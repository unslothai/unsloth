# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Causal attention on Radeon cards through Unsloth's own tiled kernels (large_head_attention.py)."""

import os
import weakref

import torch
import torch.nn.functional as F

from ..rocm_build import is_rocm_torch
from ..out_of_memory import out_of_memory_errors

__all__ = ["rocm_tiled_attention", "packed_rows_ready", "ROCM_TILED_STATS"]

# refused: calls of a head size the kernels take, on a card that uses them, that torch had to run
ROCM_TILED_STATS = {"calls": 0, "fallback": 0, "refused": 0}
_ENV = "UNSLOTH_ROCM_TILED_ATTENTION"
_ARCHS = ("gfx1151", "gfx1200", "gfx1201")
_RDNA = ("gfx103", "gfx110", "gfx115", "gfx120")
_HEAD_DIMS = (64, 128)
# Packed rows of Transformers' own attention (hf_packed_attention.py): head sizes timed per card.
_PACKED_HEAD_DIMS = {
    "gfx1151": (64, 128, 256, 512),
    "gfx1200": (64, 128),
    "gfx1201": (64, 128, 256, 512),
}
_MIN_LENGTH = 32
_ARCH_OK = {}
_CHECKED = {}
_INTERVALS = [None]
_KERNELS = []


def _arch(index):
    try:
        arch = str(torch.cuda.get_device_properties(index).gcnArchName)
    except Exception:
        return ""
    return arch.split(":", 1)[0].strip().lower()


def _arch_ok(index):
    setting = os.environ.get(_ENV, "1").strip().lower()
    if setting in ("0", "false", "no", "off"):
        return False
    key = (index, setting)
    if key not in _ARCH_OK:
        arch = _arch(index)
        _ARCH_OK[key] = arch in _ARCHS or (setting == "all" and arch.startswith(_RDNA))
    return _ARCH_OK[key]


def _kernels():
    """The kernel module, or None where Triton is missing or was turned off (_triton_off.py)."""
    if not _KERNELS:
        try:
            from . import large_head_attention as lh
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] != "triton":
                raise
            lh = None
        _KERNELS.append(lh)
    return _KERNELS[0]


def _packed_intervals(cu_seqlens, total, sliding_window):
    """First and last key of every row, int32 [1, total]; one entry is kept, layers share a batch."""
    mode = torch.is_inference_mode_enabled()
    entry = _INTERVALS[0]
    if entry is not None and cu_seqlens is not None and not cu_seqlens.is_inference():
        ref, version, *rest = entry
        if ref() is cu_seqlens and version == cu_seqlens._version:
            if rest[0] == (total, sliding_window, mode):
                return rest[1]
    rows = torch.arange(total, device = cu_seqlens.device, dtype = torch.int32)
    document = torch.searchsorted(cu_seqlens, rows, right = True) - 1
    lo = cu_seqlens[document].to(torch.int32)
    if sliding_window is not None:
        lo = torch.maximum(lo, rows - (sliding_window - 1))
    result = lo[None], rows[None]
    if not cu_seqlens.is_inference():
        _INTERVALS[0] = (
            weakref.ref(cu_seqlens),
            cu_seqlens._version,
            (total, sliding_window, mode),
            result,
        )
    return result


def _dense_intervals(batch, total, sliding_window, device):
    hi = torch.arange(total, device = device, dtype = torch.int32)
    lo = torch.zeros_like(hi)
    if sliding_window is not None:
        lo = (hi - (sliding_window - 1)).clamp_(min = 0)
    return lo.expand(batch, total).contiguous(), hi.expand(batch, total).contiguous()


def _mask_intervals(mask, batch, total, sliding_window):
    """Keys each row may see as one range [lo, hi], int32 [batch, total], or None where they are not one."""
    if mask.dim() == 4:
        from .large_head_attention import intervals_from_mask

        # The window is part of a 4D mask already.
        return intervals_from_mask(mask, batch, total)
    if mask.dim() != 2 or mask.shape != (batch, total):
        return None
    keep = mask != 0
    kept = None if mask.is_inference() else getattr(mask, "_unsloth_rocm_intervals", None)
    key = None if mask.is_inference() else (mask._version, sliding_window)
    if kept is not None and kept[0] == key:
        return kept[1]
    rows = torch.arange(total, device = mask.device, dtype = torch.int32)
    first = torch.where(keep, rows, total).amin(-1, keepdim = True)
    last = torch.where(keep, rows, -1).amax(-1, keepdim = True)
    lo, hi = first.expand(batch, total), torch.minimum(rows, last)
    if sliding_window is not None:
        lo = torch.maximum(lo, rows - (sliding_window - 1))
    alone = lo > hi
    lo, hi = (torch.where(alone, rows, x).to(torch.int32).contiguous() for x in (lo, hi))
    # One host read per batch: the layers share the mask.
    result = (lo, hi) if bool((keep.sum(-1) == (last - first)[:, 0] + 1).all()) else None
    if key is not None:
        try:
            mask._unsloth_rocm_intervals = (key, result)
        except Exception:
            pass
    return result


def _self_check(device, dtype, head_dim):
    """Two packed documents with grouped heads, output and Q / K / V gradients against fp32 math."""
    key = (device.index, dtype, head_dim)
    if key in _CHECKED:
        return _CHECKED[key]
    from . import large_head_attention as lh

    passed = False
    lengths = (150, 87)
    total = sum(lengths)
    try:
        gen = torch.Generator(device = device).manual_seed(0)
        # Detached saves: a first call inside a checkpoint must not pack these tensors into its frame.
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)
        with torch.inference_mode(False), torch.enable_grad(), hooks:
            q, k, v = (
                torch.randn(1, total, h, head_dim, device = device, dtype = dtype, generator = gen)
                .transpose(1, 2)
                .detach()
                .requires_grad_()
                for h in (4, 2, 2)
            )
            g = torch.randn(1, total, 4, head_dim, device = device, dtype = dtype, generator = gen)
            cu = torch.tensor([0, lengths[0], total], device = device, dtype = torch.int32)
            rows = torch.arange(total, device = device, dtype = torch.int32)
            lo = cu[torch.searchsorted(cu, rows, right = True) - 1][None]
            out = lh.large_head_attention(q, k, v, lo, rows[None])
            grads = torch.autograd.grad(out, (q, k, v), g)
            qf, kf, vf = (x.detach().float().requires_grad_() for x in (q, k, v))
            keep = (rows[None, :] <= rows[:, None]) & (rows[None, :] >= lo[0][:, None])
            scores = qf @ kf.repeat_interleave(2, 1).transpose(-1, -2) * head_dim**-0.5
            weights = F.softmax(scores.masked_fill(~keep, float("-inf")), dim = -1)
            ref = (weights @ vf.repeat_interleave(2, 1)).transpose(1, 2)
            ref_grads = torch.autograd.grad(ref, (qf, kf, vf), g.float())
        # Detached: autograd ops on `out` / `ref` here would also be saved into an enclosing checkpoint.
        out, ref = out.detach(), ref.detach()
        passed = all(
            bool(torch.isfinite(a).all())
            and bool((a.float() - b).abs().max() <= 0.02 * b.abs().max() + 1e-3)
            for a, b in zip((out, *grads), (ref, *ref_grads))
        )
        if not passed:
            lh._warn_once("Unsloth: the Radeon attention kernel failed its check; using torch's.")
    except out_of_memory_errors():
        return False  # says nothing about the kernel: check again on a later call
    except Exception as exc:
        lh._warn_once(f"Unsloth: the Radeon attention kernel is off ({exc}); using torch's.")
    _CHECKED[key] = passed
    return passed


def packed_rows_ready(device_index, dtype, head_dim):
    """Whether packed rows of this head size run on Unsloth's kernels: a timed Radeon whose check passed."""
    if (
        not is_rocm_torch(torch)
        or dtype not in (torch.float16, torch.bfloat16)
        or not _arch_ok(device_index)
        or head_dim not in _PACKED_HEAD_DIMS.get(_arch(device_index), _HEAD_DIMS)
        or _kernels() is None
    ):
        return False
    return _self_check(torch.device("cuda", device_index), dtype, head_dim)


def rocm_tiled_attention(
    Q,
    K,
    V,
    *,
    cu_seqlens = None,
    attention_mask = None,
    sliding_window = None,
    scale = None,
):
    """Q [B, H, T, D], K / V [B, H_kv, T, D] -> [B, T, H, D]; None when torch's attention has to run the call."""
    if not (Q.is_cuda and Q.dim() == 4 and Q.shape[-1] in _HEAD_DIMS and _arch_ok(Q.device.index)):
        return None
    out = _tiled(Q, K, V, cu_seqlens, attention_mask, sliding_window, scale)
    if out is None:
        ROCM_TILED_STATS["refused"] += 1
    return out


def _tiled(Q, K, V, cu_seqlens, attention_mask, sliding_window, scale):
    B, H, T, D = Q.shape
    if (
        T < _MIN_LENGTH
        or Q.dtype not in (torch.float16, torch.bfloat16)
        or K.dtype != Q.dtype
        or V.dtype != Q.dtype
        or K.shape != V.shape
        or K.shape[0] != B
        or K.shape[2:] != Q.shape[2:]
        or H % K.shape[1]
        or (cu_seqlens is not None and B != 1)
        # sdpa_kernel(MATH) / enable_flash_sdp(False) ask for torch's own math.
        or not torch.backends.cuda.flash_sdp_enabled()
    ):
        return None
    lh = _kernels()
    if (
        lh is None
        or lh._autocast_dtype_differs(Q)
        or max(lh._row_span(x) for x in (Q, K, V)) > lh._INT32_MAX
        or not _self_check(Q.device, Q.dtype, D)
    ):
        return None
    if sliding_window is not None and not 0 < sliding_window < T:
        sliding_window = None
    try:
        if attention_mask is not None:
            intervals = _mask_intervals(attention_mask.to(Q.device), B, T, sliding_window)
            if intervals is None:
                return None
            lo, hi = intervals
        elif cu_seqlens is None:
            lo, hi = _dense_intervals(B, T, sliding_window, Q.device)
        else:
            lo, hi = _packed_intervals(cu_seqlens, T, sliding_window)
        out = lh.large_head_attention(Q, K, V, lo, hi, scale)
        ROCM_TILED_STATS["calls"] += 1
        return out
    except out_of_memory_errors():
        ROCM_TILED_STATS["fallback"] += 1
    except Exception as exc:
        # Non-reentrant checkpointing ends a recompute by raising through the forward.
        if type(exc).__name__ in ("_StopRecomputationError", "CheckpointError"):
            raise
        ROCM_TILED_STATS["fallback"] += 1
        _CHECKED[(Q.device.index, Q.dtype, D)] = False
        lh._warn_once(f"Unsloth: the Radeon attention kernel failed ({exc}); using torch's.")
    return None
