# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Runs packed rows of transformers' sdpa / flex attention on varlen kernels when the mask allows it."""

import contextlib
import inspect
import logging
import operator
import os
import sys
import weakref

import torch

from .flash_impl import active_flash_impl
from .._gtx10_attention import in_float32, runs_in_half
from ..out_of_memory import is_out_of_memory, out_of_memory_errors

__all__ = ["enable_hf_packed_attention", "HF_PACKED_ATTENTION_STATS"]

_FLAG = "_unsloth_hf_packed_varlen"
_ENV = "UNSLOTH_HF_PACKED_VARLEN"
_ORIG_SDPA = [None]
# transformers' "flex_attention" entry (Gemma 3 trains on flex).
_ORIG_FLEX = [None]
_FLEX_ENV = "UNSLOTH_HF_PACKED_FLEX_VARLEN"
_FLEX_FLAG = "_unsloth_hf_packed_flex_varlen"
# Rows past this many tokens keep flex: the BlockMask check builds a dense T x T mask once per step.
_FLEX_CHECK_MAX_TOKENS = 16384
# Longest flex row that leaves flex without a static layout: the mask check briefly holds about 3 T x T bytes.
_FLEX_EXACT_MAX_TOKENS = 8192
# True inside _block_compile's own compiled blocks, not a user's outer compile.
IN_COMPILED_BLOCK = [False]
HF_PACKED_ATTENTION_STATS = {
    "fast": 0,
    "fallback": 0,
    "mask_checks": 0,
    "efficient": 0,
    "large_head": 0,
    "compiled": 0,
    "int32_split": 0,
    "static": 0,
}
BLOCK_VARLEN_KWARG = "_unsloth_block_varlen"
# Static layout pads the document count to its bucket, so one block CUDA graph per bucket serves every layout.
_STATIC_ENV = "UNSLOTH_HF_PACKED_STATIC"
_MOE_STATIC_ENV = "UNSLOTH_BLOCK_CUDAGRAPHS_MOE_PACKED"
_MOE_ATTENTION = "_unsloth_moe_block_attention"
_STATIC_ROWS = []
# BLOCK_VARLEN_KWARG value for rows the eager wrapper must split under the int32 limit.
_LEAVE_BLOCK = "leave"
# Layers of one window share a mask object: window -> [weakref, (cu_seqlens, versions), verdict].
_MASK_CHECK = {}
_MASK_CHECK_ROWS = 1024


def _disabled() -> bool:
    return os.environ.get(_ENV, "1").lower() in ("0", "false", "no", "off")


def _mask_is_block_causal(
    attention_mask,
    cu_seqlens,
    total,
    window = None,
) -> bool:
    """True when the mask is exactly causal (k > q - window when windowed) inside each document and closed across them."""
    if not (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.dtype == torch.bool
        and attention_mask.dim() == 4
        and attention_mask.shape[0] == 1
        and attention_mask.shape[1] == 1
        and attention_mask.shape[-2:] == (total, total)
    ):
        return False
    # Versions catch in-place edits; inference tensors have none, so are always rechecked.
    cacheable = not (torch.is_inference(attention_mask) or torch.is_inference(cu_seqlens))
    key = (attention_mask._version, cu_seqlens._version, total) if cacheable else None
    ref, checked, verdict = _MASK_CHECK.get(window, (None, None, None))
    if (
        cacheable
        and ref is not None
        and ref() is attention_mask
        and checked[0] is cu_seqlens
        and checked[1] == key
    ):
        return verdict
    HF_PACKED_ATTENTION_STATS["mask_checks"] += 1
    verdict = False
    if int(cu_seqlens[-1].item()) == total:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
        # output_size: no host sync to size the result.
        segment = torch.repeat_interleave(
            torch.arange(lengths.numel(), device = attention_mask.device),
            lengths.to(attention_mask.device),
            output_size = total,
        )
        position = torch.arange(total, device = attention_mask.device)
        # Row blocks avoid a second T x T mask; one host sync for the whole mask.
        mismatch = torch.zeros((), dtype = torch.bool, device = attention_mask.device)
        for start in range(0, total, _MASK_CHECK_ROWS):
            rows = slice(start, min(start + _MASK_CHECK_ROWS, total))
            expected = (segment[rows, None] == segment[None, :]) & (
                position[None, :] <= position[rows, None]
            )
            if window is not None:
                # transformers' sliding_window_overlay: kv_idx > q_idx - sliding_window.
                expected &= position[None, :] > position[rows, None] - window
            mismatch |= (attention_mask[0, 0, rows] != expected).any()
        verdict = not bool(mismatch)
    if cacheable:
        _MASK_CHECK[window] = [weakref.ref(attention_mask), (cu_seqlens, key), verdict]
    return verdict


def _autocast_dtype(device_type):
    try:
        enabled = torch.is_autocast_enabled(device_type)
        return torch.get_autocast_dtype(device_type) if enabled else None
    except (AttributeError, TypeError):
        return torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None


def _autocast_dtype_differs(query) -> bool:
    dtype = _autocast_dtype(query.device.type)
    return dtype is not None and dtype != query.dtype


def _autocast_float32(query, key, value):
    """Cast fp32 Q / K / V to the autocast dtype as SDPA would (fp32 q_norm / k_norm in full finetuning)."""
    if not (query.dtype == key.dtype == value.dtype == torch.float32):
        return query, key, value
    dtype = _autocast_dtype(query.device.type)
    if dtype not in (torch.float16, torch.bfloat16):
        return query, key, value
    return query.to(dtype), key.to(dtype), value.to(dtype)


_NO_WINDOW = object()


def _sliding_window(module, kwargs):
    """None, a positive int window, or _NO_WINDOW when varlen cannot take the window."""
    window = kwargs.get("sliding_window")
    if window is None:
        window = getattr(module, "sliding_window", None)
    if window is None:
        return None
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        return _NO_WINDOW
    return window


def _softcapped(module, kwargs) -> bool:
    if kwargs.get("softcap") or getattr(module, "sinks", None) is not None:
        return True
    if getattr(module, "attn_logit_softcapping", None):
        return True
    config = getattr(module, "config", None)
    return bool(getattr(config, "attn_logit_softcapping", None))


_TORCH_VARLEN = []
_TORCH_VARLEN_GQA = []
_TORCH_VARLEN_DEVICES = {}


def _torch_varlen(device):
    if not _TORCH_VARLEN:
        fn, native_gqa = None, False
        try:
            # attention_dispatch's kill switch for torch's varlen_attn covers this path too.
            if os.environ.get("UNSLOTH_TORCH_VARLEN", "1").lower() in ("0", "false", "no", "off"):
                raise ImportError
            from torch.nn.attention.varlen import varlen_attn

            # 2.11 added scale / window_size, 2.12 enable_gqa; 2.10 only had is_causal and is not used.
            parameters = inspect.signature(varlen_attn).parameters.keys()
            if {"scale", "window_size"} <= parameters:
                fn, native_gqa = varlen_attn, "enable_gqa" in parameters
        except Exception:
            fn = None
        _TORCH_VARLEN.append(fn)
        _TORCH_VARLEN_GQA[:] = [native_gqa]
    fn = _TORCH_VARLEN[0]
    if fn is None:
        return None
    ok = _TORCH_VARLEN_DEVICES.get(device.index)
    if ok is None:
        if torch.version.hip is not None:
            ok = _hip_varlen_matches(device, None)
        else:
            ok = torch.cuda.get_device_capability(device)[0] >= 8
        _TORCH_VARLEN_DEVICES[device.index] = ok
    return fn if ok else None


_HIP_WINDOW_OK = {}
_HIP_CHECK_LENGTHS = (5, 37, 22)
_HIP_CHECK_WINDOW = 8


def _document_reference(
    query,
    key,
    value,
    lengths,
    scale,
    window,
    causal = True,
):
    """fp32 causal (windowed) attention inside each document: (1, H, T, D) -> (1, T, H, D)."""
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    outs, start = [], 0
    for length in lengths:
        rows = slice(start, start + length)
        scores = (query[:, :, rows] @ key[:, :, rows].transpose(-1, -2)) * scale
        index = torch.arange(length, device = query.device)
        allowed = index[None, :] <= index[:, None] if causal else scores.new_ones((), dtype = bool)
        if window is not None:
            allowed &= index[None, :] > index[:, None] - window
        outs.append(scores.masked_fill(~allowed, float("-inf")).softmax(-1) @ value[:, :, rows])
        start += length
    return torch.cat(outs, dim = 2).transpose(1, 2)


def _hip_varlen_matches(device, window) -> bool:
    """ROCm: flash varlen runs only if its GQA forward and backward match a per-document fp32 reference."""
    fn = _TORCH_VARLEN[0]
    if fn is None:
        return False
    with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
        try:
            generator = torch.Generator().manual_seed(0)
            total, longest = sum(_HIP_CHECK_LENGTHS), max(_HIP_CHECK_LENGTHS)
            cu_seqlens = torch.tensor(
                [0, *torch.tensor(_HIP_CHECK_LENGTHS).cumsum(0).tolist()],
                dtype = torch.int32,
                device = device,
            )
            for head_dim in (128, 256):
                q, k, v = (
                    torch.randn(1, heads, total, head_dim, generator = generator)
                    .to(device, torch.bfloat16)
                    .requires_grad_()
                    for heads in (4, 2, 2)
                )
                grad = torch.randn(1, total, 4, head_dim, generator = generator).to(
                    device, torch.bfloat16
                )
                scale = head_dim**-0.5
                ref_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
                ref = _document_reference(*ref_inputs, _HIP_CHECK_LENGTHS, scale, window)
                wants = (ref, *torch.autograd.grad(ref, ref_inputs, grad.float()))
                for run in (_call_torch_varlen, None):
                    if run is None:
                        out = _flash_varlen(q, k, v, cu_seqlens, longest, scale, window)
                    else:
                        out = run(fn, q, k, v, cu_seqlens, longest, scale, window)
                    gots = (out, *torch.autograd.grad(out, (q, k, v), grad))
                    for got, want in zip(gots, wants):
                        error = (got.float() - want).abs().max()
                        if not torch.isfinite(got).all() or error > 0.02 * want.abs().max() + 1e-3:
                            return False
            return True
        except Exception:
            return False


def _hip_window_ok(device, window) -> bool:
    """Sliding windows on ROCm need their own match: flash-attn's ROCm backend lists them as work in progress."""
    if window is None or torch.version.hip is None:
        return True
    ok = _HIP_WINDOW_OK.get(device.index)
    if ok is None:
        ok = _HIP_WINDOW_OK[device.index] = _hip_varlen_matches(device, _HIP_CHECK_WINDOW)
    return ok


_EFFICIENT_ENV = "UNSLOTH_HF_PACKED_EFFICIENT"
# Above flash's 256 cap (Gemma-4 global layers are 512); wider heads are untested.
_EFFICIENT_MAX_HEAD_DIM = 512
_EFFICIENT_VARLEN = []
_ACCELERATOR_ERROR = getattr(torch, "AcceleratorError", None)  # torch 2.8+
_EFFICIENT_DEVICES = {}
_EFFICIENT_CHECKED = {}


def _efficient_before_flash(device) -> bool:
    old = _EFFICIENT_DEVICES.get(device.index)
    if old is None:
        old = torch.cuda.get_device_capability(device)[0] < 8
        _EFFICIENT_DEVICES[device.index] = old
    return old


def _efficient_varlen_matches(device, dtype, head_dim, n_heads, n_kv_heads, window, causal) -> bool:
    """Once per shape, against a per-document fp32 reference: not every torch build ships this kernel here."""
    key = (device.index, dtype, head_dim, n_heads, n_kv_heads, window is not None, causal)
    if key in _EFFICIENT_CHECKED:
        return _EFFICIENT_CHECKED[key]
    ok, lengths = False, _HIP_CHECK_LENGTHS
    window = None if window is None else _HIP_CHECK_WINDOW
    no_autocast = torch.autocast(device.type, enabled = False)
    with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks(), no_autocast:
        try:
            generator = torch.Generator().manual_seed(0)
            total, scale = sum(lengths), head_dim**-0.5
            cu_seqlens = torch.tensor(
                [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype = torch.int32, device = device
            )
            q, k, v = (
                torch.randn(1, heads, total, head_dim, generator = generator)
                .to(device, dtype)
                .requires_grad_()
                for heads in (n_heads, n_kv_heads, n_kv_heads)
            )
            grad = torch.randn(1, total, n_heads, head_dim, generator = generator).to(device, dtype)
            out = _efficient_varlen(q, k, v, cu_seqlens, max(lengths), scale, window, causal)
            gots = (out, *torch.autograd.grad(out, (q, k, v), grad))
            inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
            ref = _document_reference(*inputs, lengths, scale, window, causal)
            wants = (ref, *torch.autograd.grad(ref, inputs, grad.float()))
            ok = all(
                bool((got.float() - want).abs().max() <= 0.02 * want.abs().max() + 1e-3)
                for got, want in zip(gots, wants)
            )
        except out_of_memory_errors():
            return False  # Not cached: no verdict on the kernel.
        except RuntimeError as exc:
            if _ACCELERATOR_ERROR is not None and isinstance(exc, _ACCELERATOR_ERROR):
                raise
    _EFFICIENT_CHECKED[key] = ok
    return ok


def _efficient_varlen_takes(
    query,
    window,
    n_kv_heads = None,
    causal = True,
) -> bool:
    """SDPA's memory-efficient kernel over cu_seqlens: no T x T bias. Off under any policy asking for SDPA."""
    if os.environ.get(_EFFICIENT_ENV, "1").lower() in ("0", "false", "no", "off"):
        return False
    if not _EFFICIENT_VARLEN:
        ok = True
        try:
            schema = torch.ops.aten._efficient_attention_forward.default._schema
            names = {argument.name for argument in schema.arguments}
            ok = ok and {"cu_seqlens_q", "scale"} <= names
            schema = torch.ops.aten._efficient_attention_backward.default._schema
            ok = ok and "cu_seqlens_q" in {argument.name for argument in schema.arguments}
            # A build without the window argument still takes rows that have none.
            windows = "window_size" in names and "window_size" in {a.name for a in schema.arguments}
        except Exception:
            ok = windows = False
        _EFFICIENT_VARLEN[:] = [ok, windows]
    head_dim = query.shape[-1]
    if (
        not _EFFICIENT_VARLEN[0]
        or torch.version.hip is not None
        or head_dim > _EFFICIENT_MAX_HEAD_DIM
        or head_dim % 8 != 0
        # Its backward is nondeterministic.
        or torch.are_deterministic_algorithms_enabled()
        or not torch.backends.cuda.mem_efficient_sdp_enabled()
    ):
        return False
    if window is not None and not (_EFFICIENT_VARLEN[1:] or [True])[0]:
        return False
    before_flash = _efficient_before_flash(query.device)
    if before_flash and query.dtype not in (torch.float16, torch.float32):
        return False
    from torch.nn.attention import SDPBackend
    from .attention_dispatch import _sdpa_backend_state

    # A math-first priority (or a disabled efficient backend) for these shapes keeps SDPA.
    n_heads = query.shape[1]
    _, choice = _sdpa_backend_state(
        str(query.device), query.dtype, head_dim, n_heads, n_heads, True, False
    )
    if choice in (int(SDPBackend.MATH), -1):
        return False
    return not before_flash or _efficient_varlen_matches(
        query.device,
        query.dtype,
        head_dim,
        n_heads,
        n_heads if n_kv_heads is None else n_kv_heads,
        window,
        causal,
    )


def _efficient_before_flash_takes(module, query, key, window, kwargs) -> bool:
    """Without this, T4 / V100 / RTX 20 run the dense mask; xformers asks for flash first, so GQA never reached it."""
    from .attention_dispatch import _VARLEN_INT32_GUARD_DISABLED, _varlen_backward_overflows_int32

    if not query.is_cuda or torch.version.hip is not None:
        return False
    if not _efficient_before_flash(query.device):
        return False
    if (
        not _VARLEN_INT32_GUARD_DISABLED
        and (getattr(module, "training", False) or torch.is_grad_enabled())
        and _varlen_backward_overflows_int32(
            kwargs["packed_seq_lengths"].numel(), query.shape[2], query.shape[1], query.shape[3]
        )
    ):
        return False
    return _efficient_varlen_takes(query, window, key.shape[1])


_LH_MODULE = "unsloth.kernels.large_head_attention"


def _large_head_takes(query, key, value, dropout, window, kwargs) -> bool:
    """Reads only shapes and cached state, so it is safe while tracing."""
    lh = sys.modules.get(_LH_MODULE)
    return (
        lh is not None
        and window is None
        and not dropout
        and kwargs.get("softcap", None) is None
        and lh._enabled()
        and lh._shapes_qualify(query, key, value)
        and not lh._autocast_dtype_differs(query)
        and not lh._math_sdpa_requested()
        and lh._SELF_CHECK.get((str(query.device), query.dtype), False) is True
    )


def _large_head_varlen(
    query,
    key,
    value,
    cu_seqlens,
    scale,
    window = None,
):
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D): row r attends its document's start to r."""
    rows = torch.arange(query.shape[2], device = query.device, dtype = torch.int32)
    starts = cu_seqlens.to(device = query.device, dtype = torch.int32)
    lo = starts[(torch.searchsorted(starts, rows, right = True) - 1).clamp_min(0)]
    if window is not None:
        lo = torch.maximum(lo, rows - (window - 1))
    return (
        sys.modules[_LH_MODULE]
        .large_head_attention(query, key, value, lo[None], rows[None], scale)
        .contiguous()
    )


_TILED_ROWS_MIN = 32


def _tiled_rows_eager(device_index, dtype, head_dim):
    from ..kernels.rocm_attention import packed_rows_ready
    return packed_rows_ready(device_index, dtype, head_dim)


def _tiled_rows(query) -> bool:
    """Radeon: Unsloth's kernels read only each row's own document, torch scores the whole packed row."""
    return torch.version.hip is not None and _tiled_rows_probe(
        query.device.index, query.dtype, int(query.shape[-1])
    )


def _tiled_layer(attention, hidden_states, kwargs, dtype, head_dim, n_heads) -> bool:
    """The same question for a layer about to run compiled, before its Q / K / V exist."""
    total = hidden_states.shape[1]
    return (
        torch.version.hip is not None
        and attention.config._attn_implementation == "sdpa"
        and total >= _TILED_ROWS_MIN
        and total * n_heads * head_dim < 2**31
        and not _eager_varlen_rejects(attention, kwargs, head_dim)
        and _tiled_rows_eager(hidden_states.device.index, dtype, head_dim)
    )


def _expand_heads(x, groups):
    """Expands K / V heads as transformers' sdpa path does: query head j reads kv head j // groups."""
    if groups == 1:
        return x
    _, total, heads, head_dim = x.shape
    return x.unsqueeze(3).expand(1, total, heads, groups, head_dim).flatten(2, 3)


# The kernel's backward takes documents x longest document x heads x head_dim float32 of working memory.
_EFFICIENT_BACKWARD_EXTRA_BYTES = 256 * 2**20
_EFFICIENT_BACKWARD_PADDING = 2


def _even_groups(starts):
    """Neighbouring documents of like length as (first, end, longest)."""
    groups, first, longest = [], 0, 0
    for index, (start, stop) in enumerate(zip(starts, starts[1:])):
        grown = max(longest, stop - start)
        padded = (index + 1 - first) * grown
        if index > first and padded > _EFFICIENT_BACKWARD_PADDING * (stop - starts[first]):
            groups.append((first, index, longest))
            first, grown = index, stop - start
        longest = grown
    groups.append((first, len(starts) - 1, longest))
    return groups


def efficient_varlen_backward(rows, logsumexp, cu_seqlens, max_seqlen, philox, causal, **kwargs):
    """Gradients of Q, K, V; rows = (grad, Q, K, V, out), each (1, T, H, D). One long document beside many short
    ones runs in groups, so that the short ones are not padded to the long one."""

    def backward(rows, logsumexp, cu_seqlens, max_seqlen):
        grad, query, key, value, out = rows
        return torch.ops.aten._efficient_attention_backward(
            grad,
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            logsumexp,
            0.0,
            *philox,
            int(causal),
            False,
            **kwargs,
        )[:3]

    _, total, n_heads, head_dim = rows[1].shape
    padding = (cu_seqlens.shape[0] - 1) * max_seqlen - total
    if padding * n_heads * head_dim * 4 > _EFFICIENT_BACKWARD_EXTRA_BYTES:
        starts = cu_seqlens.tolist()
        groups = _even_groups(starts)
        if len(groups) > 1:
            parts = []
            for first, end, longest in groups:
                start, stop = starts[first], starts[end]
                if start == stop:
                    continue
                parts.append(
                    backward(
                        [x[:, start:stop] for x in rows],
                        # (documents, heads, longest document rounded up to 32)
                        logsumexp[first:end, :, : (longest + 31) // 32 * 32].contiguous(),
                        cu_seqlens[first : end + 1] - start,
                        longest,
                    )
                )
            return tuple(torch.cat(part, dim = 1) for part in zip(*parts))
    return backward(rows, logsumexp, cu_seqlens, max_seqlen)


class _EfficientVarlenAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens, max_seqlen, scale, window, causal):
        groups = query.shape[2] // key.shape[2]
        out, logsumexp, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
            query,
            _expand_heads(key, groups),
            _expand_heads(value, groups),
            None,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            int(causal),
            any(ctx.needs_input_grad[:3]),
            scale = scale,
            **({} if window is None else {"window_size": window}),
        )
        ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
        ctx.max_seqlen, ctx.scale, ctx.window, ctx.causal = max_seqlen, scale, window, causal
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        groups = query.shape[2] // key.shape[2]
        grad_q, grad_k, grad_v = efficient_varlen_backward(
            (
                grad_out.contiguous(),
                query,
                _expand_heads(key, groups),
                _expand_heads(value, groups),
                out,
            ),
            logsumexp,
            cu_seqlens,
            ctx.max_seqlen,
            (seed, offset),
            ctx.causal,
            scale = ctx.scale,
            **({} if ctx.window is None else {"window_size": ctx.window}),
        )
        if groups > 1:
            grad_k, grad_v = (
                g.unflatten(2, (-1, groups)).sum(3, dtype = torch.float32).to(g.dtype)
                for g in (grad_k, grad_v)
            )
        return grad_q, grad_k, grad_v, None, None, None, None, None


def _efficient_varlen(
    query,
    key,
    value,
    cu_seqlens,
    max_seqlen,
    scale,
    window,
    causal = True,
):
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D)."""

    def heads_last(x):
        x = x.transpose(1, 2)
        # The kernel needs a unit stride on the head dim; a refusal would turn the route off for good.
        return x if x.stride(-1) == 1 else x.contiguous()

    def attend(
        query,
        key,
        value,
        mask = None,
        part = None,
    ):
        return _EfficientVarlenAttention.apply(
            query,
            key,
            value,
            cu_seqlens.to(torch.int32),
            int(max_seqlen),
            float(scale),
            window,
            causal,
        )

    query, key, value = heads_last(query), heads_last(key), heads_last(value)
    if runs_in_half(query):
        split = query.shape[2] == key.shape[2]
        return in_float32(attend, query, key, value, 2 if split else 0, split)
    return attend(query, key, value)


_SDPA_MATH = []


def _sdpa_requested(
    query,
    key,
    tiled = False,
) -> bool:
    """True when deterministic mode or the SDPA backend settings ask for SDPA itself, so no varlen kernel may run."""
    return _sdpa_policy_requested(
        query.device, query.dtype, query.shape[-1], query.shape[1], key.shape[1], tiled
    )


def _sdpa_policy_requested(
    device,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    tiled = False,
) -> bool:
    """Reads process state, so never call it while tracing."""
    if torch.are_deterministic_algorithms_enabled():
        return True
    if tiled:  # torch takes its math path for shapes its own kernels lack, ours have them
        return not torch.backends.cuda.flash_sdp_enabled()
    if not _SDPA_MATH:
        from torch.nn.attention import SDPBackend
        from .attention_dispatch import _sdpa_backend_state
        _SDPA_MATH[:] = [int(SDPBackend.MATH), _sdpa_backend_state]
    math, backend_state = _SDPA_MATH
    flash, choice = backend_state(
        str(device),
        dtype,
        head_dim,
        n_heads,
        n_kv_heads,
        True,
        n_heads != n_kv_heads,
    )
    return not flash or choice == math


def _eager_varlen_rejects(module, kwargs, head_dim) -> bool:
    """Layers _static_window always refuses: leaving a compiled block for them only adds a graph break."""
    dropout = getattr(module, "attention_dropout", 0) if getattr(module, "training", False) else 0
    return bool(
        head_dim % 8 != 0
        or dropout
        or getattr(module, "is_causal", True) is False
        or kwargs.get("position_bias") is not None
        or _softcapped(module, kwargs)
    )


def _static_window(module, query, key, value, dropout, is_causal, kwargs):
    """The window when a varlen kernel can take the call, else _NO_WINDOW; reads no tensor data, so safe in tracing."""
    bsz, n_heads, q_len, head_dim = query.shape
    window = _sliding_window(module, kwargs)
    if (
        bsz == 1
        and q_len > 0
        and query.is_cuda
        and query.device == key.device == value.device
        and key.shape[0] == value.shape[0] == 1
        and key.shape[1] == value.shape[1]
        and key.shape[2] == value.shape[2] == q_len
        # Not MLA (192 / 128).
        and key.shape[-1] == value.shape[-1] == head_dim
        and head_dim % 8 == 0
        and query.dtype in (torch.float16, torch.bfloat16)
        and query.dtype == key.dtype == value.dtype
        and not _autocast_dtype_differs(query)
        and not dropout
        and is_causal is not False
        and getattr(module, "is_causal", True)
        and kwargs.get("position_bias") is None
        and kwargs.get("cache") is None
        and kwargs.get("past_key_values") is None
        and n_heads % key.shape[1] == 0
        and not _softcapped(module, kwargs)
    ):
        return window
    return _NO_WINDOW


def _call_torch_varlen(torch_varlen, query, key, value, cu_seqlens, max_seqlen, scale, window):
    n_heads, n_kv_heads = query.shape[1], key.shape[1]
    gqa, k_in, v_in = {}, key, value
    if n_kv_heads != n_heads:
        if not _TORCH_VARLEN_GQA or _TORCH_VARLEN_GQA[0]:
            gqa = {"enable_gqa": True}
        else:
            # torch 2.11: no enable_gqa, so repeat the K/V heads as transformers' sdpa path does.
            k_in = key.repeat_interleave(n_heads // n_kv_heads, dim = 1)
            v_in = value.repeat_interleave(n_heads // n_kv_heads, dim = 1)
    out = torch_varlen(
        query[0].transpose(0, 1),
        k_in[0].transpose(0, 1),
        v_in[0].transpose(0, 1),
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        scale = scale,
        window_size = (-1, 0) if window is None else (window - 1, 0),
        **gqa,
    )
    return out.unsqueeze(0)


def _flash_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window):
    """Calls the aten op directly: varlen_attn's Python custom op adds host time per call. Takes grouped K / V."""
    query, key, value = (x[0].transpose(0, 1) for x in (query, key, value))
    # Op's fake kernel follows input layout, so FA4 / FA3 need contiguous rows under compile.
    if torch.compiler.is_compiling() and active_flash_impl() is not None:
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    out = torch.ops.aten._flash_attention_forward(
        query,
        key,
        value,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        0.0,
        False,
        False,
        scale = scale,
        # Causal through the window: right 0, left unbounded or window - 1 (transformers' overlay).
        window_size_left = -1 if window is None else window - 1,
        window_size_right = 0,
    )[0]
    return out.unsqueeze(0)


def _int32_safe_groups(lengths, n_heads, head_dim):
    """Groups as (first, end, start token, stop token, longest); None when one document alone overflows int32."""
    from .attention_dispatch import _varlen_backward_overflows_int32

    groups, first, start, tokens, longest = [], 0, 0, 0, 0
    for index, length in enumerate(lengths):
        if index > first and _varlen_backward_overflows_int32(
            index - first + 1, tokens + length, n_heads, head_dim
        ):
            groups.append((first, index, start, start + tokens, longest))
            first, start, tokens, longest = index, start + tokens, 0, 0
        if index == first and _varlen_backward_overflows_int32(1, length, n_heads, head_dim):
            return None
        tokens += length
        longest = max(longest, length)
    groups.append((first, len(lengths), start, start + tokens, longest))
    return groups


def _run_document_groups(run, query, key, value, seq_info, groups):
    """Documents attend only inside themselves, so groups run separately on rebased cu_seqlens and are joined back."""
    lengths, cu_seqlens, _ = seq_info
    outs = []
    for first, end, start, stop, longest in groups:
        rows = slice(start, stop)
        info = (lengths[first:end], cu_seqlens[first : end + 1] - start, longest)
        outs.append(run(query[:, :, rows], key[:, :, rows], value[:, :, rows], info))
    HF_PACKED_ATTENTION_STATS["int32_split"] += 1
    return torch.cat(outs, dim = 1)


def _sdpa_packed_varlen(
    module,
    query,
    key,
    value,
    attention_mask,
    *args,
    dropout = 0.0,
    scaling = None,
    is_causal = None,
    **kwargs,
):
    orig = _ORIG_SDPA[0]
    if args:
        # Positional dropout / scaling / is_causal (and later parameters) go back exactly as given.
        named = {"dropout": dropout, "scaling": scaling, "is_causal": is_causal}
        for name in list(named)[: len(args)]:
            named.pop(name)
        if kwargs.get("packed_seq_lengths") is not None and not torch.compiler.is_compiling():
            HF_PACKED_ATTENTION_STATS["fallback"] += 1
        return orig(module, query, key, value, attention_mask, *args, **named, **kwargs)
    block_varlen = kwargs.pop(BLOCK_VARLEN_KWARG, None)
    if isinstance(block_varlen, str):
        if torch.compiler.is_compiling() and not _disabled():
            return _sdpa_packed_varlen_eager(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout = dropout,
                scaling = scaling,
                is_causal = is_causal,
                **kwargs,
            )
        block_varlen = None
    # Fallback gets the uncast Q / K / V so GQA's dK / dV reduce in fp32 after repeat_kv.
    given = (query, key, value)
    if kwargs.get("packed_seq_lengths") is not None and not _disabled():
        query, key, value = _autocast_float32(query, key, value)
    # Before any counter while tracing: Dynamo would guard on it and recompile every forward.
    if block_varlen is not None and torch.compiler.is_compiling() and not _disabled():
        window = _static_window(module, query, key, value, dropout, is_causal, kwargs)
        if window is not _NO_WINDOW and _tiled_rows(query):
            scale = query.shape[-1] ** -0.5 if scaling is None else scaling
            return _large_head_varlen(query, key, value, block_varlen[0], scale, window), None
        if (
            window is not _NO_WINDOW
            and query.shape[-1] <= 256
            and _varlen_in_graph(
                query.device.index,
                query.dtype,
                int(query.shape[-1]),
                int(query.shape[1]),
                int(key.shape[1]),
                window,
                active_flash_impl(),
            )
        ):
            scale = query.shape[-1] ** -0.5 if scaling is None else scaling
            cu_seqlens, max_seqlen = block_varlen
            if isinstance(max_seqlen, torch.Tensor):
                max_seqlen = max_seqlen.shape[0]
            return _flash_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window), None
        if query.shape[-1] > 256 and _large_head_takes(query, key, value, dropout, window, kwargs):
            scale = query.shape[-1] ** -0.5 if scaling is None else scaling
            return _large_head_varlen(query, key, value, block_varlen[0], scale), None
    if (
        IN_COMPILED_BLOCK[0]
        and torch.compiler.is_compiling()
        and kwargs.get("packed_seq_lengths") is not None
        and not _disabled()
        and _leaves_block(
            query.device.type,
            query.device.index,
            query.dtype,
            int(query.shape[-1]),
            _window_key(module, kwargs),
        )
    ):
        return _sdpa_packed_varlen_eager(
            module,
            *given,
            attention_mask,
            dropout = dropout,
            scaling = scaling,
            is_causal = is_causal,
            **kwargs,
        )
    if kwargs.get("packed_seq_lengths") is None or _disabled() or torch.compiler.is_compiling():
        return orig(
            module,
            *given,
            attention_mask,
            dropout = dropout,
            scaling = scaling,
            is_causal = is_causal,
            **kwargs,
        )
    from .flash_impl import flash_impl_allows
    from .attention_dispatch import (
        _VARLEN_INT32_GUARD_DISABLED,
        FLASH_VARLEN,
        XFORMERS,
        _varlen_backward_overflows_int32,
        select_attention_backend,
    )
    from .packing import get_packed_info_from_kwargs

    bsz, n_heads, q_len, head_dim = query.shape
    seq_info = torch_varlen = backend = groups = None
    efficient = large_head = False
    window = _static_window(module, query, key, value, dropout, is_causal, kwargs)
    if window is not _NO_WINDOW:
        if (
            torch.version.hip is not None
            and q_len >= _TILED_ROWS_MIN
            and q_len * n_heads * head_dim < 2**31
            and not _sdpa_requested(query, key, True)
            and _tiled_rows(query)
        ):
            large_head = efficient = True
        elif head_dim > 256:
            large_head = _large_head_takes(query, key, value, dropout, window, kwargs)
            efficient = large_head or _efficient_varlen_takes(query, window, key.shape[1])
        elif _efficient_before_flash_takes(module, query, key, window, kwargs):
            efficient = True
        elif not _sdpa_requested(query, key):
            torch_varlen = _torch_varlen(query.device)
            if torch_varlen is not None and not _hip_window_ok(query.device, window):
                torch_varlen = None
            # An FA4 / FA3 impl behind torch's flash op lacks some shapes (sm100: hd 136-248, hd256 + window).
            refused = torch_varlen is not None and not flash_impl_allows(
                head_dim, window, query.device
            )
            if refused:
                torch_varlen = None
            backend = select_attention_backend(use_varlen = True)
            # flash-attn's ROCm backend lists sliding windows as work in progress: windowed rows keep sdpa there.
            if window is not None and torch.version.hip is not None:
                backend = None
            # Flash-2 varlen backward faults past int32; keyed on grad mode so checkpoint recompute agrees.
            if (
                not _VARLEN_INT32_GUARD_DISABLED
                and (getattr(module, "training", False) or torch.is_grad_enabled())
                and _varlen_backward_overflows_int32(
                    kwargs["packed_seq_lengths"].numel(), q_len, n_heads, head_dim
                )
            ):
                from .packing import _host_segment_lengths
                refused, groups = (
                    False,
                    _int32_safe_groups(
                        _host_segment_lengths(kwargs["packed_seq_lengths"]), n_heads, head_dim
                    ),
                )
                if groups is None:
                    torch_varlen, backend = None, None
            if refused and backend not in (FLASH_VARLEN, XFORMERS):
                efficient = _efficient_varlen_takes(query, window, key.shape[1])
        if efficient or torch_varlen is not None or backend in (FLASH_VARLEN, XFORMERS):
            seq_info = get_packed_info_from_kwargs(kwargs, query.device)
    if seq_info is None or not _mask_is_block_causal(attention_mask, seq_info[1], q_len, window):
        HF_PACKED_ATTENTION_STATS["fallback"] += 1
        return orig(
            module,
            *given,
            attention_mask,
            dropout = dropout,
            scaling = scaling,
            is_causal = is_causal,
            **kwargs,
        )
    HF_PACKED_ATTENTION_STATS["fast"] += 1
    scale = head_dim**-0.5 if scaling is None else scaling
    n_kv_heads = key.shape[1]
    _, cu_seqlens, max_seqlen = seq_info
    if large_head:
        HF_PACKED_ATTENTION_STATS["large_head"] += 1
        return _large_head_varlen(query, key, value, cu_seqlens, scale, window), None
    if efficient:
        try:
            out = _efficient_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window)
        except out_of_memory_errors():
            raise
        except RuntimeError as exc:
            # A CUDA fault is not a refusal: let it surface.
            if _ACCELERATOR_ERROR is not None and isinstance(exc, _ACCELERATOR_ERROR):
                raise
            # A build without this kernel shape refuses at forward: stop using it, this call goes to sdpa.
            _EFFICIENT_VARLEN[:] = [False]
            logging.getLogger(__name__).warning(
                f"Unsloth: efficient varlen attention unavailable, packed rows past head dim 256 use sdpa ({exc})"
            )
            HF_PACKED_ATTENTION_STATS["fast"] -= 1
            HF_PACKED_ATTENTION_STATS["fallback"] += 1
            return orig(
                module,
                *given,
                attention_mask,
                dropout = dropout,
                scaling = scaling,
                is_causal = is_causal,
                **kwargs,
            )
        HF_PACKED_ATTENTION_STATS["efficient"] += 1
        return out, None
    if torch_varlen is not None:
        try:
            if groups is None:
                out = _call_torch_varlen(
                    torch_varlen, query, key, value, cu_seqlens, max_seqlen, scale, window
                )
            else:
                out = _run_document_groups(
                    lambda q, k, v, info: _call_torch_varlen(
                        torch_varlen, q, k, v, info[1], info[2], scale, window
                    ),
                    query,
                    key,
                    value,
                    seq_info,
                    groups,
                )
        except out_of_memory_errors():
            raise
        except RuntimeError as exc:
            if _ACCELERATOR_ERROR is not None and isinstance(exc, _ACCELERATOR_ERROR):
                raise
            # Varlen on cuDNN refuses causal GQA: stop using it and send the call to sdpa.
            _TORCH_VARLEN[:] = [None]
            logging.getLogger(__name__).info(f"Unsloth: torch varlen_attn unavailable ({exc})")
            HF_PACKED_ATTENTION_STATS["fast"] -= 1
            HF_PACKED_ATTENTION_STATS["fallback"] += 1
            return orig(
                module,
                *given,
                attention_mask,
                dropout = dropout,
                scaling = scaling,
                is_causal = is_causal,
                **kwargs,
            )
        return out, None
    from .attention_dispatch import AttentionConfig, AttentionContext, run_attention

    config = AttentionConfig(
        backend = backend,
        n_kv_heads = n_kv_heads,
        n_groups = n_heads // n_kv_heads,
        flash_varlen_kwargs = {
            "dropout_p": 0.0,
            "causal": True,
            "softmax_scale": scale,
            **({} if window is None else {"window_size": (window - 1, 0)}),
        },
        sdpa_kwargs = {"scale": scale},
        xformers_kwargs = {"scale": scale},
    )

    def dispatch(query, key, value, seq_info):
        context = AttentionContext(
            bsz = 1,
            q_len = query.shape[2],
            kv_seq_len = query.shape[2],
            n_heads = n_heads,
            head_dim = head_dim,
            # xformers' backward (reentrant checkpoint, even under no_grad) rejects grouped 5D.
            requires_grad = query.requires_grad or key.requires_grad or value.requires_grad,
            seq_info = seq_info,
            attention_mask = None,
            causal_mask = None,
            sliding_window = window,
        )
        return run_attention(config = config, context = context, Q = query, K = key, V = value)

    if groups is None:
        out = dispatch(query, key, value, seq_info)
    else:
        out = _run_document_groups(dispatch, query, key, value, seq_info, groups)
    return out.contiguous(), None


_sdpa_packed_varlen_eager = torch.compiler.disable(_sdpa_packed_varlen)

# Compiled cuDNN SDPA over a dense mask builds a plan per new length, slowly before torch 2.13.
_SLOW_CUDNN_PLANS = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 13)
_LEAVES_BLOCK = {}


def _window_key(module, kwargs):
    window = _sliding_window(module, kwargs)
    return -1 if window is _NO_WINDOW else window


def _leaves_block_eager(device_type, device_index, dtype, head_dim, window):
    """Packed rows leave a compiled block only to dodge slow cuDNN plans, when an eager varlen kernel exists."""
    key = (device_type, device_index, dtype, head_dim, window)
    if key not in _LEAVES_BLOCK:
        _LEAVES_BLOCK[key] = _leaves_block_probe(*key)
    return _LEAVES_BLOCK[key]


def _leaves_block_probe(device_type, device_index, dtype, head_dim, window):
    if (
        not _SLOW_CUDNN_PLANS
        or device_type != "cuda"
        or window == -1
        or head_dim % 8
        or head_dim > 256
    ):
        return False
    try:
        from .flash_impl import flash_impl_allows
        from .attention_dispatch import FLASH_VARLEN, XFORMERS, select_attention_backend
        from torch.nn.attention import SDPBackend

        device = torch.device("cuda", device_index)
        kernel = _torch_varlen(device) is not None and flash_impl_allows(head_dim, window, device)
        if not kernel and select_attention_backend(use_varlen = True) not in (FLASH_VARLEN, XFORMERS):
            return False
        q = torch.zeros(1, 2, 64, head_dim, device = device, dtype = dtype, requires_grad = True)
        mask = torch.ones(64, 64, dtype = torch.bool, device = device).tril()[None, None]
        choice = torch._fused_sdp_choice(q, q, q, attn_mask = mask, dropout_p = 0.0, is_causal = False)
        return choice == int(SDPBackend.CUDNN_ATTENTION)
    except Exception:
        return False


def _constant_probe(fn):
    """assume_constant_result takes only Python constants; operator.index specialises a SymInt, int() does not."""
    constant = torch._dynamo.assume_constant_result(fn)

    def probe(*args):
        return constant(
            *(
                operator.index(arg)
                if isinstance(arg, (int, torch.SymInt)) and not isinstance(arg, bool)
                else arg
                for arg in args
            )
        )

    probe.__name__, probe.__qualname__, probe.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
    return probe


# Baked in at trace time. Not an lru_cache: Dynamo traces those via __wrapped__ (fake tensors).
_leaves_block = _constant_probe(_leaves_block_eager)
_tiled_rows_probe = _constant_probe(_tiled_rows_eager)

_VARLEN_IN_GRAPH = {}


def _varlen_in_graph_eager(
    device_index,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    window,
    impl = None,
):
    # impl is the FA4 / FA3 behind torch's flash op when probed; each needs its own cached answer.
    key = (device_index, dtype, head_dim, n_heads, n_kv_heads, window, impl)
    if key not in _VARLEN_IN_GRAPH:
        from .attention_dispatch import _wait_for_memory, _waits_for_memory

        if _waits_for_memory("graph", key):
            return False
        ok = _varlen_in_graph_probe(*key[:-1])
        if ok is None:
            return _wait_for_memory("graph", key)
        _VARLEN_IN_GRAPH[key] = ok
    return _VARLEN_IN_GRAPH[key]


def _no_saved_tensor_hooks():
    # Only the innermost pair applies. Pushing raises while torch has hooks disabled: keep the ambient state.
    enabled = getattr(torch._C._autograd, "_saved_tensors_hooks_is_enabled", lambda: True)
    if enabled():
        return torch.autograd.graph.saved_tensors_hooks(_detach_saved, _identity)
    return contextlib.nullcontext()


def _detach_saved(tensor):
    # Pack hook returning its input forms a cycle gc cannot break; an unrun probe graph leaks.
    return tensor.detach()


def _identity(tensor):
    return tensor


def _varlen_in_graph_probe(device_index, dtype, head_dim, n_heads, n_kv_heads, window):
    """Runs a real forward and backward: a build that refuses at run time would fail inside the compiled graph."""
    # Force grad on: the result is cached for all grad modes and the first trace may be under no_grad.
    with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
        try:
            from .flash_impl import flash_impl_allows

            device = torch.device("cuda", device_index)
            torch_varlen = _torch_varlen(device)
            # Hardware and build only: the sdpa policy can change, block_varlen_kwargs checks it each step.
            if (
                torch_varlen is None
                or not _hip_window_ok(device, window)
                or not flash_impl_allows(head_dim, window, device)
            ):
                return False
            query = torch.zeros(1, n_heads, 16, head_dim, device = device, dtype = dtype)
            key = torch.zeros(1, n_kv_heads, 16, head_dim, device = device, dtype = dtype)
            query.requires_grad_()
            cu_seqlens = torch.tensor([0, 7, 16], dtype = torch.int32, device = device)
            out = _flash_varlen(query, key, key, cu_seqlens, 9, 1.0, window)
            out.float().sum().backward()
            return _flash_meta_matches(query, key, cu_seqlens, 9, window)
        except Exception as error:
            return None if is_out_of_memory(error) else False


def _flash_meta_matches(
    query,
    key,
    cu_seqlens,
    max_seqlen,
    window,
    op = None,
) -> bool:
    """Compiled graphs assert the fake kernel's output shapes; ROCm's varlen returns a logsumexp of another rank."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    op = torch.ops.aten._flash_attention_forward if op is None else op
    query, key = (x[0].transpose(0, 1).detach() for x in (query, key))
    # Same layout _flash_varlen gives FA4 / FA3 under compile.
    if active_flash_impl() is not None:
        query, key = query.contiguous(), key.contiguous()
    args = (query, key, key, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0, False, False)
    kwargs = {
        "scale": 1.0,
        "window_size_left": -1 if window is None else window - 1,
        "window_size_right": 0,
    }
    with torch.no_grad():
        real = op(*args, **kwargs)
        with FakeTensorMode() as mode:
            fake = op(*(mode.from_tensor(a) if torch.is_tensor(a) else a for a in args), **kwargs)
    return all(tuple(r.shape) == tuple(f.shape) for r, f in zip(real[:2], fake[:2]))


_varlen_in_graph = _constant_probe(_varlen_in_graph_eager)


def block_varlen_kwargs(layer, hidden_states, kwargs):
    """Call eagerly before a compiled block: (cu_seqlens, max_seqlen carrier), None (dense path) or _LEAVE_BLOCK."""
    seq_lengths, mask = kwargs.get("packed_seq_lengths"), kwargs.get("attention_mask")
    attention = getattr(layer, "self_attn", None)
    # Layers of one forward (and its checkpoint recompute) share the lengths and their window's mask.
    window = _sliding_window(attention, kwargs) if attention is not None else None
    # Per-layer eligibility (head_dim, dropout, sinks, softcap) changes the result on ROCm: key on it too.
    head_dim = getattr(attention, "head_dim", None)
    key = (
        window,
        head_dim,
        isinstance(head_dim, int) and _eager_varlen_rejects(attention, kwargs, head_dim),
    )
    entry = _BLOCK_PREP.get(key)
    if (
        entry is not None
        # Live tensors only: a dead weakref is None, and so is a missing mask.
        and isinstance(seq_lengths, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        and entry[0]() is seq_lengths
        and entry[1]() is mask
        and entry[2] == (hidden_states.device, seq_lengths._version, mask._version)
        # cu_seqlens built under inference_mode cannot be saved for a training step's backward.
        and (not entry[4] or torch.is_inference_mode_enabled())
        # sdpa_kernel / deterministic mode can change between calls on the same tensors.
        and (entry[5] is None or _sdpa_policy_requested(*entry[5]) == entry[6])
    ):
        if isinstance(entry[3], tuple):
            HF_PACKED_ATTENTION_STATS["compiled"] += 1
        return entry[3]
    policy = []
    result = _block_varlen_prepare(layer, attention, hidden_states, kwargs, policy)
    if (
        isinstance(seq_lengths, torch.Tensor)
        and isinstance(mask, torch.Tensor)
        # Versions catch in-place edits; inference tensors have none, so are always rechecked.
        and not (torch.is_inference(seq_lengths) or torch.is_inference(mask))
        and not _disabled()
    ):
        # Weak: the T x T mask must not outlive its step.
        _BLOCK_PREP[key] = (
            weakref.ref(seq_lengths),
            weakref.ref(mask),
            (hidden_states.device, seq_lengths._version, mask._version),
            result,
            torch.is_inference_mode_enabled(),
            *(policy[0] if policy else (None, None)),
        )
    return result


_BLOCK_PREP = {}


def _head_counts(attention, config):
    """(heads, kv heads) per layer: Gemma-4 unified raises on the global kv count."""
    n_heads = getattr(config, "num_attention_heads", None)
    groups = getattr(attention, "num_key_value_groups", None)
    if (
        isinstance(n_heads, int)
        and isinstance(groups, int)
        and groups > 0
        and n_heads % groups == 0
    ):
        return n_heads, n_heads // groups
    try:
        return n_heads, getattr(config, "num_key_value_heads", None) or n_heads
    except Exception:
        return n_heads, None


def _block_varlen_prepare(
    layer,
    attention,
    hidden_states,
    kwargs,
    policy = None,
):
    config = getattr(attention, "config", None)
    impl = getattr(config, "_attn_implementation", None)
    _moe_block_static(layer, attention)
    if (
        _disabled()
        or (
            _ORIG_SDPA[0] if impl == "sdpa" else _ORIG_FLEX[0] if impl == "flex_attention" else None
        )
        is None
        or kwargs.get("packed_seq_lengths") is None
        or not isinstance(hidden_states, torch.Tensor)
        or not hidden_states.is_cuda
        or hidden_states.dim() != 3
        or hidden_states.shape[0] != 1
    ):
        return None
    window = _sliding_window(attention, kwargs)
    if window is _NO_WINDOW:
        return None
    from .attention_dispatch import (
        _VARLEN_INT32_GUARD_DISABLED,
        _varlen_backward_overflows_int32,
        _waits_for_memory,
    )
    from .packing import get_packed_info_from_kwargs

    total = hidden_states.shape[1]
    head_dim = getattr(attention, "head_dim", None)
    n_heads, n_kv_heads = _head_counts(attention, config)
    if not all(isinstance(n, int) for n in (head_dim, n_heads, n_kv_heads)):
        return None
    # SDPA runs in the autocast dtype when autocast casts fp32 activations (_autocast_float32).
    dtype = hidden_states.dtype
    if dtype == torch.float32:
        dtype = _autocast_dtype(hidden_states.device.type) or dtype
        dtype = dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
    tiled = _tiled_layer(attention, hidden_states, kwargs, dtype, head_dim, n_heads)
    if not tiled and (
        _torch_varlen(hidden_states.device) is None
        or not _hip_window_ok(hidden_states.device, window)
    ):
        return None
    policy_args = (hidden_states.device, dtype, head_dim, n_heads, n_kv_heads, tiled)
    wants_sdpa = _sdpa_policy_requested(*policy_args)
    if policy is not None:
        policy.append((policy_args, wants_sdpa))
    if wants_sdpa:
        return None
    if (
        not tiled
        and not _VARLEN_INT32_GUARD_DISABLED
        and _varlen_backward_overflows_int32(
            kwargs["packed_seq_lengths"].numel(), total, n_heads, head_dim
        )
    ):
        from .packing import _host_segment_lengths

        # Splitting documents inside the graph would need per-step shapes, so the eager wrapper splits them.
        lengths = _host_segment_lengths(kwargs["packed_seq_lengths"])
        return None if _int32_safe_groups(lengths, n_heads, head_dim) is None else _LEAVE_BLOCK
    seq_info = get_packed_info_from_kwargs(kwargs, hidden_states.device)
    if seq_info is None:
        return None
    if impl == "flex_attention":
        # Check eligibility before the mask: the mask check builds a dense mask.
        flex_exact = _flex_exact_row_ok(
            attention, kwargs, hidden_states, dtype, head_dim, n_heads, n_kv_heads, window
        )
        if torch.version.hip is not None or not (
            flex_exact
            or _static_row_ok(
                attention, kwargs, hidden_states, dtype, head_dim, n_heads, n_kv_heads, window
            )
        ):
            return None
        if not _block_mask_is_block_causal(
            kwargs.get("attention_mask"), seq_info[1], total, window
        ):
            return None
    elif not _mask_is_block_causal(kwargs.get("attention_mask"), seq_info[1], total, window):
        return None
    shape = (
        hidden_states.device.index, dtype, head_dim, n_heads, n_kv_heads, window, active_flash_impl(),
    )  # fmt: skip
    if (
        not tiled
        and dtype in (torch.float16, torch.bfloat16)
        and head_dim <= 256
        and not _varlen_in_graph(*shape)
        and (torch.version.hip is not None or _waits_for_memory("graph", shape))
    ):
        # ROCm builds whose flash varlen mismatches its fake kernel cannot trace it, so the eager wrapper runs it.
        # So too on out of memory: tracing now would keep the slow path in the compiled block.
        return None if _eager_varlen_rejects(attention, kwargs, head_dim) else _LEAVE_BLOCK
    _, cu_seqlens, max_seqlen = seq_info
    static = _static_row_ok(
        attention, kwargs, hidden_states, dtype, head_dim, n_heads, n_kv_heads, window
    )
    if static:
        padded = _static_layout(cu_seqlens, total, n_heads, head_dim)
        static = padded is not None
        if static:
            cu_seqlens, max_seqlen = padded, total
    if impl == "flex_attention" and not (static or flex_exact):
        return None
    # The segment count changes every step: one graph for all of them.
    torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
    # The carrier's dynamic length avoids a recompile per new max; min 2 avoids specialising on 1.
    carrier = torch.empty(max(int(max_seqlen), 2), dtype = torch.uint8, device = hidden_states.device)
    torch._dynamo.maybe_mark_dynamic(carrier, 0)
    HF_PACKED_ATTENTION_STATS["compiled"] += 1
    if static:
        HF_PACKED_ATTENTION_STATS["static"] += 1
        _STATIC_ROWS[:] = [ref for ref in _STATIC_ROWS if ref() is not None]
        _STATIC_ROWS.append(weakref.ref(cu_seqlens))
    return cu_seqlens, carrier


# Weak ref to the BlockMask kept out of the running compiled block, and whether a traced call wanted it.
_HELD_BLOCK_MASK = [None]
_BLOCK_MASK_WANTED = [False]


def with_block_varlen(kwargs, varlen):
    """Drops the BlockMask and packed_seq_lengths, unused by varlen: dynamo guards on both and would recompile."""
    kwargs = {**kwargs, BLOCK_VARLEN_KWARG: varlen}
    mask = kwargs.get("attention_mask")
    _HELD_BLOCK_MASK[0] = None
    if (
        isinstance(varlen, tuple)
        and type(mask).__name__ == "BlockMask"
        and not _BLOCK_MASK_WANTED[0]
        and _flex_varlen_outermost()
    ):
        _HELD_BLOCK_MASK[0] = weakref.ref(mask)
        kwargs["attention_mask"] = kwargs["packed_seq_lengths"] = None
    return kwargs


def _flex_varlen_outermost() -> bool:
    """Another flex wrapper seeing the call first could take the missing mask for a plain causal row."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        return ALL_ATTENTION_FUNCTIONS.get("flex_attention") is _flex_packed_varlen
    except Exception:
        return False


@torch._dynamo.disable
def _flex_with_held_mask(module, query, key, value, *args, **kwargs):
    """A block that got no BlockMask but does not run varlen gets flex with the real mask here."""
    held = _HELD_BLOCK_MASK[0]
    mask = None if held is None else held()
    if mask is not None:
        _BLOCK_MASK_WANTED[0] = True
    return _ORIG_FLEX[0](module, query, key, value, mask, *args, **kwargs)


_BLOCK_MASK_CHECK = {}


def _block_mask_is_block_causal(
    block_mask,
    cu_seqlens,
    total,
    window = None,
) -> bool:
    """True when the BlockMask's mask_mod, evaluated densely, is exactly the block causal (windowed) mask."""
    if (
        type(block_mask).__name__ != "BlockMask"
        or not callable(getattr(block_mask, "mask_mod", None))
        or total > _FLEX_CHECK_MAX_TOKENS
        # transformers may round the BlockMask's lengths up to its block size: only the first total rows matter.
        or len(getattr(block_mask, "shape", ())) != 4
        or block_mask.shape[0] != 1
        or min(block_mask.shape[-2:]) < total
    ):
        return False
    key = (cu_seqlens._version, total)
    ref, checked, verdict = _BLOCK_MASK_CHECK.get(window, (None, None, None))
    if ref is not None and ref() is block_mask and checked[0] is cu_seqlens and checked[1] == key:
        return verdict
    verdict = False
    try:
        from torch.nn.attention.flex_attention import create_mask
        with torch.no_grad():
            dense = create_mask(block_mask.mask_mod, 1, 1, total, total, device = cu_seqlens.device)
        verdict = _mask_is_block_causal(dense.bool(), cu_seqlens, total, window)
    except Exception:
        verdict = False
    _BLOCK_MASK_CHECK[window] = [weakref.ref(block_mask), (cu_seqlens, key), verdict]
    return verdict


def _flex_packed_varlen(module, query, key, value, attention_mask, *args, **kwargs):
    """Relies on block_varlen_kwargs having checked that the BlockMask is block causal."""
    block_varlen = kwargs.pop(BLOCK_VARLEN_KWARG, None)
    orig = _ORIG_FLEX[0]
    if (
        isinstance(block_varlen, tuple)
        and not args
        and torch.compiler.is_compiling()
        and not _disabled()
        and _flex_varlen_enabled()
    ):
        query, key, value = _autocast_float32(query, key, value)
        dropout = kwargs.get("dropout", 0.0)
        window = _static_window(module, query, key, value, dropout, kwargs.get("is_causal"), kwargs)
        if (
            window is not _NO_WINDOW
            and query.shape[-1] <= 256
            and _varlen_in_graph(
                query.device.index,
                query.dtype,
                int(query.shape[-1]),
                int(query.shape[1]),
                int(key.shape[1]),
                window,
                active_flash_impl(),
            )
        ):
            scaling = kwargs.get("scaling")
            scale = query.shape[-1] ** -0.5 if scaling is None else scaling
            cu_seqlens, max_seqlen = block_varlen
            if isinstance(max_seqlen, torch.Tensor):
                max_seqlen = max_seqlen.shape[0]
            return _flash_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window), None
    if attention_mask is None and isinstance(block_varlen, tuple):
        return _flex_with_held_mask(module, query, key, value, *args, **kwargs)
    return orig(module, query, key, value, attention_mask, *args, **kwargs)


def _flex_varlen_enabled() -> bool:
    return os.environ.get(_FLEX_ENV, "1").lower() not in ("0", "false", "no", "off")


def _enable_flex_packed_varlen(attention_functions) -> None:
    if not _flex_varlen_enabled():
        return
    current = attention_functions.get("flex_attention", None)
    if current is None or getattr(current, _FLEX_FLAG, False) or _ORIG_FLEX[0] is not None:
        return
    _ORIG_FLEX[0] = current
    try:
        for name, value in vars(current).items():
            if name.startswith(("_unsloth_", "__unsloth_")):
                setattr(_flex_packed_varlen, name, value)
    except Exception:
        pass
    setattr(_flex_packed_varlen, _FLEX_FLAG, True)
    attention_functions["flex_attention"] = _flex_packed_varlen


def _moe_block_static(layer, attention) -> bool:
    if not isinstance(layer, torch.nn.Module) or not isinstance(attention, torch.nn.Module):
        return False
    moe = attention.__dict__.get(_MOE_ATTENTION)
    if moe is None:
        in_moe_model = getattr(
            sys.modules.get("unsloth.models._block_compile"), "in_moe_model", lambda layer: False
        )
        moe = any("experts" in m._modules for m in layer.modules()) or in_moe_model(layer)
        attention.__dict__[_MOE_ATTENTION] = moe
    return moe


def _static_enabled(impl = "flex_attention", moe = False) -> bool:
    value = os.environ.get(_STATIC_ENV, "").lower()
    if value in ("0", "false", "no", "off"):
        return False
    if moe and os.environ.get(_MOE_STATIC_ENV, "1").lower() not in ("0", "false", "no", "off"):
        allowed = getattr(
            sys.modules.get("unsloth.models._block_compile"), "moe_packed_layout_ok", None
        )
        if allowed is None or allowed():
            return True
    return impl == "flex_attention" or value in ("1", "true", "yes", "on")


def _static_layout_wanted(hidden_states) -> bool:
    """The row is at a block CUDA graph bucket length while graphs may still turn on."""
    if (
        not _static_enabled()
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 3
    ):
        return False
    from .attention_dispatch import _packed_static_layout

    return _packed_static_layout(hidden_states.shape[1])


def _static_row_ok(attention, kwargs, hidden_states, dtype, head_dim, n_heads, n_kv_heads, window):
    """A static layout keeps this layer's traced attention on flash varlen and bit-identical: the call takes
    the in-graph kernel (dtype, head dim, no softcap / dropout), and the kernel gives the same rows and grads
    with empty documents appended and max_seqlen = total. Other rows keep their exact cu_seqlens."""
    attn_impl = getattr(getattr(attention, "config", None), "_attn_implementation", None)
    if (
        torch.version.hip is not None
        or not _static_enabled(attn_impl, getattr(attention, _MOE_ATTENTION, False))
        or dtype not in (torch.float16, torch.bfloat16)
        or head_dim > 256
        or _eager_varlen_rejects(attention, kwargs, head_dim)
        or not _static_layout_wanted(hidden_states)
    ):
        return False
    from .attention_dispatch import _packed_static_ok_eager

    index, impl = hidden_states.device.index, active_flash_impl()
    return _varlen_in_graph_eager(
        index, dtype, head_dim, n_heads, n_kv_heads, window, impl
    ) and _packed_static_ok_eager(index, dtype, head_dim, n_heads, n_kv_heads, window, impl)


def _flex_exact_row_ok(
    attention, kwargs, hidden_states, dtype, head_dim, n_heads, n_kv_heads, window
):
    """A flex row outside the bucket layout can run flash varlen in the block too, with its exact cu_seqlens."""
    return (
        torch.version.hip is None
        and _flex_varlen_enabled()
        and dtype in (torch.float16, torch.bfloat16)
        and head_dim <= 256
        and hidden_states.shape[1] <= _FLEX_EXACT_MAX_TOKENS
        and not _eager_varlen_rejects(attention, kwargs, head_dim)
        and _varlen_in_graph_eager(
            hidden_states.device.index,
            dtype,
            head_dim,
            n_heads,
            n_kv_heads,
            window,
            active_flash_impl(),
        )
    )


def _static_cu_seqlens(cu_seqlens):
    """Empty documents up to the block graph's document bucket (each attends nothing)."""
    module = sys.modules.get("unsloth.models._block_compile")
    docs = cu_seqlens.numel() - 1
    pad = module.graph_doc_bucket(docs) - docs if module is not None else 0
    if pad > 0:
        cu_seqlens = torch.cat([cu_seqlens, cu_seqlens[-1:].expand(pad)])
    return cu_seqlens


def _static_layout(cu_seqlens, total, n_heads, head_dim):
    """None when the padded document count overflows flash varlen's int32 backward."""
    from .attention_dispatch import _VARLEN_INT32_GUARD_DISABLED, _varlen_backward_overflows_int32

    padded = _static_cu_seqlens(cu_seqlens)
    if not _VARLEN_INT32_GUARD_DISABLED and _varlen_backward_overflows_int32(
        padded.numel() - 1, total, n_heads, head_dim
    ):
        return None
    return padded


def block_varlen_static(varlen) -> bool:
    return (
        isinstance(varlen, tuple)
        and len(varlen) == 2
        and isinstance(varlen[0], torch.Tensor)
        and any(ref() is varlen[0] for ref in _STATIC_ROWS)
    )


def enable_hf_packed_attention() -> bool:
    """Wrap transformers' "sdpa" attention entry once. True when the wrapper is installed."""
    if _disabled():
        return False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except Exception:
        return False
    try:
        _enable_flex_packed_varlen(ALL_ATTENTION_FUNCTIONS)
    except Exception:
        pass
    current = ALL_ATTENTION_FUNCTIONS.get("sdpa", None)
    if current is None:
        return False
    # gemma-4's router drops our sentinel, so re-wrapping would loop through its original.
    if getattr(current, _FLAG, False) or _ORIG_SDPA[0] is not None:
        return True
    _ORIG_SDPA[0] = current
    # Zoo sdpa routers re-run per load and check their sentinel on the installed entry: forward them.
    try:
        for name, value in vars(current).items():
            if name.startswith(("_unsloth_", "__unsloth_")):
                setattr(_sdpa_packed_varlen, name, value)
    except Exception:
        pass
    setattr(_sdpa_packed_varlen, _FLAG, True)
    # Direct assignment: register() does not update the mapping layers read.
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_packed_varlen
    return True
