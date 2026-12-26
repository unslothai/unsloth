# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Shared helpers for attention backend selection and execution."""

from __future__ import annotations

import contextlib
import functools
import math
import operator
import os
import sys
import weakref
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.utils.checkpoint
from torch import Tensor
import torch.nn.functional as F
from packaging.version import Version

from ..device_type import DEVICE_TYPE, distributed_launch
from ..import_fixes import _unmask_rows_attending_to_nothing
from ..models._utils import *
from ..models._utils import _BF16_BY_DEVICE, _BF16_LACKING_DEVICES
from ..context_parallel import get_cp_manager
from .ulysses import ulysses_attention
from .rocm_sdpa_check import rocm_sdpa_verdict  # noqa: F401  (re-exported)
from ..utils.packing import (
    PACKED_BLOCK_KWARG,
    PackedVarlen,
    _built_in_inference_mode,
    _cache_hit,
    build_sdpa_packed_attention_mask,
    build_xformers_block_causal_mask,
    cover_padded_cu_seqlens,
    get_packed_info_from_kwargs,
    move_xformers_attention_bias,
    packed_block_mask,
    packed_segment_lengths,
)

flash_attn_func = None
flash_attn_varlen_func = None
if HAS_FLASH_ATTENTION:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
HAS_XFORMERS = xformers is not None

# True while a traced block's attention runs eagerly (saved-attention graph break): keep traced dispatch.
_AS_TRACED = [False]


def _compiling():
    return torch.compiler.is_compiling() or _AS_TRACED[0]


def _xformers_runs_on_device(device = "cuda", supports_bf16 = None) -> bool:
    """One tiny attention forward + backward; True iff both xformers kernels actually run here.
    A build can ship the forward kernel for a card but not the backward one, which would pass a
    forward-only probe and then fail on the first training step."""
    try:
        # Pre-Ampere (sm < 80) has no bfloat16 attention kernel but runs xformers in float16.
        if supports_bf16 is None:
            supports_bf16 = SUPPORTS_BFLOAT16
        dtype = torch.bfloat16 if supports_bf16 else torch.float16
        # The lazy per-device probe can run during generation, so force autograd on here.
        with torch.inference_mode(False), torch.enable_grad():
            q = torch.zeros((1, 8, 1, 64), device = device, dtype = dtype, requires_grad = True)
            attn_bias = xformers.attn_bias.BlockDiagonalCausalMask.from_seqlens([8])
            out = xformers_attention(q, q, q, attn_bias = attn_bias)
            out.backward(torch.ones_like(out))
        # Launches are async, so synchronize or a deferred kernel failure escapes this probe.
        torch.cuda.synchronize(device)
        return True
    except Exception:
        return False


def _xformers_fa3_enabled() -> bool:
    return getattr(xformers, "_get_use_fa3", lambda: True)()


def _xformers_disabled_for_capability(
    capability,
    probe = _xformers_runs_on_device,
    fa3_enabled = _xformers_fa3_enabled,
) -> bool:
    # At sm_120 (RTX 50-series) xformers' cutlass op is capability-rejected (it caps at sm_90) and its
    # flash-2 op runs only if the build ships an sm_120 kernel, so run one real forward + backward to decide.
    # On sm_90 FA3 is off only for builds without sm_90a (_utils), which may also ship no sm_90 kernel
    # at all (conda-forge xformers >= 0.0.33), so probe those too; elsewhere xformers works.
    if capability[0] >= 12 or (tuple(capability) == (9, 0) and not fa3_enabled()):
        return not probe()
    return False


# FlashAttention always wins in select_attention_backend, so skip the probe when installed.
if HAS_XFORMERS and not HAS_FLASH_ATTENTION and torch.cuda.is_available():
    if _xformers_disabled_for_capability(torch.cuda.get_device_capability()):
        HAS_XFORMERS = False

# On sm_100+ (B200, sm_120) xformers' fp32-capable cutlass op is capability-rejected and only its
# fp16/bf16 flash-2 op runs, so fp32 Q/K/V (DoRA, #1013) must be downcast there; below sm_100
# cutlass handles fp32 natively. Device 0 only: _xformers_rejects_fp32 reads Q's card.
_XFORMERS_FP32_UNSUPPORTED = (
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
)


def _original_checkpoint():
    """torch's own checkpoint even if it was replaced before this import: Unsloth's versions can offload
    all of Q / K / V per chunk. By code, not __module__, which a functools.wraps wrapper copies."""
    module = torch.utils.checkpoint
    for name in ("checkpoint", "_unsloth_pristine_checkpoint", "_old_checkpoint"):
        func = getattr(module, name, None)
        for _ in range(16):
            if func is None:
                break
            if getattr(func, "__globals__", {}).get("__name__") in (
                "torch._compile",
                module.__name__,
            ):
                return func
            func = getattr(func, "__wrapped__", None) or getattr(func, "_unsloth_original", None)
    return module.checkpoint


_torch_checkpoint = _original_checkpoint()

# Math-only ROCm calls (gfx1200) whose (..., Lq, Lk) scores exceed the budget run in row chunks of the smaller size.
# Two limits: split just above its own size, a call trains up to 1.33x slower than in one piece (gfx1151).
_ROCM_MATH_SCORES_BUDGET = 512 << 20
_ROCM_MATH_CHUNK_BYTES = 128 << 20
# torch takes the first six positionally; scale and enable_gqa are keyword-only.
_SDPA_POSITIONAL = 6
_SDPA_ARG_NAMES = (
    "query",
    "key",
    "value",
    "attn_mask",
    "dropout_p",
    "is_causal",
    "scale",
    "enable_gqa",
)


def _sdpa_rows(sdpa, query, key, value, attn_mask, is_causal, start, stop, kwargs):
    dtype = query.dtype
    query = query[..., start:stop, :].to(key.dtype)
    if is_causal:
        keys = min(stop, key.shape[-2])
        key, value = key[..., :keys, :], value[..., :keys, :]
        rows = torch.arange(start, stop, device = query.device)
        attn_mask = rows[:, None] >= torch.arange(keys, device = query.device)[None, :]
    elif isinstance(attn_mask, Tensor) and attn_mask.dim() >= 2 and attn_mask.shape[-2] != 1:
        attn_mask = attn_mask[..., start:stop, :]
    out = sdpa(query, key, value, attn_mask = attn_mask, **kwargs)
    # Autocast picks the output dtype itself, whatever the inputs were.
    return out if torch.is_autocast_enabled(out.device.type) else out.to(dtype)


def _math_sdpa_rows(*part):
    # Checkpoint replays this in backward, after the caller's sdpa_kernel scope has exited.
    with _sdpa_kernel(_CUDNN_FREE_BACKENDS[4]):
        return _sdpa_rows(*part)


def _rocm_chunked_math_sdpa(sdpa, args, kwargs):
    """sdpa(*args, **kwargs) in query-row chunks when its scores exceed the budget, else None."""
    if len(args) > _SDPA_POSITIONAL or torch.compiler.is_compiling():
        return None
    call = dict(zip(_SDPA_ARG_NAMES, args))
    if set(call) & set(kwargs) or set(kwargs) - set(_SDPA_ARG_NAMES):
        return None
    call.update(kwargs)
    query, key, value = call.pop("query", None), call.pop("key", None), call.pop("value", None)
    if not all(
        isinstance(t, Tensor) and t.dim() >= 2 and not t.is_nested and t.dtype == query.dtype
        for t in (query, key, value)
    ):
        return None
    if call.pop("dropout_p", 0.0):
        return None
    attn_mask = call.pop("attn_mask", None)
    is_causal = bool(call.pop("is_causal", False))
    if is_causal and attn_mask is not None:
        return None
    q_len = query.shape[-2]
    row_bytes = math.prod(query.shape[:-2]) * key.shape[-2] * 4
    if row_bytes * q_len <= _ROCM_MATH_SCORES_BUDGET:
        return None
    chunk = max(1, _ROCM_MATH_CHUNK_BYTES // row_bytes)
    inputs = (query, key, value) + ((attn_mask,) if isinstance(attn_mask, Tensor) else ())
    recompute = torch.is_grad_enabled() and any(t.requires_grad for t in inputs)
    if query.dtype in (torch.float16, torch.bfloat16):
        # Math runs in fp32. Converted once, so the chunks' K / V gradients also add up in fp32.
        key, value = key.float(), value.float()
        if isinstance(attn_mask, Tensor) and attn_mask.is_floating_point():
            attn_mask = attn_mask.float()
    outs = []
    for start in range(0, q_len, chunk):
        part = (
            sdpa,
            query,
            key,
            value,
            attn_mask,
            is_causal,
            start,
            min(start + chunk, q_len),
            call,
        )
        if recompute:
            # No dropout here, so nothing random to replay: skip reading and restoring the device RNG.
            outs.append(
                _torch_checkpoint(
                    _math_sdpa_rows,
                    *part,
                    use_reentrant = False,
                    preserve_rng_state = False,
                )
            )
        else:
            outs.append(_sdpa_rows(*part))
    return torch.cat(outs, dim = -2)


def _rocm_guarded_sdpa(sdpa, index, args, kwargs):
    with _sdpa_kernel(_CUDNN_FREE_BACKENDS[index]):
        if index == 4:  # math only
            out = _rocm_chunked_math_sdpa(sdpa, args, kwargs)
            if out is not None:
                return out
        return sdpa(*args, **kwargs)


def scaled_dot_product_attention(*args, **kwargs):
    """The only SDPA entry point here (tests/utils/test_rocm_sdpa_check.py enforces it), so ROCm
    kernels refused by rocm_sdpa_check stay out of every call."""
    # Resolved per call: context_parallel monkey patches torch.nn.functional.
    if _ROCM_SDPA_GUARD and args and isinstance(args[0], Tensor) and args[0].is_cuda:
        index = _rocm_sdpa_index(args[0].device.index)
        if _CUDNN_FREE_BACKENDS[index] is not None:
            return _rocm_guarded_sdpa(F.scaled_dot_product_attention, index, args, kwargs)
    return F.scaled_dot_product_attention(*args, **kwargs)


# ROCm: AOTriton kernels that failed rocm_sdpa_check on a device are kept out of every SDPA call here.
_ROCM_SDPA_GUARD = torch.version.hip is not None


def _rocm_training_contiguous(Q: Tensor, K: Tensor, V: Tensor):
    """ROCm: AOTriton's flash backward is slow on strided views, so copy only for calls that will backward."""
    if (
        _ROCM_SDPA_GUARD
        and torch.is_grad_enabled()
        and (Q.requires_grad or K.requires_grad or V.requires_grad)
    ):
        return Q.contiguous(), K.contiguous(), V.contiguous()
    return Q, K, V


def _avoids_cudnn(Q, training):
    """Training calls on SM100 run without cuDNN attention (_training_sdpa); probes must match."""
    return bool(training) and Q.is_cuda and Q.device.index in _NO_CUDNN_TRAINING


# torch < 2.14 compiled masked SDPA backward faults on an unaligned bias; pad the call to a multiple of 8.
_MASKED_SDPA_ALIGNMENT = 8
_MASKED_SDPA_NEEDS_ALIGNMENT = Version(torch.__version__.split("+")[0]) < Version("2.14.0")


def _masked_sdpa_needs_alignment(Q, K, attn_mask):
    return (
        _MASKED_SDPA_NEEDS_ALIGNMENT
        and isinstance(attn_mask, torch.Tensor)
        and Q.is_cuda
        and Q.shape[-2] == K.shape[-2]
        and torch.compiler.is_compiling()
    )


def _segment_training_sdpa(*args, **kwargs):
    """Packed segments skip the no-flash cuDNN route: cuDNN loses on small calls (RTX 5090 SFT: 1.29x slower)."""
    return _training_sdpa(*args, _no_flash_cudnn = False, **kwargs)


def _training_sdpa(
    *args,
    _no_flash_cudnn = True,
    **kwargs,
):
    """Avoid per-length cuDNN planning on SM100 training calls, including traced forwards."""
    if len(args) >= 3 and _masked_sdpa_needs_alignment(args[0], args[1], kwargs.get("attn_mask")):
        # Pad 2..9, never 0 or 1: dynamo specialises those and recompiles.
        Q, K, V = args[:3]
        q_len = Q.shape[-2]
        pad = 2 + (-q_len - 2) % _MASKED_SDPA_ALIGNMENT
        Q, K, V = (F.pad(x, (0, 0, 0, pad)) for x in (Q, K, V))
        kwargs = {**kwargs, "attn_mask": _padded_bucket_mask(kwargs["attn_mask"], pad)}
        return _training_sdpa_call(Q, K, V, *args[3:], _no_flash_cudnn = _no_flash_cudnn, **kwargs)[
            ..., :q_len, :
        ]
    return _training_sdpa_call(*args, _no_flash_cudnn = _no_flash_cudnn, **kwargs)


def _training_sdpa_call(
    *args,
    _no_flash_cudnn = True,
    **kwargs,
):
    if args and _avoids_cudnn(args[0], True):
        # Narrows the caller's sdpa_kernel policy (MATH stays math); cuDNN-only runs as asked.
        backends = _CUDNN_FREE_BACKENDS[_cudnn_free_index()]
        if backends is not None:
            with _sdpa_kernel(backends):
                return scaled_dot_product_attention(*args, **kwargs)
    if _no_flash_cudnn and len(args) >= 3 and _no_flash_cudnn_applies(*args[:3], **kwargs):
        # Length-bucketed to bound cuDNN's per-length plans; aligned lengths are not padded.
        if torch.compiler.is_compiling():
            return _cudnn_first_graph_node(*args, **kwargs)
        out = _cudnn_first_eager(*args, **kwargs)
        if out is not None:
            return out
    if len(args) >= 3 and _cudnn_length_bucket_applies(*args[:3], **kwargs):
        return _cudnn_length_bucketed_sdpa(*args, **kwargs)
    return scaled_dot_product_attention(*args, **kwargs)


def _cudnn_first_sdpa(*args, **kwargs):
    q_len = args[0].shape[-2]
    aligned = type(q_len) is int and q_len % max(_CUDNN_LENGTH_BUCKET, 1) == 0
    if _CUDNN_LENGTH_BUCKET and not aligned:
        return _cudnn_length_bucketed_sdpa(*args, **kwargs)
    return scaled_dot_product_attention(*args, **kwargs)


# Shape classes whose cuDNN-first call raised (plan rejected; out of memory is not kept): they keep
# the caller's order. Keyed on (device, dtype, batch, heads, kv heads, head_dim, length bucket).
_NO_FLASH_CUDNN_FAILED = set()


def _cudnn_first_class(Q, K):
    bucket = max(_CUDNN_LENGTH_BUCKET, 1)
    q_len = Q.shape[-2]
    return (
        Q.device.index,
        Q.dtype,
        Q.shape[0],
        Q.shape[1],
        K.shape[1],
        Q.shape[-1],
        (q_len + bucket - 1) // bucket,
    )


def _cudnn_first_eager(*args, **kwargs):
    """cuDNN ahead of mem-efficient only for this call; None when the caller's order must run instead."""
    if _NO_FLASH_CUDNN_FAILED and _cudnn_first_class(args[0], args[1]) in _NO_FLASH_CUDNN_FAILED:
        return None
    orders = _cudnn_first_orders()
    if orders is None:
        return None
    # Only the priority order changes: the caller's enabled backends are never written.
    torch._C._set_sdp_priority_order(orders[1])
    try:
        return _cudnn_first_sdpa(*args, **kwargs)
    except RuntimeError as error:
        # The probe ran one small shape; a larger one can still be rejected. Running out of memory is
        # transient (fragmentation, a neighbour's tensors): that shape class tries cuDNN again later.
        if not _is_out_of_memory(error):
            _NO_FLASH_CUDNN_FAILED.add(_cudnn_first_class(args[0], args[1]))
    finally:
        torch._C._set_sdp_priority_order(orders[0])
    return _cudnn_free_retry(*args, **kwargs)


def _is_out_of_memory(error):
    return isinstance(error, _OUT_OF_MEMORY) or "out of memory" in str(error).lower()


def _cudnn_free_retry(*args, **kwargs):
    """The call cuDNN-first raised on, again without cuDNN (the caller's order could pick it once more);
    the caller's own policy is only narrowed. A caller that enabled only cuDNN keeps it."""
    backends = [
        b
        for b, flag in (
            (_SDPBackend.FLASH_ATTENTION, torch.backends.cuda.flash_sdp_enabled),
            (_SDPBackend.EFFICIENT_ATTENTION, torch.backends.cuda.mem_efficient_sdp_enabled),
            (_SDPBackend.MATH, torch.backends.cuda.math_sdp_enabled),
        )
        if flag()
    ]
    if not backends:
        return scaled_dot_product_attention(*args, **kwargs)
    with _sdpa_kernel(backends):
        return scaled_dot_product_attention(*args, **kwargs)


def _cudnn_first_graph_node(*args, **kwargs):
    """One graph node (allow_in_graph): reads the caller's policy at run time, and restores the order
    even when tracing or the call raises (paired enter / exit nodes leaked it on a failed trace).
    A declining policy takes the eager fallthrough: bucketed only if the caller's pick is cuDNN, so
    sdpa_kernel(MATH) runs unpadded and sdpa_kernel(CUDNN_ATTENTION) keeps its length buckets."""
    orders = _cudnn_first_orders()
    if orders is None:
        if len(args) >= 3 and _cudnn_length_bucket_applies(*args[:3], **kwargs):
            return _cudnn_length_bucketed_sdpa(*args, **kwargs)
        return scaled_dot_product_attention(*args, **kwargs)
    torch._C._set_sdp_priority_order(orders[1])
    try:
        return _cudnn_first_sdpa(*args, **kwargs)
    finally:
        torch._C._set_sdp_priority_order(orders[0])


if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "allow_in_graph"):
    _cudnn_first_graph_node = torch._dynamo.allow_in_graph(_cudnn_first_graph_node)


def _no_flash_cudnn_applies(
    Q,
    K,
    V,
    attn_mask = None,
    dropout_p = 0.0,
    is_causal = False,
    **kwargs,
):
    if not _NO_FLASH_CUDNN_TRAINING or attn_mask is not None or dropout_p or not is_causal:
        return False
    if not (isinstance(Q, Tensor) and Q.is_cuda and Q.device.index in _NO_FLASH_CUDNN_TRAINING):
        return False
    if Q.dim() != 4 or K.dim() != 4 or V.dim() != 4 or Q.shape[-2] != K.shape[-2]:
        return False
    if Q.shape[0] * Q.shape[1] * Q.shape[-2] * Q.shape[-2] < _NO_FLASH_CUDNN_MIN_WORK:
        return False
    if Q.dtype not in (torch.float16, torch.bfloat16) or K.dtype != Q.dtype or V.dtype != Q.dtype:
        return False
    # Sequence shards under context parallelism must not be length-padded.
    if get_cp_manager() is not None:
        return False
    # Eager: the caller's policy before the probe, so under sdpa_kernel(MATH) and the like nothing else
    # runs. Compiled: a graph replays with no guard on the policy, so _cudnn_first_graph_node reads
    # it at run time instead of baking the policy seen while tracing.
    if not torch.compiler.is_compiling() and _cudnn_first_orders() is None:
        return False
    enable_gqa = True if kwargs.get("enable_gqa", False) else False
    # Compiled: the answer is baked into the graph, so the probe must settle it (no transient decline).
    settle = True if torch.compiler.is_compiling() else False
    return _no_flash_cudnn_ok(
        str(Q.device), Q.dtype, Q.shape[-1], Q.shape[1], K.shape[1], enable_gqa, settle
    )


def _inference_sdpa(*args, **kwargs):
    """Non-training SDPA: a prefill also pays cuDNN's per-length plan, so it is bucketed too."""
    if len(args) >= 3 and _cudnn_length_bucket_applies(*args[:3], **kwargs):
        return _cudnn_length_bucketed_sdpa(*args, **kwargs)
    return scaled_dot_product_attention(*args, **kwargs)


# Wherever SDPA picks cuDNN attention for a training call (H100 on torch 2.14: the default
# priority), every new sequence length builds a new cuDNN plan, ~170 ms forward plus backward on
# H100. Padded batches change length every step, so that cost landed on nearly every step. Padding
# Q / K / V along the sequence to a multiple of this bucket bounds the plans to max_len / bucket.
# Causal calls: causal masking hides the padded keys. Masked calls (GRPO / DPO padding): the mask is
# padded too (new keys masked out, new query rows attend everything and get zero gradient). 0 disables.
try:
    _CUDNN_LENGTH_BUCKET = max(int(os.environ.get("UNSLOTH_SDPA_CUDNN_BUCKET", "128")), 0)
except ValueError:
    _CUDNN_LENGTH_BUCKET = 128


def _cudnn_length_bucket_applies(
    Q,
    K,
    V,
    attn_mask = None,
    dropout_p = 0.0,
    is_causal = False,
    **kwargs,
):
    if not _CUDNN_LENGTH_BUCKET or _CUDNN_CHOICE is None:
        return False
    # Under context parallelism the tensors can be sequence shards: padding a shard would put unmasked
    # zero keys inside the global sequence.
    if get_cp_manager() is not None:
        return False
    if dropout_p or (attn_mask is None) != bool(is_causal):
        return False
    if not (isinstance(Q, Tensor) and Q.is_cuda and Q.dim() == 4 and K.dim() == 4 and V.dim() == 4):
        return False
    if Q.dtype not in (torch.float16, torch.bfloat16) or Q.shape[-2] != K.shape[-2]:
        return False
    enable_gqa = True if kwargs.get("enable_gqa", False) else False
    if attn_mask is not None:
        if not _cudnn_bucket_mask_ok(attn_mask, Q, K):
            return False
        needs_grad = torch.is_grad_enabled() and (
            Q.requires_grad or K.requires_grad or V.requires_grad
        )
        choice = _sdpa_masked_choice(
            str(Q.device),
            Q.dtype,
            Q.shape[-1],
            Q.shape[1],
            K.shape[1],
            enable_gqa,
            True if needs_grad else False,
        )
        return choice == _CUDNN_CHOICE
    _, choice = _sdpa_backend_state(
        str(Q.device),
        Q.dtype,
        Q.shape[-1],
        Q.shape[1],
        K.shape[1],
        True,
        enable_gqa,
    )
    return choice == _CUDNN_CHOICE


def _cudnn_bucket_mask_ok(attn_mask, Q, K):
    """Per-batch 4D padding masks only (bool or Q-dtype additive, no grad). Batch-shared cached masks
    are skipped: a padded copy per layer would multiply their memory."""
    if not isinstance(attn_mask, Tensor) or attn_mask.dim() != 4 or attn_mask.requires_grad:
        return False
    if attn_mask.dtype != torch.bool and attn_mask.dtype != Q.dtype:
        return False
    if attn_mask.device != Q.device or attn_mask.shape[-1] != K.shape[-2]:
        return False
    if attn_mask.shape[-2] != 1 and attn_mask.shape[-2] != Q.shape[-2]:
        return False
    if Q.shape[0] == 1 or attn_mask.shape[0] != Q.shape[0]:
        return False
    return attn_mask.shape[1] == 1 or attn_mask.shape[1] == Q.shape[1]


def _sdpa_masked_choice(device, dtype, head_dim, n_heads, n_kv_heads, enable_gqa, needs_grad):
    """SDPBackend SDPA picks for a masked, non-causal call with these shapes (-1 if unknown)."""
    cuda = torch.backends.cuda
    backends = (
        cuda.flash_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        tuple(getattr(torch._C, "_get_sdp_priority_order", tuple)()),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    gqa, mha = _sdpa_gqa_choices(
        device, dtype, head_dim, n_heads, n_kv_heads, False, True, needs_grad, 0.0, backends
    )
    return gqa if enable_gqa else mha


def _cudnn_length_bucketed_sdpa(
    Q,
    K,
    V,
    attn_mask = None,
    dropout_p = 0.0,
    is_causal = False,
    **kwargs,
):
    # Pad 1..bucket rows, never 0 (dynamo specialises it); exact multiples get a spare bucket.
    q_len = Q.shape[-2]
    pad = _CUDNN_LENGTH_BUCKET - q_len % _CUDNN_LENGTH_BUCKET
    Q, K, V = (F.pad(x, (0, 0, 0, pad)) for x in (Q, K, V))
    if attn_mask is None:
        out = scaled_dot_product_attention(Q, K, V, is_causal = True, **kwargs)
        return out[..., :q_len, :]
    padded = _padded_bucket_mask(attn_mask, pad)
    out = scaled_dot_product_attention(Q, K, V, attn_mask = padded, **kwargs)
    return out[..., :q_len, :]


def _padded_bucket_mask(attn_mask, pad):
    # Padded query rows attend everything (no fully masked row) and are sliced off; padded keys are masked.
    rows, k_len = attn_mask.shape[-2], attn_mask.shape[-1]
    shape = (*attn_mask.shape[:-2], rows if rows == 1 else rows + pad, k_len + pad)
    if attn_mask.dtype == torch.bool:
        padded = attn_mask.new_ones(shape)
        padded[..., :rows, k_len:] = False
    else:
        padded = attn_mask.new_zeros(shape)
        padded[..., :rows, k_len:] = torch.finfo(attn_mask.dtype).min
    padded[..., :rows, :k_len] = attn_mask
    return padded


def _rerouted_sdpa(*args, **kwargs):
    """Compiled xformers stand-in: avoid cuDNN's per-length planning."""
    backends = _CUDNN_FREE_BACKENDS[_cudnn_free_index()]
    if backends is None:
        return scaled_dot_product_attention(*args, **kwargs)
    with _sdpa_kernel(backends):
        return scaled_dot_product_attention(*args, **kwargs)


# Module level: reading SDPBackend's attributes while traced breaks the graph.
try:
    from torch.nn.attention import SDPBackend as _SDPBackend, sdpa_kernel as _sdpa_kernel

    _XFORMERS_LIKE_BACKENDS = [
        _SDPBackend.FLASH_ATTENTION,
        _SDPBackend.EFFICIENT_ATTENTION,
        _SDPBackend.MATH,
    ]
    _CUDNN_FREE_BACKENDS = (None,) + tuple(
        [b for j, b in enumerate(_XFORMERS_LIKE_BACKENDS) if i >> j & 1] for i in range(1, 8)
    )
    _CUDNN_CHOICE = (
        int(_SDPBackend.CUDNN_ATTENTION) if hasattr(_SDPBackend, "CUDNN_ATTENTION") else None
    )
    _CUDNN_FIRST_BACKENDS = (
        [_SDPBackend.CUDNN_ATTENTION, _SDPBackend.EFFICIENT_ATTENTION, _SDPBackend.MATH]
        if _CUDNN_CHOICE is not None
        else None
    )
except Exception:
    _rerouted_sdpa = scaled_dot_product_attention
    _CUDNN_FREE_BACKENDS = (None,) * 8
    _CUDNN_CHOICE = None
    _CUDNN_FIRST_BACKENDS = None

# torch's built-in priority order (ATen's sdp_priority_order initialiser), never the order seen at
# import: unsloth can be imported inside a caller's sdpa_kernel(set_priority = True) scope.
_DEFAULT_SDP_ORDER = _SDP_ENABLED_FLAGS = _EFFICIENT_CHOICE = None
if _CUDNN_FIRST_BACKENDS is not None:
    try:
        _stock = tuple(
            int(getattr(_SDPBackend, name))
            for name in (
                "FLASH_ATTENTION",
                "EFFICIENT_ATTENTION",
                "MATH",
                "CUDNN_ATTENTION",
                "OVERRIDEABLE",
            )
            if hasattr(_SDPBackend, name)
        )
        _current = tuple(torch._C._get_sdp_priority_order())
        # torch < 2.9 lists 4 backends in a 5-slot array, so the last slot is zero (MATH): [1, 2, 0, 3, 0].
        _legacy = _stock[:4] + (int(_SDPBackend.MATH),) * (len(_current) - 4)
        for _candidate in (_stock, _legacy):
            if sorted(_current) == sorted(_candidate):
                _DEFAULT_SDP_ORDER = _candidate
                break
        else:
            # A torch whose order holds other backends has another default: the route stays off.
            raise ValueError
        _EFFICIENT_CHOICE = int(_SDPBackend.EFFICIENT_ATTENTION)
        _SDP_ENABLED_FLAGS = (
            (int(_SDPBackend.MATH), torch.backends.cuda.math_sdp_enabled),
            (int(_SDPBackend.FLASH_ATTENTION), torch.backends.cuda.flash_sdp_enabled),
            (_EFFICIENT_CHOICE, torch.backends.cuda.mem_efficient_sdp_enabled),
            (_CUDNN_CHOICE, torch.backends.cuda.cudnn_sdp_enabled),
        )
        if _CUDNN_CHOICE not in _DEFAULT_SDP_ORDER or _EFFICIENT_CHOICE not in _DEFAULT_SDP_ORDER:
            raise ValueError
    except Exception:
        _DEFAULT_SDP_ORDER = _SDP_ENABLED_FLAGS = _EFFICIENT_CHOICE = None


def _per_device_backends(capabilities):
    """(flash runs, xformers runs, xformers rejects fp32, bf16 kernels) per CUDA device index, or None
    when every device has device 0's capability class, so homogeneous hosts never consult the table.
    xformers runs is None where it needs a probe on that card, taken on first dispatch there."""
    if len({(c[0] >= 8, c[0] >= 10, c[0] >= 12) for c in capabilities}) < 2:
        return None
    table = []
    for index, capability in enumerate(capabilities):
        flash = HAS_FLASH_ATTENTION and capability[0] >= 8
        xformers_ok = HAS_XFORMERS
        # Device 0 was probed above; xformers only serves another sm_120 card when flash cannot.
        if xformers_ok and index > 0 and not flash and capability[0] >= 12:
            xformers_ok = None
        table.append((flash, xformers_ok, capability[0] >= 10, capability[0] >= 8))
    if all(row == table[0] for row in table):
        return None
    return tuple(table)


def _visible_capabilities():
    if DEVICE_TYPE != "cuda" or not torch.cuda.is_available():
        return ()
    try:
        return tuple(torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))
    except Exception:
        return ()


def _no_cudnn_training_devices():
    """Device indices whose training SDPA calls avoid cuDNN attention (SM100). UNSLOTH_SDPA_TRAIN_CUDNN=1 keeps it."""
    if os.environ.get("UNSLOTH_SDPA_TRAIN_CUDNN", "0") == "1" or torch.version.hip is not None:
        return frozenset()
    return frozenset(i for i, cap in enumerate(_visible_capabilities()) if cap[0] == 10)


_NO_CUDNN_TRAINING = _no_cudnn_training_devices()


def _sdpa_kernel_takes_priority():
    """sdpa_kernel(set_priority = ...) in eager and under dynamo (block-compiled decoder layers)."""
    try:
        import inspect
        from torch.nn.attention import sdpa_kernel
        from torch._dynamo.variables.ctx_manager import SDPAKernelVariable

        return "set_priority" in inspect.signature(sdpa_kernel).parameters and (
            "set_priority" in inspect.signature(SDPAKernelVariable.create).parameters
        )
    except Exception:
        return False


def _no_flash_cudnn_training_devices():
    """sm_80+ devices running causal training SDPA cuDNN-first on flash-less builds (all Windows wheels).
    Mem-efficient's backward is ~3x slower there (RTX 5090 Windows: 5.39 -> 1.79 ms fwd+bwd at 2 x 2048)."""
    if os.environ.get("UNSLOTH_SDPA_NO_FLASH_CUDNN", "1").lower() in ("0", "false", "no", "off"):
        return frozenset()
    if torch.version.hip is not None or not torch.cuda.is_available():
        return frozenset()
    try:
        if torch.backends.cuda.is_flash_attention_available():
            return frozenset()
        if not torch.backends.cudnn.is_available() or not hasattr(
            torch.backends.cuda, "cudnn_sdp_enabled"
        ):
            return frozenset()
    except Exception:
        return frozenset()
    if (
        _CUDNN_FIRST_BACKENDS is None
        or _DEFAULT_SDP_ORDER is None
        or not _sdpa_kernel_takes_priority()
    ):
        return frozenset()
    return frozenset(
        i
        for i, cap in enumerate(_visible_capabilities())
        if cap[0] >= 8 and i not in _NO_CUDNN_TRAINING
    )


_NO_FLASH_CUDNN_TRAINING = _no_flash_cudnn_training_devices()
# batch x query heads x length^2 below which cuDNN's per-call cost loses (RTX 5090 Windows, 32 heads:
# 1 x 700 0.68x, 4 x 300 0.52x, 1 x 1024 2.15x, 4 x 512 1.88x vs mem-efficient fwd+bwd).
_NO_FLASH_CUDNN_MIN_WORK = 1 << 25


def _decode_no_cudnn_devices():
    """sm90 / sm100 devices whose decode SDPA avoids cuDNN: it builds a plan per key length, i.e. per
    generated token. UNSLOTH_SDPA_DECODE_CUDNN=1 keeps it."""
    if os.environ.get("UNSLOTH_SDPA_DECODE_CUDNN", "0") == "1" or torch.version.hip is not None:
        return frozenset()
    return frozenset(i for i, cap in enumerate(_visible_capabilities()) if cap[0] in (9, 10))


_NO_CUDNN_DECODE = _decode_no_cudnn_devices()


_DECODE_PICKS_CUDNN = {}


def _decode_picks_cudnn(query, key, attn_mask, enable_gqa):
    """Whether torch would pick cuDNN for this decode call (else sdpa_kernel is ~25 us of overhead)."""
    cuda = torch.backends.cuda
    # Everything torch's pick reads: toggling any backend or the priority order re-probes.
    backends = (
        cuda.flash_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        tuple(getattr(torch._C, "_get_sdp_priority_order", tuple)()),
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    cache_key = (
        query.device.index,
        query.dtype,
        query.shape[-1],
        query.shape[1],
        key.shape[1],
        attn_mask is not None,
        enable_gqa,
        backends,
    )
    picks = _DECODE_PICKS_CUDNN.get(cache_key)
    if picks is None:
        gqa, mha = _sdpa_gqa_choices(
            str(query.device), query.dtype, query.shape[-1], query.shape[1], key.shape[1],
            False, attn_mask is not None, False, 0.0, backends, single_query = True,
        )  # fmt: skip
        picks = _DECODE_PICKS_CUDNN[cache_key] = (gqa if enable_gqa else mha) == _CUDNN_CHOICE
    return picks


def decode_scaled_dot_product_attention(query, key, value, *args, **kwargs):
    """Decode SDPA, kept off cuDNN where torch would pick it on _NO_CUDNN_DECODE devices."""
    if _ROCM_SDPA_GUARD and query.is_cuda:
        return scaled_dot_product_attention(query, key, value, *args, **kwargs)
    if (
        _CUDNN_CHOICE is not None
        and query.is_cuda
        and query.shape[-2] == 1
        and query.device.index in _NO_CUDNN_DECODE
        and (
            _compiling()
            or _decode_picks_cudnn(
                query,
                key,
                kwargs.get("attn_mask", args[0] if args else None),
                bool(kwargs.get("enable_gqa", False)),
            )
        )  # fmt: skip
    ):
        # Caller's non-cuDNN backends are kept (MATH stays math); cuDNN-only is left as is.
        backends = _CUDNN_FREE_BACKENDS[_cudnn_free_index()]
        if backends is not None:
            with _sdpa_kernel(backends):
                return scaled_dot_product_attention(query, key, value, *args, **kwargs)
    return scaled_dot_product_attention(query, key, value, *args, **kwargs)


def _cudnn_free_index():
    """Bit 0 / 1 / 2: flash / efficient / math SDPA enabled; 0 when cuDNN is disabled (nothing to avoid)."""
    cuda = torch.backends.cuda
    if not cuda.cudnn_sdp_enabled():
        return 0
    return (
        (1 if cuda.flash_sdp_enabled() else 0)
        | (2 if cuda.mem_efficient_sdp_enabled() else 0)
        | (4 if cuda.math_sdp_enabled() else 0)
    )


decode_scaled_dot_product_attention.__doc__ = (
    F.scaled_dot_product_attention.__doc__ or ""
) + decode_scaled_dot_product_attention.__doc__


# Mixed-generation hosts: re-check per Q's device; device 0's verdict is wrong for other cards.
_DEVICE_BACKENDS = _per_device_backends(_visible_capabilities())
# Read at import so a traced call only indexes a tuple.
_XFORMERS_FP32_UNSUPPORTED_BY_INDEX = tuple(c[0] >= 10 for c in _visible_capabilities())


def _xformers_rejects_fp32(device) -> bool:
    """sm_100+ CUDA only: CPU tensors on a B200 host must not inherit device 0's answer."""
    if getattr(device, "type", None) != "cuda":
        return False
    index = getattr(device, "index", None)
    if index is not None and index < len(_XFORMERS_FP32_UNSUPPORTED_BY_INDEX):
        return _XFORMERS_FP32_UNSUPPORTED_BY_INDEX[index]
    return _XFORMERS_FP32_UNSUPPORTED


def _on_tensor_device(X):
    """xformers' grouped (5-D) forward uses the current device, not X's: wrong attention / NaN under device_map."""
    if (
        DEVICE_TYPE in ("cuda", "hip")
        and X.is_cuda
        # Eager under a traced caller too: only Inductor's graph applied a device guard.
        and not torch.compiler.is_compiling()
        and X.device.index != torch.cuda.current_device()
    ):
        return torch.cuda.device(X.device)
    return contextlib.nullcontext()


# Lazy so import never opens a CUDA context on another rank's card (torchrun sees every GPU).
_XFORMERS_PROBED: dict = {}


def _xformers_runs_on(index: int) -> bool:
    if index not in _XFORMERS_PROBED:
        if _compiling():
            return False  # never probe inside a traced region; SDPA is always valid
        # Any failure latches, OOM included: a later flip would recompile traced blocks and could change the
        # backend between a checkpointed forward and its recompute; re-probing syncs, which CUDA graph capture forbids.
        _XFORMERS_PROBED[index] = _xformers_runs_on_device(f"cuda:{index}", supports_bf16 = True)
    return _XFORMERS_PROBED[index]


def _backend_for_device(
    backend: str,
    device,
    dtype = None,
) -> str:
    index = getattr(device, "index", None)
    if getattr(device, "type", None) != "cuda" or index is None or index >= len(_DEVICE_BACKENDS):
        return backend
    flash, xformers_ok, _, bf16 = _DEVICE_BACKENDS[index]
    if backend in (FLASH_DENSE, FLASH_VARLEN) and not flash:
        return SDPA
    # A bfloat16 model (chosen from device 0) has no xformers kernel on a pre-Ampere card.
    if backend == XFORMERS:
        if dtype == torch.bfloat16 and not bf16:
            return SDPA
        if xformers_ok is None:
            xformers_ok = _xformers_runs_on(index)
        if not xformers_ok:
            return SDPA
    return backend


SDPA_HAS_GQA = "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")

# Packed SDPA runs per segment: a dense (T, T) mask + enable_gqa leaves only the math kernel.
_SDPA_PACKED_SEGMENTS = os.environ.get("UNSLOTH_SDPA_PACKED_SEGMENTS", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _load_torch_varlen_attn():
    # Needs window_size (torch 2.11) and enable_gqa (2.12); older builds keep the per-segment path.
    if os.environ.get("UNSLOTH_TORCH_VARLEN", "1").lower() in ("0", "false", "no", "off"):
        return None
    try:
        import inspect
        from torch.nn.attention.varlen import varlen_attn
    except Exception:
        return None
    params = inspect.signature(varlen_attn).parameters
    if "window_size" not in params or "enable_gqa" not in params:
        return None
    # Causal varlen always uses torch's bundled flash kernel, which some source builds omit.
    if not getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)():
        return None
    return varlen_attn


_TORCH_VARLEN_ATTN = _load_torch_varlen_attn()

# varlen_attn is a torch.library custom op: per call it pays Python custom-op dispatch twice (forward
# and backward), a cuDNN eligibility check and a zeros launch for its rng state. Padding-free training
# runs it once per layer per micro-batch, which on a launch-bound step costs more than the padding it
# saves. Eager calls that torch would send to flash anyway take the same aten flash kernels through
# a plain autograd.Function. UNSLOTH_LEAN_VARLEN=0 restores varlen_attn everywhere.
_LEAN_VARLEN = _TORCH_VARLEN_ATTN is not None and os.environ.get(
    "UNSLOTH_LEAN_VARLEN", "1"
).lower() not in ("0", "false", "no", "off")
if _LEAN_VARLEN:
    try:
        # torch 2.15 removed _can_use_cudnn: varlen_attn takes the first eligible backend in SDPA
        # priority order, and the per-device _should_use_cudnn below would rule lean out on every H100 / B200.
        from torch.nn.attention.varlen import (
            _CUDNN_ATTENTION_BACKEND as _VARLEN_CUDNN,
            _select_backend as _varlen_select_backend,
        )
        def _varlen_can_use_cudnn(
            query,
            key,
            value,
            cu_seqlens,
            max_q,
            window_size,
            enable_gqa = False,
        ):
            try:
                backend = _varlen_select_backend(
                    query, key, value, cu_seqlens, cu_seqlens, max_q, window_size
                )
            except RuntimeError:
                return True  # no flash either: varlen_attn raises its own error
            return backend == _VARLEN_CUDNN

    except Exception:
        try:
            from torch.nn.attention.varlen import _can_use_cudnn as _torch_varlen_can_use_cudnn
            def _varlen_can_use_cudnn(
                query,
                key,
                value,
                cu_seqlens,
                max_q,
                window_size,
                enable_gqa = False,
            ):
                return _torch_varlen_can_use_cudnn(
                    query, key, value, max_q, window_size, enable_gqa
                )

        except Exception:
            # torch 2.12 / 2.13 decide per device only (_should_use_cudnn, False on every GPU in 2.13).
            try:
                from torch.nn.attention.varlen import _should_use_cudnn as _varlen_should_use_cudnn
                def _varlen_can_use_cudnn(
                    query,
                    key,
                    value,
                    cu_seqlens,
                    max_q,
                    window_size,
                    enable_gqa = False,
                ):
                    return query.is_cuda and _varlen_should_use_cudnn(query.device.index)

            except Exception:
                _LEAN_VARLEN = False


class _LeanFlashVarlen(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, query, key, value, cu_seqlens, max_seqlen, is_causal, scale, window_left, window_right
    ):
        out, lse, philox_seed, philox_offset, _ = torch.ops.aten._flash_attention_forward(
            query,
            key,
            value,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            is_causal,
            return_debug_mask = False,
            scale = scale,
            window_size_left = window_left,
            window_size_right = window_right,
        )
        ctx.save_for_backward(query, key, value, cu_seqlens, out, lse, philox_seed, philox_offset)
        ctx.max_seqlen, ctx.is_causal, ctx.scale = max_seqlen, is_causal, scale
        ctx.window = (window_left, window_right)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, cu_seqlens, out, lse, philox_seed, philox_offset = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            query,
            key,
            value,
            out,
            lse,
            cu_seqlens,
            cu_seqlens,
            ctx.max_seqlen,
            ctx.max_seqlen,
            0.0,
            ctx.is_causal,
            philox_seed,
            philox_offset,
            scale = ctx.scale,
            window_size_left = ctx.window[0],
            window_size_right = ctx.window[1],
        )
        return dq, dk, dv, None, None, None, None, None, None


def _varlen_attn_call(Q_f, K_f, V_f, cu_seqlens, max_seqlen, *, scale, window_size, enable_gqa):
    if (
        _LEAN_VARLEN
        and not _compiling()
        and not _varlen_can_use_cudnn(
            Q_f, K_f, V_f, cu_seqlens, max_seqlen, list(window_size), enable_gqa
        )
    ):
        return _LeanFlashVarlen.apply(
            Q_f,
            K_f,
            V_f,
            cu_seqlens,
            max_seqlen,
            window_size == (-1, 0),
            scale,
            window_size[0],
            window_size[1],
        )
    return _TORCH_VARLEN_ATTN(
        Q_f,
        K_f,
        V_f,
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        scale = scale,
        window_size = window_size,
        enable_gqa = enable_gqa,
    )


from .flash_impl import active_flash_impl, flash_impl_allows  # noqa: E402


def _torch_varlen_takes(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    sdpa_kwargs: dict,
    is_causal: bool,
    sliding_window: Optional[int],
) -> bool:
    """True when torch's varlen kernel computes exactly what the per-segment SDPA path would."""
    if _TORCH_VARLEN_ATTN is None or not Q.is_cuda or torch.version.hip is not None:
        return False
    if Q.dtype not in (torch.float16, torch.bfloat16) or K.dtype != Q.dtype or V.dtype != Q.dtype:
        return False
    if (
        Q.shape[-1] > 256
        or Q.shape[-1] % 8 != 0
        or torch.cuda.get_device_capability(Q.device)[0] < 8
    ):
        return False
    # A bidirectional window has no (left, right) spelling matching packed_block_mask.
    if set(sdpa_kwargs) - {"scale", "dropout_p"} or sdpa_kwargs.get("dropout_p"):
        return False
    if sliding_window is not None and not is_causal:
        return False
    # torch 2.14 routes bidirectional MHA to cuDNN ragged on sm90/sm100: no head_dim 256 plan.
    if not is_causal and Q.shape[1] == K.shape[1]:
        return False
    # An FA4 / FA3 impl behind torch's flash op lacks some shapes (sm100: hd 136-248, hd256 + window).
    if not flash_impl_allows(Q.shape[-1], sliding_window, Q.device):
        return False
    return not torch.are_deterministic_algorithms_enabled()


# Above this mean segment length cuDNN's per-segment SDPA beats torch's varlen flash kernel (B200 sweep).
# Only sm_100-family: on H100 the same cuDNN choice is 2.2x to 2.6x slower than varlen at mean lengths
# 1024 to 2048, so there varlen always wins.
_VARLEN_CUDNN_MAX_MEAN_LEN = 1024
_VARLEN_CUDNN_ARCH_MAJORS = frozenset({10})


@functools.lru_cache(maxsize = 64)
def _sdpa_choice(device, dtype, head_dim, n_heads, n_kv_heads, is_causal, enable_gqa, backends):
    try:
        q = torch.empty(1, n_heads, 128, head_dim, device = device, dtype = dtype)
        k = torch.empty(1, n_kv_heads, 128, head_dim, device = device, dtype = dtype)
        return int(torch._fused_sdp_choice(q, k, k, is_causal = is_causal, enable_gqa = enable_gqa))
    except Exception:
        return -1


def _sdpa_backend_state(device, dtype, head_dim, n_heads, n_kv_heads, is_causal, enable_gqa):
    """(flash SDPA enabled, SDPBackend SDPA would pick) for these shapes. Both reads break a dynamo graph."""
    cuda = torch.backends.cuda
    backends = (
        cuda.flash_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        tuple(getattr(torch._C, "_get_sdp_priority_order", tuple)()),
    )
    choice = _sdpa_choice(
        device, dtype, head_dim, n_heads, n_kv_heads, is_causal, enable_gqa, backends
    )
    return backends[0], choice


def _constant_probe(fn):
    """torch.compiler.assume_constant_result for a shape probe. Dynamo can only hand it Python
    constants, and dynamic=True makes head counts / head_dim SymInts, so those are specialised
    (operator.index guards them) first: they are fixed per model, batch and length stay dynamic.
    Plain ints pass through unchanged, so eager and static-shape answers are the same."""
    if not hasattr(torch.compiler, "assume_constant_result"):
        return fn
    # Marks fn itself, so no functools.wraps: copying its __dict__ would mark the wrapper too.
    constant = torch.compiler.assume_constant_result(fn)

    def probe(*args, **kwargs):
        concrete = []
        for arg in args:
            # Dynamo reports a SymInt as an int; index() on a plain int is the identity.
            if isinstance(arg, (int, torch.SymInt)) and not isinstance(arg, bool):
                arg = operator.index(arg)
            concrete.append(arg)
        return constant(*concrete, **kwargs)

    probe.__name__, probe.__qualname__, probe.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
    probe.__wrapped__ = fn
    return probe


def _cudnn_first_orders():
    """(caller's order, that order with cuDNN moved just ahead of mem-efficient), or None when the
    caller's policy must stay: cuDNN or mem-efficient disabled, or any priority order other than
    torch's built-in one. The whole order is compared: sdpa_kernel(set_priority = True) appends the
    backends it was not given, so an explicit list matching the stock order of the enabled backends
    still differs there. (sdpa_kernel's exit also moves globally disabled backends last; that state
    cannot be told apart from an explicit order, so it keeps the caller's order too.)"""
    if _SDP_ENABLED_FLAGS is None:
        return None
    enabled = {b for b, is_enabled in _SDP_ENABLED_FLAGS if is_enabled()}
    if _CUDNN_CHOICE not in enabled or _EFFICIENT_CHOICE not in enabled:
        return None
    order = list(torch._C._get_sdp_priority_order())
    if tuple(order) != _DEFAULT_SDP_ORDER:
        return None
    first = [b for b in order if b != _CUDNN_CHOICE]
    first.insert(first.index(_EFFICIENT_CHOICE), _CUDNN_CHOICE)
    return order, first


_sdpa_backend_state = _constant_probe(_sdpa_backend_state)
_sdpa_masked_choice = _constant_probe(_sdpa_masked_choice)
_cudnn_free_index = _constant_probe(_cudnn_free_index)


def _rocm_sdpa_index_now(device_index) -> int:
    """_CUDNN_FREE_BACKENDS index of the enabled SDPA backends minus AOTriton kernels that failed
    rocm_sdpa_check on this device; 0 leaves the caller's choice as it is."""
    if not _ROCM_SDPA_GUARD:
        return 0
    from .rocm_sdpa_check import rocm_sdpa_verdict

    verdict = rocm_sdpa_verdict(device_index)
    if verdict["flash"] and verdict["efficient"]:
        return 0
    cuda = torch.backends.cuda
    enabled = (
        (1 if cuda.flash_sdp_enabled() else 0)
        | (2 if cuda.mem_efficient_sdp_enabled() else 0)
        | (4 if cuda.math_sdp_enabled() else 0)
    )
    allowed = enabled & ~((0 if verdict["flash"] else 1) | (0 if verdict["efficient"] else 2))
    # Only refused kernels enabled (sdpa_kernel([FLASH])): 0. Math alone: 4, so its calls are chunked.
    return 0 if allowed == 0 or allowed == enabled != 4 else allowed


_rocm_sdpa_index = _constant_probe(_rocm_sdpa_index_now)


def rocm_math_needs_chunks(device_index, n_scores) -> bool:
    """Whether this device runs SDPA on math alone (refused kernels) and n_scores fp32 scores pass the budget."""
    return (
        _ROCM_SDPA_GUARD
        and n_scores * 4 > _ROCM_MATH_SCORES_BUDGET
        and _rocm_sdpa_index_now(device_index) == 4
    )


@functools.lru_cache(maxsize = 128)
def _sdpa_gqa_choices(
    device,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    is_causal,
    has_mask,
    needs_grad,
    dropout_p,
    backends,
    single_query = False,
    single_key = False,
):
    """(SDPBackend with enable_gqa, SDPBackend with K/V expanded) for these shapes, -1 if unknown.
    The probe tensors carry the real call's requires_grad, dropout and single-query (decode) shape:
    backends differ on all three (cuDNN rejects single-query dropout, for one)."""
    # Lengths of 1 change eligibility (cuDNN rejects a K/V length of 1); longer ones do not.
    q_len = 1 if single_query else 128
    kv_len = 1 if single_key else 128
    try:
        q = torch.empty(1, n_heads, q_len, head_dim, device = device, dtype = dtype)
        k = torch.empty(1, n_kv_heads, kv_len, head_dim, device = device, dtype = dtype)
        k_full = torch.empty(1, n_heads, kv_len, head_dim, device = device, dtype = dtype)
        if needs_grad:
            q, k, k_full = (t.requires_grad_() for t in (q, k, k_full))
        mask = (
            torch.ones(1, 1, q_len, kv_len, device = device, dtype = torch.bool) if has_mask else None
        )
    except Exception:
        return -1, -1
    causal = is_causal and not has_mask

    def probe(key, **kwargs):
        # Probe separately: torch raises if no backend fits; GQA then needs the expanded probe.
        try:
            with torch.set_grad_enabled(needs_grad):
                return int(
                    torch._fused_sdp_choice(
                        q, key, key, attn_mask = mask, dropout_p = dropout_p, is_causal = causal, **kwargs
                    )
                )
        except Exception:
            return None

    gqa = probe(k, enable_gqa = True)
    mha = probe(k_full)
    if gqa is None:
        # Nothing takes GQA here: expand when the expanded call has a backend, else unknown.
        return (_SDPA_NO_BACKEND, mha) if mha is not None else (-1, -1)
    return gqa, -1 if mha is None else mha


# _sdpa_gqa_choices' answer when no enabled SDPA backend accepts the GQA call at all.
_SDPA_NO_BACKEND = -2


def _sdpa_gqa_state_now(
    device,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    is_causal,
    has_mask,
    needs_grad = False,
    dropout_p = 0.0,
    single_query = False,
    single_key = False,
) -> bool:
    """False when enable_gqa would leave SDPA only its math kernel while expanded K/V would not.
    Flash and cuDNN take GQA, the memory-efficient kernel does not (before torch 2.14), so fp32,
    pre-sm80 GPUs and masked calls flash cannot run would otherwise fall to math: several times
    slower and a (T, T) score matrix per head. Asked of torch, so ROCm's backend set is covered too."""
    cuda = torch.backends.cuda
    backends = (
        cuda.flash_sdp_enabled(),
        cuda.cudnn_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
        tuple(getattr(torch._C, "_get_sdp_priority_order", tuple)()),
        # Strict deterministic mode makes cuDNN SDPA ineligible.
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    gqa, mha = _sdpa_gqa_choices(
        device,
        dtype,
        head_dim,
        n_heads,
        n_kv_heads,
        is_causal,
        has_mask,
        needs_grad,
        dropout_p,
        backends,
        single_query,
        single_key,
    )
    from torch.nn.attention import SDPBackend

    math = int(SDPBackend.MATH)
    if gqa == _SDPA_NO_BACKEND:
        return False
    return not (gqa == math and mha not in (math, -1))


def _sdpa_gqa_state(*args, no_cudnn = False):
    """_sdpa_gqa_state_now; no_cudnn probes under the kernels the call runs with (_training_sdpa,
    _rerouted_sdpa), whose enabled flags are part of the probe's cache key."""
    backends = _CUDNN_FREE_BACKENDS[_cudnn_free_index()] if no_cudnn else None
    if _ROCM_SDPA_GUARD:
        rocm = _rocm_sdpa_index_now(torch.device(args[0]).index)
        if rocm:
            backends = _CUDNN_FREE_BACKENDS[rocm]
    if backends is not None:
        with _sdpa_kernel(backends):
            return _sdpa_gqa_state_now(*args)
    return _sdpa_gqa_state_now(*args)


_sdpa_gqa_state = _constant_probe(_sdpa_gqa_state)


def _sdpa_takes_gqa(
    Q: Tensor,
    K: Tensor,
    is_causal: bool,
    has_mask: bool,
    V: Optional[Tensor] = None,
    dropout_p = 0.0,
    no_cudnn = False,
) -> bool:
    """Whether to pass enable_gqa (True) or expand K/V (False) for this SDPA call. no_cudnn: the
    call runs without cuDNN attention (SM100 training, xformers stand-in), so the probe does too."""
    if not SDPA_HAS_GQA:
        return False
    if not Q.is_cuda:
        return True
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (Q, K, V)
    )
    # Branch, not bool(): assume_constant_result cannot take a dynamic SymBool.
    single_query = True if Q.shape[-2] == 1 else False
    single_key = True if K.shape[-2] == 1 else False
    is_causal = True if is_causal else False
    has_mask = True if has_mask else False
    args = (
        str(Q.device),
        Q.dtype,
        Q.shape[-1],
        Q.shape[1],
        K.shape[1],
        bool(is_causal),
        bool(has_mask),
        bool(needs_grad),
        float(dropout_p or 0.0),
        single_query,
        single_key,
    )
    if no_cudnn:
        return _sdpa_gqa_state(*args, no_cudnn = True)
    return _sdpa_gqa_state(*args)


def _torch_varlen_beats_segments(
    Q: Tensor, K: Tensor, lengths: Tuple[int, ...], n_groups: int, is_causal: bool
) -> bool:
    """Varlen saves one SDPA launch per run of equal lengths, but its flash kernel is slower per token
    than cuDNN on long segments; with flash already chosen, the kernel is the same and only launches drop."""
    lengths = [length for length in lengths if length > 0]
    # Lengths overrunning the row would send cu_seqlens past the tensor; leave them to the old path's error.
    if sum(lengths) != Q.shape[-2]:
        return False
    runs = sum(1 for i, length in enumerate(lengths) if i == 0 or lengths[i - 1] != length)
    if runs <= 1:
        return False
    flash, choice = _sdpa_backend_state(
        str(Q.device),
        Q.dtype,
        Q.shape[-1],
        Q.shape[1],
        K.shape[1],
        is_causal,
        n_groups != 1 and _sdpa_flash_takes_gqa(Q),
    )
    # varlen_attn calls flash directly: honour a disabled flash backend and math / efficient-first priorities.
    from torch.nn.attention import SDPBackend

    if not flash:
        return False
    if choice == int(SDPBackend.FLASH_ATTENTION):
        return True
    if choice == int(SDPBackend.CUDNN_ATTENTION):
        if torch.cuda.get_device_capability(Q.device)[0] not in _VARLEN_CUDNN_ARCH_MAJORS:
            return True
        return sum(lengths) / len(lengths) <= _VARLEN_CUDNN_MAX_MEAN_LEN
    return False


def _torch_varlen_packed(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    seq_info,
    *,
    n_groups: int,
    is_causal: bool,
    sliding_window: Optional[int],
    scale: Optional[float],
) -> Tensor:
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D) over the row's segments, pad tail included."""
    total = Q.shape[-2]
    cu_seqlens, max_seqlen = cover_padded_cu_seqlens(seq_info, total)
    # seq_info may live on the CPU.
    cu_seqlens = cu_seqlens.to(device = Q.device, dtype = torch.int32, non_blocking = True)
    if not is_causal:
        window_size = (-1, -1)
    elif sliding_window is not None:
        window_size = (sliding_window - 1, 0)  # packed_block_mask keeps k >= q - (window - 1)
    else:
        window_size = (-1, 0)
    # squeeze, not [0]: select's backward allocates and zero-fills a full gradient per tensor.
    Q_f, K_f, V_f = (x.squeeze(0).transpose(0, 1).contiguous() for x in (Q, K, V))
    out = _varlen_attn_call(
        Q_f,
        K_f,
        V_f,
        cu_seqlens,
        max_seqlen,
        scale = scale,
        window_size = window_size,
        enable_gqa = n_groups != 1,
    )
    return out.unsqueeze(0)


def _sdpa_flash_takes_gqa(Q: Tensor) -> bool:
    # Only flash / math take enable_gqa: expand K/V elsewhere (pre-sm80, fp32, wide heads, ROCm).
    return (
        SDPA_HAS_GQA
        and Q.is_cuda
        and torch.version.hip is None
        and Q.dtype in (torch.float16, torch.bfloat16)
        and Q.shape[-1] <= 256
        and Q.shape[-1] % 8 == 0
        and torch.cuda.get_device_capability(Q.device)[0] >= 8
    )


def _sdpa_packed_segments(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    lengths: Tuple[int, ...],
    *,
    n_groups: int,
    is_causal: bool,
    sliding_window: Optional[int],
    sdpa_kwargs: dict,
    training: bool = False,
) -> Optional[Tensor]:
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D), the block-diagonal mask's result;
    None when the lengths do not tile the row."""
    if sum(length for length in lengths if length > 0) != Q.shape[-2]:
        return None
    expanded = None

    def kv(gqa):
        nonlocal expanded
        if n_groups == 1 or gqa:
            return K, V
        if expanded is None:
            expanded = (
                K.repeat_interleave(n_groups, dim = 1),
                V.repeat_interleave(n_groups, dim = 1),
            )
        return expanded

    outs, start, i = [], 0, 0
    lengths = [length for length in lengths if length > 0]
    while i < len(lengths):
        length = lengths[i]
        j = i
        while j < len(lengths) and lengths[j] == length:
            j += 1
        n = j - i
        end = start + n * length

        def split(x):
            return x[0, :, start:end].unflatten(1, (n, length)).transpose(0, 1)

        kwargs = dict(sdpa_kwargs)
        windowed = sliding_window is not None and length > sliding_window
        if windowed:
            kwargs["attn_mask"] = packed_block_mask(
                length,
                dtype = Q.dtype,
                device = Q.device,
                sliding_window = sliding_window,
                is_causal = is_causal,
            )
        kwargs["is_causal"] = is_causal and not windowed
        Q_run = split(Q)
        # Probe the run's own tensors: a one-token run has different eligibility than the row.
        gqa = n_groups != 1 and _sdpa_takes_gqa(
            Q_run,
            split(K),
            kwargs["is_causal"],
            windowed,
            split(V),
            kwargs.get("dropout_p", 0.0),
            # Passed only when set: callers and tests wrap the probe with the old signature.
            **({"no_cudnn": True} if _avoids_cudnn(Q_run, training) else {}),
        )
        if gqa:
            kwargs["enable_gqa"] = True
        K_run, V_run = kv(gqa)
        out = (_segment_training_sdpa if training else _inference_sdpa)(
            *_rocm_training_contiguous(Q_run, split(K_run), split(V_run)), **kwargs
        )
        outs.append(out.transpose(1, 2).flatten(0, 1))
        start, i = end, j
    return torch.cat(outs, dim = 0).unsqueeze(0)


# PrefixGrouper kernel, resolved once when the env gate is on so PG-off users never load torch flex_attention.
_flex_shared_prefix_attention = None
if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in ("0", "false", "no", "off"):
    try:
        from .prefix_grouper_kernel import (
            TORCH_SUPPORTS_PREFIX_GROUPER as _pg_torch_ok,
            flex_shared_prefix_attention as _flex_shared_prefix_attention,
        )
        if not _pg_torch_ok:
            _flex_shared_prefix_attention = None
    except Exception:
        _flex_shared_prefix_attention = None

FLASH_VARLEN = "flash_varlen"
FLASH_DENSE = "flash_dense"
XFORMERS = "xformers"
SDPA = "sdpa"


XFORMERS_BLOCK_DIAG_CLS = xformers.attn_bias.BlockDiagonalCausalMask if HAS_XFORMERS else None
_XFORMERS_SQUARE_LOCAL_CACHE = {}


def _xformers_square_local_bias(bsz, q_len, window, device):
    key = (bsz, q_len, window, device, torch.is_inference_mode_enabled())
    bias = _XFORMERS_SQUARE_LOCAL_CACHE.get(key)
    if bias is None:
        if len(_XFORMERS_SQUARE_LOCAL_CACHE) >= 16:
            _XFORMERS_SQUARE_LOCAL_CACHE.clear()
        bias = XFORMERS_BLOCK_DIAG_CLS.from_seqlens([q_len] * bsz).make_local_attention(
            window_size = window
        )
        bias = move_xformers_attention_bias(bias, device)
        _XFORMERS_SQUARE_LOCAL_CACHE[key] = bias
    return bias


# flash-attn 2 varlen backward: int32 dq_accum at 2**31 elements poisons CUDA; forward safe.
_INT32_ELEMENTS = 2**31
_VARLEN_INT32_GUARD_DISABLED = os.environ.get(
    "UNSLOTH_DISABLE_VARLEN_INT32_GUARD", "0"
).lower() in (
    "1",
    "true",
    "yes",
    "on",
)
_VARLEN_INT32_WARNED = [False]
# Kill switch: an overflowing flash varlen row reverts to the SDPA reroute (softcap: the error).
_VARLEN_INT32_SPLIT_DISABLED = os.environ.get(
    "UNSLOTH_DISABLE_VARLEN_INT32_SPLIT", "0"
).lower() in ("1", "true", "yes", "on")
VARLEN_INT32_SPLIT_STATS = {"split": 0}


def _varlen_int32_groups(seq_info, total_q: int, n_heads: int, head_dim: int):
    """Whole-document groups (pad tail included, as in cover_padded_cu_seqlens) each under the int32
    limit; None when one document alone overflows."""
    from .hf_packed_attention import _int32_safe_groups
    from .packing import _host_segment_lengths, _with_padding_segment

    lengths = _with_padding_segment(_host_segment_lengths(seq_info[0]), total_q)
    return _int32_safe_groups(lengths, n_heads, head_dim)


def _varlen_backward_dq_accum_elements(
    n_seqs: int, total_q: int, n_heads: int, head_dim: int
) -> int:
    """Element count of flash-attn 2's varlen-backward ``dq_accum`` for these shapes."""
    head_dim_rounded = ((head_dim + 31) // 32) * 32
    return (total_q + 128 * n_seqs) * n_heads * head_dim_rounded


def _varlen_backward_overflows_int32(
    n_seqs: int, total_q: int, n_heads: int, head_dim: int
) -> bool:
    if n_seqs <= 0:
        return False
    return _varlen_backward_dq_accum_elements(n_seqs, total_q, n_heads, head_dim) >= _INT32_ELEMENTS


def _configured_softcap(config) -> Optional[float]:
    """The attention logit softcap this layer asked the fast kernels for, if any.

    Only flash and the xformers ops take a `softcap`; the SDPA branch below has no way to
    apply one. Gemma 2 passes it exclusively through these kwargs
    (`unsloth/models/gemma2.py`), so a backend swap that ignores them would train on
    uncapped logits.
    """
    for kwargs in (
        config.flash_varlen_kwargs,
        config.flash_dense_kwargs,
        config.xformers_kwargs,
    ):
        if not kwargs:
            continue
        softcap = kwargs.get("softcap")
        if softcap:
            return softcap
    return None


def _warn_varlen_int32_overflow_once(backend: str, n_seqs: int, total_q: int, elements: int):
    if _VARLEN_INT32_WARNED[0]:
        return
    _VARLEN_INT32_WARNED[0] = True
    print(
        f"Unsloth: A packed row holds {n_seqs} documents over {total_q} tokens. The "
        f"{backend} backward kernel would index a {elements:,}-element buffer with int32 "
        f"(limit {_INT32_ELEMENTS:,}), which faults with 'CUDA error: an illegal memory "
        "access was encountered' and poisons the CUDA context for the rest of the process.\n"
        "Unsloth has fallen back to SDPA for these batches, which is CORRECT but far slower "
        "and far heavier: SDPA's packed path materialises a dense mask and can use ~10x the "
        "memory, so it may OOM instead.\n"
        "To keep the fast kernel, pack fewer documents per row -- lower the packing length, or "
        "filter out very short documents so one row cannot collect thousands of them."
    )


@dataclass
class AttentionConfig:
    """
    Per-layer attention metadata.

    NOTE(djsaunde): Constructed on every forward pass (not once per layer) since
        it can be invalid across passes (e.g. switching training/inference). Kept
        separate from AttentionContext to group params.
    """

    backend: str
    n_kv_heads: int
    n_groups: int
    flash_dense_kwargs: Optional[dict[str, Any]] = None
    flash_varlen_kwargs: Optional[dict[str, Any]] = None
    sdpa_kwargs: Optional[dict[str, Any]] = None
    xformers_kwargs: Optional[dict[str, Any]] = None


@dataclass
class AttentionContext:
    """Per-call info required to run attention."""

    bsz: int
    q_len: int
    kv_seq_len: int
    n_heads: int
    head_dim: int
    requires_grad: bool
    seq_info: Optional[Tuple[Tensor, Tensor, int]]
    attention_mask: Optional[Tensor]
    causal_mask: Optional[Any]
    sliding_window: Optional[int] = None
    # PrefixGrouper: non-None routes Q/K/V via the FlexAttention shared-prefix kernel; None is unchanged
    prefix_seg_info: Optional[Any] = None
    is_causal: bool = True
    # The attention module's .training: also true for a checkpointed forward run without grad.
    training: bool = False


def _ring_attention_active() -> bool:
    manager = get_cp_manager()
    return manager is not None and manager.backend == "ring"


def _native_beats_xformers(capabilities, varlen_loaded: bool) -> bool:
    """Without FlashAttention, torch's own kernels match or beat xformers 0.0.35 (which itself calls
    torch's flash / memory-efficient ops) once torch has a varlen kernel (2.12+) on sm_80+ CUDA:
    packed / padding-free 1.00x to 1.06x on A100, L4, RTX PRO 6000 and H100. Below sm_80 there is no
    torch varlen, and xformers' block-diagonal kernel stays 8% to 21% faster (T4); a mixed host keeps
    xformers for its older card."""
    if not varlen_loaded or not capabilities or torch.version.hip is not None:
        return False
    return all(capability[0] >= 8 for capability in capabilities)


_NATIVE_BEATS_XFORMERS = _native_beats_xformers(
    _visible_capabilities(), _TORCH_VARLEN_ATTN is not None
)


def select_attention_backend(use_varlen: bool = False, dropout_p: float = 0.0) -> str:
    """Return attention backend based on availability / priority order."""

    if _ring_attention_active():
        if use_varlen:
            raise ValueError(
                "Unsloth: ring context parallelism does not support packing / padding-free; "
                "use context_parallel_backend = 'ulysses'."
            )
        return SDPA
    if HAS_FLASH_ATTENTION:
        if use_varlen:
            return FLASH_VARLEN
        else:
            return FLASH_DENSE
    # Only the packed route prefers torch's kernels (varlen / per-segment SDPA). Dense calls keep
    # xformers: it alone consumes a caller's block-diagonal causal_mask, and expanding a GQA KV cache
    # for SDPA on fp32 decode costs memory. With UNSLOTH_SDPA_PACKED_SEGMENTS off, packed SDPA would
    # build a dense (T, T) mask, so xformers stays there too. Torch varlen takes no dropout, so a
    # packed call with dropout would become one SDPA launch per run: xformers keeps those as well.
    if HAS_XFORMERS and not (
        use_varlen and not dropout_p and _NATIVE_BEATS_XFORMERS and _SDPA_PACKED_SEGMENTS
    ):
        return XFORMERS
    return SDPA


def _packed_fp32_prefers_xformers(config, context, Q: Tensor, K: Tensor, V: Tensor) -> bool:
    """Torch varlen takes fp16 / bf16 only, so packed fp32 would run SDPA per segment (#14158)."""
    if not (HAS_XFORMERS and _NATIVE_BEATS_XFORMERS and _SDPA_PACKED_SEGMENTS):
        return False
    if context.seq_info is None or context.attention_mask is not None or not Q.is_cuda:
        return False
    if torch.float32 not in (Q.dtype, K.dtype, V.dtype):
        return False
    if (config.sdpa_kwargs or {}).get("dropout_p") or _ring_attention_active():
        return False
    # xformers' flash backward is non-deterministic, and sm_100+ (downcast to it) lacks head_dim > 256.
    if torch.are_deterministic_algorithms_enabled():
        return False
    if Q.shape[-1] > 256 and _xformers_rejects_fp32(Q.device):
        return False
    # sm_100+ xformers would run an fp32 model's attention in bf16: per-segment SDPA keeps fp32.
    if _xformers_rejects_fp32(Q.device) and _keeps_fp32_attention(Q, K, V):
        return False
    return True


def _keeps_fp32_attention(Q: Tensor, K: Tensor, V: Tensor) -> bool:
    """fp32 Q/K/V without autocast: 16-bit-only kernels must not downcast (~1e-2 nats/token drift)."""
    return (
        Q.dtype == torch.float32
        and K.dtype == torch.float32
        and V.dtype == torch.float32
        and not torch.is_autocast_enabled()
    )


def _sdpa_replaces_half_kernel(config, context) -> bool:
    """SDPA reproduces this flash / xformers call: no softcap, no kernel-only kwargs or bias."""
    if _configured_softcap(config) is not None or config.xformers_kwargs:
        return False
    sdpa_kwargs = config.sdpa_kwargs or {}
    for kwargs in (config.flash_dense_kwargs or {}, config.flash_varlen_kwargs or {}):
        if set(kwargs) - {"causal", "dropout_p", "softmax_scale"}:
            return False
        if kwargs.get("dropout_p"):
            return False
        if kwargs.get("softmax_scale") is not None and kwargs["softmax_scale"] != sdpa_kwargs.get(
            "scale"
        ):
            return False
    # A caller-built xformers bias other than plain causal is only consumed by xformers.
    mask = context.causal_mask
    if (
        mask is not None
        and context.seq_info is None
        and type(mask).__name__ != "LowerTriangularMask"
    ):
        return False
    # SDPA's unmasked call is causal only for square shapes: cached multi-token queries keep the kernel.
    if (
        context.is_causal
        and context.seq_info is None
        and context.attention_mask is None
        and 1 < context.q_len != context.kv_seq_len
    ):
        return False
    return True


def resolve_prefix_seg_info(kwargs, past_key_value, attention_mask):
    """PrefixGrouper shared-prefix segment table resolver for the arch attention forwards.

    The GRPO PrefixGrouper packed path rides a ``PrefixSegInfo`` in through ``**kwargs``
    (same route as ``packed_seq_lengths``). When present, the forward must route Q/K/V
    through the FlexAttention shared-prefix kernel via ``AttentionContext.prefix_seg_info``.

    Returns the seg table (or ``None`` when PrefixGrouper did not group this batch -- the
    unchanged path). Hardened: the shared-prefix stream is NOT a plain causal sequence, so running
    it under a KV cache or an explicit padding mask would silently produce wrong logprobs.
    That combination can only arise from misuse (PrefixGrouper only rides in via the GRPO
    logprob forward, which is mask-free prefill), so we RAISE loudly instead of degrading
    to a wrong result.

    Factored here so every arch (llama/mistral/qwen3/gemma2/cohere/granite/falcon_h1)
    shares one implementation and cannot drift.
    """
    seg = kwargs.get("prefix_seg_info", None)
    if seg is not None and (past_key_value is not None or attention_mask is not None):
        raise RuntimeError(
            "PrefixGrouper: prefix_seg_info requires prefill with no KV cache and no "
            f"attention_mask (got past_key_value={past_key_value is not None}, "
            f"attention_mask={attention_mask is not None})."
        )
    return seg


# Marks forwards that apply prefix_seg_info; a bool on a model overrides detection (prefix_seg_info_applied).
APPLIES_PREFIX_SEG_INFO = "_unsloth_applies_prefix_seg_info"


def applies_prefix_seg_info(forward):
    """Mark an attention forward that passes ``resolve_prefix_seg_info``'s table to ``run_attention``."""
    setattr(forward, APPLIES_PREFIX_SEG_INFO, True)
    return forward


# One dense window mask per (device, shape, window) shared by all layers: at 32K it is 1 GiB.
_WINDOW_MASK_CACHE: dict = {}


def _build_windowed_causal_mask(q_len, k_len, sliding_window, device, q_offset) -> Tensor:
    q_pos = torch.arange(q_offset, q_offset + q_len, device = device)
    k_pos = torch.arange(k_len, device = device)
    mask = k_pos[None, :] <= q_pos[:, None]
    if sliding_window is not None:
        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - (sliding_window - 1)))
    return mask[None, None, :, :]


def _capturing_cuda_graph(device) -> bool:
    return torch.device(device).type == "cuda" and torch.cuda.is_current_stream_capturing()


try:
    from torch.backends.cuda import (
        SDPAParams as _SDPAParams,
        can_use_efficient_attention as _can_use_efficient_attention,
        can_use_flash_attention as _can_use_flash_attention,
    )
    from torch.nn.attention.bias import CausalBias as _CausalBias, causal_lower_right
except Exception:
    _CausalBias = None
# ROCm keeps the dense mask: CausalBias hands Flash a non-square is_causal call, unverified there.
_LOWER_RIGHT_BIAS_OK = _CausalBias is not None and torch.version.hip is None


def _lower_right_causal_bias(Q, K, V, enable_gqa, dropout_p):
    """Eager CUDA suffix whose queries are K's last rows: a lower right CausalBias keeps Flash and
    mem-efficient SDPA eligible and allocates no (q_len, k_len) mask. None when neither kernel takes
    the call (the bias would materialise the mask anyway) or when traced / captured (unsupported)."""
    if not _LOWER_RIGHT_BIAS_OK or not Q.is_cuda or torch.compiler.is_compiling():
        return None
    if torch.cuda.is_current_stream_capturing() or _ring_attention_active():
        return None
    try:
        params = _SDPAParams(Q, K, V, None, float(dropout_p or 0.0), False, bool(enable_gqa))
        if not (_can_use_flash_attention(params) or _can_use_efficient_attention(params)):
            return None
    except Exception:
        return None
    return causal_lower_right(Q.shape[-2], K.shape[-2])


def _windowed_causal_mask(
    q_len: int,
    k_len: int,
    sliding_window: Optional[int],
    device,
    q_offset = None,
) -> Tensor:
    """Causal band mask (1, 1, q_len, k_len), cached and shared: callers must not mutate it."""
    if q_offset is None:
        q_offset = k_len - q_len
    if torch.compiler.is_compiling():
        # Traced: a cached hit guards on its Python params, which specialises dynamic suffix and decode
        # lengths (marked dims then raise). Square prefill keeps the one mask shared by all layers.
        if q_offset != 0 or q_len != k_len:
            return _build_windowed_causal_mask(q_len, k_len, sliding_window, device, q_offset)
    elif _capturing_cuda_graph(device):
        # A capture must own its mask: replay reads the address, and the cache drops it on a shape change.
        return _build_windowed_causal_mask(q_len, k_len, sliding_window, device, q_offset)
    params = (q_len, k_len, sliding_window, q_offset)
    entry = _WINDOW_MASK_CACHE.get(device)
    if entry is not None and entry["params"] == params and _cache_hit(entry):
        return entry["mask"]
    # Drop the outgoing mask first so a shape change does not peak a whole mask higher.
    _WINDOW_MASK_CACHE.pop(device, None)
    entry = None
    mask = _build_windowed_causal_mask(q_len, k_len, sliding_window, device, q_offset)
    _WINDOW_MASK_CACHE[device] = {
        "params": params,
        "mask": mask,
        "inference": _built_in_inference_mode(),
    }
    return mask


def context_parallel_attention(forward = None, *, rl = False):
    """Mark a forward that attends via run_attention and sizes RoPE by the global sequence under CP.
    `rl = True` also opens DPO / GRPO: their decoder hooks need their own parity run per forward."""
    if forward is None:
        return lambda f: context_parallel_attention(f, rl = rl)
    forward._unsloth_context_parallel = {"rl": bool(rl)}
    return forward


def is_context_parallel_attention(forward, rl = False) -> bool:
    mark = getattr(forward, "_unsloth_context_parallel", None)
    return isinstance(mark, dict) and (not rl or mark["rl"])


PACKED_BLOCK_STATS = {"compiled": 0, "eager": 0, "static": 0}
_STATIC_PACKED_ROW = [None]


def packed_row_static(cu_seqlens):
    ref = _STATIC_PACKED_ROW[0]
    return ref is not None and ref() is cu_seqlens


_PACKED_BLOCK_PREP = [None]


_PACKED_VARLEN_OK = {}


def _packed_varlen_ok_eager(
    device_index,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    window,
    impl = None,
):
    """aten's flash varlen runs this shape here: one real forward and backward, cached per impl
    (active_flash_impl: the FA4 / FA3 behind torch's flash op, None for the bundled kernel)."""
    key = (device_index, dtype, head_dim, n_heads, n_kv_heads, window, impl)
    if key not in _PACKED_VARLEN_OK:
        from .flash_impl import flash_impl_allows
        from .hf_packed_attention import _flash_meta_matches, _flash_varlen, _no_saved_tensor_hooks

        ok = False
        with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
            try:
                device = torch.device("cuda", device_index)
                if (
                    torch.version.hip is None
                    and torch.cuda.get_device_capability(device)[0] >= 8
                    and getattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)()
                    and flash_impl_allows(head_dim, window, device)
                ):
                    query = torch.zeros(1, n_heads, 16, head_dim, device = device, dtype = dtype)
                    key_ = torch.zeros(1, n_kv_heads, 16, head_dim, device = device, dtype = dtype)
                    query.requires_grad_()
                    cu_seqlens = torch.tensor([0, 7, 16], dtype = torch.int32, device = device)
                    _flash_varlen(
                        query, key_, key_, cu_seqlens, 9, 1.0, window
                    ).float().sum().backward()
                    # A compiled graph asserts the op's outputs against its fake kernel.
                    ok = _flash_meta_matches(query, key_, cu_seqlens, 9, window)
            except Exception:
                ok = False
        _PACKED_VARLEN_OK[key] = ok
    return _PACKED_VARLEN_OK[key]


_packed_varlen_ok = _constant_probe(_packed_varlen_ok_eager)


_NO_FLASH_CUDNN_OK = {}
_NO_FLASH_CUDNN_OOMS = {}
_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


def _no_flash_cudnn_ok_eager(device, dtype, head_dim, n_heads, n_kv_heads, enable_gqa):
    """True if cuDNN is SDPA's pick here and a real fwd+bwd matches mem-efficient; cached per shape."""
    key = (device, dtype, head_dim, n_heads, n_kv_heads, enable_gqa)
    if key not in _NO_FLASH_CUDNN_OK:
        from .hf_packed_attention import _no_saved_tensor_hooks

        ok = False
        # sdpa_kernel(set_priority) leaves disabled backends last on exit: restore the full order.
        order = torch._C._get_sdp_priority_order()
        with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
            try:
                if _CUDNN_CHOICE is not None and (enable_gqa or n_heads == n_kv_heads):
                    gen = torch.Generator(device = device).manual_seed(0)
                    shape = (1, n_heads, 256, head_dim)
                    kv_shape = (1, n_kv_heads, 256, head_dim)
                    q = torch.randn(shape, device = device, dtype = dtype, generator = gen)
                    k = torch.randn(kv_shape, device = device, dtype = dtype, generator = gen)
                    v = torch.randn(kv_shape, device = device, dtype = dtype, generator = gen)
                    go = torch.randn(shape, device = device, dtype = dtype, generator = gen)
                    kw = (
                        {"is_causal": True, "enable_gqa": True}
                        if enable_gqa
                        else {"is_causal": True}
                    )
                    grads = []
                    for backends in (_CUDNN_FIRST_BACKENDS, [_SDPBackend.EFFICIENT_ATTENTION]):
                        leaves = [t.detach().requires_grad_() for t in (q, k, v)]
                        with _sdpa_kernel(backends, set_priority = True):
                            if (
                                backends is _CUDNN_FIRST_BACKENDS
                                and int(torch._fused_sdp_choice(*leaves, **kw)) != _CUDNN_CHOICE
                            ):
                                break
                            out = scaled_dot_product_attention(*leaves, **kw)
                            out.backward(go)
                        grads.append([out.detach().float()] + [t.grad.float() for t in leaves])
                    if len(grads) == 2:
                        ok = all(
                            bool(torch.isfinite(a).all())
                            and float((a - b).norm()) <= 0.02 * float(b.norm()) + 1e-6
                            for a, b in zip(*grads)
                        )
            except _OUT_OF_MEMORY:
                # Transient: decline this call, retry later; a shape that keeps failing is declined for good.
                _NO_FLASH_CUDNN_OOMS[key] = _NO_FLASH_CUDNN_OOMS.get(key, 0) + 1
                if _NO_FLASH_CUDNN_OOMS[key] < 3:
                    return False
                ok = False
            except Exception:
                ok = False
            finally:
                torch._C._set_sdp_priority_order(order)
        _NO_FLASH_CUDNN_OK[key] = ok
    return _NO_FLASH_CUDNN_OK[key]


def _no_flash_cudnn_ok_settled(*key_and_settle):
    """_no_flash_cudnn_ok_eager; with settle, out-of-memory attempts are retried at once until the
    answer is cached (three OOMs cache False), so a traced graph never keeps a transient decline."""
    *key, settle = key_and_settle
    ok = _no_flash_cudnn_ok_eager(*key)
    while settle and tuple(key) not in _NO_FLASH_CUDNN_OK:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ok = _no_flash_cudnn_ok_eager(*key)
    return ok


_no_flash_cudnn_ok = _constant_probe(_no_flash_cudnn_ok_settled)


# Pre-Ampere CUDA (T4 / V100) has no flash varlen, so packed rows ran each block uncompiled. aten's
# memory-efficient varlen kernel (the one xformers' block-diagonal mask runs there) does the same work,
# but its backward fake kernel misreads its arguments (torch 2.14 raises "multiple values for argument
# 'scale'"), so a compiled block cannot trace it directly. Opaque custom ops with their own fake kernels
# carry it into the graph instead; only unwindowed rows take it (window_size is not threaded through).
# Opt-in (UNSLOTH_PACKED_BLOCK_EFFICIENT=1): on T4 cheaper compiled layers let gradient checkpointing keep
# more activations, so Qwen3-4B peaked 1-1.4 GB higher; with that off the peak matched the uncompiled forward.
_PACKED_EFFICIENT_ENV = "UNSLOTH_PACKED_BLOCK_EFFICIENT"
_PACKED_EFFICIENT_OK = {}
_PACKED_EFFICIENT_LENGTHS = (5, 37, 22)
_EFFICIENT_OPS = None


def _expand_kv(x, groups):
    """(1, T, H_kv, D) -> contiguous (1, T, H_kv * groups, D): query head i reads kv head i // groups."""
    if groups == 1:
        return x
    b, t, h, d = x.shape
    return x.unsqueeze(3).expand(b, t, h, groups, d).reshape(b, t, h * groups, d)


if (
    hasattr(torch, "library")
    and hasattr(torch.library, "custom_op")
    and hasattr(torch.library, "register_autograd")
):
    try:
        # Spelled torch.Tensor / tuple[...]: under postponed annotations torch 2.6 cannot resolve Tensor or Tuple[...].
        @torch.library.custom_op("unsloth::packed_efficient_varlen", mutates_args = ())
        def _packed_efficient_fwd(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
            scale: float,
            compute_lse: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            groups = query.shape[2] // key.shape[2]
            out, lse = torch.ops.aten._efficient_attention_forward(
                query,
                _expand_kv(key, groups),
                _expand_kv(value, groups),
                None,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                0.0,
                1,  # causal from the top left of each document
                compute_lse,
                scale = scale,
            )[:2]
            return out.contiguous(), lse.contiguous()

        @_packed_efficient_fwd.register_fake
        def _packed_efficient_fwd_fake(
            query, key, value, cu_seqlens, max_seqlen, scale, compute_lse
        ):
            # CUDA pads the logsumexp rows to 32 (torch's own fake kernel for this op).
            rows = ((max_seqlen + 31) // 32) * 32 if compute_lse else 0
            return (
                query.new_empty((*query.shape[:-1], value.shape[-1])),
                query.new_empty(
                    (cu_seqlens.shape[0] - 1, query.shape[2], rows), dtype = torch.float32
                ),
            )

        @torch.library.custom_op("unsloth::packed_efficient_varlen_bwd", mutates_args = ())
        def _packed_efficient_bwd(
            grad: torch.Tensor,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            out: torch.Tensor,
            lse: torch.Tensor,
            cu_seqlens: torch.Tensor,
            max_seqlen: int,
            scale: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # No dropout: the philox seed / offset are never read.
            seed = torch.zeros((), dtype = torch.int64)
            groups = query.shape[2] // key.shape[2]
            grads = torch.ops.aten._efficient_attention_backward(
                grad.contiguous(),
                query,
                _expand_kv(key, groups),
                _expand_kv(value, groups),
                None,
                out,
                cu_seqlens,
                cu_seqlens,
                max_seqlen,
                max_seqlen,
                lse,
                0.0,
                seed,
                seed,
                1,
                False,
                scale = scale,
            )
            dq, dk, dv = grads[:3]
            if groups > 1:
                # fp32 sum over each kv head's query group, as autograd reduces an expand.
                shape = (*key.shape[:3], groups, key.shape[3])
                dk, dv = (g.view(shape).sum(3, dtype = torch.float32).to(key.dtype) for g in (dk, dv))
            return dq.contiguous(), dk.contiguous(), dv.contiguous()

        @_packed_efficient_bwd.register_fake
        def _packed_efficient_bwd_fake(
            grad, query, key, value, out, lse, cu_seqlens, max_seqlen, scale
        ):
            return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)

        def _packed_efficient_setup(ctx, inputs, output):
            query, key, value, cu_seqlens, max_seqlen, scale, _ = inputs
            ctx.save_for_backward(query, key, value, output[0], output[1], cu_seqlens)
            ctx.max_seqlen, ctx.scale = max_seqlen, scale

        def _packed_efficient_backward(ctx, grad, grad_lse):
            query, key, value, out, lse, cu_seqlens = ctx.saved_tensors
            dq, dk, dv = _packed_efficient_bwd(
                grad, query, key, value, out, lse, cu_seqlens, ctx.max_seqlen, ctx.scale
            )
            return dq, dk, dv, None, None, None, None

        torch.library.register_autograd(
            "unsloth::packed_efficient_varlen",
            _packed_efficient_backward,
            setup_context = _packed_efficient_setup,
        )
        _EFFICIENT_OPS = _packed_efficient_fwd
    except Exception:
        _EFFICIENT_OPS = None


def _efficient_block_varlen(query, key, value, cu_seqlens, max_seqlen, scale):
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D), causal inside each document. max_seqlen
    stays as given (a SymInt inside the graph), so pack layouts share one graph."""
    # The kernel has no GQA: the ops repeat K / V heads only inside each call, so autograd keeps
    # n_kv_heads rows. Contiguous rows: the fake kernels promise contiguous outputs and gradients.
    query, key, value = (
        x[0].transpose(0, 1).unsqueeze(0).contiguous() for x in (query, key, value)
    )
    compute_lse = torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value))
    return _EFFICIENT_OPS(
        query, key, value, cu_seqlens.to(torch.int32), max_seqlen, float(scale), compute_lse
    )[0]


def _efficient_compiles(query, key, value, cu_seqlens, longest, scale, eager_out, grad):
    """The same call through a dynamic fullgraph compile (fake kernels for forward and backward)
    matches eager: a block that fails to trace would drop every layer of its kind to eager."""

    def run(q, k, v, cu, carrier):
        return _efficient_block_varlen(q, k, v, cu, carrier.shape[0], scale)

    carrier = torch.empty(longest, dtype = torch.uint8, device = query.device)
    inputs = [x.detach().requires_grad_() for x in (query, key, value)]
    compiled = torch.compile(run, backend = "aot_eager", fullgraph = True, dynamic = True)
    out = compiled(*inputs, cu_seqlens, carrier)
    grads = torch.autograd.grad(out, inputs, grad)
    eager_grads = torch.autograd.grad(
        _efficient_block_varlen(query, key, value, cu_seqlens, longest, scale),
        (query, key, value),
        grad,
    )
    return all(
        torch.allclose(a.float(), b.float(), atol = 1e-2, rtol = 1e-2)
        for a, b in zip((out, *grads), (eager_out, *eager_grads))
    )


def _packed_efficient_ok_eager(device_index, dtype, head_dim, n_heads, n_kv_heads):
    """aten's memory-efficient varlen matches a per-document fp32 reference (forward and backward) for
    this shape, also through a compile, and the op's fake kernel promises the shapes and strides it returns."""
    # The opt-in switch and the SDPA mem-efficient policy can change mid process: read them on every
    # call, so only the device / shape verdict is cached.
    if not (
        os.environ.get(_PACKED_EFFICIENT_ENV, "0").lower() in ("1", "true", "yes", "on")
        and torch.backends.cuda.mem_efficient_sdp_enabled()
    ):
        return False
    key = (device_index, dtype, head_dim, n_heads, n_kv_heads)
    if key not in _PACKED_EFFICIENT_OK:
        ok = False
        if _EFFICIENT_OPS is not None and torch.version.hip is None and head_dim % 8 == 0:
            from torch._subclasses.fake_tensor import FakeTensorMode
            from .hf_packed_attention import _document_reference, _no_saved_tensor_hooks
            with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
                try:
                    device = torch.device("cuda", device_index)
                    generator = torch.Generator().manual_seed(0)
                    lengths = _PACKED_EFFICIENT_LENGTHS
                    total, longest = sum(lengths), max(lengths)
                    cu_seqlens = torch.tensor(
                        [0, *torch.tensor(lengths).cumsum(0).tolist()],
                        dtype = torch.int32,
                        device = device,
                    )
                    q, k, v = (
                        torch.randn(1, heads, total, head_dim, generator = generator)
                        .to(device, dtype)
                        .requires_grad_()
                        for heads in (n_heads, n_kv_heads, n_kv_heads)
                    )
                    grad = torch.randn(1, total, n_heads, head_dim, generator = generator)
                    grad = grad.to(device, dtype)
                    scale = head_dim**-0.5
                    ref_inputs = [x.detach().float().requires_grad_() for x in (q, k, v)]
                    ref = _document_reference(*ref_inputs, lengths, scale, None)
                    wants = (ref, *torch.autograd.grad(ref, ref_inputs, grad.float()))
                    out = _efficient_block_varlen(q, k, v, cu_seqlens, longest, scale)
                    gots = (out, *torch.autograd.grad(out, (q, k, v), grad))
                    ok = all(
                        torch.isfinite(got).all()
                        and (got.float() - want).abs().max() <= 0.02 * want.abs().max() + 1e-3
                        for got, want in zip(gots, wants)
                    )
                    ok = ok and _efficient_compiles(
                        q, k, v, cu_seqlens, longest, scale, out.detach(), grad
                    )
                    if ok:
                        # Inductor asserts each output's size and stride against the fake kernel.
                        x = q.detach()[0].transpose(0, 1).unsqueeze(0).contiguous()
                        args = (x, x, x, cu_seqlens, longest, scale, True)
                        with torch.no_grad():
                            real = _EFFICIENT_OPS(*args)
                            with FakeTensorMode() as mode:
                                fake = _EFFICIENT_OPS(
                                    *(
                                        mode.from_tensor(a) if torch.is_tensor(a) else a
                                        for a in args
                                    )
                                )
                        ok = all(
                            tuple(r.shape) == tuple(f.shape) and r.stride() == f.stride()
                            for r, f in zip(real, fake)
                        )
                except torch.OutOfMemoryError:
                    # Memory pressure is not a verdict on the kernel: decline now, probe again later.
                    return False
                except Exception:
                    ok = False
        _PACKED_EFFICIENT_OK[key] = bool(ok)
    return _PACKED_EFFICIENT_OK[key]


_packed_efficient_ok = _constant_probe(_packed_efficient_ok_eager)


def _packed_block_shards() -> int:
    """Context parallel shards of one packed row: 1 without it, 0 when the blocks must stay uncompiled."""
    manager = get_cp_manager()
    if manager is None:
        return 1
    if (
        manager.backend != "ulysses"
        or os.environ.get("UNSLOTH_CP_PACKED_BLOCK_COMPILE", "1") == "0"
    ):
        return 0
    return manager.size


def _cp_attention_heads(n_heads, n_kv_heads, shards):
    """The query and key/value heads of one rank's attention, None when they do not split evenly."""
    from .ulysses import ulysses_head_plan

    try:
        plan = ulysses_head_plan(n_heads, n_kv_heads, shards)
    except ValueError:
        return None
    return plan.local_heads, plan.local_kv_heads


def _packed_block_kernel(layer, hidden_states) -> bool:
    """A traceable varlen kernel exists for this layer's packed rows (host checks, eager)."""
    attention = getattr(layer, "self_attn", None)
    config = getattr(attention, "config", None)
    if (
        config is None
        or any(hasattr(layer, name) for name in ("mamba", "linear_attn", "mixer"))
        or getattr(config, "attn_logit_softcapping", None)
        or _packed_block_shards() == 0
        or _DEVICE_BACKENDS is not None
        or torch.are_deterministic_algorithms_enabled()
        or hidden_states.dtype not in (torch.float16, torch.bfloat16)
        # UNSLOTH_TORCH_VARLEN=0 turns torch's varlen kernels off; the graph would run one anyway.
        or os.environ.get("UNSLOTH_TORCH_VARLEN", "1").lower() in ("0", "false", "no", "off")
        # sdpa_kernel([MATH]) / enable_flash_sdp(False): the graph would call flash directly.
        or not torch.backends.cuda.flash_sdp_enabled()
        # Dropout: the graph's flash path takes none and the mask fallback is quadratic.
        or (layer.training and float(getattr(attention, "attention_dropout", 0.0) or 0.0) > 0.0)
    ):
        return False
    dims = _packed_attention_dims(attention, config)
    if dims is None:
        return False
    head_dim, n_heads, n_kv_heads, window = dims
    if head_dim > 256:
        return False
    index, impl = hidden_states.device.index, active_flash_impl()
    if all(
        _packed_varlen_ok_eager(index, hidden_states.dtype, head_dim, n_heads, n_kv_heads, w, impl)
        for w in {None, window}
    ):
        return True
    return window is None and _packed_efficient_ok_eager(
        index, hidden_states.dtype, head_dim, n_heads, n_kv_heads
    )


def _packed_attention_dims(attention, config):
    head_dim = getattr(attention, "head_dim", None)
    n_heads = attention.__dict__.get(
        "_unsloth_tp_heads", getattr(config, "num_attention_heads", None)
    )
    if "_unsloth_tp_kv_heads" in attention.__dict__:
        n_kv_heads = attention.__dict__["_unsloth_tp_kv_heads"]
    else:
        try:
            n_kv_heads = getattr(config, "num_key_value_heads", None) or n_heads
        except Exception:
            groups = getattr(attention, "num_key_value_groups", None)
            n_kv_heads = (
                n_heads // groups
                if isinstance(n_heads, int) and isinstance(groups, int) and groups > 0
                else None
            )
    if not all(isinstance(n, int) for n in (head_dim, n_heads, n_kv_heads)):
        return None
    shards = _packed_block_shards()
    if shards > 1:
        heads = _cp_attention_heads(n_heads, n_kv_heads, shards)
        if heads is None:
            return None
        n_heads, n_kv_heads = heads
    window = getattr(config, "sliding_window", None)
    window = window if isinstance(window, int) and window > 0 else None
    return head_dim, n_heads, n_kv_heads, window


_PACKED_STATIC_OK = {}


def _packed_static_ok_eager(
    device_index,
    dtype,
    head_dim,
    n_heads,
    n_kv_heads,
    window,
    impl = None,
):
    """Probe: flash varlen gives bit-identical rows and grads for the static packed layout, once per shape and impl."""
    key = (device_index, dtype, head_dim, n_heads, n_kv_heads, window, impl)
    if key not in _PACKED_STATIC_OK:
        from .hf_packed_attention import _flash_varlen, _no_saved_tensor_hooks

        ok = False
        with torch.inference_mode(False), torch.enable_grad(), _no_saved_tensor_hooks():
            try:
                device = torch.device("cuda", device_index)
                generator = torch.Generator(device = device).manual_seed(0)
                lengths, empty = (21, 29, 14), 5
                total = sum(lengths)
                q = torch.randn(
                    1, n_heads, total, head_dim, device = device, dtype = dtype, generator = generator
                )
                k, v = (
                    torch.randn(
                        1,
                        n_kv_heads,
                        total,
                        head_dim,
                        device = device,
                        dtype = dtype,
                        generator = generator,
                    )
                    for _ in range(2)
                )
                grad = torch.randn(
                    1, total, n_heads, head_dim, device = device, dtype = dtype, generator = generator
                )
                offsets = [0]
                for length in lengths:
                    offsets.append(offsets[-1] + length)
                results = []
                for cu, longest in ((offsets, max(lengths)), (offsets + [total] * empty, total)):
                    cu = torch.tensor(cu, dtype = torch.int32, device = device)
                    leaves = [t.detach().requires_grad_() for t in (q, k, v)]
                    out = _flash_varlen(*leaves, cu, longest, head_dim**-0.5, window)
                    results.append((out, *torch.autograd.grad(out, leaves, grad)))
                ok = all(torch.equal(a, b) for a, b in zip(*results))
            except Exception:
                ok = False
        _PACKED_STATIC_OK[key] = ok
    return _PACKED_STATIC_OK[key]


def _packed_static_kernel(layer, hidden_states):
    attention = getattr(layer, "self_attn", None)
    config = getattr(attention, "config", None)
    dims = None if config is None else _packed_attention_dims(attention, config)
    if dims is None:
        return False
    head_dim, n_heads, n_kv_heads, window = dims
    index, impl = hidden_states.device.index, active_flash_impl()
    return all(
        _packed_varlen_ok_eager(index, hidden_states.dtype, head_dim, n_heads, n_kv_heads, w, impl)
        and _packed_static_ok_eager(
            index, hidden_states.dtype, head_dim, n_heads, n_kv_heads, w, impl
        )
        for w in {None, window}
    )


def _packed_static_layout(total):
    module = sys.modules.get("unsloth.models._block_compile")
    layout = getattr(module, "packed_graph_layout", None)
    try:
        return bool(layout is not None and layout(total))
    except Exception:
        return False


def prepare_packed_block(layer, hidden_states, kwargs):
    """Kwargs with packed_seq_lengths as dynamic device cu_seqlens + max_seqlen carrier, so one
    graph serves every layout; None keeps the stock forward."""
    seq_lengths = kwargs.get("packed_seq_lengths")
    if (
        not isinstance(seq_lengths, Tensor)
        or seq_lengths.numel() == 0
        or not isinstance(hidden_states, Tensor)
        or not hidden_states.is_cuda
        or hidden_states.dim() != 3
        or hidden_states.shape[0] != 1
        or kwargs.get("prefix_seg_info") is not None
        or kwargs.get("attention_mask") is not None
        or torch.is_inference(seq_lengths)  # no version counter to key the cache on
        # One token: the carrier below would claim max_seqlen 2 > total, which the memory-efficient
        # backward rejects ("Invalid max_seqlen_k"); the stock forward handles it.
        or hidden_states.shape[1] < 2
    ):
        return None
    shards = _packed_block_shards()
    # Packed lengths count the whole row, of which a context parallel rank holds one shard.
    total = hidden_states.shape[1] * max(shards, 1)
    device = hidden_states.device
    static = shards == 1 and _packed_static_layout(total)
    # The SDPA flash / mem-efficient switches, the efficient opt-in and deterministic mode decide
    # eligibility, so a cache hit must see them too.
    key = (
        seq_lengths,
        static,
        seq_lengths._version,
        total,
        shards,
        device,
        type(layer),
        hidden_states.dtype,
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        os.environ.get(_PACKED_EFFICIENT_ENV, "0").lower(),
        torch.are_deterministic_algorithms_enabled(),
    )
    entry = _PACKED_BLOCK_PREP[0]
    if entry is not None and entry[0] is seq_lengths and entry[1] == key[1:]:
        prepared = entry[2]
    else:
        _PACKED_BLOCK_PREP[0] = None
        prepared = None
        if _packed_block_kernel(layer, hidden_states):
            seq_info = get_packed_info_from_kwargs(kwargs, device)
            if seq_info is not None and sum(packed_segment_lengths(seq_info)) <= total:
                cu_seqlens, max_seqlen = cover_padded_cu_seqlens(seq_info, total)
                static = static and _packed_static_kernel(layer, hidden_states)
                if static:
                    # Empty documents up to the count bucket; total as max_seqlen (each document attends its own rows).
                    module = sys.modules["unsloth.models._block_compile"]
                    docs = cu_seqlens.numel() - 1
                    pad = module.graph_doc_bucket(docs) - docs
                    if pad > 0:
                        cu_seqlens = torch.cat([cu_seqlens, cu_seqlens[-1:].expand(pad)])
                    max_seqlen = total
                    PACKED_BLOCK_STATS["static"] += 1
                attention = layer.self_attn
                if _VARLEN_INT32_GUARD_DISABLED or not _varlen_backward_overflows_int32(
                    cu_seqlens.numel() - 1,
                    total,
                    attention.__dict__.get(
                        "_unsloth_tp_heads", attention.config.num_attention_heads
                    )
                    // shards,
                    attention.head_dim,
                ):
                    cu_seqlens = cu_seqlens.to(device = device, dtype = torch.int32)
                    # 2+: a length of 1 would specialise; an upper bound is still exact for varlen.
                    carrier = torch.empty(max(int(max_seqlen), 2), dtype = torch.uint8, device = device)
                    torch._dynamo.maybe_mark_dynamic(cu_seqlens, 0)
                    torch._dynamo.maybe_mark_dynamic(carrier, 0)
                    prepared = (cu_seqlens, carrier)
                    if static:
                        _STATIC_PACKED_ROW[0] = weakref.ref(cu_seqlens)
        _PACKED_BLOCK_PREP[0] = (seq_lengths, key[1:], prepared)
    if prepared is None:
        PACKED_BLOCK_STATS["eager"] += 1
        return None
    PACKED_BLOCK_STATS["compiled"] += 1
    out = {k: v for k, v in kwargs.items() if k != "packed_seq_lengths"}
    out[PACKED_BLOCK_KWARG] = prepared
    return out


def _packed_block_mask(cu_seqlens, total, sliding_window, is_causal, device):
    """Block-diagonal (causal / windowed) bool mask from device cu_seqlens: no host read."""
    position = torch.arange(total, device = device)
    segment = torch.searchsorted(cu_seqlens[1:].to(torch.int64), position, right = True)
    mask = segment[:, None] == segment[None, :]
    if is_causal:
        mask &= position[None, :] <= position[:, None]
        if sliding_window is not None:
            mask &= position[None, :] > position[:, None] - sliding_window
    return mask[None, None]


# Ranks must cast alike, so a distributed launch keeps the process-wide answer (every visible card).
_SHARED_BF16 = distributed_launch()


def _bf16_on_device(index):
    if index is None or _SHARED_BF16:
        return SUPPORTS_BFLOAT16
    if index in _BF16_LACKING_DEVICES:
        return False
    # torch reports bf16 for every ROCm card, so on HIP only the arch list rules it out.
    if DEVICE_TYPE == "hip":
        return True
    if _BF16_BY_DEVICE is not None:
        return _BF16_BY_DEVICE.get(index, SUPPORTS_BFLOAT16)
    return SUPPORTS_BFLOAT16


def _downcast_fp32_qkv(Q, K, V):
    """Flash kernels take fp16 / bf16 only: the autocast dtype, else a non-fp32 input's dtype, then clamp."""
    if torch.is_autocast_enabled():
        try:
            dtype = torch.get_autocast_dtype("cuda")
        except (AttributeError, TypeError):
            dtype = torch.get_autocast_gpu_dtype()
    else:
        dtype = next((d for d in (Q.dtype, K.dtype, V.dtype) if d != torch.float32), None)
    if dtype not in (torch.float16, torch.bfloat16):
        dtype = torch.bfloat16 if _bf16_on_device(Q.device.index) else torch.float16
    return Q.to(dtype), K.to(dtype), V.to(dtype)


def _prepared_packed_attention(config, context, Q, K, V):
    """Attention for a row prepared by prepare_packed_block, traced inside the compiled block."""
    bsz, n_heads, q_len, head_dim = Q.shape
    seq_info = context.seq_info
    cu_seqlens, max_seqlen = seq_info.cu_seqlens, seq_info.max_seqlen
    sliding_window = context.sliding_window
    if sliding_window is not None and sliding_window <= 0:
        sliding_window = None
    sdpa_kwargs = config.sdpa_kwargs or {}
    scale = sdpa_kwargs.get("scale")
    if scale is None:
        scale = (config.flash_varlen_kwargs or {}).get("softmax_scale")
    # DoRA's fp32 q/k/v (#1013): downcast as the unprepared flash path does, not a dense T x T mask.
    if Q.is_cuda and torch.float32 in (Q.dtype, K.dtype, V.dtype):
        Q, K, V = _downcast_fp32_qkv(Q, K, V)
    if (
        context.is_causal
        and context.attention_mask is None
        and Q.dtype in (torch.float16, torch.bfloat16)
        and K.dtype == Q.dtype
        and V.dtype == Q.dtype
        and not (set(sdpa_kwargs) - {"scale", "dropout_p"})
        and not sdpa_kwargs.get("dropout_p")
        and head_dim <= 256
    ):
        from .hf_packed_attention import _flash_varlen
        if _packed_varlen_ok(
            Q.device.index,
            Q.dtype,
            head_dim,
            n_heads,
            K.shape[1],
            sliding_window,
            active_flash_impl(),
        ):
            if scale is None:
                scale = head_dim**-0.5
            return _flash_varlen(Q, K, V, cu_seqlens, max_seqlen, scale, sliding_window)
        if sliding_window is None and _packed_efficient_ok(
            Q.device.index, Q.dtype, head_dim, n_heads, K.shape[1]
        ):
            if scale is None:
                scale = head_dim**-0.5
            return _efficient_block_varlen(Q, K, V, cu_seqlens, max_seqlen, scale)
    mask = _packed_block_mask(cu_seqlens, q_len, sliding_window, context.is_causal, Q.device)
    if K.shape[1] != n_heads:
        K = K.repeat_interleave(n_heads // K.shape[1], dim = 1)
        V = V.repeat_interleave(n_heads // V.shape[1], dim = 1)
    out = scaled_dot_product_attention(
        Q, K, V, attn_mask = mask, scale = scale, dropout_p = sdpa_kwargs.get("dropout_p", 0.0)
    )
    return out.transpose(1, 2)


def run_attention(
    *, config: AttentionConfig, context: AttentionContext, Q: Tensor, K: Tensor, V: Tensor
) -> Tensor:
    """
    Run attention using config / context info.

    Backend priority (speed): FlashAttention if installed (varlen for packed
    inputs with `seq_info`, else dense), then xFormers, then SDPA as fallback.
    Varlen flash is preferred for packed batches as it avoids padding; xFormers
    and SDPA handle packing via a block-diagonal mask.
    """
    manager = get_cp_manager()
    if manager is not None and manager.backend == "ulysses":
        return ulysses_attention(_run_attention, config, context, Q, K, V, manager.group)
    if (
        _SAVE_ATTENTION
        and context.training
        and manager is None
        and (
            _explicit_saves_attention()
            if _SAVE_ATTENTION_MIN_SEQ is None
            else _auto_saves_attention(config, context)
        )
    ):
        # GC replay reuses the first pass's attention output + logsumexp; graph breaks under compile.
        traced = torch.compiler.is_compiling()
        return _saved_attention_call(
            lambda Q, K, V: _run_attention_as(traced, config, context, Q, K, V),
            Q,
            K,
            V,
        )
    if _ROCM_SDPA_GUARD and manager is None:
        out = _rocm_tiled(config, context, Q, K, V)
        if out is not None:
            return out
    return _run_attention(config = config, context = context, Q = Q, K = K, V = V)


def _rocm_tiled(config, context, Q, K, V):
    """Eager causal calls on Radeon cards: Unsloth's own kernel, or None for the usual route."""
    sdpa_kwargs = config.sdpa_kwargs or {}
    if (
        config.backend != SDPA
        or _compiling()
        or not context.is_causal
        or context.prefix_seg_info is not None
        or isinstance(context.seq_info, PackedVarlen)
        or context.kv_seq_len != context.q_len
        or set(sdpa_kwargs) - {"scale", "dropout_p"}
        or sdpa_kwargs.get("dropout_p")
        or _configured_softcap(config)
    ):
        return None
    from ..kernels.rocm_attention import rocm_tiled_attention

    cu_seqlens, mask = None, context.attention_mask
    if mask is not None and (
        not isinstance(mask, Tensor) or mask.requires_grad or context.seq_info is not None
    ):
        return None
    if context.seq_info is not None:
        if Q.shape[0] != 1:
            return None
        cu_seqlens = cover_padded_cu_seqlens(context.seq_info, Q.shape[-2])[0].to(Q.device)
    return rocm_tiled_attention(
        Q,
        K,
        V,
        cu_seqlens = cu_seqlens,
        attention_mask = mask,
        sliding_window = context.sliding_window,
        scale = sdpa_kwargs.get("scale"),
    )


def _run_attention_as(traced, config, context, Q, K, V):
    previous = _AS_TRACED[0]
    _AS_TRACED[0] = traced or previous
    try:
        return _run_attention(config = config, context = context, Q = Q, K = K, V = V)
    finally:
        _AS_TRACED[0] = previous


def _auto_saves_attention(config, context) -> bool:
    # Auto (unsloth_zoo): only long unpacked SDPA calls, measured faster; else no graph break.
    return (
        context.q_len >= _SAVE_ATTENTION_MIN_SEQ
        and config.backend == SDPA
        and context.seq_info is None
        and context.prefix_seg_info is None
        and _saved_attention_frames_possible()
    )


def _unsloth_checkpoint_installed_now() -> bool:
    # zoo makes frames only under its smart checkpoint, and in automatic mode only while the setting is
    # still "auto": UNSLOTH_GC_SAVE_ATTENTION=0 set after import turns frames off but not this routing.
    if (
        getattr(torch.utils.checkpoint.CheckpointFunction, "__name__", "")
        != "UnslothCheckpointFunction"
    ):
        return False
    setting = os.environ.get("UNSLOTH_GC_SAVE_ATTENTION", "auto").strip().lower() or "auto"
    return setting == "auto"


# Dynamo cannot read a Function class's name; patched once at get_peft_model, before any trace.
_unsloth_checkpoint_installed = _constant_probe(_unsloth_checkpoint_installed_now)


def _saved_attention_frames_possible() -> bool:
    # Frames exist only inside Unsloth's smart checkpoint (use_gradient_checkpointing = "unsloth"); any
    # other call reaches saved_attention_call with no frame and runs plain behind torch.compiler.disable:
    # a graph break per layer for nothing, Unsupported under a user's fullgraph=True.
    if not _unsloth_checkpoint_installed():
        return False
    return not torch.compiler.is_compiling() or _in_unsloth_compiled_region()


def _may_cross_into_saved_attention() -> bool:
    # Eager code, Unsloth blocks, breakable compiles cross compiler.disable so both checkpoint
    # passes route alike (zoo matches replays by position); only fatal-break compiles stay in graph.
    if not torch.compiler.is_compiling() or _in_unsloth_compiled_region():
        return True
    return not _graph_break_is_fatal()


def _in_unsloth_compiled_region() -> bool:
    # Own compile: fullgraph=False; unset if inlined in user's compile (may be fullgraph=True).
    flag = getattr(sys.modules.get("unsloth.models._block_compile"), "_IN_COMPILED_REGION", None)
    return bool(flag) and bool(flag[0])


def _graph_break_is_fatal_now() -> bool:
    # The tracing root's fullgraph=True / error_on_graph_break. Unknown (no tracer API): assume fatal.
    try:
        from torch._dynamo.symbolic_convert import InstructionTranslator
        tx = InstructionTranslator.current_tx()
    except Exception:
        return True
    if tx is None:
        return True
    return bool(getattr(tx, "one_graph", True)) or bool(getattr(tx, "error_on_graph_break", False))


# Read once per traced graph: fullgraph is fixed per torch.compile call.
_graph_break_is_fatal = _constant_probe(_graph_break_is_fatal_now)


def _explicit_saves_attention() -> bool:
    # UNSLOTH_GC_SAVE_ATTENTION=1 / offload. zoo makes a frame only for a checkpoint on a device whose
    # SDPA keeps an attention kernel, so a call outside a frame stays in the caller's graph instead of
    # crossing compiler.disable (Unsupported under fullgraph=True). Dynamo guards on the frame read.
    # Inside a frame, a fullgraph=True compile stays in the graph (nothing kept for that call).
    # The in-graph route must fill / take its call's entry so both passes line up whichever route each takes.
    skip_slot = getattr(
        sys.modules.get("unsloth_zoo.saved_attention"), "saved_attention_skip_slot", None
    )
    if skip_slot is None:
        # Old zoo (no skip slot): ROCm keeps nothing to consume; other builds route as before.
        return not _ROCM_SDPA_GUARD
    if not _saved_attention_active():
        return False
    if _may_cross_into_saved_attention():
        return True
    skip_slot()
    return False


def _select_rocm_saved_sdpa(q):
    """zoo's ROCm saved-attention selector: the SDPA backend a training call on q's device runs here,
    under the same rocm_sdpa_check filter as scaled_dot_product_attention; a refused kernel is ERROR."""
    from torch.nn.attention import SDPBackend
    from .rocm_sdpa_check import rocm_sdpa_verdict

    index = q.device.index
    verdict = rocm_sdpa_verdict(index)
    backends = _CUDNN_FREE_BACKENDS[_rocm_sdpa_index_now(index)]
    with _sdpa_kernel(backends) if backends is not None else contextlib.nullcontext():
        choice = int(torch._fused_sdp_choice(q, q, q, is_causal = True))
    if (choice == int(SDPBackend.FLASH_ATTENTION) and not verdict["flash"]) or (
        choice == int(SDPBackend.EFFICIENT_ATTENTION) and not verdict["efficient"]
    ):
        return int(SDPBackend.ERROR)
    return choice


def _load_saved_attention():
    """(call, min_seq): min_seq None = every training call (UNSLOTH_GC_SAVE_ATTENTION=1 / offload);
    an int = automatic mode from that query length. An unsloth_zoo without automatic mode stays off.
    Configuration only: no device is touched here (ranks are placed later; zoo decides per checkpoint)."""
    try:
        from unsloth_zoo import saved_attention as sa
        saved_attention_call = sa.saved_attention_call
    except Exception:
        return None, None
    register = getattr(sa, "register_rocm_saved_attention_selector", None)
    # Older zoo: save_attention_enabled() is the configuration (and keeps ROCm off).
    if getattr(sa, "save_attention_requested", sa.save_attention_enabled)():
        if _ROCM_SDPA_GUARD and register is not None:
            register(_select_rocm_saved_sdpa)
        return saved_attention_call, None
    try:
        from unsloth_zoo.saved_attention import save_attention_auto_min_seq
        min_seq = save_attention_auto_min_seq()
    except Exception:
        return None, None
    if min_seq is None:
        return None, None
    # Auto mode on ROCm also needs the selector: zoo keeps calls only where its SDPA kernel is kept.
    if _ROCM_SDPA_GUARD and register is not None:
        register(_select_rocm_saved_sdpa)
    return saved_attention_call, min_seq


_saved_attention_call, _SAVE_ATTENTION_MIN_SEQ = _load_saved_attention()
_SAVE_ATTENTION = _saved_attention_call is not None
_saved_attention_active = getattr(
    sys.modules.get("unsloth_zoo.saved_attention"), "saved_attention_active", lambda: False
)


def _run_attention(
    *, config: AttentionConfig, context: AttentionContext, Q: Tensor, K: Tensor, V: Tensor
) -> Tensor:
    # PrefixGrouper: kernel in/out [1, T, H, D] like other backends; Q/K/V are [bsz, H, T, D].
    if context.prefix_seg_info is not None:
        flex_shared_prefix_attention = _flex_shared_prefix_attention
        if flex_shared_prefix_attention is None:
            # Gate flipped on after import, or a one-time load failed: resolve lazily.
            from ..utils.prefix_grouper_kernel import flex_shared_prefix_attention

        scale = None
        if config.flash_varlen_kwargs:
            scale = config.flash_varlen_kwargs.get("softmax_scale")
        A = flex_shared_prefix_attention(
            Q.transpose(1, 2),
            K.transpose(1, 2),
            V.transpose(1, 2),
            context.prefix_seg_info,
            scale = scale,
        )
        return A  # [1, T, n_heads, head_dim]

    if isinstance(context.seq_info, PackedVarlen):
        return _prepared_packed_attention(config, context, Q, K, V)

    backend = config.backend
    if backend == FLASH_VARLEN and context.seq_info is None:
        backend = FLASH_DENSE if HAS_FLASH_ATTENTION else SDPA
    xformers_fp32_unsupported = _xformers_rejects_fp32(Q.device)
    # sm_100+ downcast below must not hand bf16 to an fp32 o_proj (old SDPA path returned fp32).
    packed_out_dtype = None
    if backend == SDPA and _packed_fp32_prefers_xformers(config, context, Q, K, V):
        backend = XFORMERS
        if not torch.is_autocast_enabled():
            packed_out_dtype = Q.dtype
    if _DEVICE_BACKENDS is not None and backend != SDPA:
        device_backend = _backend_for_device(backend, Q.device, Q.dtype)
        if device_backend != backend and _configured_softcap(config):
            raise RuntimeError(
                f"Unsloth: This model softcaps attention logits, which needs Flash Attention, but "
                f"{Q.device} cannot run it (compute capability below 8.0). Place the model on "
                "Ampere or newer GPUs, e.g. with CUDA_VISIBLE_DEVICES."
            )
        backend = device_backend

    # Flash/xFormers do not support arbitrary attn masks, so a padding mask falls back to SDPA.
    if context.attention_mask is not None and backend in (
        FLASH_DENSE,
        FLASH_VARLEN,
        XFORMERS,
    ):
        backend = SDPA

    int32_groups = None
    # Both varlen backends hit the flash-attn 2 backward kernel, so guard both.
    if backend in (FLASH_VARLEN, XFORMERS) and not _VARLEN_INT32_GUARD_DISABLED:
        # Checkpoint's no_grad pass and LoRA's grad-requiring Q would pick different backends.
        will_backward = context.requires_grad or (
            torch.is_grad_enabled() and (Q.requires_grad or K.requires_grad or V.requires_grad)
        )
        if will_backward:
            seq_info = context.seq_info
            total_q = context.bsz * context.q_len
            # Includes the collator's trailing pad segment.
            n_seqs = (
                cover_padded_cu_seqlens(seq_info, total_q)[0].numel() - 1
                if seq_info is not None
                else context.bsz
            )
            if _varlen_backward_overflows_int32(n_seqs, total_q, context.n_heads, context.head_dim):
                # Documents are independent: flash on groups of them stays under the limit, exactly.
                if backend == FLASH_VARLEN and not _VARLEN_INT32_SPLIT_DISABLED:
                    int32_groups = _varlen_int32_groups(
                        context.seq_info, total_q, context.n_heads, context.head_dim
                    )
                # SDPA cannot apply logit softcapping, so rerouting Gemma 2 would train on wrong logits.
                softcap = _configured_softcap(config)
                if int32_groups is None and softcap:
                    raise RuntimeError(
                        f"Unsloth: A packed row holds {n_seqs} documents over {total_q} "
                        f"tokens, so the {backend} backward kernel would index a "
                        f"{_varlen_backward_dq_accum_elements(n_seqs, total_q, context.n_heads, context.head_dim):,}"
                        f"-element buffer with int32 (limit {_INT32_ELEMENTS:,}) and fault "
                        "with 'CUDA error: an illegal memory access was encountered'.\n"
                        f"This model softcaps attention logits (softcap={softcap}), and the "
                        "SDPA fallback cannot reproduce that, so falling back would silently "
                        "train on wrong logits.\n"
                        "Pack fewer documents per row: lower the packing length, or filter "
                        "out very short documents so one row cannot collect thousands of them."
                    )
                elif int32_groups is None:
                    _warn_varlen_int32_overflow_once(
                        backend,
                        n_seqs,
                        total_q,
                        _varlen_backward_dq_accum_elements(
                            n_seqs, total_q, context.n_heads, context.head_dim
                        ),
                    )
                    backend = SDPA

    # Traced xformers bias objects break the graph per layer: plain causal calls take SDPA.
    xformers_rerouted = False
    if (
        backend == XFORMERS
        and _compiling()
        and context.seq_info is None
        and context.attention_mask is None
        and context.is_causal
        and context.q_len == context.kv_seq_len
        and (
            context.causal_mask is None
            or type(context.causal_mask).__name__ == "LowerTriangularMask"
        )
        and not config.xformers_kwargs
        and _configured_softcap(config) is None
    ):
        backend = SDPA
        xformers_rerouted = True
    # Windowed suffix: no xformers backward takes the bottom-right local bias before sm80; grad calls use SDPA.
    if (
        backend == XFORMERS
        and context.seq_info is None
        and context.attention_mask is None
        and context.causal_mask is None
        and context.is_causal
        and context.sliding_window is not None
        and 0 < context.sliding_window < context.kv_seq_len
        and context.q_len < context.kv_seq_len
        and (
            context.requires_grad
            or (torch.is_grad_enabled() and (Q.requires_grad or K.requires_grad or V.requires_grad))
        )
    ):
        backend = SDPA
    flash_dense_kwargs = config.flash_dense_kwargs or {}
    flash_varlen_kwargs = config.flash_varlen_kwargs or {}
    sdpa_kwargs = config.sdpa_kwargs or {}
    xformers_kwargs = config.xformers_kwargs or {}
    # Mask builders only see is_causal when False, so causal callers and their patches are unchanged.
    direction = {}
    if not context.is_causal:
        flash_dense_kwargs = {**flash_dense_kwargs, "causal": False}
        flash_varlen_kwargs = {**flash_varlen_kwargs, "causal": False}
        direction = {"is_causal": False}

    bsz = context.bsz
    n_heads = context.n_heads
    q_len = context.q_len
    head_dim = context.head_dim
    kv_seq_len = context.kv_seq_len
    # Eval forwards can backpropagate (LoRA-GA calibration); xformers' inference GQA layout cannot.
    requires_grad = context.requires_grad or (
        torch.is_grad_enabled() and (Q.requires_grad or K.requires_grad or V.requires_grad)
    )
    sliding_window = context.sliding_window
    # A non-positive window means no local attention.
    if sliding_window is not None and sliding_window <= 0:
        sliding_window = None

    # DoRA promotes q/k/v_proj outputs to fp32, which FlashAttention rejects (as does the xformers
    # flash-2 op on sm_100+), so downcast any fp32 Q/K/V to a supported dtype (#1013).
    # Ring attention (context parallelism) likewise needs a flash-eligible dtype.
    ring = backend == SDPA and _ring_attention_active()
    cp_out_dtype = Q.dtype if ring else None
    # An fp32 model must not get bf16 attention behind its back: SDPA computes fp32 natively.
    if (
        not ring
        and (
            backend in (FLASH_DENSE, FLASH_VARLEN)
            or ((backend == XFORMERS or xformers_rerouted) and xformers_fp32_unsupported)
        )
        and _keeps_fp32_attention(Q, K, V)
        and _sdpa_replaces_half_kernel(config, context)
    ):
        backend = SDPA
        xformers_rerouted = False
        packed_out_dtype = None
    if (
        backend in (FLASH_DENSE, FLASH_VARLEN)
        or ((backend == XFORMERS or xformers_rerouted) and xformers_fp32_unsupported)
        or ring
    ) and torch.float32 in (
        Q.dtype,
        K.dtype,
        V.dtype,
    ):
        Q, K, V = _downcast_fp32_qkv(Q, K, V)
    # Ring on half-precision inputs (also fp32 downcast above): flash / cuDNN only, never the ringed efficient kernel.
    ring_kernels = contextlib.nullcontext()
    if ring and Q.dtype in (torch.float16, torch.bfloat16):
        from ..context_parallel import _ring_sdpa_backends
        backends = _ring_sdpa_backends()
        if backends is not None:
            ring_kernels = _sdpa_kernel(backends)

    if backend == FLASH_VARLEN:
        Q_f = Q.transpose(1, 2).reshape(bsz * q_len, n_heads, head_dim)
        K_f = K.transpose(1, 2).reshape(bsz * q_len, config.n_kv_heads, head_dim)
        V_f = V.transpose(1, 2).reshape(bsz * q_len, config.n_kv_heads, head_dim)
        cu_seqlens, max_seqlen = cover_padded_cu_seqlens(context.seq_info, bsz * q_len)
        if int32_groups is not None:
            outs = []
            for first, end, start, stop, longest in int32_groups:
                cu = cu_seqlens[first : end + 1] - start
                rows = slice(start, stop)
                outs.append(
                    flash_attn_varlen_func(
                        Q_f[rows],
                        K_f[rows],
                        V_f[rows],
                        cu,
                        cu,
                        longest,
                        longest,
                        **flash_varlen_kwargs,
                    )
                )
            VARLEN_INT32_SPLIT_STATS["split"] += 1
            return torch.cat(outs, dim = 0).view(bsz, q_len, n_heads, head_dim)
        return flash_attn_varlen_func(
            Q_f,
            K_f,
            V_f,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            **flash_varlen_kwargs,
        ).view(bsz, q_len, n_heads, head_dim)
    elif backend == FLASH_DENSE:
        Q_t = Q.transpose(1, 2)
        K_t = K.transpose(1, 2)
        V_t = V.transpose(1, 2)
        return flash_attn_func(Q_t, K_t, V_t, **flash_dense_kwargs).reshape(
            bsz, q_len, n_heads, head_dim
        )
    elif backend == XFORMERS:
        base_mask = context.causal_mask
        # Only CausalLM_fast_forward supplies the mask; a direct decoder call (Liger, TRL's get_decoder paths) would attend bidirectionally.
        if (
            base_mask is None
            and context.is_causal
            and xformers is not None
            and context.seq_info is None
            and q_len == kv_seq_len
        ):
            base_mask = xformers.attn_bias.LowerTriangularMask()
        elif (
            base_mask is None
            and context.is_causal
            and xformers is not None
            and context.seq_info is None
            and (q_len > 1 or sliding_window is not None)
            and 0 < q_len < kv_seq_len == K.shape[-2]
            and hasattr(xformers.attn_bias, "LowerTriangularFromBottomRightMask")
        ):
            # Queries are the last q_len keys: bottom-right aligned, unlike SDPA's top-left is_causal.
            base_mask = xformers.attn_bias.LowerTriangularFromBottomRightMask()
        if (
            sliding_window is not None
            and context.seq_info is None
            and q_len == kv_seq_len > sliding_window
            and type(base_mask).__name__ == "LowerTriangularMask"
            and XFORMERS_BLOCK_DIAG_CLS is not None
        ):
            # LowerTriangularMask has no make_local_attention, so the window would be dropped.
            # Per-row block-diagonal local mask instead: CUTLASS backward takes it, not the bottom-right one.
            attn_bias = _xformers_square_local_bias(bsz, q_len, sliding_window, Q.device)
        else:
            attn_bias = build_xformers_block_causal_mask(
                context.seq_info,
                sliding_window = sliding_window,
                base_mask = base_mask,
                total_tokens = K.shape[-2],
                **direction,
            )
            attn_bias = move_xformers_attention_bias(attn_bias, Q.device)

        Q_t = Q.transpose(1, 2)
        K_t = K.transpose(1, 2)
        V_t = V.transpose(1, 2)

        K_mod = K_t
        V_mod = V_t
        Q_mod = Q_t

        if config.n_groups != 1:
            K_mod = K_t.view(bsz, kv_seq_len, config.n_kv_heads, 1, head_dim)
            V_mod = V_t.view(bsz, kv_seq_len, config.n_kv_heads, 1, head_dim)
            K_mod = K_mod.expand(bsz, kv_seq_len, config.n_kv_heads, config.n_groups, head_dim)
            V_mod = V_mod.expand(bsz, kv_seq_len, config.n_kv_heads, config.n_groups, head_dim)

            if requires_grad:
                K_mod = K_mod.reshape(bsz, kv_seq_len, n_heads, head_dim)
                V_mod = V_mod.reshape(bsz, kv_seq_len, n_heads, head_dim)
            else:
                Q_mod = Q_t.view(bsz, q_len, config.n_kv_heads, config.n_groups, head_dim)

        has_block = XFORMERS_BLOCK_DIAG_CLS is not None and isinstance(
            attn_bias, XFORMERS_BLOCK_DIAG_CLS
        )

        if config.n_groups == 1 and has_block and bsz != 1:
            Q_mod = Q_mod.reshape(1, bsz * q_len, n_heads, head_dim)
            K_mod = K_mod.reshape(1, bsz * kv_seq_len, n_heads, head_dim)
            V_mod = V_mod.reshape(1, bsz * kv_seq_len, n_heads, head_dim)
        if config.n_groups != 1 and has_block:
            if not requires_grad:
                Q_mod = Q_mod.view(1, bsz * q_len, config.n_kv_heads, config.n_groups, head_dim)
                K_mod = K_mod.view(
                    1, bsz * kv_seq_len, config.n_kv_heads, config.n_groups, head_dim
                )
                V_mod = V_mod.view(
                    1, bsz * kv_seq_len, config.n_kv_heads, config.n_groups, head_dim
                )
            else:
                Q_mod = Q_mod.view(1, bsz * q_len, n_heads, head_dim)
                K_mod = K_mod.view(1, bsz * kv_seq_len, n_heads, head_dim)
                V_mod = V_mod.view(1, bsz * kv_seq_len, n_heads, head_dim)

        with _on_tensor_device(Q_mod):
            out = xformers_attention(
                Q_mod,
                K_mod,
                V_mod,
                attn_bias = attn_bias,
                **xformers_kwargs,
            )

        if config.n_groups != 1 and not requires_grad:
            out = out.view(bsz, q_len, config.n_kv_heads, config.n_groups, head_dim)
            out = out.reshape(bsz, q_len, n_heads, head_dim)
        else:
            out = out.view(bsz, q_len, n_heads, head_dim)
        return out if packed_out_dtype is None else out.to(packed_out_dtype)
    else:
        local_mask = context.attention_mask
        is_causal_local = False
        if (
            _SDPA_PACKED_SEGMENTS
            and context.seq_info is not None
            and local_mask is None
            and Q.shape[0] == 1
            and Q.shape[-2] == K.shape[-2]
        ):
            lengths = packed_segment_lengths(context.seq_info, K.shape[-2])
            if (
                _torch_varlen_takes(Q, K, V, sdpa_kwargs, context.is_causal, sliding_window)
                and _torch_varlen_beats_segments(Q, K, lengths, config.n_groups, context.is_causal)
            ) and not (
                # Varlen backward may share flash-attn 2's int32 dq_accum limit.
                requires_grad
                and not _VARLEN_INT32_GUARD_DISABLED
                and _varlen_backward_overflows_int32(
                    cover_padded_cu_seqlens(context.seq_info, Q.shape[-2])[0].numel() - 1,
                    Q.shape[-2],
                    n_heads,
                    head_dim,
                )
            ):
                return _torch_varlen_packed(
                    Q,
                    K,
                    V,
                    context.seq_info,
                    n_groups = config.n_groups,
                    is_causal = context.is_causal,
                    sliding_window = sliding_window,
                    scale = sdpa_kwargs.get("scale"),
                )
            out = _sdpa_packed_segments(
                Q,
                K,
                V,
                lengths,
                n_groups = config.n_groups,
                is_causal = context.is_causal,
                sliding_window = sliding_window,
                sdpa_kwargs = sdpa_kwargs,
                training = context.training,
            )
            if out is not None:
                return out
        if context.seq_info is not None and local_mask is None:
            local_mask = build_sdpa_packed_attention_mask(
                context.seq_info,
                dtype = Q.dtype,
                device = Q.device,
                sliding_window = sliding_window,
                total_tokens = K.shape[-2],
                **direction,
            )
        else:
            q_len_local = Q.shape[-2]
            k_len_local = K.shape[-2]
            # Queries are the last q_len filled keys; K may have spare preallocated columns.
            filled = context.kv_seq_len
            q_offset_local = (
                filled - q_len_local
                if isinstance(filled, (int, torch.SymInt)) and q_len_local <= filled <= k_len_local
                else k_len_local - q_len_local
            )
            if local_mask is not None and isinstance(local_mask, torch.Tensor):
                local_mask = local_mask.to(device = Q.device)

                if local_mask.dim() == 2:
                    # Key padding keep mask (bsz, k_len), 1/True is a real token.
                    if local_mask.dtype == torch.bool:
                        key_keep = local_mask
                    else:
                        # tokenizer attention_mask is typically int 0/1
                        key_keep = local_mask != 0

                    past_len = q_offset_local  # works for prefill (0) and decode
                    q_pos = torch.arange(past_len, past_len + q_len_local, device = Q.device)
                    k_pos = torch.arange(k_len_local, device = Q.device)

                    causal_keep = (
                        k_pos[None, :] <= q_pos[:, None]
                        if context.is_causal
                        else torch.ones(
                            (q_len_local, k_len_local), dtype = torch.bool, device = Q.device
                        )
                    )  # True = allowed (SDPA)
                    if sliding_window is not None:
                        causal_keep &= k_pos[None, :] >= (q_pos[:, None] - (sliding_window - 1))

                    # (bsz, 1, q_len, k_len) boolean keep mask.
                    local_mask = causal_keep[None, None, :, :] & key_keep[:, None, None, :]

                elif local_mask.dim() == 3:
                    # (bsz, q_len, k_len) -> (bsz, 1, q_len, k_len)
                    local_mask = local_mask[:, None, :, :]

                elif local_mask.dim() == 4:
                    if local_mask.dtype != torch.bool:
                        # Use boolean keep masks for better SDPA stability.
                        local_mask = local_mask.eq(0)
                else:
                    raise ValueError(f"Unsupported SDPA attention_mask rank: {local_mask.dim()}")

                # Avoid NaNs from fully-masked rows, common with left padding.
                if local_mask.dtype == torch.bool:
                    if context.is_causal:
                        # Causal: own key only, so left-pad queries cannot read real tokens.
                        if local_mask.shape[-2] != q_len_local:
                            local_mask = local_mask.expand(
                                *local_mask.shape[:-2], q_len_local, local_mask.shape[-1]
                            )
                        local_mask = _unmask_rows_attending_to_nothing(
                            local_mask,
                            q_offset = q_offset_local
                            if local_mask.shape[-1] == k_len_local
                            else local_mask.shape[-1] - q_len_local,
                        )
                    else:
                        no_allowed = ~local_mask.any(dim = -1, keepdim = True)  # (bsz,1,q_len,1)
                        local_mask = local_mask | no_allowed

            if local_mask is None and context.is_causal:
                # SDPA's is_causal is top-left and windowless: only square prefill or 1-token decode needs no mask.
                windowed = sliding_window is not None and k_len_local > sliding_window
                native = q_offset_local + q_len_local == k_len_local and (
                    q_offset_local == 0 or q_len_local == 1
                )
                if windowed or not native:
                    if (
                        not windowed
                        and not torch.compiler.is_compiling()
                        and q_offset_local + q_len_local == k_len_local
                    ):
                        local_mask = _lower_right_causal_bias(
                            Q,
                            K,
                            V,
                            config.n_groups != 1,
                            sdpa_kwargs.get("dropout_p", 0.0),
                        )
                    if local_mask is None:
                        local_mask = _windowed_causal_mask(
                            q_len_local, k_len_local, sliding_window, Q.device, q_offset_local
                        )
            elif local_mask is None and sliding_window is not None and k_len_local > sliding_window:
                # SDPA's is_causal has no window, so build the windowed mask explicitly.
                local_mask = _windowed_causal_mask(
                    q_len_local, k_len_local, sliding_window, Q.device
                )

            is_causal_local = (
                True
                if context.is_causal and local_mask is None and q_len_local == k_len_local
                else False
            )

        kwargs = dict(sdpa_kwargs)
        sdpa = _training_sdpa if context.training else _inference_sdpa
        kwargs.setdefault("attn_mask", local_mask)
        kwargs.setdefault("is_causal", is_causal_local)

        use_sdpa_gqa = SDPA_HAS_GQA and config.n_groups != 1
        # Flash takes GQA natively, halving the ring's K/V peak; UNSLOTH_CP_GQA=0 expands.
        if (
            use_sdpa_gqa
            and _ring_attention_active()
            and os.environ.get("UNSLOTH_CP_GQA", "1") == "0"
        ):
            use_sdpa_gqa = False
        if (
            use_sdpa_gqa
            and (not requires_grad)
            and isinstance(local_mask, torch.Tensor)
            and not (_CausalBias is not None and isinstance(local_mask, _CausalBias))
            and local_mask.dim() >= 3
            and local_mask.shape[0] > 1
        ):
            # Batched masked inference drifts with SDPA GQA, so expand KV explicitly.
            use_sdpa_gqa = False

        if use_sdpa_gqa and not _sdpa_takes_gqa(
            Q,
            K,
            kwargs.get("is_causal", False),
            kwargs.get("attn_mask") is not None,
            V,
            kwargs.get("dropout_p", 0.0),
            **(
                {"no_cudnn": True}
                if xformers_rerouted or _avoids_cudnn(Q, context.training)
                else {}
            ),
        ):
            use_sdpa_gqa = False

        if use_sdpa_gqa:
            kwargs.setdefault("enable_gqa", True)
            with ring_kernels:
                out = (_rerouted_sdpa if xformers_rerouted else sdpa)(
                    *_rocm_training_contiguous(Q, K, V), **kwargs
                )
            out = out.transpose(1, 2)
            return out if cp_out_dtype is None else out.to(cp_out_dtype)

        K_mod = K
        V_mod = V
        if config.n_groups != 1:
            K_mod = K[:, :, None, :, :].expand(
                bsz, config.n_kv_heads, config.n_groups, kv_seq_len, head_dim
            )
            V_mod = V[:, :, None, :, :].expand(
                bsz, config.n_kv_heads, config.n_groups, kv_seq_len, head_dim
            )
            K_mod = K_mod.reshape(bsz, n_heads, kv_seq_len, head_dim)
            V_mod = V_mod.reshape(bsz, n_heads, kv_seq_len, head_dim)

        with ring_kernels:
            out = (_rerouted_sdpa if xformers_rerouted else sdpa)(
                Q.contiguous(),
                K_mod.contiguous(),
                V_mod.contiguous(),
                **kwargs,
            )
        out = out.transpose(1, 2).contiguous()
        return out if cp_out_dtype is None else out.to(cp_out_dtype)


_ROCM_SDPA_GUARD_FLAG = "_unsloth_rocm_sdpa_guard"


def _install_rocm_sdpa_guard():
    """Hugging Face attention calls F.scaled_dot_product_attention itself: guard it too. Compiled, the verdict is a constant."""
    original = F.scaled_dot_product_attention
    if not _ROCM_SDPA_GUARD or getattr(original, _ROCM_SDPA_GUARD_FLAG, False):
        return

    @functools.wraps(original)
    def guarded(*args, **kwargs):
        query = args[0] if args else kwargs.get("query")
        if isinstance(query, Tensor) and query.is_cuda:
            index = _rocm_sdpa_index(query.device.index)
            if _CUDNN_FREE_BACKENDS[index] is not None:
                return _rocm_guarded_sdpa(original, index, args, kwargs)
        return original(*args, **kwargs)

    guarded.__wrapped__ = original
    setattr(guarded, _ROCM_SDPA_GUARD_FLAG, True)
    F.scaled_dot_product_attention = guarded


_install_rocm_sdpa_guard()


__all__ = [
    "AttentionConfig",
    "AttentionContext",
    "select_attention_backend",
    "resolve_prefix_seg_info",
    "APPLIES_PREFIX_SEG_INFO",
    "applies_prefix_seg_info",
    "run_attention",
    "context_parallel_attention",
    "is_context_parallel_attention",
]
