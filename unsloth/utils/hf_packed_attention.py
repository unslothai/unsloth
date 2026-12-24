# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Packed rows use varlen flash; heads past 256 and shapes FA4/FA3 refuses use SDPA mem-efficient;
anything else goes to the wrapped sdpa."""

import contextlib
import inspect
import logging
import operator
import os
import sys
import weakref

import torch

from .flash_impl import active_flash_impl

__all__ = ["enable_hf_packed_attention", "HF_PACKED_ATTENTION_STATS"]

_FLAG = "_unsloth_hf_packed_varlen"
_ENV = "UNSLOTH_HF_PACKED_VARLEN"
_ORIG_SDPA = [None]
# transformers' "flex_attention" entry (Gemma 3 trains on flex): a statically laid out packed row inside a compiled
# block runs flash varlen instead. UNSLOTH_HF_PACKED_FLEX_VARLEN=0 keeps flex for every row.
_ORIG_FLEX = [None]
_FLEX_ENV = "UNSLOTH_HF_PACKED_FLEX_VARLEN"
_FLEX_FLAG = "_unsloth_hf_packed_flex_varlen"
# Rows past this many tokens keep flex: the BlockMask check builds a dense T x T mask once per step.
_FLEX_CHECK_MAX_TOKENS = 16384
# Longest flex row that leaves flex without a static layout: the mask check holds about 3 T x T bytes for a moment.
_FLEX_EXACT_MAX_TOKENS = 8192
# True inside _block_compile's own compiled blocks (not a user's outer compile); see _leaves_block.
IN_COMPILED_BLOCK = [False]
# efficient: fast SDPA mem-efficient calls; int32_split: doc groups keep flash under int32.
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
# Bucketed packed rows laid out statically (document count padded to its bucket, max_seqlen = total), so a
# block CUDA graph recorded once per bucket serves every layout. On by default for flex blocks (Gemma 3, measured);
# and MoE blocks (UNSLOTH_BLOCK_CUDAGRAPHS_MOE_PACKED=0 turns them off); other sdpa blocks need UNSLOTH_HF_PACKED_STATIC=1.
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
    """Exactly causal (k > q - window when windowed) inside each packed segment and closed across
    them; other windows, bidirectional spans, pad tails and None keep the wrapped path."""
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
    """None, a positive int window, or _NO_WINDOW when the window is not one varlen can take."""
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
    """torch's own flash varlen (a third of xformers' host cost per call), else None."""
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


def _document_reference(query, key, value, lengths, scale, window):
    """fp32 causal (windowed) attention inside each document: (1, H, T, D) -> (1, T, H, D)."""
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    outs, start = [], 0
    for length in lengths:
        rows = slice(start, start + length)
        scores = (query[:, :, rows] @ key[:, :, rows].transpose(-1, -2)) * scale
        index = torch.arange(length, device = query.device)
        allowed = index[None, :] <= index[:, None]
        if window is not None:
            allowed &= index[None, :] > index[:, None] - window
        outs.append(scores.masked_fill(~allowed, float("-inf")).softmax(-1) @ value[:, :, rows])
        start += length
    return torch.cat(outs, dim = 2).transpose(1, 2)


def _hip_varlen_matches(device, window) -> bool:
    """ROCm: torch's flash varlen runs only once a GQA forward and backward over three documents matches
    a per-document fp32 reference through both entry points (eager varlen_attn, aten op in graphs)."""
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
    """Sliding windows on ROCm need their own match (flash-attn's ROCm backend lists them as work in progress)."""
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


def _efficient_varlen_takes(query, window) -> bool:
    """SDPA's memory-efficient kernel over cu_seqlens: no T x T bias. Off under any policy asking for SDPA."""
    if os.environ.get(_EFFICIENT_ENV, "1").lower() in ("0", "false", "no", "off"):
        return False
    if not _EFFICIENT_VARLEN:
        ok = True
        try:
            schema = torch.ops.aten._efficient_attention_forward.default._schema
            names = {argument.name for argument in schema.arguments}
            ok = ok and {"cu_seqlens_q", "scale", "window_size"} <= names
            schema = torch.ops.aten._efficient_attention_backward.default._schema
            ok = ok and "window_size" in {argument.name for argument in schema.arguments}
        except Exception:
            ok = False
        _EFFICIENT_VARLEN.append(ok)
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
    ok = _EFFICIENT_DEVICES.get(query.device.index)
    if ok is None:
        ok = torch.cuda.get_device_capability(query.device)[0] >= 8
        _EFFICIENT_DEVICES[query.device.index] = ok
    if not ok:
        return False
    from torch.nn.attention import SDPBackend
    from .attention_dispatch import _sdpa_backend_state

    # A math-first priority (or a disabled efficient backend) for these shapes keeps SDPA.
    n_heads = query.shape[1]
    _, choice = _sdpa_backend_state(
        str(query.device), query.dtype, head_dim, n_heads, n_heads, True, False
    )
    return choice not in (int(SDPBackend.MATH), -1)


_LH_MODULE = "unsloth.kernels.large_head_attention"


def _large_head_takes(query, key, value, dropout, window, kwargs) -> bool:
    """Head dim 512, no window (Gemma-4 global): large head kernel, one causal interval per document.
    Shape and cached reads only, so safe while tracing."""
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


def _large_head_varlen(query, key, value, cu_seqlens, scale):
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D): row r attends its document's start to r."""
    rows = torch.arange(query.shape[2], device = query.device, dtype = torch.int32)
    starts = cu_seqlens.to(device = query.device, dtype = torch.int32)
    lo = starts[(torch.searchsorted(starts, rows, right = True) - 1).clamp_min(0)]
    return (
        sys.modules[_LH_MODULE]
        .large_head_attention(query, key, value, lo[None], rows[None], scale)
        .contiguous()
    )


class _EfficientVarlenAttention(torch.autograd.Function):
    """(1, T, H, D) Q / K / V over cu_seqlens, causal (and windowed) inside each segment."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens, max_seqlen, scale, window):
        out, logsumexp, seed, offset, _, _ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            0.0,
            1,  # causal from the top left of each segment
            any(ctx.needs_input_grad[:3]),
            scale = scale,
            window_size = window,
        )
        ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
        ctx.max_seqlen, ctx.scale, ctx.window = max_seqlen, scale, window
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_q, grad_k, grad_v, _ = torch.ops.aten._efficient_attention_backward(
            grad_out.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_seqlen,
            ctx.max_seqlen,
            logsumexp,
            0.0,
            seed,
            offset,
            1,
            False,
            scale = ctx.scale,
            window_size = ctx.window,
        )
        return grad_q, grad_k, grad_v, None, None, None, None


def _efficient_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window):
    """Q (1, H, T, D), K / V (1, H_kv, T, D) -> (1, T, H, D)."""
    _, n_heads, total, head_dim = query.shape
    n_kv_heads = key.shape[1]

    def heads_last(x):
        x = x[0].transpose(0, 1).unsqueeze(0)
        # The kernel needs a unit stride on the head dim; a refusal would turn the route off for good.
        return x if x.stride(-1) == 1 else x.contiguous()

    q, k, v = heads_last(query), heads_last(key), heads_last(value)
    if n_kv_heads != n_heads:
        # The kernel has no GQA: repeat K / V heads as transformers' sdpa path does (autograd sums back).
        groups = n_heads // n_kv_heads
        k = (
            k.unsqueeze(3)
            .expand(1, total, n_kv_heads, groups, head_dim)
            .reshape(1, total, n_heads, head_dim)
        )
        v = (
            v.unsqueeze(3)
            .expand(1, total, n_kv_heads, groups, head_dim)
            .reshape(1, total, n_heads, head_dim)
        )
    return _EfficientVarlenAttention.apply(
        q, k, v, cu_seqlens.to(torch.int32), int(max_seqlen), float(scale), window
    )


_SDPA_MATH = []


def _sdpa_requested(query, key) -> bool:
    """Deterministic mode, a disabled flash SDPA backend or a math-first sdpa_kernel priority asks for
    SDPA itself, so no varlen kernel (torch's, xformers or flash-attn) may replace it."""
    return _sdpa_policy_requested(
        query.device, query.dtype, query.shape[-1], query.shape[1], key.shape[1]
    )


def _sdpa_policy_requested(device, dtype, head_dim, n_heads, n_kv_heads) -> bool:
    """_sdpa_requested from shapes; reads process state, so never while tracing."""
    if torch.are_deterministic_algorithms_enabled():
        return True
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
    """The layer-level conditions under which _static_window refuses every call of this layer (no tensors
    needed): leaving a compiled block for such a layer only adds a graph break before the dense path."""
    dropout = getattr(module, "attention_dropout", 0) if getattr(module, "training", False) else 0
    return bool(
        head_dim % 8 != 0
        or dropout
        or getattr(module, "is_causal", True) is False
        or kwargs.get("position_bias") is not None
        or _softcapped(module, kwargs)
    )


def _static_window(module, query, key, value, dropout, is_causal, kwargs):
    """The window for a call a varlen kernel can take (shapes, dtypes, masking), else _NO_WINDOW.
    Only shapes, dtypes and attributes: also safe while tracing."""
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
    """aten's flash varlen, what torch's varlen_attn runs for these rows, called directly: a native op
    with a C++ backward (varlen_attn's Python custom op cost ~37 us of host time per call in a
    compiled step) that takes grouped K / V heads as they are."""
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
    """Consecutive documents in groups whose varlen backward stays under the int32 limit, as
    (first, end, start token, stop token, longest); None when one document alone overflows."""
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
    """Documents attend only inside themselves: each group runs on its own rows and rebased
    cu_seqlens, and the rows are joined back (autograd splits the backward the same way)."""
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
            # Host inputs were prepared eagerly (block_varlen_kwargs); the kernel call traces.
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
        if head_dim > 256:
            large_head = _large_head_takes(query, key, value, dropout, window, kwargs)
            efficient = large_head or _efficient_varlen_takes(query, window)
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

                # Documents are independent: groups of them stay under the limit, exactly.
                refused, groups = (
                    False,
                    _int32_safe_groups(
                        _host_segment_lengths(kwargs["packed_seq_lengths"]), n_heads, head_dim
                    ),
                )
                if groups is None:
                    torch_varlen, backend = None, None
            if refused and backend not in (FLASH_VARLEN, XFORMERS):
                efficient = _efficient_varlen_takes(query, window)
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
        return _large_head_varlen(query, key, value, cu_seqlens, scale), None
    if efficient:
        try:
            out = _efficient_varlen(query, key, value, cu_seqlens, max_seqlen, scale, window)
        except torch.OutOfMemoryError:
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
        except torch.OutOfMemoryError:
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
    """Packed rows leave a compiled block only to dodge those plans, and only when the eager wrapper
    has a varlen kernel for them; elsewhere the graph break is pure cost."""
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
    """assume_constant_result only takes Python constants; int() keeps a SymInt symbolic, so
    operator.index specialises it with a guard (head sizes are fixed per model). dynamic=None is unchanged."""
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


# Baked into the graph at trace time. Not an lru_cache: Dynamo traces those via __wrapped__ (fake tensors).
_leaves_block = _constant_probe(_leaves_block_eager)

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
    # impl: the FA4 / FA3 behind torch's flash op when probed (active_flash_impl); each answers for itself.
    key = (device_index, dtype, head_dim, n_heads, n_kv_heads, window, impl)
    if key not in _VARLEN_IN_GRAPH:
        _VARLEN_IN_GRAPH[key] = _varlen_in_graph_probe(*key[:-1])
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
    """aten's flash varlen takes this shape on this device: one real forward and backward (a build
    that refuses at run time would otherwise fail inside the compiled graph)."""
    # Cached for all grad modes; first trace may be no_grad (reentrant checkpoint), where backward raises.
    # Identity hooks: a non-reentrant checkpoint's pack hooks would make the probe's backward recompute the block.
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
        except Exception:
            return False


def _flash_meta_matches(
    query,
    key,
    cu_seqlens,
    max_seqlen,
    window,
    op = None,
) -> bool:
    """aten's flash varlen returns the output and logsumexp shapes its fake kernel promises. A compiled
    graph asserts them (assert_size_stride), and ROCm's varlen returns a logsumexp of another rank,
    so eager runs while every compiled block fails; such builds keep the eager varlen wrapper."""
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
    """Eager, before _block_compile runs a compiled decoder block: (cu_seqlens, max_seqlen carrier, a
    tensor as long as the longest document) for its packed row, so attention runs torch's varlen op
    inside the graph. Building them there needs a host read of the longest segment and the mask check a
    host sync, which is why the traced wrapper used to fall back to SDPA over the dense mask. None keeps
    that path; _LEAVE_BLOCK runs the eager wrapper."""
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
    if (
        window is _NO_WINDOW
        or _torch_varlen(hidden_states.device) is None
        or not _hip_window_ok(hidden_states.device, window)
    ):
        return None
    from .attention_dispatch import _VARLEN_INT32_GUARD_DISABLED, _varlen_backward_overflows_int32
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
    policy_args = (hidden_states.device, dtype, head_dim, n_heads, n_kv_heads)
    wants_sdpa = _sdpa_policy_requested(*policy_args)
    if policy is not None:
        policy.append((policy_args, wants_sdpa))
    if wants_sdpa:
        return None
    if not _VARLEN_INT32_GUARD_DISABLED and _varlen_backward_overflows_int32(
        kwargs["packed_seq_lengths"].numel(), total, n_heads, head_dim
    ):
        from .packing import _host_segment_lengths

        # Splitting at document boundaries in the graph would need per-step shapes: the eager wrapper
        # splits instead (a graph break for these rows only). One document alone keeps the dense path.
        lengths = _host_segment_lengths(kwargs["packed_seq_lengths"])
        return None if _int32_safe_groups(lengths, n_heads, head_dim) is None else _LEAVE_BLOCK
    seq_info = get_packed_info_from_kwargs(kwargs, hidden_states.device)
    if seq_info is None:
        return None
    if impl == "flex_attention":
        # Checked first, the mask check builds a dense mask: a flex row's other path is flex itself, which
        # needs no varlen inputs.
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
    if (
        torch.version.hip is not None
        and dtype in (torch.float16, torch.bfloat16)
        and head_dim <= 256
        and not _varlen_in_graph(
            hidden_states.device.index,
            dtype,
            head_dim,
            n_heads,
            n_kv_heads,
            window,
            active_flash_impl(),
        )
    ):
        # ROCm builds whose flash varlen disagrees with its fake kernel (gfx1151, torch 2.11) cannot run it
        # in the graph, and a traced call would attend over the dense mask: the eager wrapper runs varlen.
        # A layer the eager wrapper rejects anyway (_static_window) keeps the dense path inside the graph.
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
    # Longest document as a dynamic length (prepare_packed_block's carrier): a guarded Python int
    # recompiled per new max; min 2 avoids specialising on 1; upper bound is exact for varlen.
    carrier = torch.empty(max(int(max_seqlen), 2), dtype = torch.uint8, device = hidden_states.device)
    torch._dynamo.maybe_mark_dynamic(carrier, 0)
    HF_PACKED_ATTENTION_STATS["compiled"] += 1
    if static:
        HF_PACKED_ATTENTION_STATS["static"] += 1
        # Live entries are bounded by _BLOCK_PREP (one per window / head kind).
        _STATIC_ROWS[:] = [ref for ref in _STATIC_ROWS if ref() is not None]
        _STATIC_ROWS.append(weakref.ref(cu_seqlens))
    return cu_seqlens, carrier


# The BlockMask with_block_varlen kept out of the running compiled block (weak), and whether a traced call wanted it.
_HELD_BLOCK_MASK = [None]
_BLOCK_MASK_WANTED = [False]


def with_block_varlen(kwargs, varlen):
    """A compiled block's kwargs for the row block_varlen_kwargs prepared. Flash varlen reads neither a flex row's
    BlockMask nor packed_seq_lengths, but dynamo guards on both (the mask's functions, one document or several):
    a row that differs only there would compile every layer kind again, so they stay out of the graph."""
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
    """No other flex wrapper sees the call first: one could take the missing mask for a plain causal row."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        return ALL_ATTENTION_FUNCTIONS.get("flex_attention") is _flex_packed_varlen
    except Exception:
        return False


@torch._dynamo.disable
def _flex_with_held_mask(module, query, key, value, *args, **kwargs):
    """A block that got no BlockMask but does not run varlen after all (dtype, dynamo's recompile limit): flex with
    the real mask here, and later blocks get theirs again."""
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
    """A transformers flex BlockMask whose mask_mod, evaluated densely, is exactly the block causal (windowed)
    mask of cu_seqlens; cached per BlockMask and cu_seqlens, like _mask_is_block_causal."""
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
    """transformers' flex entry: a packed row inside a compiled block (block_varlen_kwargs checked its
    BlockMask is the block causal mask of its documents) runs flash varlen; everything else stays on flex."""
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
    """Whether this attention's layer belongs to a MoE model; cached on the attention module."""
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
    """A flex row outside the bucket layout runs flash varlen in the block too (exact cu_seqlens): no flex
    kernel to compile, and the graphs of its bucketed rows serve it once auto mode turns CUDA graphs off."""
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
    """_static_cu_seqlens, or None when the padded document count overflows flash varlen's int32 backward."""
    from .attention_dispatch import _VARLEN_INT32_GUARD_DISABLED, _varlen_backward_overflows_int32

    padded = _static_cu_seqlens(cu_seqlens)
    if not _VARLEN_INT32_GUARD_DISABLED and _varlen_backward_overflows_int32(
        padded.numel() - 1, total, n_heads, head_dim
    ):
        return None
    return padded


def block_varlen_static(varlen) -> bool:
    """block_varlen_kwargs' result for a statically laid out row (its CUDA graph serves every layout)."""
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
