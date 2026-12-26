# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chunks or reroutes large MPS SDPA calls: below torch 2.13 they can be wrong (pytorch#179352) or slow."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import sys
from typing import Any, Optional
from .inference.diffusion_compiling import is_compiling as _thread_compiling

# Half the size where macOS 15 / torch 2.11 SDPA returns wrong values.
MPS_SCORE_ELEMENTS = 2**28
GUARD_ENV = "UNSLOTH_MPS_ATTENTION_GUARD"
MATMUL_ENV = "UNSLOTH_MPS_MATMUL_ATTENTION"
MATMUL_SCORE_ELEMENTS = 2**27
MATMUL_MIN_ELEMENTS = 2**24
# DiT head dims keep QK-normed logits inside fp16.
MATMUL_HEAD_DIMS = frozenset((64, 72, 80, 96, 128, 256))
MATMUL_V_TARGET = 16384.0
_GUARD_ATTR = "_unsloth_mps_large_attention_guard"
_ARG_NAMES = ("attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")

logger = logging.getLogger(__name__)

stats = {"chunked_calls": 0, "matmul_calls": 0}


def _is_mps(t: Any) -> bool:
    return getattr(getattr(t, "device", None), "type", None) == "mps"


def _prefill_serves(query: Any, key: Any, value: Any, attn_mask: Any) -> bool:
    try:
        from core.inference.diffusion_attention import mps_prefill_attention
        return bool(mps_prefill_attention(query, key, value, attn_mask, seq_dim = -2))
    except Exception:  # noqa: BLE001 -- cannot tell: chunking is exact, so split
        return False


def _compiling() -> bool:
    try:
        return _thread_compiling()
    except Exception:  # noqa: BLE001 -- torch without torch.compiler: never tracing
        return False


def _broadcast_lead(a: tuple, b: tuple) -> Any:
    """No int() or generator, so Dynamo keeps sizes symbolic."""
    if len(a) < len(b):
        a, b = b, a
    b = (1,) * (len(a) - len(b)) + tuple(b)
    lead = 1
    for x, y in zip(a, b):
        lead = lead * (x if x >= y else y)
    return lead


def chunk_rows(query: Any, key: Any) -> Optional[int]:
    q_shape, k_shape = tuple(query.shape), tuple(key.shape)
    if len(q_shape) < 2 or len(k_shape) < 2:
        return None
    sq, sk = q_shape[-2], k_shape[-2]
    lead = _broadcast_lead(q_shape[:-2], k_shape[:-2])
    if sq <= 1 or lead * sq * sk <= MPS_SCORE_ELEMENTS:
        return None
    return max(1, MPS_SCORE_ELEMENTS // max(lead * sk, 1))


def _split(sdpa: Any, query: Any, key: Any, value: Any, rows: int, kwargs: dict) -> Any:
    import torch

    sq, sk = query.shape[-2], key.shape[-2]
    mask = kwargs.pop("attn_mask", None)
    causal = bool(kwargs.pop("is_causal", False))
    sliced_mask = mask is not None and mask.dim() >= 2 and mask.shape[-2] != 1
    outputs = []
    for start in range(0, sq, rows):
        end = min(start + rows, sq)
        part_mask = mask[..., start:end, :] if sliced_mask else mask
        if causal:
            # SDPA's is_causal is top-left aligned.
            part_mask = (
                torch.arange(sk, device = query.device)[None, :]
                <= torch.arange(start, end, device = query.device)[:, None]
            )
        outputs.append(sdpa(query[..., start:end, :], key, value, attn_mask = part_mask, **kwargs))
    return torch.cat(outputs, dim = -2)


def _matmul_disabled() -> bool:
    return os.environ.get(MATMUL_ENV, "").strip().lower() in ("0", "false", "no", "off")


def matmul_rows(query: Any, key: Any, value: Any, bound: dict) -> Optional[int]:
    import torch

    if _matmul_disabled() or _compiling() or not set(bound) <= set(_ARG_NAMES):
        return None
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
    ):
        return None
    if (
        bound.get("attn_mask") is not None
        or bool(bound.get("is_causal", False))
        or bool(bound.get("enable_gqa", False))
    ):
        return None
    if float(bound.get("dropout_p", 0.0) or 0.0) != 0.0:
        return None
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        return None
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4 or query.shape[1] < 2:
        return None
    lead = tuple(query.shape[:-2])
    if tuple(key.shape[:-2]) != lead or tuple(value.shape[:-2]) != lead:
        return None
    sq, sk = query.shape[-2], key.shape[-2]
    if query.shape[-1] not in MATMUL_HEAD_DIMS or value.shape[-1] not in MATMUL_HEAD_DIMS:
        return None
    # MPS's fused vector kernel (sq <= 8) never builds the scores.
    if query.shape[-1] != key.shape[-1] or value.shape[-2] != sk or sq <= 8 or sk < 1:
        return None
    batch = 1
    for n in lead:
        batch *= n
    if batch * sq * sk < MATMUL_MIN_ELEMENTS:
        return None
    return max(1, min(sq, MATMUL_SCORE_ELEMENTS // max(batch * sk, 1)))


def matmul_attention(
    query: Any,
    key: Any,
    value: Any,
    rows: int,
    scale: Optional[float] = None,
) -> Any:
    """fp16 logits: bf16 loses 3 mantissa bits."""
    import torch

    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    try:
        no_autocast = torch.autocast(query.device.type, enabled = False)
    except Exception:  # noqa: BLE001 - a torch without autocast for this device has none to turn off
        no_autocast = contextlib.nullcontext()
    with no_autocast:
        return _matmul_attention(query, key, value, rows, scale)


def _matmul_attention(query: Any, key: Any, value: Any, rows: int, scale: float) -> Any:
    # Autocast is off here: it would run softmax in fp32.
    import torch

    dtype = query.dtype
    *lead, sq, d = query.shape
    sk, dv = key.shape[-2], value.shape[-1]
    batch = 1
    for n in lead:
        batch *= n
    compute = torch.float16
    q = query.reshape(batch, sq, d).to(compute) * scale
    kt = key.reshape(batch, sk, d).to(compute).transpose(1, 2)
    v = value.reshape(batch, sk, dv)
    vscale = None
    if dtype == torch.bfloat16:
        # Scaling by powers of two >= 1 is exact both ways.
        amax = v.abs().amax(dim = (1, 2), keepdim = True).float()
        vscale = torch.exp2(torch.ceil(torch.log2(amax / MATMUL_V_TARGET))).clamp_min(1.0).to(dtype)
        v = v / vscale
    v = v.to(compute)
    out = torch.empty((batch, sq, dv), device = query.device, dtype = compute)
    for start in range(0, sq, rows):
        end = min(start + rows, sq)
        probs = torch.bmm(q[:, start:end], kt).softmax(dim = -1)
        # Never bmm(out=) into this strided view: MPS on macOS 14 drops the write.
        out[:, start:end] = torch.bmm(probs, v)
        del probs
    out = out.to(dtype)
    if vscale is not None:
        out = out * vscale
    return out.reshape(*lead, sq, dv)


def guard_sdpa(sdpa: Any) -> Any:
    if getattr(sdpa, _GUARD_ATTR, False):
        return sdpa

    @functools.wraps(sdpa)
    def guarded(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_mps(query) or getattr(query, "is_nested", False) or len(args) > len(_ARG_NAMES):
            return sdpa(query, key, value, *args, **kwargs)
        bound = dict(zip(_ARG_NAMES, args))
        for name in bound:
            if name in kwargs:
                return sdpa(query, key, value, *args, **kwargs)
        bound.update(kwargs)
        mask = bound.get("attn_mask")
        mm_rows = matmul_rows(query, key, value, bound)
        if mm_rows is not None and not _prefill_serves(query, key, value, mask):
            stats["matmul_calls"] += 1
            return matmul_attention(query, key, value, mm_rows, bound.get("scale"))
        rows = chunk_rows(query, key)
        if rows is None:
            return sdpa(query, key, value, *args, **kwargs)
        if mask is not None and (
            bool(bound.get("is_causal", False))
            or mask.dim() < 2
            or (mask.shape[-2] != 1 and mask.shape[-2] != query.shape[-2])
        ):
            return sdpa(query, key, value, *args, **kwargs)
        if _prefill_serves(query, key, value, mask):
            return sdpa(query, key, value, *args, **kwargs)
        if not _compiling():  # a traced counter bump would recompile on every call
            stats["chunked_calls"] += 1
        return _split(sdpa, query, key, value, rows, bound)

    setattr(guarded, _GUARD_ATTR, True)
    guarded.__wrapped__ = sdpa  # type: ignore[attr-defined]
    return guarded


def _disabled() -> bool:
    return os.environ.get(GUARD_ENV, "").strip().lower() in ("0", "false", "no", "off")


def install_mps_large_attention_guard(log: Any = None) -> bool:
    if sys.platform != "darwin" or _disabled():
        return False
    try:
        import torch
        import torch.nn.functional as F

        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return False
        if getattr(F.scaled_dot_product_attention, _GUARD_ATTR, False):
            return True
        F.scaled_dot_product_attention = guard_sdpa(F.scaled_dot_product_attention)
        (log or logger).info(
            "Apple Silicon: MPS attention calls past %d score elements without the prefill kernel run in "
            "query chunks (torch %s)",
            MPS_SCORE_ELEMENTS,
            torch.__version__,
        )
        return True
    except Exception:  # noqa: BLE001 -- stock SDPA stays rather than failing the load
        logger.debug("MPS large-attention guard not installed", exc_info = True)
        return False
