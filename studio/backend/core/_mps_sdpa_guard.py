# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Apple Silicon: split large SDPA calls that do not take the MPS prefill kernel into query-row chunks.

Below torch 2.13, MPS SDPA always runs the MPSGraph path, which builds the full score matrix and returns wrong values
(cosine 0.000 against fp64) from about 0.9 * 2^29 score elements per call on macOS 15 (pytorch#179352). New Apple
Silicon installs take torch 2.13, whose prefill kernel never builds the scores, but existing homes keep their torch.
Each query row of an attention call is independent, so running at most MPS_SCORE_ELEMENTS scores per call and
concatenating the rows is the same computation; it also caps the score memory. Calls the prefill kernel serves, calls
under the cap and every non-MPS call go to SDPA unchanged. ``UNSLOTH_MPS_ATTENTION_GUARD=0`` turns it off.

Without the prefill kernel the MPSGraph SDPA is also slow: on an M5 Max (torch 2.10, bf16, head_dim 128) a Z-Image
1024 px call takes 49 ms where fp16 matmul + softmax + matmul over query chunks takes 12 ms. Large unmasked,
non-causal half-precision multi-head inference calls the prefill kernel does not take therefore run as query-chunked
matmul attention (``matmul_attention``, a score tensor of at most MATMUL_SCORE_ELEMENTS per chunk): the DiT joint
attention of Z-Image, FLUX, Qwen-Image, SD3 and the video DiTs. The logits are computed in fp16 (bf16 logits lose 3
mantissa bits), with no host sync. Single-head or wide-head calls (VAE mid-block attention, head dim 512, no QK norm)
keep SDPA, as do masked, causal, fp32, training and compiled calls. ``UNSLOTH_MPS_MATMUL_ATTENTION=0`` keeps all on
SDPA."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import sys
from typing import Any, Optional
from .inference.diffusion_compiling import is_compiling as _thread_compiling

# Same bound as Qwen-Image-2.1's bounded attention (diffusion_qwenimage21_math.MPS_SCORE_ELEMENTS): half the size
# where macOS 15 / torch 2.11 SDPA starts returning wrong values.
MPS_SCORE_ELEMENTS = 2**28
GUARD_ENV = "UNSLOTH_MPS_ATTENTION_GUARD"
MATMUL_ENV = "UNSLOTH_MPS_MATMUL_ATTENTION"
# Score elements per matmul chunk: 256 MiB in half precision, plus as much again for the softmax output.
MATMUL_SCORE_ELEMENTS = 2**27
# Smaller calls stay on SDPA: the matmul route is measured at DiT sizes (Z-Image 512 px is 3.5e7 elements).
MATMUL_MIN_ELEMENTS = 2**24
# Head dims the route takes: the DiT ones. A QK-normed DiT bounds |logit| by sqrt(head_dim) * max |norm weight|^2, far
# inside fp16; the VAE's single 512-wide head has no norm and keeps SDPA.
MATMUL_HEAD_DIMS = frozenset((64, 72, 80, 96, 128, 256))
# bf16 V is unbounded: a (batch, head) slice past this is divided by a power of two before the fp16 cast.
MATMUL_V_TARGET = 16384.0
_GUARD_ATTR = "_unsloth_mps_large_attention_guard"
_ARG_NAMES = ("attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")

logger = logging.getLogger(__name__)

# Calls split into chunks since the guard was installed (a test / status hook).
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
    """Product of broadcast lead dims; no int() or generator so Dynamo keeps sizes symbolic."""
    if len(a) < len(b):
        a, b = b, a
    b = (1,) * (len(a) - len(b)) + tuple(b)
    lead = 1
    for x, y in zip(a, b):
        lead = lead * (x if x >= y else y)  # broadcast (one side 1), or GQA (Q has the more heads)
    return lead


def chunk_rows(query: Any, key: Any) -> Optional[int]:
    """Query rows per call when ``query`` x ``key`` exceeds the score cap, else None (one call)."""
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
            # SDPA's is_causal is top-left aligned: query row i sees keys 0..i.
            part_mask = (
                torch.arange(sk, device = query.device)[None, :]
                <= torch.arange(start, end, device = query.device)[:, None]
            )
        outputs.append(sdpa(query[..., start:end, :], key, value, attn_mask = part_mask, **kwargs))
    return torch.cat(outputs, dim = -2)


def _matmul_disabled() -> bool:
    return os.environ.get(MATMUL_ENV, "").strip().lower() in ("0", "false", "no", "off")


def matmul_rows(query: Any, key: Any, value: Any, bound: dict) -> Optional[int]:
    """Query rows per chunk when this call should run as matmul attention, else None (SDPA keeps it). Only large,
    unmasked, non-causal, dropout-free fp16 / bf16 inference calls shaped [B, H >= 2, S, D in MATMUL_HEAD_DIMS] with
    matching K / V batch dims qualify; the caller has already ruled out the prefill kernel."""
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
    # sq <= 8 is MPS's fused vector kernel (any torch), which never builds the scores.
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
    """softmax(scale * Q K^T) V over query-row chunks, in fp16: bf16 logits lose 3 mantissa bits (several times the
    error of SDPA on peaked attention), fp16 logits stay near it. No host sync: the call stays asynchronous."""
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
    # Autocast is off here: it would run softmax in fp32 and the logits in its own dtype.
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
        # Powers of two >= 1: exact both ways, and a slice inside the target keeps 1 (bit identical).
        amax = v.abs().amax(dim = (1, 2), keepdim = True).float()
        vscale = torch.exp2(torch.ceil(torch.log2(amax / MATMUL_V_TARGET))).clamp_min(1.0).to(dtype)
        v = v / vscale
    v = v.to(compute)
    out = torch.empty((batch, sq, dv), device = query.device, dtype = compute)
    for start in range(0, sq, rows):
        end = min(start + rows, sq)
        probs = torch.bmm(q[:, start:end], kt).softmax(dim = -1)
        # Never bmm(out=) into this strided view: MPS on macOS 14 writes a gathered copy and drops it.
        out[:, start:end] = torch.bmm(probs, v)
        del probs
    out = out.to(dtype)
    if vscale is not None:
        out = out * vscale
    return out.reshape(*lead, sq, dv)


def guard_sdpa(sdpa: Any) -> Any:
    """``sdpa`` with every MPS call past the score cap that the prefill kernel does not take split by query rows."""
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
        if (
            not _compiling()
        ):  # a traced counter bump becomes a guard on its value: one recompile per call
            stats["chunked_calls"] += 1
        return _split(sdpa, query, key, value, rows, bound)

    setattr(guarded, _GUARD_ATTR, True)
    guarded.__wrapped__ = sdpa  # type: ignore[attr-defined]
    return guarded


def _disabled() -> bool:
    return os.environ.get(GUARD_ENV, "").strip().lower() in ("0", "false", "no", "off")


def install_mps_large_attention_guard(log: Any = None) -> bool:
    """Wrap ``torch.nn.functional.scaled_dot_product_attention`` on an Apple Silicon host with MPS; idempotent; never
    raises. Callers look the function up per call (diffusers' native backend, its SDPA processors, transformers), so
    models loaded later are covered. True when the guard is in place."""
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
