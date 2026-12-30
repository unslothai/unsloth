# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GTX 10 chips do float16 maths at a small fraction of their float32 speed, and so does torch's attention there.

Matrix products do not suffer: cuBLAS computes them in float32. So attention gets float32 inputs, a few heads at a time.
"""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any

# GP102 to GP108. The P100 (6.0) and every card from 7.0 on are quick in float16.
SLOW_HALF = (6, 1)
# Largest float32 copy of Q, K, V and the result held at once; one head at least.
SLICE_BYTES = 64 << 20
_ATTR = "_unsloth_gtx10_attention"

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize = None)
def _slow_half(index: int) -> bool:
    import torch
    return (
        not getattr(torch.version, "hip", None)
        and tuple(torch.cuda.get_device_capability(index)[:2]) == SLOW_HALF
    )


def _in_half(query: Any, key: Any, value: Any) -> bool:
    """Whether torch would compute this call in float16 on such a card."""
    import torch

    tensors = (query, key, value)
    if any(t.device.type != "cuda" or t.is_nested for t in tensors):
        return False
    if torch.is_autocast_enabled("cuda"):
        half = torch.get_autocast_dtype("cuda") == torch.float16
        half = half and all(t.dtype in (torch.float16, torch.float32) for t in tensors)
    else:
        half = all(t.dtype == torch.float16 for t in tensors)
    if not half or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors)):
        return False
    return _slow_half(query.device.index)


def _in_float32(stock: Any, q: Any, k: Any, v: Any, kwargs: dict) -> Any:
    import torch

    mask = kwargs["attn_mask"]
    if mask is not None and mask.is_floating_point():
        mask = kwargs["attn_mask"] = mask.float()
    heads = q.shape[1] if q.dim() == k.dim() == v.dim() == 4 else 0
    at_once = 0
    if heads and q.shape[:2] == k.shape[:2] == v.shape[:2]:
        one = 4 * (q[:, 0].numel() + k[:, 0].numel() + 2 * v[:, 0].numel())
        at_once = max(1, SLICE_BYTES // max(1, one))
    if not at_once or at_once >= heads:
        return stock(q.float(), k.float(), v.float(), **kwargs).to(torch.float16)
    out = q.new_empty((*q.shape[:-1], v.shape[-1]), dtype = torch.float16)
    per_head = mask is not None and mask.dim() >= 3 and mask.shape[-3] > 1
    for start in range(0, heads, at_once):
        part = slice(start, start + at_once)
        if per_head:
            kwargs["attn_mask"] = mask[..., part, :, :]
        out[:, part] = stock(q[:, part].float(), k[:, part].float(), v[:, part].float(), **kwargs)
    return out


def wrap(stock: Any) -> Any:
    @functools.wraps(stock)
    def scaled_dot_product_attention(
        query: Any,
        key: Any,
        value: Any,
        attn_mask: Any = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        **kwargs: Any,
    ) -> Any:
        import torch

        # By name, as callers do: Studio's chunked VAE attention leaves a call with a positional dropout alone.
        kwargs.update(attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal)
        # A compiled model sits on a newer card: torch.compile has no code for this one.
        if torch.compiler.is_dynamo_compiling() or not _in_half(query, key, value):
            return stock(query, key, value, **kwargs)

        with torch.autocast("cuda", enabled = False):
            return _in_float32(stock, query, key, value, kwargs)

    setattr(scaled_dot_product_attention, _ATTR, True)
    return scaled_dot_product_attention


def attend_in_float32_on_gtx10(ordinal: int | None = None, log: Any = None) -> bool:
    """Call before a load. On any other card torch keeps its own function, so nothing is asked per call."""
    torch = sys.modules.get("torch")
    if torch is None:  # a load on the native engine
        return False
    try:
        import torch.nn.functional as F

        if getattr(F.scaled_dot_product_attention, _ATTR, False):
            return True
        if not torch.cuda.is_available():
            return False
        index = torch.cuda.current_device() if ordinal is None else int(ordinal)
        if not _slow_half(index):
            return False
        F.scaled_dot_product_attention = wrap(F.scaled_dot_product_attention)
        (log or logger).info(
            "Attention runs in float32 on %s, which is slow at float16 maths",
            torch.cuda.get_device_name(index),
        )
        return True
    except Exception:  # noqa: BLE001 - only a speed-up
        logger.debug("float32 attention for GTX 10 not installed", exc_info = True)
        return False
