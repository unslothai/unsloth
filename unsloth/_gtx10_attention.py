# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Float32 attention for GTX 10 chips, whose float16 maths is slow; cuBLAS already does matrix products in float32.

Studio loads this file by path, so it imports nothing from the package.
"""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any

import torch
import torch.nn.functional as F

try:
    from .out_of_memory import is_out_of_memory
except ImportError:  # loaded by its path

    def is_out_of_memory(error):
        text = str(error)
        return (
            isinstance(error, torch.OutOfMemoryError)
            or "ALLOC_FAILED" in text
            or "out of memory" in text
        )


# GP102 to GP108. The P100 (6.0) and every card from 7.0 on are quick in float16.
SLOW_HALF = (6, 1)
SLICE_BYTES = 64 << 20
# The backward takes more heads at once: with few of them its kernel leaves most of the chip idle.
BACKWARD_SLICE_BYTES = 512 << 20
_ATTR = "_unsloth_gtx10_attention"
TIMED_SLOW: set = set()

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize = None)
def _slow_half(index: int) -> bool:
    return (
        not getattr(torch.version, "hip", None)
        and tuple(torch.cuda.get_device_capability(index)[:2]) == SLOW_HALF
    )


def _slow_card(index: int) -> bool:
    return index in TIMED_SLOW or _slow_half(index)


def _plain_cuda(tensors: tuple) -> bool:
    return all(
        isinstance(t, torch.Tensor) and t.device.type == "cuda" and not t.is_nested for t in tensors
    )


def _in_half(query: Any, key: Any, value: Any) -> bool:
    tensors = (query, key, value)
    if not _plain_cuda(tensors):
        return False
    if torch.is_autocast_enabled("cuda"):
        if torch.get_autocast_dtype("cuda") != torch.float16:
            return False
        half = all(t.dtype in (torch.float16, torch.float32) for t in tensors)
    else:
        half = all(t.dtype == torch.float16 for t in tensors)
    index = query.device.index
    return half and (_slow_half(index) or (index in TIMED_SLOW and query.shape[-2] > 1))


def _parts(heads: int, one_head: int, limit: int) -> list:
    step = max(1, limit // max(1, one_head))
    return [slice(start, min(start + step, heads)) for start in range(0, heads, step)]


def _one_head(query: Any, key: Any, value: Any, dim: int) -> int:
    # The result has a row per query, which outnumber the values by far in a cross attention.
    out = query.numel() // max(1, query.shape[-1]) * value.shape[-1]
    return 4 * (query.numel() + key.numel() + value.numel() + out) // max(1, query.shape[dim])


def _mask_as(mask: Any, dtype: Any) -> Any:
    """In `dtype`, where a finite float32 value must not become an infinity: a row of those alone has a result."""
    if mask is None or not mask.is_floating_point() or mask.dtype == dtype:
        return mask
    cast = mask.to(dtype)
    if dtype == torch.float16:
        # In place, as the card is full here.
        cast.clamp_(min = torch.finfo(dtype).min).masked_fill_(mask == -torch.inf, -torch.inf)
    return cast


def float32_if_it_fits(run: Any, fall_back: bool) -> Any:
    try:
        return run(torch.float32)
    except RuntimeError as error:
        if not fall_back or not is_out_of_memory(error):
            raise
    # After the handler, which keeps the float32 copies alive. Float16 would split their freed blocks.
    torch.cuda.empty_cache()
    return run(torch.float16)


class _Float32Attention(torch.autograd.Function):
    """Keeps Q, K, V and the mask as they came and computes each part again in backward, so no float32 copy waits for it."""

    @staticmethod
    def forward(ctx, attend, parts, dim, mask, query, key, value):
        # Saved, the mask cannot be changed in place unnoticed. Autograd refuses one made in inference mode.
        ctx.unsaved = mask if mask is not None and mask.is_inference() else None
        ctx.save_for_backward(query, key, value, mask if ctx.unsaved is None else None)
        ctx.attend, ctx.parts, ctx.dim = attend, parts, dim
        return _forward(attend, parts, dim, mask, query, key, value)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        *inputs, mask = ctx.saved_tensors
        mask = ctx.unsaved if mask is None else mask
        few, many = ctx.parts, ctx.parts
        if few != [slice(None)]:
            many = _parts(
                inputs[0].shape[ctx.dim], _one_head(*inputs, ctx.dim), BACKWARD_SLICE_BYTES
            )
        try:
            return (None, None, None, None, *_backward(ctx, many, mask, inputs, grad))
        except RuntimeError as error:
            timed = grad.device.index in TIMED_SLOW
            if (len(many) >= len(few) and not timed) or not is_out_of_memory(error):
                raise
        torch.cuda.empty_cache()

        def run(dtype):
            parts = few
            if dtype == torch.float16 and few != [slice(None)]:
                # The stock backward has the output at hand and copies Q, K, V. Small parts make up for computing it again.
                heads = inputs[0].shape[ctx.dim]
                parts = _parts(heads, _one_head(*inputs, ctx.dim), SLICE_BYTES // 4)
            return _backward(ctx, parts, mask, inputs, grad, dtype)

        return (None, None, None, None, *float32_if_it_fits(run, timed))


def _backward(
    ctx,
    parts,
    mask,
    inputs,
    grad,
    dtype = torch.float32,
):
    dim, needed = ctx.dim, ctx.needs_input_grad[4:]
    at_once = len(parts) == 1 and dtype == torch.float16  # needs no second set of gradients
    grads = [
        torch.empty_like(t) if want and not at_once else None for t, want in zip(inputs, needed)
    ]
    for part in parts:
        at = (slice(None),) * dim + (part,)
        wide = [t[at].detach().to(dtype).requires_grad_(w) for t, w in zip(inputs, needed)]
        with torch.enable_grad(), torch.autocast("cuda", enabled = False):
            out = ctx.attend(*wide, mask, part)
        found = torch.autograd.grad(out, [t for t in wide if t.requires_grad], grad[at].to(dtype))
        if at_once:
            found = iter(found)
            return [next(found).to(t.dtype) if want else None for t, want in zip(inputs, needed)]
        for whole, piece in zip([g for g in grads if g is not None], found):
            whole[at] = piece
    return grads


def _forward(attend, parts, dim, mask, query, key, value):
    def run(dtype):
        # A full card takes all heads at once in float16, as the stock call does.
        out, pieces = None, parts if dtype == torch.float32 else [slice(None)]
        for part in pieces:
            at = (slice(None),) * dim + (part,)
            piece = attend(*(t[at].to(dtype) for t in (query, key, value)), mask, part)
            if len(pieces) == 1:
                return piece.to(torch.float16)
            if out is None:
                # Laid out as the stock result: joining the heads then needs no copy.
                # The stride of a lone head says nothing: it goes next to the columns.
                strides = [s if n > 1 else 1 for s, n in zip(piece.stride(), piece.shape)]
                order = sorted(range(piece.dim()), key = strides.__getitem__, reverse = True)
                shape = list(piece.shape)
                shape[dim] = query.shape[dim]
                out = torch.empty_permuted(shape, order, dtype = torch.float16, device = piece.device)
            out[at] = piece
            piece = None
        return out

    with torch.no_grad(), torch.autocast("cuda", enabled = False):
        return float32_if_it_fits(run, query.device.index in TIMED_SLOW)


def in_float32(
    attend: Any,
    query: Any,
    key: Any,
    value: Any,
    dim: int,
    split: bool,
    mask: Any = None,
) -> Any:
    heads, parts = query.shape[dim], [slice(None)]
    if split and heads:
        parts = _parts(heads, _one_head(query, key, value, dim), SLICE_BYTES)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        return _Float32Attention.apply(attend, parts, dim, mask, query, key, value)
    return _forward(attend, parts, dim, mask, query, key, value)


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
        # By name: Studio's chunked VAE attention leaves a call with a positional dropout alone.
        kwargs.update(attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal)
        if torch.compiler.is_dynamo_compiling() or not _in_half(query, key, value):
            return stock(query, key, value, **kwargs)
        grad = torch.is_grad_enabled()
        if grad and (dropout_p or (attn_mask is not None and attn_mask.requires_grad)):
            if query.device.index in TIMED_SLOW:
                # _slow_half.py computes it in float32 below autograd, which then keeps float16 tensors only.
                return stock(query, key, value, **kwargs)

            # Computed again, dropout would drop other scores; a trained mask needs its own gradient.
            if attn_mask is not None and attn_mask.is_floating_point():
                kwargs["attn_mask"] = attn_mask.float()
            with torch.autocast("cuda", enabled = False):
                out = stock(query.float(), key.float(), value.float(), **kwargs)
            return out.to(torch.float16)
        per_head = attn_mask is not None and attn_mask.dim() >= 3 and attn_mask.shape[-3] > 1

        def attend(q, k, v, mask, part):
            few = mask[..., part, :, :] if per_head else mask
            # Cast here, or every layer keeps a float32 copy until its backward.
            return stock(q, k, v, **{**kwargs, "attn_mask": _mask_as(few, q.dtype)})

        same = query.dim() == key.dim() == value.dim() == 4
        split = same and query.shape[:2] == key.shape[:2] == value.shape[:2]
        return in_float32(attend, query, key, value, 1 if same else 0, split, attn_mask)

    setattr(scaled_dot_product_attention, _ATTR, True)
    return scaled_dot_product_attention


def wrap_xformers(stock: Any) -> Any:
    @functools.wraps(stock)
    def memory_efficient_attention(
        query: Any,
        key: Any,
        value: Any,
        attn_bias: Any = None,
        p: float = 0.0,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        tensors = (query, key, value)
        if (
            torch.compiler.is_dynamo_compiling()
            or p
            or isinstance(attn_bias, torch.Tensor)
            or not _plain_cuda(tensors)
            or any(t.dtype != torch.float16 for t in tensors)
            or not _slow_card(query.device.index)
        ):
            return stock(query, key, value, attn_bias, p, *args, **kwargs)

        def attend(q, k, v, mask, part):
            return stock(q, k, v, attn_bias, p, *args, **kwargs)

        split = query.dim() >= 4 and query.shape[2] == key.shape[2] == value.shape[2]
        return in_float32(attend, query, key, value, 2 if split else 0, split)

    setattr(memory_efficient_attention, _ATTR, True)
    return memory_efficient_attention


def _cards() -> list:
    try:
        if not torch.cuda.is_available():
            return []
        return [i for i in range(torch.cuda.device_count()) if _slow_card(i)]
    except Exception:  # noqa: BLE001 - only a speed-up
        logger.debug("the cards could not be read", exc_info = True)
        return []


def runs_in_half(query: Any) -> bool:
    return query.dtype == torch.float16 and query.is_cuda and _slow_card(query.device.index)


def xformers_for_these_cards(stock: Any) -> Any:
    return wrap_xformers(stock) if stock is not None and _cards() else stock


def replace(F: Any, name: str, wrapped: Any) -> None:
    """torch.jit.script finds torch's own functions by identity and cannot read a wrapper."""
    try:
        from torch.jit import _builtins
        op = _builtins._find_builtin(getattr(F, name))
        if op is not None:
            _builtins._register_builtin(wrapped, op)
    except Exception:  # noqa: BLE001
        logger.debug("torch.jit.script does not know the new %s", name, exc_info = True)
    setattr(F, name, wrapped)


def attend_in_float32_on_gtx10(ordinal: int | None = None, log: Any = None) -> bool:
    if getattr(F.scaled_dot_product_attention, _ATTR, False):
        return True
    cards = _cards()
    if not cards or (ordinal is not None and int(ordinal) not in cards):
        return False
    replace(F, "scaled_dot_product_attention", wrap(F.scaled_dot_product_attention))
    (log or logger).info(
        "Attention runs in float32 on %s, which is slow at float16 maths",
        torch.cuda.get_device_name(cards[0] if ordinal is None else int(ordinal)),
    )
    return True
