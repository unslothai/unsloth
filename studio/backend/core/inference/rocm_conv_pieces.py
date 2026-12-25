# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: a VAE's 3D convolution whose workspace does not fit runs in pieces.

MIOpen asks for one block as large as input, output and weight together (1,594 MiB in the last stage of LTX-2.5's
1280x704 tiles), in channels_last with input and weight counted twice. PyTorch's cache can be cut up by then, and a request over its limit or the card is refused. PyTorch
then takes MIOpen's default solution without a word: 28.6 s per convolution on an RX 9060 XT, 229 s in one decode. Here
the same request is tried first; refused, the convolution runs over frames (rows when there are few frames) with the
neighbours each piece needs, so the numbers are the same up to rounding.

2D convolutions are left alone: MIOpen's default there is the method that asks for nine times the input, so a refusal
raises and the decode's own retries take over (diffusion_vae_oom). MiniMax-H3's encoder calls ``F.conv3d`` itself and
is not covered; its decoder has no convolutions."""

from __future__ import annotations

import os
from typing import Any

from .diffusion_compiling import is_compiling as _thread_compiling

# "0": PyTorch's own way, as before.
PIECES_ENV = "UNSLOTH_ROCM_CONV_PIECES"
# Input plus output below this: not looked at.
MIN_WORK_BYTES = 512 << 20
_PIECES = (4, 16)
# Fewer output frames than this (a picture has one): pieces of rows.
_MIN_FRAMES = 16
_MARK = "_unsloth_rocm_conv_pieces"
COUNTS = {"whole": 0, "pieces": 0, "refused": 0}


def _on_card(x: Any) -> bool:
    return bool(x.is_cuda)


def _fits(torch: Any, like: Any, *sizes: int) -> bool:
    """Whether PyTorch can hand out these blocks at once. They stay in its cache for the convolution."""
    held = []
    try:
        for size in sizes:
            held.append(torch.empty(size, dtype = torch.uint8, device = like.device))
    except torch.OutOfMemoryError:
        return False
    return True


def _channels_last(torch: Any, x: Any) -> bool:
    return not x.is_contiguous() and x.is_contiguous(memory_format = torch.channels_last_3d)


def _in_pieces(
    torch: Any, module: Any, x: Any, weight: Any, bias: Any, axis: int, length: int, step: int
) -> Any:
    pad = module.padding[axis - 2]
    span = module.dilation[axis - 2] * (weight.shape[axis] - 1)
    padding = [0 if dim == axis - 2 else p for dim, p in enumerate(module.padding)]
    last = torch.channels_last_3d if _channels_last(torch, x) else torch.contiguous_format
    out = None
    for start in range(0, length, step):
        stop = min(length, start + step)
        low, high = start - pad, stop - pad + span
        first, end = max(0, low), min(x.shape[axis], high)
        part = x.narrow(axis, first, end - first)
        if low < 0 or high > x.shape[axis]:
            edge = (max(0, -low), max(0, high - x.shape[axis]))
            part = torch.nn.functional.pad(part, (0, 0) * (4 - axis) + edge)
        part = torch.nn.functional.conv3d(
            part, weight, bias, 1, padding, module.dilation, module.groups
        )
        if out is None:
            shape = list(part.shape)
            shape[axis] = length
            out = torch.empty(shape, dtype = part.dtype, device = part.device, memory_format = last)
        out.narrow(axis, start, stop - start).copy_(part)
        del part
    return out


def _make(module: Any, original: Any, logger: Any) -> Any:
    import torch

    def _conv_forward(input: Any, weight: Any, bias: Any) -> Any:
        if _thread_compiling() or not _on_card(input) or torch.is_grad_enabled():
            return original(input, weight, bias)
        if input.dim() != 5 or not isinstance(module.padding, tuple):
            return original(input, weight, bias)
        if module.padding_mode != "zeros" or any(step != 1 for step in module.stride):
            return original(input, weight, bias)
        taken = input.numel() * input.element_size()
        sizes = [
            length + 2 * p - d * (k - 1)
            for length, p, d, k in zip(
                input.shape[2:], module.padding, module.dilation, weight.shape[2:]
            )
        ]
        given = input.shape[0] * weight.shape[0] * input.element_size()
        for size in sizes:
            given *= max(0, size)
        if taken + given < MIN_WORK_BYTES:
            return original(input, weight, bias)
        held = weight.numel() * weight.element_size()
        if _channels_last(torch, input) or _channels_last(torch, weight):
            taken, held = 2 * taken, 2 * held
        if _fits(torch, input, given, taken + given + held):
            COUNTS["whole"] += 1
            return original(input, weight, bias)
        axis = 2 if sizes[0] >= _MIN_FRAMES else 3
        length, kernel = sizes[axis - 2], weight.shape[axis]
        for pieces in _PIECES:
            step = max(kernel, -(-length // pieces))
            work = (taken + given) * (step + kernel) // length + held
            if step < length and _fits(torch, input, given, work, work):
                COUNTS["pieces"] += 1
                if COUNTS["pieces"] == 1 and logger is not None:
                    logger.info(
                        "diffusion.rocm_conv_pieces: no block of %d MiB for a convolution of %s, run in steps of %d %s",
                        (taken + given + held) >> 20,
                        tuple(input.shape),
                        step,
                        "frames" if axis == 2 else "rows",
                    )
                return _in_pieces(torch, module, input, weight, bias, axis, length, step)
        COUNTS["refused"] += 1
        return original(input, weight, bias)

    setattr(_conv_forward, _MARK, True)
    return _conv_forward


def install(vae: Any, logger: Any = None) -> int:
    """Wrap ``vae``'s 3D convolutions; how many. 0 on other devices, and where a full card spills to system memory."""
    if os.environ.get(PIECES_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return 0
    if vae is None or not callable(getattr(vae, "modules", None)) or vae.__dict__.get(_MARK):
        return 0
    from .rocm_card_room import discrete_rocm_card

    if discrete_rocm_card("cuda") is None:
        return 0
    import torch

    count = 0
    for module in vae.modules():
        if isinstance(module, torch.nn.Conv3d):
            module._conv_forward = _make(module, module._conv_forward, logger)
            count += 1
    vae.__dict__[_MARK] = count
    return count
