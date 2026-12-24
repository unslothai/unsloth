# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: a VAE convolution whose workspace does not fit runs in pieces.

MIOpen asks for one block as large as input and output together (1,594 MiB in the last stage of LTX-2.5's 1280x704
tiles). PyTorch's cache can be cut up by then, and a request over its limit or the card is refused. PyTorch then takes
MIOpen's default solution without a word: 28.6 s per convolution on an RX 9060 XT, 229 s in one decode. Here the same
request is tried first; refused, the convolution runs over frames (3D) or rows (2D) with the neighbours each piece
needs, so the numbers are the same up to rounding."""

from __future__ import annotations

import os
from typing import Any

from .diffusion_compiling import is_compiling as _thread_compiling

# "0": PyTorch's own way, as before.
PIECES_ENV = "UNSLOTH_ROCM_CONV_PIECES"
# Input plus output below this: not looked at.
MIN_WORK_BYTES = 512 << 20
_PIECES = (4, 16)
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


def _in_pieces(
    torch: Any, module: Any, x: Any, weight: Any, bias: Any, frames: int, step: int
) -> Any:
    dims = x.dim() - 2
    conv = torch.nn.functional.conv3d if dims == 3 else torch.nn.functional.conv2d
    pad, span = module.padding[0], module.dilation[0] * (weight.shape[2] - 1)
    last = torch.channels_last_3d if dims == 3 else torch.channels_last
    if x.is_contiguous() or not x.is_contiguous(memory_format = last):
        last = torch.contiguous_format
    out = None
    for start in range(0, frames, step):
        stop = min(frames, start + step)
        low, high = start - pad, stop - pad + span
        part = x[:, :, max(0, low) : min(x.shape[2], high)]
        if low < 0 or high > x.shape[2]:
            edge = (max(0, -low), max(0, high - x.shape[2]))
            part = torch.nn.functional.pad(part, (0, 0) * (dims - 1) + edge)
        part = conv(part, weight, bias, 1, (0, *module.padding[1:]), module.dilation, module.groups)
        if out is None:
            shape = (part.shape[0], part.shape[1], frames, *part.shape[3:])
            out = torch.empty(shape, dtype = part.dtype, device = part.device, memory_format = last)
        out[:, :, start:stop].copy_(part)
        del part
    return out


def _make(module: Any, original: Any, logger: Any) -> Any:
    import torch

    def _conv_forward(input: Any, weight: Any, bias: Any) -> Any:
        if _thread_compiling() or not _on_card(input) or torch.is_grad_enabled():
            return original(input, weight, bias)
        if input.dim() != weight.dim() or not isinstance(module.padding, tuple):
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
        frames, given = sizes[0], input.shape[0] * weight.shape[0] * input.element_size()
        for size in sizes:
            given *= max(0, size)
        if taken + given < MIN_WORK_BYTES:
            return original(input, weight, bias)
        if _fits(torch, input, given, taken + given):
            COUNTS["whole"] += 1
            return original(input, weight, bias)
        for pieces in _PIECES:
            step = max(weight.shape[2], -(-frames // pieces))
            work = (taken + given) * (step + weight.shape[2]) // frames
            if step < frames and _fits(torch, input, given, work, work):
                COUNTS["pieces"] += 1
                if COUNTS["pieces"] == 1 and logger is not None:
                    logger.info(
                        "diffusion.rocm_conv_pieces: no block of %d MiB for a convolution of %s, run in steps of %d",
                        (taken + given) >> 20,
                        tuple(input.shape),
                        step,
                    )
                return _in_pieces(torch, module, input, weight, bias, frames, step)
        COUNTS["refused"] += 1
        return original(input, weight, bias)

    setattr(_conv_forward, _MARK, True)
    return _conv_forward


def install(vae: Any, logger: Any = None) -> int:
    """Wrap ``vae``'s convolutions; how many. 0 on other devices, and where a full card spills to system memory."""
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
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
            module._conv_forward = _make(module, module._conv_forward, logger)
            count += 1
    vae.__dict__[_MARK] = count
    return count
