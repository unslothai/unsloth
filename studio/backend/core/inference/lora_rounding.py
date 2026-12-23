# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Writing a merged LoRA into 16-bit weights without losing it. A small LoRA (distillation, preference and lightly
trained ones: 0.02 to 0.3% of the weight) changes most entries by less than half a bf16 step, and rounding to the nearest
value puts those back where they were: 0 to 90% of such a LoRA survives. Rounding at random between the two neighbours,
with the odds of the distance, keeps all of it on average for a little more noise."""

from __future__ import annotations

import zlib
from typing import Any

# Nearest rounding stays where it keeps this share of the LoRA: there it is the closer of the two.
KEEP = 0.98
# Rows that share is measured on, spread over the layer.
_SAMPLE = 256
# Values rounded at a time: the working copies of a whole layer can be over 1 GB.
_PART = 1 << 24


def _kept(merged: Any, before: Any, dtype: Any) -> float:
    """The share of the change ``merged - before`` that nearest rounding holds, along the change's own direction."""
    rows = slice(None, None, max(1, len(merged) // _SAMPLE)) if merged.dim() else ...
    want = merged[rows]
    old = before[rows].to(device = want.device, dtype = want.dtype)
    change = want - old
    size = float(change.square().sum())
    return float(((want.to(dtype).to(want.dtype) - old) * change).sum()) / size if size else 1.0


def _draws(count: int, generator: Any) -> Any:
    """``count`` random 16-bit integers (0 to 65535) in int32. The CPU draws one value at a time: four per 64-bit draw."""
    import torch

    if generator.device.type != "cpu":
        return torch.randint(
            0, 1 << 16, (count,), dtype = torch.int32, device = generator.device, generator = generator
        )
    draw = torch.empty((count + 3) // 4, dtype = torch.int64)
    draw.random_(-(2**63), None, generator = generator)
    return draw.view(torch.int16)[:count].to(torch.int32).bitwise_and_(0xFFFF)


def round_merged(merged: Any, before: Any, dtype: Any, name: str) -> Any:
    """Float32 ``merged`` in ``dtype``. ``before``: the weight without the LoRA; ``name``: the layer, which seeds the
    rounding, so one LoRA gives the same weights on every load."""
    import torch

    if merged.dtype == dtype or _kept(merged, before, dtype) >= KEEP:
        return merged.to(dtype)
    generator = torch.Generator(device = merged.device).manual_seed(zlib.crc32(name.encode()))
    out = torch.empty(merged.numel(), dtype = dtype, device = merged.device)
    for want, got in zip(merged.reshape(-1).split(_PART), out.split(_PART)):
        draw = _draws(len(want), generator)
        if dtype == torch.bfloat16:
            # bf16 is the upper half of a float32: a random lower half carries into it with the odds of the distance
            got.view(torch.int16).copy_(draw.add_(want.view(torch.int32)).bitwise_right_shift_(16))
            continue
        low = want.to(dtype)
        wide = low.to(want.dtype)
        # the neighbour on the other side of ``want``, one step in the bits (Half has no nextafter on every device)
        step = (want.abs() >= wide.abs()).to(torch.int16).mul_(2).sub_(1)
        other = step.add_(low.view(torch.int16)).view(dtype)
        odds = (want - wide) / (other.to(want.dtype) - wide)
        got.copy_(torch.where(draw < odds * 65536, other, low))
    return out.view(merged.shape)
