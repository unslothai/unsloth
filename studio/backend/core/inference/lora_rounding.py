# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Nearest rounding loses LoRA changes under half a step; random rounding keeps them on average."""

from __future__ import annotations

import zlib
from typing import Any

KEEP = 0.98
_SAMPLE = 256
_PART = 1 << 24


def _kept(merged: Any, before: Any, dtype: Any) -> float:
    rows = slice(None, None, max(1, len(merged) // _SAMPLE)) if merged.dim() else ...
    want = merged[rows]
    old = before[rows].to(device = want.device, dtype = want.dtype)
    change = want - old
    size = float(change.square().sum())
    return float(((want.to(dtype).to(want.dtype) - old) * change).sum()) / size if size else 1.0


def _draws(count: int, generator: Any) -> Any:
    import torch

    if generator.device.type != "cpu":
        return torch.randint(
            0, 1 << 16, (count,), dtype = torch.int32, device = generator.device, generator = generator
        )
    draw = torch.empty((count + 3) // 4, dtype = torch.int64)
    draw.random_(-(2**63), None, generator = generator)
    return draw.view(torch.int16)[:count].to(torch.int32).bitwise_and_(0xFFFF)


def round_merged(merged: Any, before: Any, dtype: Any, name: str) -> Any:
    import torch

    if merged.dtype == dtype or _kept(merged, before, dtype) >= KEEP:
        return merged.to(dtype)
    generator = torch.Generator(device = merged.device).manual_seed(zlib.crc32(name.encode()))
    out = torch.empty(merged.numel(), dtype = dtype, device = merged.device)
    for want, got in zip(merged.reshape(-1).split(_PART), out.split(_PART)):
        draw = _draws(len(want), generator)
        if dtype == torch.bfloat16:
            # bf16 is a float32's upper half; a random lower half carries with the odds of the distance.
            got.view(torch.int16).copy_(draw.add_(want.view(torch.int32)).bitwise_right_shift_(16))
            continue
        low = want.to(dtype)
        wide = low.to(want.dtype)
        # The neighbour past want.
        step = (want.abs() >= wide.abs()).to(torch.int16).mul_(2).sub_(1)
        other = step.add_(low.view(torch.int16)).view(dtype)
        odds = (want - wide) / (other.to(want.dtype) - wide)
        got.copy_(torch.where(draw < odds * 65536, other, low))
    return out.view(merged.shape)
