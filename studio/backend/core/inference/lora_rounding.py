# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Writing a merged LoRA into 16-bit weights without losing it. A small LoRA (distillation, preference and lightly
trained ones: 0.02 to 0.3% of the weight) changes most entries by less than half a bf16 step, and rounding to the nearest
value puts those back where they were: 0 to 90% of such a LoRA survives. Rounding at random between the two neighbours,
with the odds of the distance, keeps all of it on average for a little more noise."""

from __future__ import annotations

import math
import zlib
from typing import Any

# Nearest rounding stays where it keeps this share of the LoRA: there it is the closer of the two.
KEEP = 0.98


# Rows are worked on in parts of this many values: a float32 copy of a whole layer can be 0.6 GB.
_PART = 1 << 24


def _parts(tensor: Any) -> list:
    rows = max(1, _PART // max(1, tensor[0].numel())) if tensor.dim() and len(tensor) else 1
    return [slice(i, i + rows) for i in range(0, len(tensor), rows)]


def _kept(near: Any, merged: Any, before: Any, parts: list) -> float:
    """The share of the change ``merged - before`` that ``near`` holds, along the change's own direction."""
    held = size = 0.0
    for part in parts:
        old = before[part].to(device = merged.device, dtype = merged.dtype)
        change = merged[part] - old
        held += float(((near[part].to(merged.dtype) - old) * change).sum())
        size += float(change.square().sum())
    return held / size if size else 1.0


def round_merged(merged: Any, before: Any, dtype: Any, name: str) -> Any:
    """Float32 ``merged`` in ``dtype``. ``before``: the weight without the LoRA; ``name``: the layer, which seeds the
    rounding, so one LoRA gives the same weights on every load."""
    import torch

    near = merged.to(dtype)
    if near.dtype == merged.dtype:
        return near
    parts = _parts(merged)
    if _kept(near, merged, before, parts) >= KEEP:
        return near
    generator = torch.Generator(device = merged.device).manual_seed(zlib.crc32(name.encode()))
    for part in parts:
        want, low = merged[part], near[part]
        wide = low.to(merged.dtype)
        other = torch.nextafter(low, torch.where(wide > want, -math.inf, math.inf).to(dtype))
        odds = (want - wide) / (other.to(merged.dtype) - wide)
        draw = torch.rand(want.shape, device = merged.device, generator = generator)
        near[part] = torch.where(draw < odds, other, low)
    return near
