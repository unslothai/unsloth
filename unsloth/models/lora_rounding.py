# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Round base + LoRA to 16 bit without losing a light LoRA.

A LoRA from a low learning rate or a short run moves many weights by less than half a 16-bit step, so round to nearest
gives the base back. There each weight goes one step up or down by chance, in proportion to the part of a step that is
left over: every weight is right on average. The chance comes from the position of the weight and the name of the tensor:
the same input gives the same weights on every device."""

import functools
import math
import os
import zlib

import torch

__all__ = [
    "KEEP_LORA_ENV",
    "keep_lora_enabled",
    "nearest_keeps_16bit",
    "round_16bit",
    "sample_rows",
]

KEEP_LORA_ENV = "UNSLOTH_MERGE_ROUNDING"


def keep_lora_enabled():
    """Off under UNSLOTH_MERGE_ROUNDING = nearest, the switch of the 16-bit and MLX merges."""
    return os.environ.get(KEEP_LORA_ENV, "auto").strip().lower() not in (
        "nearest",
        "round_to_nearest",
        "rtn",
        "",
    )


# As the 16-bit merge: round to nearest where that keeps this much of a tensor's LoRA, as it adds less error.
_NEAREST_KEEPS = 0.98


def _hash32(x):
    """murmur3's 32-bit finalizer in int64: products wrap alike on every device, and the mask keeps their low half."""
    x = (x ^ (x >> 16)) * 0x85EBCA6B & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 0xC2B2AE35 & 0xFFFFFFFF
    return x ^ (x >> 16)


_POOL = 1 << 20


@functools.lru_cache(maxsize = 2)
def _pool(size, device):
    return (_hash32(torch.arange(1, size + 1, device = device)) >> 8).to(torch.float32) * 2.0**-24


def _chance(key, first_row, rows, cols, device):
    """float32 in [0, 1) for `rows` rows of the tensor `key`. Each row is a piece of one fixed random list, from a place
    given by the tensor's name and the row, which costs a copy instead of a random number per weight."""
    pool = _pool(_POOL * max(1, -(-2 * cols // _POOL)), str(device))
    index = torch.arange(first_row, first_row + rows, device = device)
    index = _hash32(_hash32(index & 0xFFFFFFFF) ^ zlib.crc32(str(key).encode("utf-8")))
    return pool.unfold(0, cols, 1).index_select(0, index % (pool.numel() - cols + 1))


_SAMPLE_ROWS = 256
# Values rounded per step, so that the temporaries stay in a CPU's caches.
_CHUNK_ELEMENTS = 1 << 20


def sample_rows(weight):
    """Some rows of a 2-D weight in float32, for `round_16bit`."""
    return weight[:: max(1, weight.shape[0] // _SAMPLE_ROWS)].float()


def nearest_keeps_16bit(before, want, dtype):
    """Whether round to nearest keeps the LoRA that turns the rows `before` into `want`. A row that did not change (a
    token never seen) says that the sample may miss the rows with the LoRA."""
    change = want - before
    kept = ((want.to(dtype).float() - before) * change).sum()
    return bool(change.ne(0).any(1).all() and kept >= _NEAREST_KEEPS * change.square().sum())


def _ldexp(x, exponent):
    """In two halves: older torch multiplies by a float32 2**exponent, which is inf from 2**128."""
    half = exponent >> 1
    return torch.ldexp(torch.ldexp(x, half), exponent - half)


@torch.no_grad()
def round_16bit(merged, before, dtype, key):
    """float32 base + LoRA in bfloat16 or float16, by the rule of unsloth_zoo's 16-bit merge: to nearest, unless that
    keeps less than 98% of the LoRA. `before`: `sample_rows` of the base."""
    if nearest_keeps_16bit(before, sample_rows(merged), dtype):
        return merged.to(dtype)
    out = torch.empty(merged.shape, dtype = dtype, device = merged.device)
    bits, lowest = (8, -133) if dtype == torch.bfloat16 else (11, -24)
    step = max(1, _CHUNK_ELEMENTS // merged.shape[1])
    for start in range(0, merged.shape[0], step):
        part = merged[start : start + step]
        # The value in steps of `dtype`; a value it holds exactly is a whole number and stays.
        exponent = torch.frexp(part).exponent.sub_(bits).clamp_(min = lowest)
        steps = _ldexp(part.abs(), -exponent)
        steps.add_(
            _chance(key, start, *part.shape, merged.device).clamp_(max = 1 - 2.0**-12)
        ).floor_()
        out[start : start + step] = _ldexp(steps, exponent).copysign_(part)
    return out
