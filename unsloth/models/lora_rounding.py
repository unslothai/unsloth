# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Stochastic 16-bit rounding keeps a light LoRA; chance is a device-independent hash of tensor name and position."""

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
    return os.environ.get(KEEP_LORA_ENV, "auto").strip().lower() not in (
        "nearest",
        "round_to_nearest",
        "rtn",
        "",
    )


# unsloth_zoo's 16-bit merge rule: nearest unless it keeps less than this share of the LoRA.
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
    pool = _pool(_POOL * max(1, -(-2 * cols // _POOL)), str(device))
    index = torch.arange(first_row, first_row + rows, device = device)
    index = _hash32(_hash32(index & 0xFFFFFFFF) ^ zlib.crc32(str(key).encode("utf-8")))
    return pool.unfold(0, cols, 1).index_select(0, index % (pool.numel() - cols + 1))


_SAMPLE_ROWS = 256
_CHUNK_ELEMENTS = 1 << 20


def sample_rows(weight):
    return weight[:: max(1, weight.shape[0] // _SAMPLE_ROWS)].float()


def nearest_keeps_16bit(before, want, dtype):
    """False if any sampled row is unchanged (a token never seen): the sample may then miss the LoRA's rows."""
    change = want - before
    kept = ((want.to(dtype).float() - before) * change).sum()
    return bool(change.ne(0).any(1).all() and kept >= _NEAREST_KEEPS * change.square().sum())


def _ldexp(x, exponent):
    """In two halves: older torch multiplies by a float32 2**exponent, which is inf from 2**128."""
    half = exponent >> 1
    return torch.ldexp(torch.ldexp(x, half), exponent - half)


@torch.no_grad()
def round_16bit(merged, before, dtype, key):
    if nearest_keeps_16bit(before, sample_rows(merged), dtype):
        return merged.to(dtype)
    out = torch.empty(merged.shape, dtype = dtype, device = merged.device)
    bits, lowest = (8, -133) if dtype == torch.bfloat16 else (11, -24)
    step = max(1, _CHUNK_ELEMENTS // merged.shape[1])
    for start in range(0, merged.shape[0], step):
        part = merged[start : start + step]
        # In steps of `dtype`: an exactly held value is a whole number of steps, so it stays.
        exponent = torch.frexp(part).exponent.sub_(bits).clamp_(min = lowest)
        steps = _ldexp(part.abs(), -exponent)
        steps.add_(
            _chance(key, start, *part.shape, merged.device).clamp_(max = 1 - 2.0**-12)
        ).floor_()
        out[start : start + step] = _ldexp(steps, exponent).copysign_(part)
    return out
