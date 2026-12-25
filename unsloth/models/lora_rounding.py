# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Round base + LoRA to a quantized format without losing the LoRA.

A model trained on quantized weights sits exactly on the grid of its format. A LoRA usually moves a weight by less than
half a step, so round to nearest gives the base back. Here the base keeps its scales, and each weight goes one code up
or down by chance, in proportion to the part of a step that is left over: every weight is right on average, so the LoRA
survives, and the file size does not change. The chance comes from the position of the weight and the name of the
tensor: the same input gives the same file on every device and for every chunk size.

Moving only the codes that carry most of the LoRA adds less error, but always in the same input columns: on a trained
LoRA in Q5_K that kept half of the learned answers, rounding by chance nearly all of them."""

import functools
import json
import math
import os
import zlib

import torch

__all__ = [
    "KEEP_LORA_ENV",
    "keep_lora_enabled",
    "merge_bnb_4bit",
    "merge_bnb_8bit",
    "merge_gguf_rows",
    "nearest_keeps_16bit",
    "nearest_keeps_gguf",
    "round_16bit",
    "sample_rows",
    "keep_lora_in_torchao",
    "round_merged_on_grid",
    "GGUF_CODE_TYPES",
]

KEEP_LORA_ENV = "UNSLOTH_MERGE_ROUNDING"

# bitsandbytes' NF4 table, code 0 to 15.
# fmt: off
NF4_VALUES = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
# fmt: on


def keep_lora_enabled():
    return os.environ.get(KEEP_LORA_ENV, "auto").strip().lower() not in (
        "nearest",
        "round_to_nearest",
        "rtn",
        "",
    )


# unsloth_zoo's 16-bit merge rule: nearest unless it keeps less than this share of the LoRA.
_NEAREST_KEEPS = 0.98


def _nearest_keeps(step, delta):
    """Whether round to nearest keeps `delta` on weights that sit on a grid of even steps."""
    kept = step * torch.round(delta / step.masked_fill(step == 0, math.inf))
    total = delta.square().sum()
    return bool((total > 0) & ((kept * delta).sum() >= _NEAREST_KEEPS * total))


def nearest_keeps_gguf(packed, ggml_type, delta):
    """`_nearest_keeps` for some rows of a GGUF tensor: they stand for the whole tensor."""
    from ..kernels.gguf_reference import GGML_BLOCK

    blocks = packed.reshape(-1, GGML_BLOCK[int(ggml_type)][1])
    return _nearest_keeps(_gguf_steps(blocks, int(ggml_type), tuple(delta.shape))[2], delta)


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
    step = max(1, (_CHUNK_ELEMENTS >> 2) // merged.shape[1])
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


def _round_uneven(codes, base, delta, values, scale, chance):
    """New codes for base + delta on the grid `values * scale`, for formats with uneven steps. `values` ascends."""
    want = base + delta
    below = torch.searchsorted(values, want / torch.where(scale > 0, scale, 1.0), right = True) - 1
    below = below.clamp_(0, len(values) - 2)
    low, high = values[below] * scale, values[below + 1] * scale
    up = (want - low) > chance * (high - low)
    # The base's own code for a value the LoRA leaves alone: a rounding error in `want` must not move it.
    return torch.where((delta != 0) & (scale > 0), below + up, codes)


def _nf4_nearest_is_better(base, delta, values, scale, block):
    """Whether NF4 with new block scales keeps `delta`, or more of it than codes held inside the old scales can."""
    want = base + delta
    blocks = torch.nn.functional.pad(want.reshape(-1), (0, -want.numel() % block)).view(-1, block)
    fresh = blocks.abs().amax(dim = 1, keepdim = True)
    nearest = torch.bucketize(
        blocks / fresh.masked_fill(fresh == 0, 1.0), (values[1:] + values[:-1]) / 2
    )
    nearest = (values[nearest] * fresh).reshape(-1)[: want.numel()].view_as(want)
    total = delta.square().sum()
    nearest = ((nearest - base) * delta).sum()
    held = ((want.clamp(-scale, scale) - base) * delta).sum()
    return bool((total > 0) & ((nearest >= _NEAREST_KEEPS * total) | (nearest > held)))


# Mean distance of the base from the nearest value of the target grid, in steps: weights that were never on it have 0.25.
# The 16-bit copy and a row maximum the LoRA moved leave weights that were on it below 0.1.
_ON_GRID = 0.15

# A grid of codes: bits behind the leading one (None: even steps), smallest step, lowest and highest value.
FP8_GRID = (3, 2.0**-9, -448.0, 448.0)
FP4_GRID = (1, 0.5, -6.0, 6.0)


def int_grid(bits):
    return (None, 1.0, -(2.0 ** (bits - 1)), 2.0 ** (bits - 1) - 1)


@torch.no_grad()
def int4_scales(merged, delta, size):
    """The scale that each group of `size` weights of a row was stored with in symmetric INT4: NaN for a group that was not, 0
    for zeros. `merged`: 16-bit rows of that base plus `delta`, the LoRA's part of them, or None for a layer without a LoRA."""
    want = merged.float()
    base = want if delta is None else want - delta
    want, base = (x.reshape(len(x), -1, size) for x in (want, base))
    # Storing the base in 16 bits moved a weight by half a step of bf16 at most, and a merge that rounds by chance by one more;
    # near 0 the steps of fp16 stay at 2**-24. Weights trained in another way than by a LoRA are further off.
    slack = want.abs() * ((0.51 if delta is None else 1.51) / 128) + 2.0**-23
    top = base.abs().amax(2, keepdim = True)
    scale = torch.full_like(top, math.nan)
    for largest in (7, 8):
        codes = (base * (largest / top)).nan_to_num_(nan = 0.0).round_()
        # Each weight leaves a range for the scale: one scale has to be in all of them.
        low = ((base.abs() - slack) / codes.abs()).amax(2, keepdim = True)
        high = ((base.abs() + slack) / codes.abs()).amin(2, keepdim = True)
        found = (low <= high) & (codes.amax(2, keepdim = True) < 8)
        squares = codes.square().sum(2, keepdim = True).clamp_(min = 1)
        fit = (base * codes).sum(2, keepdim = True) / squares
        scale = torch.where(found, fit.clamp(low, high), scale)
    return scale[..., 0]


@torch.no_grad()
def keep_int4_scales(merged, delta_rows, scale):
    """`scale` ([rows, groups]), which a quantizer chose for `merged` = INT4 base + LoRA, with the scales of the base put back;
    None for another base. The quantizer divides the largest weight by 7.5, which no code reaches: INT4 weights would move
    to a grid that is 7% off. A group that outgrew its scale by more than a code keeps the new one."""
    rows, cols = merged.shape
    out = scale.clone()
    step = max(1, (_CHUNK_ELEMENTS >> 3) // cols)
    for start in range(0, rows, step):
        part = slice(start, min(start + step, rows))
        delta = delta_rows(part.start, part.stop).to(merged.device) if delta_rows else None
        old = int4_scales(merged[part], delta, cols // scale.shape[1]).to(scale.dtype)
        # The first rows decide for the tensor.
        if start == 0 and old.isnan().float().mean() > 0.1:
            return None
        lowest, highest = merged[part].float().reshape(*old.shape, -1).aminmax(dim = 2)
        fits = (old > 0) & (lowest >= -9 * old) & (highest <= 8 * old)
        out[part] = torch.where(fits, old, scale[part])
    return out


def _step(values, grid):
    """Distance to the next value of `grid` away from zero, for float32 values."""
    if grid[0] is None:
        return 1.0
    power = (values.view(torch.int32) & 0x7F800000).view(torch.float32)
    return power.mul_(2.0 ** -grid[0]).clamp_(min = grid[1])


@torch.no_grad()
def round_merged_on_grid(merged, delta_rows, scale, grid, key):
    """`merged` = base + LoRA, a 2-D weight, on `grid` times `scale`, or None where round to nearest keeps the LoRA: a base
    that is not on that grid, or a large LoRA. A quantizer that rounds the result to nearest returns it."""
    rows, cols = merged.shape
    low, high = grid[2:]
    out = torch.empty_like(merged)
    # Fits a CPU's caches; the first rows decide for the tensor, so it is the same on every device.
    step = max(1, (_CHUNK_ELEMENTS >> 3) // cols)
    for start in range(0, rows, step):
        part = slice(start, min(start + step, rows))
        size = scale[part].float()
        size = size.masked_fill(size == 0, math.inf)
        delta = delta_rows(part.start, part.stop).to(merged.device)
        base = (merged[part].float() - delta).div_(size)
        delta = delta / size
        unit = _step(base, grid)
        nearest = (base / unit).round_().mul_(unit).clamp_(low, high)
        if start == 0:
            if ((base - nearest).abs() / unit).mean() > _ON_GRID:
                return None
            # In real units: rows with a large scale count more.
            weighted = delta * size.square()
            total = (weighted * delta).nansum()
            # A LoRA that resembles the base moves the scales with it: from the new grid it would count twice.
            moved = ((nearest - base) * base).sum(1) / base.square().sum(1).clamp_(min = 1e-30)
            twice = (moved * (base * weighted).sum(1)).nansum().abs() > 0.05 * total
            origin = base if twice else nearest
            want = origin + delta
            unit = _step(want, grid)
            kept = (want / unit).round_().mul_(unit).clamp_(low, high).sub_(origin)
            if kept.mul_(weighted).nansum() >= _NEAREST_KEEPS * total:
                return None
        want = (base if twice else nearest).add_(delta)
        unit = _step(want, grid)
        chance = _chance(key, part.start, *want.shape, merged.device).clamp_(max = 1 - 2.0**-12)
        codes = (
            (want / unit).abs_().add_(chance).floor_().mul_(unit).copysign_(want).clamp_(low, high)
        )
        out[part] = codes.mul_(size).nan_to_num_(nan = 0.0).to(out.dtype)
    return out


def _checkpoint_key(name, keys):
    """The key of module `name`'s weight: Gemma 3 and Qwen2.5-VL files keep older prefixes than the live modules."""
    if f"{name}.weight" in keys:
        return f"{name}.weight"
    parts = name.split(".")
    for i in range(1, len(parts) - 1):
        tail = "." + ".".join(parts[i:]) + ".weight"
        found = [key for key in keys if key.endswith(tail)]
        if found:
            # A vision tower can share the tail; its prefix has less in common with `name`.
            shared = [len(set(parts[:i]) & set(key.split("."))) for key in found]
            best = max(shared)
            return found[shared.index(best)] if shared.count(best) == 1 else None
    return None


@torch.no_grad()
def keep_lora_in_torchao(model, checkpoint, factors):
    """Round torchao's FP8 / INT8 Linear weights of `model` again where the base was already on their grid, so that the
    LoRA in the safetensors file `factors` survives. `checkpoint`: folder of the merged 16-bit weights they were made
    from. Returns how many layers that were."""
    from safetensors import safe_open

    index = os.path.join(checkpoint, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index, encoding = "utf-8") as file:
            files = json.load(file)["weight_map"]
    else:
        with safe_open(os.path.join(checkpoint, "model.safetensors"), "pt") as file:
            files = dict.fromkeys(file.keys(), "model.safetensors")
    done = 0
    with safe_open(factors, "pt") as lora:
        names = {key[: -len(".lora_A")] for key in lora.keys() if key.endswith(".lora_A")}
        for name, module in model.named_modules():
            weight = module._parameters.get("weight") if name in names else None
            codes, scale = getattr(weight, "qdata", None), getattr(weight, "scale", None)
            if codes is None or scale is None or codes.is_meta:
                continue
            key = _checkpoint_key(name, files)
            if key is None:
                continue
            zero = getattr(weight, "zero_point", None)
            if zero is not None and zero.any():
                continue
            grid = {torch.float8_e4m3fn: FP8_GRID, torch.int8: int_grid(8)}.get(codes.dtype)
            if grid is None:
                continue
            with safe_open(os.path.join(checkpoint, files[key]), "pt") as file:
                merged = file.get_tensor(key)
            if merged.shape != codes.shape or scale.shape != (codes.shape[0], 1):
                continue
            merged = merged.to(codes.device).float()
            A, B = (lora.get_tensor(f"{name}.lora_{x}").to(codes.device) for x in "AB")
            scale = scale.float()
            rounded = round_merged_on_grid(
                merged, lambda start, stop: B[start:stop] @ A, scale, grid, name
            )
            if rounded is None:
                continue
            rounded = rounded / torch.where(scale > 0, scale, 1.0)
            codes.copy_((rounded.round() if codes.dtype == torch.int8 else rounded).to(codes.dtype))
            done += 1
    return done


def _bnb_absmax(state):
    if not getattr(state, "nested", False):
        return state.absmax.reshape(-1).float()
    from bitsandbytes.functional import dequantize_blockwise
    return dequantize_blockwise(state.absmax, state.state2).reshape(-1).float() + state.offset


# Values merged per step: the temporaries take about 50 bytes each.
_CHUNK_ELEMENTS = 1 << 22


@torch.no_grad()
def merge_bnb_4bit(
    weight,
    state,
    delta_rows,
    key,
    shape = None,
):
    """Packed NF4 bytes of a bitsandbytes weight plus a LoRA, on the block scales it already has. `delta_rows(start,
    stop)` gives float32 rows of the update; `shape`: rows and columns, when the weight is not a matrix. None where the
    sum is better quantized again: the first rows stand for the whole tensor."""
    rows, cols = shape or state.shape
    absmax, block = _bnb_absmax(state), state.blocksize
    values = torch.tensor(NF4_VALUES, dtype = torch.float32, device = weight.device)
    packed = weight.reshape(-1).view(torch.uint8)
    out = torch.empty_like(packed)
    # An even number of rows starts on a whole byte.
    step = max(2, _CHUNK_ELEMENTS // cols // 2 * 2)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        first, last = start * cols, stop * cols
        part = packed[first // 2 : (last + 1) // 2]
        codes = torch.stack([part >> 4, part & 15], dim = -1).reshape(-1)
        spare = codes[last - first :].clone()
        codes = codes[: last - first].int().reshape(stop - start, cols)
        index = torch.arange(first, last, device = weight.device) // block
        scale = absmax[index].reshape(stop - start, cols)
        delta = delta_rows(start, stop)
        base = values[codes] * scale
        if start == 0 and _nf4_nearest_is_better(base, delta, values, scale, block):
            return None
        chance = _chance(key, start, stop - start, cols, weight.device)
        codes = _round_uneven(codes, base, delta, values, scale, chance)
        codes = torch.cat([codes.reshape(-1).to(torch.uint8), spare]).reshape(-1, 2)
        out[first // 2 : (last + 1) // 2] = (codes[:, 0] << 4) | codes[:, 1]
    return out.view(weight.dtype).reshape(weight.shape)


def _round_steps(codes, step, change, chance):
    """New codes (float32, not yet held inside the grid) for `codes * step + offset + change`."""
    # A step of 0 cannot move: change / inf is 0.
    move = change / step.masked_fill(step == 0, math.inf)
    return move.add_(chance).floor_().add_(codes)


@torch.no_grad()
def merge_bnb_8bit(weight, scb, delta_rows, key):
    """(int8 codes, scb) of a bitsandbytes 8-bit weight (row maximum `scb` at 127) plus a LoRA, on the row scales it has; a
    row that outgrows its scale by more than a code gets a new one. None for a LoRA that survives round to nearest: new scales then hold it best."""
    rows, cols = weight.shape
    out = torch.empty_like(weight)
    scb = scb.clone()
    scale = scb.to(weight.device).reshape(-1, 1).float() / 127
    step = max(1, _CHUNK_ELEMENTS // cols)
    for start in range(0, rows, step):
        part = slice(start, min(start + step, rows))
        delta = delta_rows(part.start, part.stop)
        if start == 0 and _nearest_keeps(scale[part].expand_as(delta), delta):
            return None
        chance = _chance(key, part.start, *delta.shape, weight.device)
        codes, old = weight[part], scale[part]
        want = codes * old + delta
        needed = want.abs().amax(dim = 1, keepdim = True)
        grown = (needed > old * 128).flatten()
        codes = _round_steps(codes, old, delta, chance)
        if grown.any():
            needed = needed[grown]
            codes[grown] = _round_steps(0, needed / 127, want[grown], chance[grown])
            rows_grown = part.start + grown.nonzero().flatten().to(scb.device)
            scb.view(-1)[rows_grown] = needed.flatten().to(scb)
        out[part] = codes.clamp_(-127, 127).to(torch.int8)
    return out, scb


# GGUF code fields: (block, bytes) uint8 -> (block, codes) int16 and back. Only the codes change, never the scales.


def _nibbles(b, groups):
    # `groups` runs of codes: all low nibbles of a run, then all high ones.
    b = b.reshape(b.shape[0], groups, 1, -1)
    return torch.cat([b & 15, b >> 4], dim = 2).reshape(b.shape[0], -1)


def _set_nibbles(codes, groups):
    c = codes.reshape(codes.shape[0], groups, 2, -1)
    return (c[:, :, 0] | (c[:, :, 1] << 4)).reshape(codes.shape[0], -1)


def _planes(b, count, width, groups):
    # `count` runs of `width`-bit codes per group, one run per bit position.
    b = b.reshape(b.shape[0], groups, 1, -1)
    mask = (1 << width) - 1
    return torch.cat([(b >> (width * i)) & mask for i in range(count)], dim = 2).reshape(
        b.shape[0], -1
    )


def _set_planes(codes, count, width, groups):
    c = codes.reshape(codes.shape[0], groups, count, -1)
    out = c[:, :, 0].clone()
    for i in range(1, count):
        out |= c[:, :, i] << (width * i)
    return out.reshape(codes.shape[0], -1)


def _get_q8_0(b):
    return b[:, 2:].contiguous().view(torch.int8).to(torch.int16)


def _set_q8_0(b, c):
    b[:, 2:] = c.to(torch.int8).contiguous().view(torch.uint8)


def _get_q4_0(b):
    return _nibbles(b[:, 2:], 1).to(torch.int16)


def _set_q4_0(b, c):
    b[:, 2:] = _set_nibbles(c.to(torch.uint8), 1)


def _get_q4_1(b):
    return _nibbles(b[:, 4:], 1).to(torch.int16)


def _set_q4_1(b, c):
    b[:, 4:] = _set_nibbles(c.to(torch.uint8), 1)


def _get_q2_k(b):
    return _planes(b[:, 16:80], 4, 2, 2).to(torch.int16)


def _set_q2_k(b, c):
    b[:, 16:80] = _set_planes(c.to(torch.uint8), 4, 2, 2)


def _get_q3_k(b):
    return (_planes(b[:, 32:96], 4, 2, 2) | (_planes(b[:, :32], 8, 1, 1) << 2)).to(torch.int16)


def _set_q3_k(b, c):
    c = c.to(torch.uint8)
    b[:, 32:96] = _set_planes(c & 3, 4, 2, 2)
    b[:, :32] = _set_planes(c >> 2, 8, 1, 1)


def _get_q4_k(b):
    return _nibbles(b[:, 16:], 4).to(torch.int16)


def _set_q4_k(b, c):
    b[:, 16:] = _set_nibbles(c.to(torch.uint8), 4)


def _get_q5_k(b):
    return (_nibbles(b[:, 48:], 4) | (_planes(b[:, 16:48], 8, 1, 1) << 4)).to(torch.int16)


def _set_q5_k(b, c):
    c = c.to(torch.uint8)
    b[:, 48:] = _set_nibbles(c & 15, 4)
    b[:, 16:48] = _set_planes(c >> 4, 8, 1, 1)


def _get_q6_k(b):
    return (_nibbles(b[:, :128], 2) | (_planes(b[:, 128:192], 4, 2, 2) << 4)).to(torch.int16)


def _set_q6_k(b, c):
    c = c.to(torch.uint8)
    b[:, :128] = _set_nibbles(c & 15, 2)
    b[:, 128:192] = _set_planes(c >> 4, 4, 2, 2)


# ggml type -> (values per scale, lowest code, highest code, get, set)
GGUF_CODE_TYPES = {
    2: (32, 0, 15, _get_q4_0, _set_q4_0),
    3: (32, 0, 15, _get_q4_1, _set_q4_1),
    8: (32, -127, 127, _get_q8_0, _set_q8_0),
    10: (16, 0, 3, _get_q2_k, _set_q2_k),
    11: (16, 0, 7, _get_q3_k, _set_q3_k),
    12: (32, 0, 15, _get_q4_k, _set_q4_k),
    13: (32, 0, 31, _get_q5_k, _set_q5_k),
    14: (16, 0, 63, _get_q6_k, _set_q6_k),
}


def _gguf_steps(blocks, ggml_type, shape):
    """(values, codes, value change per code) of GGUF blocks, one row per output row."""
    from ..kernels.gguf_reference import dequantize_gguf

    _, _, high, get, put = GGUF_CODE_TYPES[ggml_type]
    if ggml_type == 8:
        step = blocks[:, :2].contiguous().view(torch.float16).float()
        codes = blocks[:, 2:].contiguous().view(torch.int8)
        return None, codes.reshape(shape), step.expand(-1, 32).reshape(shape)
    values, codes = dequantize_gguf(blocks, ggml_type, shape), get(blocks)
    top = codes == high
    beside = blocks.clone()
    put(beside, torch.where(top, codes - 1, codes + 1))
    step = dequantize_gguf(beside, ggml_type, shape) - values
    return values, codes.reshape(shape), torch.where(top.reshape(shape), -step, step)


def merge_gguf_rows(
    packed,
    ggml_type,
    delta,
    key,
    first_row = 0,
):
    """`packed` GGUF rows (uint8) plus the float32 `delta`, in the same type. Blocks keep their scales, so the base stays
    as it was; a block with a LoRA on a scale of 0, or a value more than a code out of reach, is quantized again. `first_row`: where
    in the tensor `key` the rows start."""
    from ..kernels.gguf_reference import GGML_BLOCK
    from .gguf_requant import REQUANT_TYPES, quantize_rows

    ggml_type, shape = int(ggml_type), tuple(delta.shape)
    _, low, high, _, put = GGUF_CODE_TYPES[ggml_type]
    block, size = GGML_BLOCK[ggml_type]
    blocks = packed.reshape(-1, size).clone()
    values, start, step = _gguf_steps(blocks, ggml_type, shape)
    chance = _chance(key, first_row, *shape, packed.device)
    codes = _round_steps(start, step, delta, chance)
    lowest, highest = torch.aminmax(codes)
    again = codes.new_empty(0)
    if ggml_type in REQUANT_TYPES and (lowest < low - 1 or highest > high + 1 or (step == 0).any()):
        codes = codes.reshape(-1, block)
        again = ((codes < low - 1) | (codes > high + 1)).any(dim = 1)
        again |= ((step == 0) & (delta != 0)).reshape(-1, block).any(dim = 1)
        again = again.nonzero().flatten()
    if again.numel():

        def those(x):
            return x.reshape(-1, block)[again]

        want = those(start) * those(step) if values is None else those(values)
        want = want + those(delta)
        fresh = quantize_rows(want, ggml_type)
        values, start, step = _gguf_steps(fresh, ggml_type, tuple(want.shape))
        values = start * step if values is None else values
        blocks[again] = fresh
        codes[again] = _round_steps(start, step, want - values, those(chance))
    codes = codes.clamp_(low, high).to(torch.int16)
    put(blocks, codes.reshape(-1, block))
    return blocks.reshape(shape[0], -1)
