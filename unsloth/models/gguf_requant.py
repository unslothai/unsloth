# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import torch

__all__ = ["REQUANT_TYPES", "quantize_rows"]

GGML_F32, GGML_F16, GGML_Q8_0, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_BF16 = 0, 1, 8, 12, 13, 14, 30
GGML_Q4_0, GGML_Q4_1 = 2, 3
QK_K = 256
_GROUP_MAX_EPS = 1e-15


def _nearest_int(x):
    """Round half to even, as ggml's nearest_int float-add trick does."""
    return torch.round(x)


def _sum(x):
    """Left-to-right sum, as ggml's loops do: a pairwise sum flips a few percent of Q5_K blocks."""
    total = x[..., 0].clone()
    for i in range(1, x.shape[-1]):
        total += x[..., i]
    return total


def _rdiv(numerator, t):
    """float32 `numerator / t`: torch's `scalar / tensor` uses a reciprocal, 1 ulp off, which can flip a rounding."""
    return torch.full_like(t, numerator) / t


def _divs(t, denominator):
    """float32 `t / denominator`: CUDA's `tensor / scalar` multiplies by a rounded reciprocal, 1 ulp off."""
    return t / torch.full_like(t, denominator)


def _sqrt(x):
    """Correctly rounded float32 sqrt, as C's sqrtf: torch's vectorized CPU sqrt is 1 ulp off on ~0.7% of inputs.
    A float64 sqrt rounded once to float32 is exact (53 >= 2 * 24 + 2 bits)."""
    return torch.sqrt(x.to(torch.float64)).to(torch.float32)


def _f32(value):
    return torch.tensor(value, dtype = torch.float32, device = "cpu").item()


def _fp16_round_trip(x):
    return x.to(torch.float16).to(torch.float32)


def _fp16_bytes(x):
    return x.to(torch.float16).contiguous().view(torch.uint8).reshape(*x.shape, 2)


def _make_qkx2_quants(x, weights, nmax, rmin, rdelta, nstep):
    lo = torch.clamp(x.min(dim = -1).values, max = 0.0)
    hi = x.max(dim = -1).values
    sum_w = _sum(weights)
    sum_x = _sum(weights * x)
    flat = hi == lo
    span = torch.where(flat, torch.ones_like(hi), hi - lo)
    iscale = _rdiv(nmax, span)
    scale = _rdiv(1.0, iscale)
    shifted = x - lo[:, None]
    L = torch.clamp(_nearest_int(iscale[:, None] * shifted), 0, nmax)
    diff = scale[:, None] * L + lo[:, None] - x
    best_error = _sum(weights * (diff * diff))
    lo_best = lo.clone()
    for step in range(nstep + 1):
        # As ggml: re-centre each step on the best min so far.
        span = torch.where(flat, torch.ones_like(hi), hi - lo_best)
        shifted = x - lo_best[:, None]
        numerator = _f32(_f32(rmin + _f32(_f32(rdelta) * step)) + nmax)
        iscale = _rdiv(numerator, span)
        Laux = torch.clamp(_nearest_int(iscale[:, None] * shifted), 0, nmax)
        wl = weights * Laux
        sum_l = _sum(wl)
        sum_l2 = _sum(wl * Laux)
        sum_xl = _sum(wl * x)
        D = sum_w * sum_l2 - sum_l * sum_l
        good = D > 0
        safe_D = torch.where(good, D, torch.ones_like(D))
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / safe_D
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / safe_D
        positive = this_min > 0
        this_min = torch.where(positive, torch.zeros_like(this_min), this_min)
        safe_l2 = torch.where(sum_l2 > 0, sum_l2, torch.ones_like(sum_l2))
        this_scale = torch.where(positive, sum_xl / safe_l2, this_scale)
        diff = this_scale[:, None] * Laux + this_min[:, None] - x
        cur_error = _sum(weights * (diff * diff))
        take = good & (cur_error < best_error)
        L = torch.where(take[:, None], Laux, L)
        best_error = torch.where(take, cur_error, best_error)
        scale = torch.where(take, this_scale, scale)
        lo_best = torch.where(take, this_min, lo_best)
    L = torch.where(flat[:, None], torch.zeros_like(L), L)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    return scale, -lo_best, L


def _make_qx_quants_rmse1(x, nmax):
    """ggml's make_qx_quants (rmse_type = 1) per row; L holds l + nmax."""
    absx = x.abs()
    amax, index = absx.max(dim = -1)
    signed_max = torch.gather(x, -1, index[:, None]).squeeze(-1)
    zero = amax < _GROUP_MAX_EPS
    safe_max = torch.where(zero, torch.ones_like(signed_max), signed_max)
    w = x * x

    def attempt(numerator):
        iscale = _rdiv(-numerator, safe_max)
        l = torch.clamp(_nearest_int(iscale[:, None] * x), -nmax, nmax - 1)
        sumlx = _sum(w * x * l)
        suml2 = _sum(w * l * l)
        return l, sumlx, suml2

    l, sumlx, suml2 = attempt(float(nmax))
    scale = torch.where(
        suml2 != 0, sumlx / torch.where(suml2 != 0, suml2, torch.ones_like(suml2)), 0.0
    )
    best = scale * sumlx
    for step in range(-9, 10):
        if step == 0:
            continue
        l_new, sumlx, suml2 = attempt(_f32(nmax + _f32(_f32(0.1) * step)))
        take = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        safe = torch.where(suml2 > 0, suml2, torch.ones_like(suml2))
        l = torch.where(take[:, None], l_new, l)
        scale = torch.where(take, sumlx / safe, scale)
        best = torch.where(take, scale * sumlx, best)
    L = l + nmax
    L = torch.where(zero[:, None], torch.zeros_like(L), L)
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    return scale, L


def _pack_k_scales(ls, lm):
    ls, lm = ls.to(torch.int32), lm.to(torch.int32)
    out = torch.zeros((ls.shape[0], 12), dtype = torch.int32, device = ls.device)
    out[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    out[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    return out.to(torch.uint8)


def _quantize_qk_min(x, nmax, rmin, rdelta, nstep):
    nb = x.shape[0]
    sub = x.reshape(nb * 8, 32)
    av_x = _sqrt(_sum(sub * sub) / 32)
    weights = av_x[:, None] + sub.abs()
    scales, mins, L = _make_qkx2_quants(sub, weights, nmax, rmin, rdelta, nstep)
    scales, mins, L = scales.reshape(nb, 8), mins.reshape(nb, 8), L.reshape(nb, 8, 32)
    # As ggml's running max from +0: -0 mins become +0 (clamp would keep the sign bit).
    max_scale = scales.max(dim = -1).values
    max_scale = torch.where(max_scale > 0, max_scale, 0.0)
    max_min = mins.max(dim = -1).values
    max_min = torch.where(max_min > 0, max_min, 0.0)
    inv_scale = torch.where(
        max_scale > 0, _rdiv(63.0, torch.where(max_scale > 0, max_scale, 1.0)), 0.0
    )
    inv_min = torch.where(max_min > 0, _rdiv(63.0, torch.where(max_min > 0, max_min, 1.0)), 0.0)
    ls = torch.clamp(_nearest_int(inv_scale[:, None] * scales), max = 63)
    lm = torch.clamp(_nearest_int(inv_min[:, None] * mins), max = 63)
    d = _divs(max_scale, 63.0)
    dmin = _divs(max_min, 63.0)
    d_sub = _fp16_round_trip(d)[:, None] * ls
    dm_sub = _fp16_round_trip(dmin)[:, None] * lm
    keep = d_sub == 0
    safe = torch.where(keep, torch.ones_like(d_sub), d_sub)
    fresh = torch.clamp(
        _nearest_int((x.reshape(nb, 8, 32) + dm_sub[..., None]) / safe[..., None]), 0, nmax
    )
    L = torch.where(keep[..., None], L, fresh).reshape(nb, QK_K).to(torch.int32)
    return _fp16_bytes(d), _fp16_bytes(dmin), _pack_k_scales(ls, lm), L


def _quantize_q4_k(x):
    nb = x.shape[0]
    d, dmin, scales, L = _quantize_qk_min(x, 15, -1.0, 0.1, 20)
    L = L.reshape(nb, 4, 2, 32)
    qs = (L[:, :, 0] | (L[:, :, 1] << 4)).reshape(nb, 128).to(torch.uint8)
    return torch.cat([d, dmin, scales, qs], dim = -1)


def _quantize_q5_k(x):
    nb = x.shape[0]
    d, dmin, scales, L = _quantize_qk_min(x, 31, -0.5, 0.1, 15)
    L = L.reshape(nb, 4, 2, 32)
    high = L >> 4
    low = L & 0xF
    qs = (low[:, :, 0] | (low[:, :, 1] << 4)).reshape(nb, 128).to(torch.uint8)
    shifts = (2 * torch.arange(4, device = x.device, dtype = torch.int32))[None, :, None]
    qh = ((high[:, :, 0] << shifts) | (high[:, :, 1] << (shifts + 1))).sum(dim = 1).to(torch.uint8)
    return torch.cat([d, dmin, scales, qh, qs], dim = -1)


def _quantize_q6_k(x):
    nb = x.shape[0]
    scales, L = _make_qx_quants_rmse1(x.reshape(nb * 16, 16), 32)
    scales, L = scales.reshape(nb, 16), L.reshape(nb, 16, 16)
    abs_scales = scales.abs()
    max_abs, index = abs_scales.max(dim = -1)
    max_scale = torch.gather(scales, -1, index[:, None]).squeeze(-1)
    zero = max_abs < _GROUP_MAX_EPS
    iscale = _rdiv(-128.0, torch.where(zero, torch.ones_like(max_scale), max_scale))
    d = _rdiv(1.0, iscale)
    q_scales = torch.clamp(_nearest_int(iscale[:, None] * scales), max = 127)
    d_sub = _fp16_round_trip(d)[:, None] * q_scales
    keep = d_sub == 0
    safe = torch.where(keep, torch.ones_like(d_sub), d_sub)
    fresh = torch.clamp(_nearest_int(x.reshape(nb, 16, 16) / safe[..., None]), -32, 31) + 32
    L = torch.where(keep[..., None], L, fresh).reshape(nb, 2, 4, 32).to(torch.int32)
    low, high = L & 0xF, L >> 4
    ql = torch.cat([low[:, :, 0] | (low[:, :, 2] << 4), low[:, :, 1] | (low[:, :, 3] << 4)], dim = -1)
    qh = high[:, :, 0] | (high[:, :, 1] << 2) | (high[:, :, 2] << 4) | (high[:, :, 3] << 6)
    out = torch.cat(
        [
            ql.reshape(nb, 128).to(torch.uint8),
            qh.reshape(nb, 64).to(torch.uint8),
            q_scales.to(torch.int8).view(torch.uint8),
            _fp16_bytes(d),
        ],
        dim = -1,
    )
    return torch.where(zero[:, None], torch.zeros_like(out), out)


def _quantize_q8_0(x):
    nb = x.shape[0]
    amax = x.abs().max(dim = -1).values
    d = _divs(amax, 127.0)
    inverse = torch.where(d != 0, _rdiv(1.0, torch.where(d != 0, d, 1.0)), 0.0)
    scaled = x * inverse[:, None]
    # roundf: half away from zero.
    q = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)
    return torch.cat([_fp16_bytes(d), q.to(torch.int8).view(torch.uint8).reshape(nb, 32)], dim = -1)


def _pack_q4_legacy(
    x,
    d,
    bias,
    minimum = None,
):
    """ggml's legacy 4-bit codes: (int8_t)(x * id + bias), with the bias supplying the rounding."""
    inverse = torch.where(d != 0, _rdiv(1.0, torch.where(d != 0, d, 1.0)), 0.0)
    shifted = x if minimum is None else x - minimum[:, None]
    # Multiply and add stay unfused: an FMA moves codes on exact .5 edges.
    # A float32-subnormal d makes id infinite; x86's float to int conversion then yields 0, so keep 0 there.
    scaled = shifted * inverse[:, None] + bias
    scaled = torch.where(torch.isfinite(scaled), scaled, 0.0)
    codes = torch.clamp(torch.trunc(scaled), 0, 15).to(torch.uint8)
    header = [_fp16_bytes(d)] if minimum is None else [_fp16_bytes(d), _fp16_bytes(minimum)]
    return torch.cat([*header, codes[:, :16] | (codes[:, 16:] << 4)], dim = -1)


def _quantize_q4_0(x):
    # First max |x| wins ties (ggml's strict >); an all-zero block gives d = +0 / -8 = -0 for any zero signs.
    index = x.abs().argmax(dim = -1, keepdim = True)
    extremum = torch.gather(x, -1, index).squeeze(-1)
    extremum = torch.where(extremum != 0, extremum, 0.0)
    return _pack_q4_legacy(x, extremum / -8, 8.5)


def _quantize_q4_1(x):
    minimum = torch.gather(x, -1, x.argmin(dim = -1, keepdim = True)).squeeze(-1)
    maximum = torch.gather(x, -1, x.argmax(dim = -1, keepdim = True)).squeeze(-1)
    return _pack_q4_legacy(x, _divs(maximum - minimum, 15.0), 0.5, minimum)


REQUANT_TYPES = {
    GGML_F32: (1, 4, None),
    GGML_F16: (1, 2, None),
    GGML_BF16: (1, 2, None),
    GGML_Q4_0: (32, 18, _quantize_q4_0),
    GGML_Q4_1: (32, 20, _quantize_q4_1),
    GGML_Q8_0: (32, 34, _quantize_q8_0),
    GGML_Q4_K: (QK_K, 144, _quantize_q4_k),
    GGML_Q5_K: (QK_K, 176, _quantize_q5_k),
    GGML_Q6_K: (QK_K, 210, _quantize_q6_k),
}

_CHUNK_ELEMENTS = 1 << 22


def quantize_rows(
    x,
    ggml_type,
    chunk_elements = _CHUNK_ELEMENTS,
):
    if ggml_type not in REQUANT_TYPES:
        raise NotImplementedError(f"Unsloth: no GGUF requantizer for ggml type {ggml_type}")
    rows, cols = x.shape
    block_elems, block_bytes, quantizer = REQUANT_TYPES[ggml_type]
    if cols % block_elems:
        raise ValueError(
            f"Unsloth: {cols} columns are not a multiple of the {block_elems}-element block"
        )
    x = x.to(torch.float32)
    if ggml_type == GGML_F32:
        return x.contiguous().view(torch.uint8).reshape(rows, cols * 4)
    if ggml_type in (GGML_F16, GGML_BF16):
        dtype = torch.float16 if ggml_type == GGML_F16 else torch.bfloat16
        return x.to(dtype).contiguous().view(torch.uint8).reshape(rows, cols * 2)
    row_bytes = cols // block_elems * block_bytes
    out = torch.empty((rows, row_bytes), dtype = torch.uint8, device = x.device)
    step = max(1, chunk_elements // cols)
    for start in range(0, rows, step):
        part = x[start : start + step]
        blocks = part.reshape(-1, block_elems)
        out[start : start + step] = quantizer(blocks).reshape(part.shape[0], row_bytes)
    return out


def _code_bits(ggml_type, device):
    """(byte, shift, bits) of the code of each weight in a block, its low bits first."""
    j = torch.arange(REQUANT_TYPES[ggml_type][0], device = device)
    if ggml_type == GGML_Q8_0:
        return [(2 + j, 0 * j, 8)]
    if ggml_type in (GGML_Q4_0, GGML_Q4_1):
        return [((2 if ggml_type == GGML_Q4_0 else 4) + j % 16, j // 16 * 4, 4)]
    if ggml_type == GGML_Q6_K:
        low = (j // 128 * 64 + j % 64, j % 128 // 64 * 4, 4)
        return [low, (128 + j // 128 * 32 + j % 32, j % 128 // 32 * 2, 2)]
    low = (j // 64 * 32 + j % 32, j % 64 // 32 * 4, 4)
    if ggml_type == GGML_Q4_K:
        return [(16 + low[0], *low[1:])]
    return [(48 + low[0], *low[1:]), (16 + j % 32, j // 32, 1)]


def _steps(blocks, ggml_type):
    """What one code is worth in each part of a block that has a scale of its own, one column per part."""
    at = 208 if ggml_type == GGML_Q6_K else 0
    d = blocks[:, at : at + 2].contiguous().view(torch.float16).to(torch.float32)
    if ggml_type == GGML_Q6_K:
        return d * blocks[:, 192:208].contiguous().view(torch.int8)
    if ggml_type in (GGML_Q4_K, GGML_Q5_K):
        low, high = blocks[:, 4:8], blocks[:, 12:16]
        return d * torch.cat([low & 63, (high & 15) | (low >> 6 << 4)], dim = 1)
    return d


def add_to_rows(packed, delta, weight, ggml_type, noise):
    """The blocks of `weight`, which is the decoded `packed` rows plus `delta`. `packed` sits exactly on its grid, so
    round to nearest takes an update below half a step back out. Keep the grid, and round the update up or down by
    `noise` (uniform in [0, 1)) with the fraction of a step as the odds: it then survives on average, except where a
    code is already at the end of the grid. Blocks that move by more than a third of a step are quantized again."""
    size, block_bytes, quantizer = REQUANT_TYPES[ggml_type]
    blocks = packed.reshape(-1, block_bytes)
    steps = _steps(blocks, ggml_type)
    move = (delta.reshape(*steps.shape, -1) / steps[..., None]).reshape(-1, size)
    fields = _code_bits(ggml_type, packed.device)
    codes = torch.zeros(move.shape, dtype = torch.int32, device = packed.device)
    low = 0
    for byte, shift, bits in fields:
        codes += ((blocks[:, byte].to(torch.int32) >> shift) & (2**bits - 1)) << low
        low += bits
    smallest, largest = 0, 2**low - 1
    if ggml_type == GGML_Q8_0:
        codes -= codes >> 7 << 8
        smallest, largest = -127, 127
    # nan (a scale of 0) counts as a large move.
    fresh = ~((move * move).mean(1) <= 1 / 9)
    move = torch.floor(move + noise.reshape(-1, size))
    codes = torch.clamp(
        codes + torch.where(fresh[:, None], 0.0, move).to(torch.int32), smallest, largest
    )
    out = blocks.to(torch.int32)
    for byte, _, _ in fields:
        out[:, byte] = 0
    for byte, shift, bits in fields:
        out.index_add_(1, byte, ((codes & (2**bits - 1)) << shift).to(torch.int32))
        codes = codes >> bits
    out = out.to(torch.uint8)
    if fresh.any():
        out[fresh] = quantizer(weight.reshape(-1, size)[fresh])
    return out.reshape(packed.shape)
