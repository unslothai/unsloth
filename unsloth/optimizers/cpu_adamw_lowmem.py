# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Host AdamW steps for bfloat16 weights whose moments cannot be float32 (low host RAM), in plain torch on CPU tiles.

Round to nearest freezes bfloat16 moments: at beta2 = 0.999, exp_avg_sq * beta2 rounds back to itself, so the variance
never decays. Two formats avoid that:
- "bf16": bfloat16 moments written back with stochastic rounding (unbiased), 4 bytes per element.
- "q8": 8-bit blockwise moments, 2 bytes per element (+ 8 bytes per 256): codes on the signed / unsigned dynamic map,
  one float32 absmax per block of 256, recomputed every step; each element takes one of its two bracketing codes
  stochastically, so it decays even while another element holds the block's absmax.
The weight is written back with stochastic rounding. Work goes tile by tile (_TILE elements); full tiles run
through torch.compile (fused C++ loops), the tail and any host without a working compiler run the same code eagerly. Noise is a counter hash of (seed, step, weight index, element): resumes and
replicas draw alike, and torch's RNG is never touched."""

import math
import os
import warnings

import torch

__all__ = [
    "BLOCK",
    "q8_state",
    "q8_dequantize",
    "q8_quantize",
    "adamw_lowmem_step_",
]

BLOCK = 256
_TILE = 1 << 20  # 4096 blocks per tile; the compiled tile fuses the float32 temporaries away
_MAPS = {}
_MASK = 0x7FFFFFFFFFFFFFFF


def _dynamic_map(signed):
    """The 8-bit dynamic tree code (bitsandbytes' create_dynamic_map, same float32 values)."""
    data = []
    non_sign_bits, max_exponent_bits, total_bits = 7, 7, 8
    for i in range(max_exponent_bits):
        fraction_items = int(
            2 ** (i + non_sign_bits - max_exponent_bits) + 1
            if signed
            else 2 ** (i + non_sign_bits - max_exponent_bits + 1) + 1
        )
        boundaries = torch.linspace(0.1, 1, fraction_items, dtype = torch.float32, device = "cpu")
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        data += ((10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
        if signed:
            data += (-(10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
    data.append(0)
    data.append(1.0)
    data += [0] * (2**total_bits - len(data))
    data.sort()
    return torch.tensor(data, dtype = torch.float32, device = "cpu")


def _map(signed):
    entry = _MAPS.get(signed)
    if entry is None:
        code = _dynamic_map(signed)
        if signed:
            # bitsandbytes' map has +1 but not -1: a negative absmax element would shrink to -0.993 every step.
            code[0] = -1.0
        entry = _MAPS[signed] = (code, (code[1:] + code[:-1]) * 0.5)
    return entry


_KEYS = (0x3F800000 >> 15) + 1  # |x| <= 1 by its top 17 float32 bits: 2**-8 relative buckets
_LUTS = {}


def _lut(signed):
    """Nearest code without a binary search: the dynamic map's codes are at least 2**-8 apart relative to their
    value, so a bucket of 2**-8 holds at most one midpoint. lut[bucket] = bucketize(bucket's smallest value), and
    bucketize(x) = lut[bucket] + (x > midpoint[lut[bucket]]) for every x in the bucket (checked here)."""
    lut = _LUTS.get(signed)
    if lut is None:
        _, mid = _map(signed)
        k = torch.arange(_KEYS, dtype = torch.int32, device = "cpu")
        lo, hi = (k << 15).view(torch.float32), ((k << 15) | 0x7FFF).view(torch.float32)
        ends = [(lo, hi)] + ([(-hi, -lo)] if signed else [])
        parts = []
        for low, high in ends:
            first = torch.bucketize(low, mid)
            if int((torch.bucketize(high, mid) - first).max()) > 1:
                raise RuntimeError("Unsloth: an 8-bit code bucket holds two midpoints")
            parts.append(first)
        lut = _LUTS[signed] = torch.cat(parts)
    return lut


def _nearest_code(scaled, signed):
    """torch.bucketize(scaled, midpoints) for scaled in [-1, 1] (unsigned: [0, 1]), by table lookup."""
    _, mid = _map(signed)
    key = (scaled.abs().view(torch.int32) >> 15).clamp(max = _KEYS - 1)
    if signed:
        key = key + (scaled < 0).to(torch.int32) * _KEYS
    q = _lut(signed)[key.long()]
    above = torch.cat([mid, mid.new_tensor([float("inf")])])[q]
    return q + (scaled > above).to(q.dtype)


(
    _map(True),
    _map(False),
    _lut(True),
    _lut(False),
)  # built eagerly: the compiled tiles read them as constants


def q8_state(numel):
    """Zero moment: uint8 codes [numel] and float32 absmax [ceil(numel / 256)] (absmax 0 decodes to 0)."""
    return (
        torch.zeros(numel, dtype = torch.uint8, device = "cpu"),
        torch.zeros(-(-numel // BLOCK), dtype = torch.float32, device = "cpu"),
    )


def q8_dequantize(codes, absmax, signed):
    """float32 values of codes (flat, length n) with absmax per 256 elements."""
    code, _ = _map(signed)
    n = codes.numel()
    out = code[codes.long()]
    full = n // BLOCK * BLOCK
    if full:
        out[:full].view(-1, BLOCK).mul_(absmax[: full // BLOCK, None])
    if n > full:
        out[full:].mul_(absmax[full // BLOCK])
    return out


def q8_quantize(
    x,
    codes,
    absmax,
    signed,
    noise = None,
):
    """Write float32 x (flat) as codes, absmax per 256 (in place into codes / absmax). Nearest code, or with
    noise (16 random bits per element) one of the two bracketing codes, unbiased: nearest rounding freezes a
    value that decays by less than half a code step while another element holds its block's absmax."""
    code, mid = _map(signed)
    n = x.numel()
    blocks = -(-n // BLOCK)
    pad = blocks * BLOCK - n

    def rows_of(t):
        return (
            torch.nn.functional.pad(t, (0, pad)).view(blocks, BLOCK)
            if pad
            else t.view(blocks, BLOCK)
        )

    rows = rows_of(x)
    amax = rows.abs().amax(1)
    absmax.copy_(amax)
    scaled = rows / torch.where(amax > 0, amax, torch.ones_like(amax))[:, None]
    q = _nearest_code(scaled, signed)  # = torch.bucketize(scaled, mid): nearest code by midpoint
    if noise is not None:
        lo = torch.where(code[q] > scaled, q - 1, q).clamp_(0, 254)
        low, high = code[lo], code[lo + 1]
        u = rows_of(noise).to(torch.float32) * (1.0 / 65536)
        q = lo + ((scaled - low) > u * (high - low)).to(lo.dtype)
    if not signed:
        # A positive variance never becomes 0: next to a large one in its block, a kept momentum over eps alone
        # moved the weight ~10**4 times float32 AdamW's step. The smallest code overstates it: a smaller step.
        q = torch.where(scaled > 0, q.clamp(min = 1), q)
    elif noise is None:
        # Keep the sign: one code step toward it when the nearest code crossed zero.
        flip = (torch.signbit(code[q]) != torch.signbit(scaled)) & (scaled != 0)
        q = torch.where(flip, torch.where(scaled > 0, q + 1, q - 1), q).clamp_(0, 255)
    codes.copy_(q.view(-1)[:n].to(torch.uint8))


def _hash16(base, idx):
    """16 random bits (int32) per element: splitmix64 finalizer of base + idx (int64 tensors)."""
    x = idx + base
    x = x ^ (x >> 31)
    x = x * 0x7FB5D329728EA185
    x = x ^ (x >> 27)
    x = x * (0x41C64E6DA3BC0074 | 1)
    x = x ^ (x >> 33)
    return (x & 0xFFFF).to(torch.int32)


def _noise16(seed, step, index, start, n):
    """16 random bits per element from a counter hash of (seed, step, weight index, element)."""
    return _hash16(
        torch.tensor(_base(seed, step, index), device = "cpu"),
        torch.arange(start, start + n, dtype = torch.int64, device = "cpu"),
    )


def _base(seed, step, index):
    return (
        (
            int(seed) * 0x9E3779B97F4A7C15
            + int(step) * 0xBF58476D1CE4E5B9
            + int(index) * 0x94D049BB133111EB
        )
        & _MASK
    ) & 0x3FFFFFFFFFFFFFFF


def _rounded(x, noise):
    """x (float32) rounded stochastically to bfloat16 with 16-bit noise (unbiased; inf / NaN kept)."""
    bits = x.view(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    return (
        torch.where(special, bits, (bits + noise) & -65536).view(torch.float32).to(torch.bfloat16)
    )


def _round_into(dst, x, noise):
    dst.copy_(_rounded(x, noise))


def _tile_update(w, g, m, v, hp, base, offsets):
    """AdamW on one tile in float32; returns the new float32 (weight, exp_avg, exp_avg_sq).
    hp: float32 [grad_scale, 1 - beta1, beta2, 1 - beta2, sqrt(bias correction 2), eps, step size, decay]."""
    g = g.float() / hp[0]
    m = torch.lerp(m, g, hp[1])
    v = v * hp[2] + g * g * hp[3]
    denom = v.sqrt() / hp[4] + hp[5]
    w = w.float() * hp[7] - (m / denom) * hp[6]
    idx = torch.arange(w.numel(), dtype = torch.int64, device = w.device) + offsets[0]
    return w, m, v, _rounded(w, _hash16(base, idx)), idx


def _tile_q8(w, g, mc, ma, vc, va, hp, base, offsets):
    m = q8_dequantize(mc, ma, True)
    v = q8_dequantize(vc, va, False)
    _, m, v, w_new, idx = _tile_update(w, g, m, v, hp, base, offsets)
    w.copy_(w_new)
    q8_quantize(m, mc, ma, True, _hash16(base, idx - offsets[0] + offsets[1]))
    q8_quantize(v, vc, va, False, _hash16(base, idx - offsets[0] + offsets[2]))


def _tile_bf16(w, g, m_ref, v_ref, hp, base, offsets):
    _, m, v, w_new, idx = _tile_update(w, g, m_ref.float(), v_ref.float(), hp, base, offsets)
    w.copy_(w_new)
    m_ref.copy_(_rounded(m, _hash16(base, idx - offsets[0] + offsets[1])))
    v_ref.copy_(_rounded(v, _hash16(base, idx - offsets[0] + offsets[2])))


_COMPILED = {}


def _compiled(fn):
    """torch.compile'd tile (one fused C++ loop, ~10x eager) for full tiles; None once compiling failed or when
    UNSLOTH_CPU_LOWMEM_COMPILE=0. The eager tile computes the same values."""
    if os.environ.get("UNSLOTH_CPU_LOWMEM_COMPILE", "1") == "0":
        return None
    entry = _COMPILED.get(fn)
    if entry is None and fn not in _COMPILED:
        try:
            entry = torch.compile(fn, dynamic = False, fullgraph = True)
        except Exception:
            entry = None
        _COMPILED[fn] = entry
    return entry


def _run_tile(fn, full, *args):
    compiled = _compiled(fn) if full else None
    if compiled is not None:
        try:
            return compiled(*args)
        except Exception as error:  # no C++ toolchain, old torch: eager from now on
            _COMPILED[fn] = None
            warnings.warn(
                f"Unsloth: host AdamW tiles run eagerly (torch.compile failed: {error!r})",
                stacklevel = 2,
            )
    return fn(*args)


@torch.no_grad()
def adamw_lowmem_step_(
    weight,
    grad,
    exp_avg,
    exp_avg_sq,
    step,
    index,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    seed,
    grad_scale = None,
):
    """One AdamW step of a contiguous bfloat16 CPU weight. exp_avg / exp_avg_sq: bfloat16 tensors (rounded
    stochastically) or (codes, absmax) pairs from q8_state. step: float32 scalar tensor, incremented here.
    grad_scale: gradients are divided by it (torch's fused AdamW convention)."""
    step.add_(1)
    t = float(step.item())
    hp = torch.tensor(
        [
            1.0 if grad_scale is None else float(grad_scale),
            1.0 - beta1,
            beta2,
            1.0 - beta2,
            math.sqrt(1.0 - beta2**t),
            eps,
            lr / (1.0 - beta1**t),
            1.0 - lr * weight_decay,
        ],
        dtype = torch.float32,
        device = "cpu",
    )
    base = torch.tensor(_base(seed, t, index), dtype = torch.int64, device = "cpu")
    q8 = isinstance(exp_avg, tuple)
    w_flat, g_flat = weight.view(-1), grad.reshape(-1)
    n = w_flat.numel()
    if not q8:
        m_flat, v_flat = exp_avg.view(-1), exp_avg_sq.view(-1)
    for start in range(0, n, _TILE):
        end = min(n, start + _TILE)
        full = end - start == _TILE
        offsets = torch.tensor([start, n + start, 2 * n + start], dtype = torch.int64, device = "cpu")
        w, g = w_flat[start:end], g_flat[start:end]
        if q8:
            b0, b1 = start // BLOCK, -(-end // BLOCK)
            _run_tile(
                _tile_q8,
                full,
                w,
                g,
                exp_avg[0][start:end],
                exp_avg[1][b0:b1],
                exp_avg_sq[0][start:end],
                exp_avg_sq[1][b0:b1],
                hp,
                base,
                offsets,
            )
        else:
            _run_tile(
                _tile_bf16, full, w, g, m_flat[start:end], v_flat[start:end], hp, base, offsets
            )
