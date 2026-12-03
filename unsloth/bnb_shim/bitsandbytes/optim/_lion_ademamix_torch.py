# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes' Lion / AdEMAMix updates in plain torch (CPU tensors, GPUs without Triton, a failed
Triton launch). Same algorithm, rounding points and state layout as the Triton kernels in
unsloth/kernels/lion_ademamix_8bit.py, with IEEE float32 ops instead of bitsandbytes' fast-math ones,
so a value can differ from bitsandbytes in the last bit (and a code sitting on a midpoint by one
step). `compute_dtype=torch.float64` evaluates the same update in float64 (the oracle the tests
compare both against)."""

import torch

from ._adam_torch import BLOCKSIZE, quantize_2d_torch

__all__ = [
    "lion_8bit_blockwise_torch",
    "lion_32bit_torch",
    "ademamix_8bit_blockwise_torch",
    "ademamix_32bit_torch",
]

# Blocks per chunk, bounding the float temporaries on large weights.
_CHUNK_BLOCKS = 1 << 14
_NEG_MAX = -torch.finfo(torch.float32).max


def _num(x):
    return x.item() if torch.is_tensor(x) else x


def _consts(cd, dev, *xs):
    # float32 values (bitsandbytes takes C floats), then the compute dtype: 1 - beta etc. are
    # formed from the same numbers bitsandbytes sees, in float32 or the float64 oracle
    return [torch.as_tensor(_num(x), dtype = torch.float32).to(device = dev, dtype = cd) for x in xs]


def _blocks(
    flat,
    lo,
    hi,
    pad,
    rows,
    cd,
    value = 0,
):
    return torch.nn.functional.pad(flat[lo:hi].to(cd), (0, pad), value = value).view(rows)


def _absmax(s):
    # fmaxf(-FLT_MAX, |s|) per element, max per block: NaN never wins
    return torch.where(torch.isnan(s), _NEG_MAX, s.abs()).amax(1)


def _signed_codes(code, s, new):
    q = quantize_2d_torch(code, s / new[:, None], True)
    # Keep the moment's sign: one code step towards it.
    flip = torch.signbit(code[q]) != torch.signbit(s)
    return torch.where(flip, torch.where(s > 0, q + 1, q - 1), q) & 255


def _chunks(n, blocks):
    for b0 in range(0, blocks, _CHUNK_BLOCKS):
        b1 = min(blocks, b0 + _CHUNK_BLOCKS)
        lo, hi = b0 * BLOCKSIZE, min(n, b1 * BLOCKSIZE)
        yield b0, b1, lo, hi, (b1 - b0) * BLOCKSIZE - (hi - lo), (b1 - b0, BLOCKSIZE)


@torch.no_grad()
def lion_8bit_blockwise_torch(
    p,
    g,
    state1,
    qmap1,
    absmax1,
    step,
    lr,
    beta1,
    beta2,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes optimizer_update_8bit_blockwise("lion", ...) in place."""
    n = p.numel()
    if n == 0:
        return
    cd, dev = compute_dtype, p.device
    has_decay = float(weight_decay) > 0.0
    lr, beta1, beta2, weight_decay = _consts(cd, dev, lr, beta1, beta2, weight_decay)
    code1 = qmap1.to(device = dev, dtype = cd)
    flat_p, flat_g, flat_1 = p.view(-1), g.reshape(-1), state1.view(-1)
    for b0, b1, lo, hi, pad, rows in _chunks(n, absmax1.numel()):
        valid = hi - lo
        # Padding as bitsandbytes' block loads: gradient 0, code 128.
        gv = _blocks(flat_g, lo, hi, pad, rows, cd) * gnorm_scale
        c1 = torch.nn.functional.pad(flat_1[lo:hi].long(), (0, pad), value = 128).view(rows)
        s1 = code1[c1] * absmax1[b0:b1, None].to(cd)
        pv = flat_p[lo:hi]
        stepped = pv
        if has_decay:
            stepped = (stepped.to(cd) * (1.0 - lr * weight_decay)).to(p.dtype)
        u = torch.sign(s1 * beta1 + (1.0 - beta1) * gv)  # sign(NaN) is NaN in torch: zeroed below
        u = torch.nan_to_num(u, nan = 0.0)
        upd = (lr * u).to(p.dtype).reshape(-1)[:valid]  # bitsandbytes rounds lr * sign to p's dtype
        s1 = s1 * beta2 + (1.0 - beta2) * gv
        new1 = _absmax(s1)
        absmax1[b0:b1] = new1.to(absmax1.dtype)
        pv.copy_((stepped.to(cd) - upd.to(cd)).to(p.dtype))
        flat_1[lo:hi] = _signed_codes(code1, s1, new1).reshape(-1)[:valid].to(torch.uint8)


@torch.no_grad()
def lion_32bit_torch(
    p,
    g,
    state1,
    step,
    lr,
    beta1,
    beta2,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes optimizer_update_32bit("lion", ...) in place (no max_unorm, no skip_zeros)."""
    if p.numel() == 0:
        return
    cd = compute_dtype
    has_decay = float(weight_decay) > 0.0
    lr, beta1, beta2, weight_decay = _consts(cd, p.device, lr, beta1, beta2, weight_decay)
    # bitsandbytes stores gnorm_scale * g back into the gradient's dtype first
    gv = (g.to(cd) * gnorm_scale).to(g.dtype).to(cd)
    s1 = state1.to(cd)
    stepped = p
    if has_decay:
        stepped = (p.to(cd) * (1.0 - lr * weight_decay)).to(p.dtype)
    u = torch.nan_to_num(torch.sign(s1 * beta1 + (1.0 - beta1) * gv), nan = 0.0)
    p.copy_((stepped.to(cd) - lr * u).to(p.dtype))
    state1.copy_(s1 * beta2 + (1.0 - beta2) * gv)


def _corrections(step, beta1, beta2, cd, dev):
    step = torch.as_tensor(_num(step), dtype = cd, device = dev)
    beta1, beta2 = _consts(cd, dev, beta1, beta2)
    correction1 = 1.0 - beta1**step
    correction2 = torch.sqrt(1.0 - beta2**step)
    return correction1, correction2


def _ademamix_p(p, s1, s2, s3, c1, c2, lr, alpha, eps, weight_decay, has_decay, dtype):
    stepped = (p.to(s1.dtype) - lr * ((s1 / c1 + alpha * s3) / (torch.sqrt(s2) / c2 + eps))).to(
        dtype
    )
    if has_decay:
        stepped = (stepped.to(s1.dtype) * (1.0 - lr * weight_decay)).to(dtype)
    return stepped


@torch.no_grad()
def ademamix_8bit_blockwise_torch(
    p,
    g,
    state1,
    state2,
    qmap1,
    qmap2,
    absmax1,
    absmax2,
    step,
    lr,
    beta1,
    beta2,
    beta3,
    alpha,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes optimizer_update_8bit_blockwise("ademamix", ...) in place; state1 [2, *shape],
    absmax1 [2, blocks] (m1, m2)."""
    n = p.numel()
    if n == 0:
        return
    cd, dev = compute_dtype, p.device
    has_decay = float(weight_decay) > 0.0
    c1, c2 = _corrections(step, beta1, beta2, cd, dev)
    lr, beta1, beta2, beta3, alpha, weight_decay = _consts(
        cd, dev, lr, beta1, beta2, beta3, alpha, weight_decay
    )
    eps = torch.as_tensor(eps, dtype = torch.float32).to(cd)
    code1 = qmap1.to(device = dev, dtype = cd)
    code2 = qmap2.to(device = dev, dtype = cd)
    flat_p, flat_g = p.view(-1), g.reshape(-1)
    flat_1, flat_3 = state1.view(2, -1)
    flat_2 = state2.view(-1)
    blocks = absmax2.numel()
    am1, am3 = absmax1.view(2, -1)
    for b0, b1, lo, hi, pad, rows in _chunks(n, blocks):
        valid = hi - lo
        gv = _blocks(flat_g, lo, hi, pad, rows, cd)
        codes = lambda flat, value: torch.nn.functional.pad(
            flat[lo:hi].long(), (0, pad), value = value
        ).view(rows)
        q1, q2, q3 = codes(flat_1, 128), codes(flat_2, 0), codes(flat_3, 128)
        finite = torch.isfinite(gv)
        gv = gv * gnorm_scale
        s2 = code2[q2] * absmax2[b0:b1, None].to(cd)
        s2 = s2 * beta2 + (1.0 - beta2) * gv * gv
        s1 = code1[q1] * am1[b0:b1, None].to(cd)
        s1 = s1 * beta1 + (1.0 - beta1) * gv
        s3 = code1[q3] * am3[b0:b1, None].to(cd)
        s3 = s3 * beta3 + (1.0 - beta3) * gv
        s1, s2, s3 = (torch.where(finite, s, 0.0) for s in (s1, s2, s3))
        new1, new2, new3 = _absmax(s1), _absmax(s2), _absmax(s3)
        am1[b0:b1] = new1.to(absmax1.dtype)
        absmax2[b0:b1] = new2.to(absmax2.dtype)
        am3[b0:b1] = new3.to(absmax1.dtype)
        pv = flat_p[lo:hi]
        cut = lambda s: s.reshape(-1)[:valid]
        stepped = _ademamix_p(
            pv, cut(s1), cut(s2), cut(s3), c1, c2, lr, alpha, eps, weight_decay, has_decay, p.dtype
        )
        pv.copy_(torch.where(cut(finite), stepped, pv))
        flat_1[lo:hi] = cut(_signed_codes(code1, s1, new1)).to(torch.uint8)
        flat_2[lo:hi] = cut(quantize_2d_torch(code2, s2 / new2[:, None], False)).to(torch.uint8)
        flat_3[lo:hi] = cut(_signed_codes(code1, s3, new3)).to(torch.uint8)


@torch.no_grad()
def ademamix_32bit_torch(
    p,
    g,
    state1,
    state2,
    step,
    lr,
    beta1,
    beta2,
    beta3,
    alpha,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes optimizer_update_32bit("ademamix", ...) in place; state1 [2, *shape] (m1, m2)."""
    if p.numel() == 0:
        return
    cd = compute_dtype
    has_decay = float(weight_decay) > 0.0
    c1, c2 = _corrections(step, beta1, beta2, cd, p.device)
    lr, beta1, beta2, beta3, alpha, weight_decay = _consts(
        cd, p.device, lr, beta1, beta2, beta3, alpha, weight_decay
    )
    eps = torch.as_tensor(eps, dtype = torch.float32).to(cd)
    gv = (g.to(cd) * gnorm_scale).to(g.dtype).to(cd).reshape(-1)
    m1, m2 = state1.view(2, -1)
    s1 = m1.to(cd) * beta1 + (1.0 - beta1) * gv
    s3 = m2.to(cd) * beta3 + (1.0 - beta3) * gv
    s2 = state2.view(-1).to(cd) * beta2 + (1.0 - beta2) * gv * gv
    stepped = _ademamix_p(
        p.view(-1), s1, s2, s3, c1, c2, lr, alpha, eps, weight_decay, has_decay, p.dtype
    )
    p.view(-1).copy_(stepped)
    m1.copy_(s1)
    m2.copy_(s3)
    state2.view(-1).copy_(s2)
