# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes' Adam / AdamW updates in plain torch (CPU tensors, GPUs without Triton, a failed
Triton launch). Same algorithm and state layout as the Triton kernels in
unsloth/kernels/adam8bit_blockwise.py, with IEEE float32 ops instead of bitsandbytes' fast-math
ones, so a value can differ from bitsandbytes in the last bit (and a code sitting on a midpoint
by one step). `compute_dtype=torch.float64` evaluates the same update in float64 (the oracle the
tests compare both against). Decoupled weight decay applies before the step unless
UNSLOTH_BNB_DECAY_AFTER_STEP=1 (bitsandbytes <= 0.50's order), as in the Triton kernels."""

import os

import torch

__all__ = [
    "adam_8bit_blockwise_torch",
    "adam_8bit_many_torch",
    "adam_32bit_torch",
    "quantize_2d_torch",
]

BLOCKSIZE = 256
# Blocks per chunk, bounding the float temporaries on large weights.
_CHUNK_BLOCKS = 1 << 14
# Weights stepped as one, up to this many elements: a launch per weight and operation costs more than the maths.
_MANY = 1 << 20


def _scalars(step, lr, beta1, beta2, weight_decay, dtype, device):
    t = lambda x: torch.as_tensor(x, dtype = dtype, device = device)
    step = t(step.item() if torch.is_tensor(step) else step)
    lr = t(lr.item() if torch.is_tensor(lr) else lr)
    beta1, beta2 = t(beta1), t(beta2)
    correction1 = 1.0 - beta1**step
    correction2 = torch.sqrt(1.0 - beta2**step)
    step_size = (-lr * correction2) / correction1
    decay = 1.0 - lr * t(weight_decay)
    return beta1, beta2, correction2, step_size, decay


def _boundaries(code, signed):
    """x takes the code number of boundaries below it. They are the midpoints of bitsandbytes' search, which ends
    on an even code and moves off it only strictly past a midpoint: an exact midpoint goes to the even code."""
    upper = torch.cat((code[1:-1], code.new_ones(1)))  # its search starts with 1.0 as the upper end
    middle = (code[:-1] + upper) * 0.5
    below = torch.nextafter(middle, middle.new_full((), -float("inf")))
    odd = torch.arange(middle.numel(), device = code.device) % 2 == 1
    return torch.where(odd, below, middle)


def quantize_2d_torch(code, x, signed):
    """bitsandbytes' quantize_2D: the nearer of the sorted 256-entry code by midpoint. Returns int64 codes."""
    q = torch.bucketize(x.contiguous(), _boundaries(code, signed))
    return q.masked_fill_(torch.isnan(x), 0)


def decay_first():
    return os.environ.get("UNSLOTH_BNB_DECAY_AFTER_STEP", "0").strip() != "1"


def _step_p(
    p,
    s1,
    s2,
    correction2,
    step_size,
    decay,
    eps,
    has_decay,
    dtype,
    decay_before = None,
):
    first = has_decay and (decay_first() if decay_before is None else bool(decay_before))
    base = p.to(s1.dtype)
    if first:
        base = (base * decay).to(dtype).to(s1.dtype)
    stepped = (base + step_size * (s1 / (torch.sqrt(s2) + correction2 * eps))).to(dtype)
    if has_decay and not first:
        stepped = (stepped.to(s1.dtype) * decay).to(dtype)
    return stepped


@torch.no_grad()
def adam_8bit_blockwise_torch(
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
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
    v_floor = False,
    decay_before = None,
):
    """bitsandbytes optimizer_update_8bit_blockwise("adam", ...) in place. v_floor: a positive second
    moment keeps a nonzero code, as the Triton kernels' V_FLOOR (8-bit embedding state)."""
    n = p.numel()
    if n == 0:
        return
    cd, dev = compute_dtype, p.device
    beta1, beta2, correction2, step_size, decay = _scalars(
        step, lr, beta1, beta2, weight_decay, cd, dev
    )
    eps = torch.as_tensor(eps, dtype = torch.float32).to(cd)
    has_decay = float(weight_decay) > 0.0
    code1 = qmap1.to(device = dev, dtype = cd)
    code2 = qmap2.to(device = dev, dtype = cd)
    flat_p, flat_g = p.view(-1), g.reshape(-1)
    flat_1, flat_2 = state1.view(-1), state2.view(-1)
    blocks = absmax1.numel()
    for b0 in range(0, blocks, _CHUNK_BLOCKS):
        b1 = min(blocks, b0 + _CHUNK_BLOCKS)
        lo, hi = b0 * BLOCKSIZE, min(n, b1 * BLOCKSIZE)
        pad = (b1 - b0) * BLOCKSIZE - (hi - lo)
        rows = (b1 - b0, BLOCKSIZE)
        # Padding as bitsandbytes' block loads: gradient 0, codes 128 / 0.
        gv = torch.nn.functional.pad(flat_g[lo:hi].to(cd), (0, pad)).view(rows)
        c1 = torch.nn.functional.pad(flat_1[lo:hi].long(), (0, pad), value = 128).view(rows)
        c2 = torch.nn.functional.pad(flat_2[lo:hi].long(), (0, pad), value = 0).view(rows)
        finite = torch.isfinite(gv)
        gv = gv * gnorm_scale
        s2 = code2[c2] * absmax2[b0:b1, None].to(cd)
        s2 = s2 * beta2 + (1.0 - beta2) * gv * gv
        s1 = code1[c1] * absmax1[b0:b1, None].to(cd)
        s1 = s1 * beta1 + (1.0 - beta1) * gv
        s1 = torch.where(finite, s1, 0.0)
        s2 = torch.where(finite, s2, 0.0)
        new1 = s1.abs().amax(1)
        new2 = s2.abs().amax(1)
        absmax1[b0:b1] = new1.to(absmax1.dtype)
        absmax2[b0:b1] = new2.to(absmax2.dtype)
        pv = flat_p[lo:hi]
        valid = hi - lo
        stepped = _step_p(
            pv,
            s1.reshape(-1)[:valid],
            s2.reshape(-1)[:valid],
            correction2,
            step_size,
            decay,
            eps,
            has_decay,
            p.dtype,
            decay_before,
        )
        pv.copy_(torch.where(finite.reshape(-1)[:valid], stepped, pv))
        q1 = quantize_2d_torch(code1, s1 / new1[:, None], True)
        # Keep the first moment's sign: one code step towards it.
        flip = torch.signbit(code1[q1]) != torch.signbit(s1)
        if v_floor:
            flip = flip & (s1 != 0)
        q1 = torch.where(flip, torch.where(s1 > 0, q1 + 1, q1 - 1), q1) & 255
        q2 = quantize_2d_torch(code2, s2 / new2[:, None], False)
        if v_floor:
            q2 = torch.where((s2 > 0) & (q2 == 0), 1, q2)
        flat_1[lo:hi] = q1.reshape(-1)[:valid].to(torch.uint8)
        flat_2[lo:hi] = q2.reshape(-1)[:valid].to(torch.uint8)


def _side_by_side(tensors, pads, value):
    """One flat copy, every tensor padded to whole blocks as adam_8bit_blockwise_torch pads one."""
    first = tensors[0]
    fill = first.new_full((BLOCKSIZE,), value)
    parts = []
    for t, pad in zip(tensors, pads):
        parts.append(t.reshape(-1))
        if pad:
            parts.append(fill[:pad])
    return torch.cat(parts)


@torch.no_grad()
def adam_8bit_many_torch(
    members,
    *scalars,
    v_floor = False,
):
    """adam_8bit_blockwise_torch for many small weights of one device, dtype, code and hyperparameters, with the same
    bits. members: (p, g, state1, state2, qmap1, qmap2, absmax1, absmax2); scalars: step ... weight_decay."""
    while members:
        count = total = 0
        while count < len(members) and (not count or total + members[count][0].numel() <= _MANY):
            total += members[count][0].numel()
            count += 1
        part, members = members[:count], members[count:]
        if count == 1:
            adam_8bit_blockwise_torch(*part[0], *scalars, v_floor = v_floor)
            continue
        p, g, state1, state2, qmap1, qmap2, absmax1, absmax2 = zip(*part)
        pads = [-t.numel() % BLOCKSIZE for t in p]
        flat = [
            _side_by_side(p, pads, 0),
            _side_by_side(g, pads, 0),
            _side_by_side(state1, pads, 128),
            _side_by_side(state2, pads, 0),
        ]
        absmaxes = [torch.cat([a.reshape(-1) for a in absmax]) for absmax in (absmax1, absmax2)]
        adam_8bit_blockwise_torch(*flat, qmap1[0], qmap2[0], *absmaxes, *scalars, v_floor = v_floor)
        sizes = [n for t, pad in zip(p, pads) for n in ((t.numel(), pad) if pad else (t.numel(),))]
        keep = [k for pad in pads for k in ((True, False) if pad else (True,))]
        for home, new in ((p, flat[0]), (state1, flat[2]), (state2, flat[3])):
            new = [t for t, k in zip(new.split(sizes), keep) if k]
            torch._foreach_copy_([t.view(-1) for t in home], new)
        blocks = [a.numel() for a in absmax1]
        for home, new in ((absmax1, absmaxes[0]), (absmax2, absmaxes[1])):
            torch._foreach_copy_([t.view(-1) for t in home], new.split(blocks))


@torch.no_grad()
def adam_32bit_torch(
    p,
    g,
    state1,
    state2,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    compute_dtype = torch.float32,
    update_scale = None,
    round_g = False,
    decay_before = None,
):
    """bitsandbytes optimizer_update_32bit("adam", ...) in place (no skip_zeros). update_scale: a 0-d
    tensor multiplying the step size; round_g rounds the scaled gradient to its dtype (bnb 32-bit kernel)."""
    if p.numel() == 0:
        return
    cd = compute_dtype
    beta1, beta2, correction2, step_size, decay = _scalars(
        step, lr, beta1, beta2, weight_decay, cd, p.device
    )
    if update_scale is not None:
        step_size = update_scale.to(cd) * step_size
    eps = torch.as_tensor(eps, dtype = torch.float32).to(cd)
    gv = g.to(cd) * gnorm_scale
    if round_g:
        gv = gv.to(g.dtype).to(cd)
    s1 = state1.to(cd) * beta1 + (1.0 - beta1) * gv
    s2 = state2.to(cd) * beta2 + (1.0 - beta2) * (gv * gv)
    p.copy_(
        _step_p(
            p,
            s1,
            s2,
            correction2,
            step_size,
            decay,
            eps,
            float(weight_decay) > 0.0,
            p.dtype,
            decay_before,
        )  # fmt: skip
    )
    state1.copy_(s1)
    state2.copy_(s2)
