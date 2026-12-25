# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""SGD (momentum), RMSprop, Adagrad, LARS and LAMB in plain torch (CPU, or no Triton): IEEE float32, so the last bit
can differ from bitsandbytes. Its CPU and CUDA kernels differ in two details, followed per device: CPU LARS counts this
step's weight decay in the update norm, and only CUDA rounds a decayed float16 gradient (32-bit state)."""

import torch

from ._adam_torch import (
    _MANY,
    _side_by_side,
    adam_8bit_blockwise_torch,
    adam_32bit_torch,
    decay_first,
)
from ._lion_ademamix_torch import _absmax, _blocks, _chunks, _consts, _signed_codes

__all__ = ["one_state_torch", "one_state_many_torch", "lamb_torch"]


def _moment(name, s, g, beta1, step):
    if name == "rmsprop":
        return s * beta1 + (1.0 - beta1) * (g * g)
    if name == "adagrad":
        return s + g * g
    return g if step == 1 else s * beta1 + g


def _trust_scale(p, unorm_vec, squared, max_unorm):
    # an all zero weight steps unscaled, as in unsloth/kernels/one_state_lamb_8bit.py
    unorm_vec.copy_(squared.reshape(1))
    norm = torch.linalg.vector_norm(p, dtype = torch.float32)
    update = torch.sqrt(unorm_vec[0])
    limit = norm * max_unorm
    return torch.where((update > limit) & (norm > 0), limit / update, 1.0)


@torch.no_grad()
def one_state_torch(
    name,
    p,
    g,
    state,
    step,
    lr,
    beta1,
    beta2,  # unused, as in bitsandbytes
    eps,
    weight_decay,
    max_unorm = 0.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes' "momentum" / "rmsprop" / "adagrad" / "lars" update in place, on an Optimizer1State state dict."""
    n = p.numel()
    if n == 0:
        return
    cd, dev = compute_dtype, p.device
    eight = state["state1"].dtype == torch.uint8
    cuda = dev.type != "cpu"
    decays = float(weight_decay) > 0.0
    lr, beta1, eps, wd = _consts(cd, dev, lr, beta1, eps, weight_decay)
    flat_p, flat_g, flat_s = p.view(-1), g.reshape(-1), state["state1"].view(-1)
    blocks = -(n // -256)
    if eight:
        code, absmax = state["qmap1"].to(device = dev, dtype = cd), state["absmax1"]
    round_g = cuda and not eight and p.dtype == torch.float16

    def moment(b0, b1, lo, hi, pad, rows, decays):
        gv = _blocks(flat_g, lo, hi, pad, rows, cd)
        if decays:
            gv = gv + _blocks(flat_p, lo, hi, pad, rows, cd) * wd
            if round_g:
                gv = gv.to(p.dtype).to(cd)
        if eight:  # padding as bitsandbytes' block loads: code 128
            codes = torch.nn.functional.pad(flat_s[lo:hi].long(), (0, pad), value = 128).view(rows)
            old = code[codes] * absmax[b0:b1, None].to(cd)
        else:
            old = _blocks(flat_s, lo, hi, pad, rows, cd)
        return gv, _moment(name, old, gv, beta1, step)

    scale = 1.0
    if max_unorm > 0.0:
        total = torch.zeros((), dtype = torch.float64, device = dev)
        for chunk in _chunks(n, blocks):
            _, s1 = moment(*chunk, decays and not cuda)
            valid = s1.reshape(-1)[: chunk[3] - chunk[2]]
            total += torch.linalg.vector_norm(valid, dtype = torch.float64).square()
        scale = _trust_scale(p, state["unorm_vec"], total, max_unorm).to(cd)
    for chunk in _chunks(n, blocks):
        b0, b1, lo, hi = chunk[:4]
        gv, s1 = moment(*chunk, decays)
        x = s1 if name in ("momentum", "lars") else gv / (torch.sqrt(s1) + eps)
        pv = flat_p[lo:hi]
        pv.copy_((pv.to(cd) - scale * (lr * x).reshape(-1)[: hi - lo]).to(p.dtype))
        if eight:
            new = _absmax(s1)
            absmax[b0:b1] = new.to(absmax.dtype)
            s1 = _signed_codes(code, s1, new)
        flat_s[lo:hi] = s1.reshape(-1)[: hi - lo].to(flat_s.dtype)


@torch.no_grad()
def one_state_many_torch(name, members, step, *scalars):
    """one_state_torch for weights [(p, g, state)] of one device, dtype, state kind and hyperparameters, with the same
    bits; small ones are stepped as one, since a launch per weight and operation costs more than the maths."""
    while members:
        count = total = 0
        while count < len(members) and (not count or total + members[count][0].numel() <= _MANY):
            total += members[count][0].numel()
            count += 1
        part, members = members[:count], members[count:]
        if count == 1:
            one_state_torch(name, *part[0], step, *scalars)
            continue
        ps, gs, states = zip(*part)
        eight = states[0]["state1"].dtype == torch.uint8
        pads = [-p.numel() % 256 if eight else 0 for p in ps]
        old = [s["state1"] for s in states]
        p, g = _side_by_side(ps, pads, 0), _side_by_side(gs, pads, 0)
        state = {"state1": _side_by_side(old, pads, 128)}
        if eight:
            absmax = [s["absmax1"] for s in states]
            state["qmap1"], state["absmax1"] = states[0]["qmap1"], torch.cat(absmax)
        one_state_torch(name, p, g, state, step, *scalars)
        sizes = [n for q, pad in zip(ps, pads) for n in (q.numel(), pad)]
        for home, new in ((ps, p), (old, state["state1"])):
            torch._foreach_copy_([t.view(-1) for t in home], new.split(sizes)[::2])
        if eight:
            torch._foreach_copy_(absmax, state["absmax1"].split([a.numel() for a in absmax]))


@torch.no_grad()
def lamb_torch(
    p,
    g,
    state,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    max_unorm = 0.0,
    compute_dtype = torch.float32,
):
    """bitsandbytes' "lamb" update (Adam with the trust scale) in place, on an Optimizer2State state dict."""
    n = p.numel()
    if n == 0:
        return
    cd, dev = compute_dtype, p.device
    keys = ("state1", "state2", "qmap1", "qmap2", "absmax1", "absmax2")
    eight = state["state1"].dtype == torch.uint8
    tensors = [state[k] for k in (keys if eight else keys[:2])]
    scale = None
    if max_unorm > 0.0:
        b1, b2, e = _consts(cd, dev, beta1, beta2, eps)
        total = torch.zeros((), dtype = torch.float64, device = dev)
        flat_g = g.reshape(-1)
        for first, last, lo, hi, _, _ in _chunks(n, -(n // -256)):
            gv = flat_g[lo:hi].to(cd)
            old = [t.view(-1)[lo:hi] for t in tensors[:2]]
            if eight:
                old = [
                    q.to(device = dev, dtype = cd)[t.long()]
                    * a[first:last].repeat_interleave(256)[: hi - lo].to(cd)
                    for t, q, a in zip(old, tensors[2:4], tensors[4:])
                ]
            s1 = (old[0].to(cd) * b1 + (1.0 - b1) * gv) / (1.0 - b1**step)
            s2 = (old[1].to(cd) * b2 + (1.0 - b2) * gv * gv) / (1.0 - b2**step)
            x = s1 / (torch.sqrt(s2) + e)
            if eight:
                x = torch.where(torch.isfinite(gv), x, 0.0)
            total += torch.linalg.vector_norm(x, dtype = torch.float64).square()
        scale = _trust_scale(p, state["unorm_vec"], total, max_unorm)
    args = (p, g, *tensors, step)
    if not eight:
        adam_32bit_torch(
            *args, lr, beta1, beta2, eps, weight_decay, compute_dtype = cd, update_scale = scale
        )
        return
    if scale is None:
        adam_8bit_blockwise_torch(*args, lr, beta1, beta2, eps, weight_decay, compute_dtype = cd)
        return
    # the scale multiplies the step, not the decay: decay the weight here
    decays, first = float(weight_decay) > 0.0, decay_first()

    def decay():
        shrunk = (p.to(cd) * (1.0 - float(lr) * float(weight_decay))).to(p.dtype)
        p.copy_(torch.where(torch.isfinite(g), shrunk, p))

    if decays and first:
        decay()
    adam_8bit_blockwise_torch(
        *args, float(lr) * scale.double(), beta1, beta2, eps, 0.0, compute_dtype = cd
    )
    if decays and not first:
        decay()
