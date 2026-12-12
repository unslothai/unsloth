# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""First-order entropy backward of the vocab-parallel softmax stats: bitwise equal to the
out-of-place formula, close to a dense fp64 oracle, and at most two private tiles of scratch."""

import os
import sys
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402


class _Ctx:
    needs_input_grad = (True, False, False, False, False, False)

    def __init__(self, saved):
        self.saved_tensors = saved


def _reference_backward(z, m, log_s, entropy, logp, local_target, owned, grad_logp, grad_entropy):
    """The out-of-place first-order formula this backward used before the scratch reuse."""
    log_p = (z - m.unsqueeze(-1)) - log_s.unsqueeze(-1)
    p = torch.exp(log_p)
    index = local_target.unsqueeze(-1)
    grad = torch.zeros_like(z)
    target_grad = torch.zeros_like(logp)
    if grad_logp is not None:
        grad = grad - p * grad_logp.unsqueeze(-1)
        target_grad = target_grad + grad_logp * -torch.expm1(logp)
    if grad_entropy is not None:
        plogp = torch.where(p > 0, p * (log_p + entropy.unsqueeze(-1)), 0.0)
        grad = grad - plogp * grad_entropy.unsqueeze(-1)
        p_t = torch.exp(logp)
        target_grad = target_grad - grad_entropy * torch.where(p_t > 0, p_t * (logp + entropy), 0.0)
    kept = grad.gather(-1, index).squeeze(-1)
    grad.scatter_(-1, index, torch.where(owned, target_grad, kept).unsqueeze(-1))
    idle = (grad_entropy == 0) if grad_logp is None else (grad_logp == 0)
    if grad_logp is not None and grad_entropy is not None:
        idle = idle & (grad_entropy == 0)
    grad.masked_fill_(idle.unsqueeze(-1), 0.0)
    return grad


def _saved(
    z,
    target,
    lo = 0,
    vocab = None,
):
    """Single-shard stats as forward saves them; lo / vocab place the tile inside a larger vocab."""
    width = z.shape[-1]
    vocab = vocab or width
    raw = target - lo
    owned = (raw >= 0) & (raw < width)
    local = torch.where(owned, raw, 0)
    zd = z.double()
    full = torch.cat(
        [
            torch.full((z.shape[0], lo), -30.0, dtype = zd.dtype),
            zd,
            torch.full((z.shape[0], vocab - lo - width), -30.0, dtype = zd.dtype),
        ],
        -1,
    )
    gmax = full.amax(-1)
    m = torch.where(torch.isfinite(gmax), gmax, torch.zeros_like(gmax))
    lse = (full - m.unsqueeze(-1)).logsumexp(-1)
    lp = full.log_softmax(-1)
    ent = -torch.where(lp.exp() > 0, lp.exp() * lp, 0.0).sum(-1)
    logp = lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    f = lambda t: t.float()
    return (z, f(m), f(lse), f(ent), f(logp), local, owned)


def _cases():
    g = torch.Generator().manual_seed(1234)
    for scale in (0.0, 1.0, 20.0, 100.0):
        for width in (1, 31, 256):
            z = torch.randn(23, width, generator = g) * scale
            target = torch.randint(0, width, (23,), generator = g)
            if width > 1:
                z[2, 0] = z[2, -1] = 150.0  # tie
                z[3, : width // 2] = float("-inf")  # underflow to p == 0
                target[3] = width - 1
            yield z, target


def _grads(n, seed):
    g = torch.Generator().manual_seed(seed)
    gl, ge = torch.randn(n, generator = g), torch.randn(n, generator = g)
    gl[::5], ge[::7] = 0.0, 0.0
    ge[::5] = 0.0  # fully idle rows
    return gl, ge


def _backward(saved, gl, ge):
    with torch.no_grad():
        return tpn._VocabParallelSoftmaxStats.backward(_Ctx(saved), gl, ge)[0]


def test_first_order_entropy_backward_bitwise_matches_out_of_place():
    count = 0
    for z, target in _cases():
        saved = _saved(z, target)
        gl, ge = _grads(z.shape[0], count)
        for grad_logp in (gl, None):
            before = z.clone()
            got = _backward(saved, grad_logp, ge)
            ref = _reference_backward(*saved, grad_logp, ge)
            assert torch.equal(got.view(torch.int32), ref.view(torch.int32)), (
                count,
                grad_logp is None,
            )
            assert torch.equal(
                z.view(torch.int32), before.view(torch.int32)
            ), "saved logits changed"
            count += 1
    assert count == 24


def test_masked_nonfinite_rows_stay_zero():
    z = torch.randn(9, 40)
    target = torch.randint(0, 40, (9,))
    saved = list(_saved(z, target))
    z = z.clone()
    z[4] = float("nan")
    saved[0] = z
    saved[3] = saved[3].clone()
    saved[3][4] = float("nan")
    gl, ge = torch.randn(9), torch.randn(9)
    gl[4] = ge[4] = 0.0
    for grad_logp in (gl, None):
        got = _backward(tuple(saved), grad_logp, ge)
        ref = _reference_backward(*saved, grad_logp, ge)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(got[4], torch.zeros(40)) and torch.isfinite(got).all()


def test_first_order_entropy_backward_matches_fp64_oracle():
    g = torch.Generator().manual_seed(7)
    vocab, width, lo = 96, 48, 48
    worst = 0.0
    for scale in (1.0, 10.0):
        full = torch.randn(17, vocab, generator = g) * scale
        target = torch.randint(0, vocab, (17,), generator = g)
        a = full.double().requires_grad_()
        lp = a.log_softmax(-1)
        ent = -(lp.exp() * lp).sum(-1)
        tgt = lp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
        gl, ge = torch.randn(17, generator = g), torch.randn(17, generator = g)
        oracle = torch.autograd.grad((tgt, ent), a, (gl.double(), ge.double()))[0][
            :, lo : lo + width
        ]
        z = full[:, lo : lo + width].contiguous()
        dz = full.double()
        gmax = dz.amax(-1)
        lse = (dz - gmax.unsqueeze(-1)).logsumexp(-1)
        raw = target - lo
        owned = (raw >= 0) & (raw < width)
        saved = (
            z,
            gmax.float(),
            lse.float(),
            ent.detach().float(),
            tgt.detach().float(),
            torch.where(owned, raw, 0),
            owned,
        )
        got = _backward(saved, gl, ge)
        worst = max(worst, (got.double() - oracle).abs().max().item())
        torch.testing.assert_close(got.double(), oracle, rtol = 5e-5, atol = 5e-6)
    assert worst < 5e-6


class _LiveBytes(TorchDispatchMode):
    """Peak bytes of storages created by operators (inputs excluded)."""

    def __init__(self, inputs):
        super().__init__()
        self.inputs = {t.untyped_storage()._cdata for t in inputs if torch.is_tensor(t)}
        self.live = {}
        self.peak = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            if torch.is_tensor(t):
                s = t.untyped_storage()
                if s._cdata not in self.inputs:
                    self.live[s._cdata] = (weakref.ref(s), s.nbytes())
        self.peak = max(self.peak, sum(n for r, n in self.live.values() if r() is not None))
        return out


@pytest.mark.parametrize("joint", [True, False])
def test_first_order_entropy_backward_scratch_is_two_tiles(joint):
    z = torch.randn(64, 1024)
    target = torch.randint(0, 1024, (64,))
    saved = _saved(z, target)
    gl, ge = _grads(64, 3)
    grad_logp = gl if joint else None
    with torch.no_grad(), _LiveBytes([*saved, gl, ge]) as probe:
        out = tpn._VocabParallelSoftmaxStats.backward(_Ctx(saved), grad_logp, ge)[0]
    tile = z.nbytes
    # Two [rows, width] fp32 tiles plus a bool mask; the out-of-place form held ~6 tiles.
    assert probe.peak < 3 * tile, probe.peak / tile
    del out
