# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The fused steps on the residual streams against the module's own code and a float64 reference."""

import types

import pytest
import torch
import torch.utils.checkpoint
from real_accelerator import has_real_cuda

from unsloth.models.deepseek_v41 import _fused_streams as fused
from unsloth.models.deepseek_v41 import modeling
from unsloth.models.deepseek_v41.configuration import DeepseekV41TextConfig

HIDDEN, STREAMS = 96, 4


@pytest.fixture
def on(monkeypatch):
    """Fused on this device too, with a clean state."""
    monkeypatch.setitem(fused._STATE, "failed", False)
    monkeypatch.setitem(fused._STATE, "calls", 0)
    monkeypatch.setattr(fused, "_fits", lambda hc, x: not fused._STATE["failed"])
    return fused._STATE


def _connection(seed = 0):
    config = DeepseekV41TextConfig(hidden_size = HIDDEN, num_hidden_layers = 1, hc_mult = STREAMS)
    hc = modeling.DeepseekV41HyperConnection(config)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        hc.fn.copy_(torch.randn(hc.fn.shape, generator = generator) * 0.05)
        hc.base.copy_(torch.randn(hc.base.shape, generator = generator))
        hc.scale.copy_(torch.rand(3, generator = generator) + 0.5)
    return hc.requires_grad_(False)


def _inputs(
    rows,
    scale,
    batch = 2,
    dtype = torch.bfloat16,
):
    generator = torch.Generator().manual_seed(rows)
    x = (torch.randn(batch, rows, STREAMS, HIDDEN, generator = generator) * scale).to(dtype)
    h = (torch.randn(batch, rows, HIDDEN, generator = generator) * scale).to(dtype)
    pre = torch.rand(batch, rows, STREAMS, generator = generator)
    grads = [torch.randn(shape, generator = generator) for shape in ((batch, rows, HIDDEN), x.shape)]
    return x, h, pre, grads


def _step(hc, x, h, pre, grads):
    """One sublayer's stream steps: (read, write, gradients of x, h and pre)."""
    x, h, pre = (t.detach().clone().requires_grad_() for t in (x, h, pre))
    (_, post, comb), read, write = modeling._mixing(hc, x, False)
    out = [read(x, pre), write(h, x, post, comb)]
    torch.autograd.backward(out, [g.to(o.dtype) for g, o in zip(grads, out)])
    return [t.detach() for t in out] + [x.grad, h.grad, pre.grad]


def _reference(hc, x, h, pre, grads):
    """The same formulas in float64."""
    x, h, pre = (t.detach().double().requires_grad_() for t in (x, h, pre))
    flat = x.flatten(2)
    mixes = (
        flat @ hc.fn.double().t() * torch.rsqrt(flat.square().mean(-1, keepdim = True) + hc.norm_eps)
    )
    _, post, comb = fused._mix(
        mixes, hc.scale.double(), hc.base.double(), hc.sinkhorn_iters, hc.hc_eps, hc.hc_mult
    )
    out = [
        (pre.unsqueeze(-1) * x).sum(2),
        post.unsqueeze(-1) * h.unsqueeze(-2) + torch.einsum("bsij,bsid->bsjd", comb, x),
    ]
    torch.autograd.backward(out, [g.double() for g in grads])
    return [t.detach() for t in out] + [x.grad, h.grad, pre.grad]


def _error(got, want):
    return float((got.double() - want).norm() / want.norm())


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("rows", [7, 40])
def test_no_larger_error_than_the_separate_steps(on, monkeypatch, rows, scale):
    hc, inputs = _connection(), _inputs(rows, scale)
    got = _step(hc, *inputs)
    assert on["calls"] == 3 and not on["failed"]
    monkeypatch.setattr(fused, "_fits", lambda hc, x: False)
    before, want = _step(hc, *inputs), _reference(hc, *inputs)
    assert on["calls"] == 3
    for name, a, b, c in zip(("read", "write", "x", "h", "pre"), got, before, want):
        assert a.dtype == b.dtype and a.isfinite().all(), name
        assert _error(a, c) <= _error(b, c) * 1.02 + 1e-6, (name, _error(a, c), _error(b, c))


def test_new_lengths_do_not_compile_again(on):
    hc = _connection()
    for rows in (9, 12):
        _step(hc, *_inputs(rows, 1.0))
    with torch.compiler.set_stance("fail_on_recompile"):
        for rows in (13, 31, 57):
            _step(hc, *_inputs(rows, 1.0))
    assert not on["failed"]


def test_every_card_gets_its_own_code():
    one, two = (fused._compiled(fused._read, torch.device("cuda", i)) for i in range(2))
    assert one is not two
    assert one is fused._compiled(fused._read, torch.device("cuda", 0))


def test_a_failure_leaves_the_steps_to_the_module(on, monkeypatch, capsys):
    hc, inputs = _connection(), _inputs(8, 1.0)

    def broken(function, device):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(fused, "_compiled", broken)
    got = [_step(hc, *inputs) for _ in range(2)]
    assert on["failed"] and on["calls"] == 0
    assert capsys.readouterr().out.count("no compiler here") == 1
    monkeypatch.setattr(fused, "_fits", lambda hc, x: False)
    want = _step(hc, *inputs)
    assert all(torch.equal(a, b) for step in got for a, b in zip(step, want))


@pytest.mark.parametrize("last", ["read", "write"])
def test_gradient_checkpointing(on, last):
    """The recomputation ends inside a compiled function, by an exception that is no failure."""
    hc, (x, h, pre, grads) = _connection(), _inputs(8, 1.0)

    def sublayer(x, h, pre):
        (_, post, comb), read, write = modeling._mixing(hc, x, False)
        return write(h, x, post, comb) if last == "write" else read(x, pre) * comb.mean()

    def run(checkpointed):
        leaves = [t.detach().clone().requires_grad_() for t in (x, h, pre)]
        if checkpointed:
            out = torch.utils.checkpoint.checkpoint(sublayer, *leaves, use_reentrant = False)
        else:
            out = sublayer(*leaves)
        out.float().square().sum().backward()
        return [out.detach()] + [t.grad for t in leaves if t.grad is not None]

    assert all(torch.equal(a, b) for a, b in zip(run(True), run(False), strict = True))
    assert not on["failed"]


def test_out_of_memory_is_not_swallowed(on, monkeypatch):
    def full(function, device):
        raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(fused, "_compiled", full)
    with pytest.raises(torch.OutOfMemoryError):
        _step(_connection(), *_inputs(8, 1.0))
    assert not on["failed"]


def test_when_it_is_used(monkeypatch):
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising = False)
    monkeypatch.delenv("UNSLOTH_DSV41_FUSED_STREAMS", raising = False)
    monkeypatch.setitem(fused._STATE, "failed", False)
    monkeypatch.setitem(fused._STATE, "pays", True)
    monkeypatch.setattr(torch.version, "hip", None)
    card = torch.device("cuda", 0)

    def fits(
        training = True,
        dtype = torch.bfloat16,
        weight = card,
        trains = False,
        is_cuda = True,
    ):
        x = types.SimpleNamespace(is_cuda = is_cuda, dtype = dtype, device = card)
        fn = types.SimpleNamespace(device = weight, requires_grad = trains)
        return fused._fits(types.SimpleNamespace(training = training, fn = fn), x)

    assert fits() and fits(dtype = torch.float16)
    assert not fits(training = False)
    assert not fits(dtype = torch.float32)
    assert not fits(weight = torch.device("cpu"))
    assert not fits(trains = True)
    assert not fits(is_cuda = False)
    for name, value in (("UNSLOTH_DSV41_FUSED_STREAMS", "0"), ("TORCHDYNAMO_DISABLE", "1")):
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            assert not fits()
    monkeypatch.setitem(fused._STATE, "pays", False)
    assert not fits()
    monkeypatch.setenv("UNSLOTH_DSV41_FUSED_STREAMS", "1")
    assert fits()


class _Trainer:
    def __init__(
        self,
        steps,
        accumulation = 1,
    ):
        self.state = types.SimpleNamespace(max_steps = steps, global_step = 0)
        self.args = types.SimpleNamespace(gradient_accumulation_steps = accumulation)


@pytest.mark.parametrize(
    "steps,accumulation,tokens,pays",
    [
        (20, 1, 2048, False),
        (60, 1, 2048, True),
        (60, 4, 1024, True),
        (60, 1, 512, False),
        (2000, 1, 512, True),
    ],
)
def test_a_short_run_does_not_compile(monkeypatch, steps, accumulation, tokens, pays):
    for name, value in dict(pays = False, step = None, gains = []).items():
        monkeypatch.setitem(fused._STATE, name, value)
    trainer = _Trainer(steps, accumulation)
    model, x = types.SimpleNamespace(training = True), torch.zeros(1, tokens, 1, device = "meta")
    monkeypatch.setattr(fused, "active_trainer", lambda: None)
    fused.weigh_run(model, range(40), x)
    assert not fused._STATE["pays"], "the length of an own loop is not known"
    monkeypatch.setattr(fused, "active_trainer", lambda: trainer)
    fused.weigh_run(types.SimpleNamespace(training = False), range(40), x)
    assert not fused._STATE["pays"]
    fused.weigh_run(model, range(40), x)
    assert fused._STATE["pays"] == pays


def test_the_code_changes_only_between_two_steps(monkeypatch):
    for name, value in dict(pays = False, step = None, gains = []).items():
        monkeypatch.setitem(fused._STATE, name, value)
    trainer = _Trainer(200)
    monkeypatch.setattr(fused, "active_trainer", lambda: trainer)
    model = types.SimpleNamespace(training = True)
    short, long = (torch.zeros(1, n, 1, device = "meta") for n in (64, 2048))
    fused.weigh_run(model, range(40), short)
    fused.weigh_run(model, range(40), long)
    assert not fused._STATE["pays"], "the first forward of the step has not had its backward yet"
    trainer.state.global_step = 1
    fused.weigh_run(model, range(40), long)
    assert fused._STATE["pays"]


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA card")
def test_on_a_card(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DSV41_FUSED_STREAMS", "1")
    fused._STATE.update(failed = False, calls = 0)
    hc = _connection().cuda().train()
    x, h, pre, grads = _inputs(300, 1.0)
    inputs = x.cuda(), h.cuda(), pre.cuda(), [g.cuda() for g in grads]
    got = _step(hc, *inputs)
    assert not fused._STATE["failed"] and fused._STATE["calls"] == 3
    before, want = _step(hc.eval(), *inputs), _reference(hc, *inputs)
    assert fused._STATE["calls"] == 3
    for a, b, c in zip(got, before, want):
        assert _error(a, c) <= _error(b, c) * 1.02 + 1e-6
