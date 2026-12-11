# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/optimizers/torchao_fast_4bit.py on a GPU: torchao AdamW4bit stepped by the Triton launches against
torchao's own compiled step from the same start (4-bit and small unquantized weights, two param groups, an lr
change), the kernel against the torch reference, engagement counts, the kill switch, and checkpoints moving
between the two steps."""

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao.optim")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason = "needs an NVIDIA GPU"
)

SHAPES = [(256, 64), (128, 384), (1 << 16,), (1000,), (48, 128), (300,)]


def _modules():
    from unsloth.optimizers import torchao_chunked_step as chunked
    from unsloth.optimizers import torchao_fast_4bit as fast
    return chunked, fast


def _train(
    dtype,
    hook,
    steps = 30,
    start = 0,
    state = None,
    sr = False,
):
    from torchao.optim import AdamW4bit

    chunked, fast = _modules()
    g0 = torch.Generator().manual_seed(0)
    ps = [
        torch.nn.Parameter((torch.randn(s, generator = g0) * 0.05).to("cuda", dtype)) for s in SHAPES
    ]
    opt = AdamW4bit(
        [{"params": ps[:2], "weight_decay": 0.1}, {"params": ps[2:], "lr": 3e-3}],
        lr = 1e-3,
        weight_decay = 0.01,
        bf16_stochastic_round = sr,
    )
    chunked.chunk_torchao_low_bit_step(opt)
    if hook:
        assert fast.fast_torchao_4bit_step(opt)
    if state is not None:
        weights, opt_state = state
        with torch.no_grad():
            for p, w in zip(ps, weights):
                p.copy_(w)
        opt.load_state_dict(opt_state)
    for s in range(start, start + steps):
        gg = torch.Generator().manual_seed(100 + s)
        for p in ps:
            p.grad = (torch.randn(p.shape, generator = gg) * 10.0 ** (-(s % 3))).to("cuda", dtype)
        if s == 15:
            for group in opt.param_groups:
                group["lr"].fill_(float(group["lr"]) * 0.5)
        opt.step()
    torch.cuda.synchronize()
    return ps, opt


def _dtypes():
    out = [torch.float32]
    # collected on CPU-only hosts too, where the capability query raises
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        out.append(torch.bfloat16)
    return out


@pytest.mark.parametrize("dtype", _dtypes())
def test_matches_torchao_step(monkeypatch, dtype):
    monkeypatch.setenv("UNSLOTH_TORCHAO_FAST_4BIT", "1")
    _, fast = _modules()
    before = fast.STATS["fast_steps"]
    ref, ref_opt = _train(dtype, hook = False)
    out, opt = _train(dtype, hook = True)
    assert fast.STATS["fast_steps"] == before + 30
    assert fast.STATS["fast_weights"] == len(SHAPES)
    tol = 1e-6 if dtype is torch.float32 else 2**-6
    for a, b in zip(ref, out):
        assert (a.float() - b.float()).abs().max().item() <= tol * max(
            1.0, a.float().abs().max().item()
        )
        sa, sb = ref_opt.state[a], opt.state[b]
        assert float(sa["step"]) == float(sb["step"]) == 30.0
        if type(sa["exp_avg"]).__name__ == "OptimState4bit":
            for k in ("exp_avg", "exp_avg_sq"):
                assert (sa[k].codes != sb[k].codes).float().mean().item() <= 1e-3
                torch.testing.assert_close(sa[k].scale, sb[k].scale, rtol = 1e-2, atol = 0)
        else:
            torch.testing.assert_close(
                sa["exp_avg"].float(), sb["exp_avg"].float(), rtol = 2e-2, atol = 1e-6
            )


def test_kill_switch_is_torchao(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TORCHAO_FAST_4BIT", "0")
    _, fast = _modules()
    before = dict(fast.STATS)
    ref, _ = _train(torch.float32, hook = False, steps = 5)
    out, _ = _train(torch.float32, hook = True, steps = 5)
    assert fast.STATS["fast_steps"] == before["fast_steps"]
    assert fast.STATS["torchao_steps"] == before["torchao_steps"] + 5
    for a, b in zip(ref, out):
        assert torch.equal(a, b)


@pytest.mark.parametrize("first_hooked", [True, False])
def test_checkpoint_resumes_across_steps(monkeypatch, first_hooked):
    monkeypatch.setenv("UNSLOTH_TORCHAO_FAST_4BIT", "1")
    ps, opt = _train(torch.float32, hook = first_hooked, steps = 10)
    state = ([p.detach().clone() for p in ps], opt.state_dict())
    resumed, _ = _train(torch.float32, hook = not first_hooked, steps = 10, start = 10, state = state)
    straight, _ = _train(torch.float32, hook = False, steps = 20)
    for a, b in zip(straight, resumed):
        assert (a - b).abs().max().item() <= 1e-5


def test_kernel_matches_reference():
    from torchao.optim.subclass_4bit import OptimState4bit
    from unsloth.kernels.torchao_adamw_4bit import TorchaoMultiTensorPlan4bit

    _, fast = _modules()
    g = torch.Generator(device = "cuda").manual_seed(1)
    params, views, refs = [], [], []
    for n in (128 * 33, 4096, 1 << 18, 128 * 1001):
        p = torch.randn(n, device = "cuda", generator = g) * 0.05
        m = OptimState4bit.zeros(n, True, 128, "cuda")
        v = OptimState4bit.zeros(n, False, 128, "cuda")
        m.copy_(torch.randn(n, device = "cuda", generator = g) * 1e-3)
        v.copy_(torch.rand(n, device = "cuda", generator = g) * 1e-6)
        view = dict(m_codes = m.codes, m_scale = m.scale, m_qmap = m.qmap, v_codes = v.codes, v_scale = v.scale, v_qmap = v.qmap)  # fmt: skip
        params.append(p)
        views.append(view)
        refs.append((p.clone(), {k: t.clone() for k, t in view.items()}))
    grads = [torch.randn(p.shape, device = "cuda", generator = g) * 1e-2 for p in params]
    plan = TorchaoMultiTensorPlan4bit(params, views, [0] * len(params))
    plan.set_grads(grads)
    t = torch.tensor(7.0)
    bc1, sqrt_bc2 = float(1 - 0.9**t), float((1 - 0.999**t).sqrt())
    lr = torch.tensor(1e-3)
    plan.launch(0.9, 0.999, 1e-8, bc1, sqrt_bc2, [float(lr)], [float(lr * 0.01)])
    torch.cuda.synchronize()
    for p, gr, (rp, rv), view in zip(params, grads, refs, views):
        fast.reference_step(
            rp, gr, rv, float(lr), float(lr * 0.01), 0.9, 0.999, 1e-8, bc1, sqrt_bc2
        )
        torch.testing.assert_close(p, rp, rtol = 0, atol = 1e-7)
        for k in ("m_codes", "v_codes"):
            assert (view[k] != rv[k]).sum().item() <= 2
        for k in ("m_scale", "v_scale"):
            torch.testing.assert_close(view[k], rv[k], rtol = 1e-6, atol = 0)


def _train_skipping(hook, steps = 12):
    # the last weight has no gradient on step 1, so its step count trails the others from then on
    from torchao.optim import AdamW4bit

    chunked, fast = _modules()
    g0 = torch.Generator().manual_seed(0)
    ps = [torch.nn.Parameter((torch.randn(s, generator = g0) * 0.05).cuda()) for s in SHAPES]
    opt = AdamW4bit(ps, lr = 1e-3, weight_decay = 0.01)
    chunked.chunk_torchao_low_bit_step(opt)
    if hook:
        assert fast.fast_torchao_4bit_step(opt)
    for s in range(steps):
        gg = torch.Generator().manual_seed(200 + s)
        for p in ps:
            p.grad = (torch.randn(p.shape, generator = gg) * 1e-2).cuda()
        if s == 1:
            ps[2].grad = None
        opt.step()
    torch.cuda.synchronize()
    return ps, opt


def test_trailing_step_keeps_its_plan(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TORCHAO_FAST_4BIT", "1")
    _, fast = _modules()
    ref, ref_opt = _train_skipping(hook = False)
    builds = fast.STATS["plan_builds"]
    out, opt = _train_skipping(hook = True)
    # dense + 4-bit for the leading weights, 4-bit for the trailing one after step 1, plus step 1's own
    assert fast.STATS["plan_builds"] - builds <= 5
    assert float(opt.state[out[2]]["step"]) == 11.0
    # a 4-bit code flip near a rounding tie moves a weight by a fraction of lr; a wrong bias correction on the
    # trailing weight would move it by a large part of lr on every early step
    for a, b in zip(ref, out):
        assert (a - b).abs().max().item() <= 2e-5
