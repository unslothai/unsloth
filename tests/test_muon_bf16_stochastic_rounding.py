# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os

import pytest
import torch

_OPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "optimizers"
)


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_OPT, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = _load("_test_muon_sr_muon", "muon.py")


@pytest.fixture
def sr(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    return _load("_test_muon_sr_sr", "bf16_stochastic_rounding.py")


STEPS = 50
_SHAPES = [(64, 48), (48, 64), (3, 16, 24)]


def _weights(dtype):
    g = torch.Generator().manual_seed(0)
    shapes = _SHAPES + [
        (96, 16),
        (48,),
    ]
    return [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.05).to(torch.bfloat16).to(dtype))
        for s in shapes
    ]


def _grads(params, step):
    g = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = (torch.randn(p.shape, generator = g) * 1e-3).to(device = p.device, dtype = p.dtype)


def _make(params, **kw):
    groups = [
        {"params": params[:3], "use_muon": True},
        {"params": params[3:], "use_muon": False},
    ]
    return M.UnslothMuon(
        groups, lr = kw.pop("lr", 5e-5), weight_decay = kw.pop("weight_decay", 0.0), **kw
    )


def _train(
    sr,
    mode,
    steps = STEPS,
    **kw,
):
    params = _weights(torch.float32 if mode == "fp32" else torch.bfloat16)
    start = [p.detach().float().clone() for p in params]
    opt = _make(params, **kw)
    if mode == "sr":
        assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == len(params)
    for step in range(steps):
        _grads(params, step)
        opt.step()
        opt.zero_grad(set_to_none = True)
    return [p.detach().float() - s for p, s in zip(params, start)], opt


def _kept(delta, ref):
    # Share of ref's update that delta keeps (projection): about 1 when unbiased.
    ref = ref.double()
    return float((delta.double() * ref).sum() / (ref * ref).sum())


@pytest.mark.parametrize("batched", [True, False])
def test_bf16_muon_keeps_the_float32_update(sr, batched):
    ref, _ = _train(sr, "fp32", batched = batched)
    rne, _ = _train(sr, "rne", batched = batched)
    rounded, opt = _train(sr, "sr", batched = batched)
    for i, (r, a, b) in enumerate(zip(ref[:4], rne, rounded)):
        # Round to nearest drops most updates smaller than a bfloat16 spacing; the rounded run keeps them.
        assert _kept(a, r) < 0.2, (i, _kept(a, r))
        assert abs(_kept(b, r) - 1) < 0.1, (i, _kept(b, r))
        assert (b != 0).float().mean() > 2 * (a != 0).float().mean()
    assert opt._unsloth_sr_muon_float32 == 3 * STEPS
    adamw = sum(
        opt.__dict__.get(k, 0)
        for k in (
            "_unsloth_sr_muon_adamw_float32",
            "_unsloth_sr_cpu_native_weights",
            "_unsloth_sr_cpu_eager_weights",
        )
    )
    assert adamw == 2 * STEPS


def test_unpatched_bf16_muon_loses_small_updates(sr):
    rne, _ = _train(sr, "rne")
    assert max((d != 0).float().mean().item() for d in rne[:3]) < 0.5


def test_adamw_group_exp_avg_sq_keeps_decaying(sr):
    def run(mode):
        params = _weights(torch.float32 if mode == "fp32" else torch.bfloat16)
        opt = _make(params)
        if mode == "sr":
            sr.enable_bf16_stochastic_rounding(opt, verbose = False)
        for step in range(300):
            for p in params:
                p.grad = torch.full_like(p, 1.0 if step == 0 else 0.0)
            opt.step()
        return opt.state[params[3]]["exp_avg_sq"].float().mean().item()

    ref, rne, rounded = run("fp32"), run("rne"), run("sr")
    assert abs(ref - 1e-3 * 0.999**299) < 1e-7
    assert rne > 0.99e-3
    assert abs(rounded - ref) / ref < 0.01


@pytest.mark.parametrize("kind", ["muon"])
def test_cpu_route_keeps_exp_avg_sq_decaying(sr, kind):
    # zoo's CPU step (when unsloth_zoo is importable) rounds bfloat16 moments to nearest, which froze exp_avg_sq:
    # Muon's AdamW group keeps float32 moments there (else the float32 copy rounds them stochastically).
    p = torch.nn.Parameter(torch.full((96, 16), 0.05, dtype = torch.bfloat16))
    if kind == "adamw":
        opt = torch.optim.AdamW([p], lr = 5e-5, weight_decay = 0.0)
    else:
        opt = M.UnslothMuon([{"params": [p], "use_muon": False}], lr = 5e-5, weight_decay = 0.0)
    sr.enable_bf16_stochastic_rounding(opt, verbose = False)
    for step in range(300):
        p.grad = torch.full_like(p, 1.0 if step == 0 else 0.0)
        opt.step()
    v = opt.state[p]["exp_avg_sq"].float().mean().item()
    assert abs(v - 1e-3 * 0.999**299) / v < 0.01, (v, opt.__dict__)


def test_resume_draws_what_an_uninterrupted_run_draws(sr):
    full, _ = _train(sr, "sr", steps = 8)
    params = _weights(torch.bfloat16)
    start = [p.detach().float().clone() for p in params]
    opt = _make(params)
    sr.enable_bf16_stochastic_rounding(opt, verbose = False)
    for step in range(4):
        _grads(params, step)
        opt.step()
        opt.zero_grad(set_to_none = True)
    saved = opt.state_dict()
    opt = _make(params)
    sr.enable_bf16_stochastic_rounding(opt, verbose = False)
    opt.load_state_dict(saved)
    for step in range(4, 8):
        _grads(params, step)
        opt.step()
        opt.zero_grad(set_to_none = True)
    for a, p, s in zip(full, params, start):
        assert torch.equal(a, p.detach().float() - s)


def test_float32_checkpoint_into_bf16_weights_without_rounding():
    # The plain AdamW step needs moments in the weight's dtype: only rounded weights keep float32 ones.
    fp32 = _weights(torch.float32)
    saved = _make(fp32)
    _grads(fp32, 0)
    saved.step()
    params = _weights(torch.bfloat16)
    opt = _make(params)
    opt.load_state_dict(saved.state_dict())
    assert opt.state[params[3]]["exp_avg_sq"].dtype == torch.bfloat16
    _grads(params, 1)
    opt.step()


def test_expert_stack_slices_and_weight_decay(sr, monkeypatch):
    # _MAX_STACK_BYTES of one 16x24 slice: each slice rounds at its own offset.
    monkeypatch.setattr(M, "_MAX_STACK_BYTES", 16 * 24 * 4)
    ref, _ = _train(sr, "fp32", weight_decay = 0.1, lr = 1e-4)
    rounded, opt = _train(sr, "sr", weight_decay = 0.1, lr = 1e-4)
    assert abs(_kept(rounded[2], ref[2]) - 1) < 0.1


def test_kill_switch_and_kind(sr, monkeypatch):
    params = _weights(torch.bfloat16)
    opt = _make(params)
    monkeypatch.setenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", "0")
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == 0
    assert "_unsloth_sr_muon" not in opt.__dict__
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING")
    assert sr._kind(opt) == "muon"
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == len(params)
    assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == len(params)
    fp32 = _weights(torch.float32)
    assert sr.enable_bf16_stochastic_rounding(_make(fp32), verbose = False) == 0


def _cuda():
    try:
        from real_accelerator import (
            has_real_cuda,
        )
    except ImportError:
        return torch.cuda.is_available()
    return has_real_cuda()


needs_triton_cuda = pytest.mark.skipif(not _cuda(), reason = "the one-pass Muon kernel needs CUDA")


@needs_triton_cuda
def test_muon_kernel_matches_float32_then_round(sr):
    if sr.triton is None or not sr._triton_ok(torch.device("cuda")):
        pytest.skip("Triton unavailable")
    g = torch.Generator(device = "cuda").manual_seed(0)
    p = (torch.randn(5000, 77, generator = g, device = "cuda") * 0.05).bfloat16()
    for u_dtype in (torch.bfloat16, torch.float16, torch.float32):
        u = torch.randn(p.shape, generator = g, device = "cuda").to(u_dtype)
        decay, alpha, seed = 1 - 1e-5, -3e-5, (1 << 41) + 12345
        x = p.float() * decay
        x = x + alpha * u.float()
        want = torch.empty_like(p)
        sr._round_cuda_(want, x, seed)
        got = p.clone()
        sr._muon_kernel[sr._grid(p.numel())](
            got, u, p.numel(), seed, 0, decay, alpha, BLOCK = sr._BLOCK, enable_fp_fusion = False
        )
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), u_dtype
        part = p.clone().view(-1)
        a = 3 * 1024 + 5
        sr._muon_kernel[sr._grid(part.numel() - a)](
            part[a:], u.view(-1)[a:], part.numel() - a, seed, a, decay, alpha,
            BLOCK = sr._BLOCK, enable_fp_fusion = False,
        )  # fmt: skip
        assert torch.equal(part[a:].view(torch.int16), want.view(-1)[a:].view(torch.int16))


@needs_triton_cuda
@pytest.mark.parametrize("batched", [True, False])
def test_cuda_bf16_muon_takes_the_one_pass_routes(sr, batched):
    def train(mode):
        params = [
            torch.nn.Parameter(p.detach().cuda())
            for p in _weights(torch.float32 if mode == "fp32" else torch.bfloat16)
        ]
        start = [p.detach().float().clone() for p in params]
        opt = _make(params, batched = batched, weight_decay = 0.1)
        if mode == "sr":
            assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == len(params)
        for step in range(STEPS):
            _grads(params, step)
            opt.step()
            opt.zero_grad(set_to_none = True)
        return [p.detach().float().cpu() - s.cpu() for p, s in zip(params, start)], opt

    ref, _ = train("fp32")
    rne, _ = train("rne")
    rounded, opt = train("sr")
    if sr._triton_ok(torch.device("cuda")):
        assert opt._unsloth_sr_muon_fused == 3 * STEPS
        assert opt._unsloth_sr_fused_steps == 2 * STEPS
    for i, (r, a, b) in enumerate(zip(ref[:4], rne, rounded)):
        assert _kept(a, r) < 0.3, (i, _kept(a, r))
        assert abs(_kept(b, r) - 1) < 0.1, (i, _kept(b, r))


def test_weights_added_after_enabling_are_rounded(sr):
    params = _weights(torch.bfloat16)
    opt = _make(params[:2] + params[3:])
    sr.enable_bf16_stochastic_rounding(opt, verbose = False)
    opt.add_param_group({"params": [params[2]]})
    assert sr._MuonRounding.covers(opt._unsloth_sr_muon, params[2])
    _grads(params, 0)
    opt.step()
    assert "step" in opt.state[params[2]]


def test_rounding_steps_aside_under_tracing(sr, monkeypatch):
    params = _weights(torch.bfloat16)
    opt = _make(params)
    sr.enable_bf16_stochastic_rounding(opt, verbose = False)
    monkeypatch.setattr(sr, "_tracing", lambda: True)
    _grads(params, 0)
    opt.step()
    assert not any("step" in opt.state[p] for p in params[:3])
    assert not opt.__dict__.get("_unsloth_sr_muon_float32")
