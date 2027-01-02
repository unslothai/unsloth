# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
from pathlib import Path

import pytest
import torch

from real_accelerator import has_real_cuda

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "requires CUDA"),
]
pytest.importorskip("triton")

SHAPES = [(3,), (1025,), (16384 * 2 + 5,), (96, 257), (0,), (64, 64)]
G_DTYPES = [
    torch.bfloat16,
    torch.bfloat16,
    torch.float32,
    torch.bfloat16,
    torch.bfloat16,
    torch.float16,
]


@pytest.fixture
def sr(monkeypatch):
    for name in (
        "UNSLOTH_BF16_STOCHASTIC_ROUNDING",
        "UNSLOTH_BF16_SR_FUSED",
        "UNSLOTH_BF16_SR_MULTI_TENSOR",
    ):
        monkeypatch.delenv(name, raising = False)
    path = Path(__file__).resolve().parents[1] / "unsloth/optimizers/bf16_stochastic_rounding.py"
    spec = importlib.util.spec_from_file_location("_test_bf16_sr_multi", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _active(step, index):
    """Weight 0 starts at step 2 and weight 3 skips step 3, so one launch has mixed steps."""
    return not (index == 0 and step < 2) and not (index == 3 and step == 3)


def _run(
    sr,
    monkeypatch,
    multi,
    steps = 6,
    state = None,
    start = 0,
    groups = False,
):
    monkeypatch.setenv("UNSLOTH_BF16_SR_MULTI_TENSOR", "1" if multi else "0")
    g = torch.Generator().manual_seed(0)
    params = [
        torch.nn.Parameter((torch.randn(shape, generator = g) * 0.05).to(torch.bfloat16).cuda())
        for shape in SHAPES
    ]
    for p, dtype in zip(params, G_DTYPES):
        if dtype != p.dtype and hasattr(p, "grad_dtype"):
            p.grad_dtype = None  # torch >= 2.10 refuses another gradient dtype unless asked
    if state is not None:
        for p, w in zip(params, state["weights"]):
            p.data.copy_(w)
    if groups:
        param_groups = [
            {"params": params[:3], "weight_decay": 0.01},
            {"params": params[3:], "weight_decay": 0.0, "lr": 3e-4},
        ]
    else:
        param_groups = [{"params": params}]
    opt = torch.optim.AdamW(param_groups, lr = 1e-3, weight_decay = 0.01)
    assert sr.enable_bf16_stochastic_rounding(opt, seed = 7, verbose = False) == len(params)
    if state is not None:
        opt.load_state_dict(state["optimizer"])
    for step in range(start, start + steps):
        gen = torch.Generator().manual_seed(100 + step)
        for i, (p, dtype) in enumerate(zip(params, G_DTYPES)):
            grad = torch.randn(p.shape, generator = gen) * 1e-3
            if _active(step, i):
                p.grad = grad.to(dtype).cuda()
        opt.step()
        opt.zero_grad(set_to_none = True)
    return params, opt


def _same(a_params, a_opt, b_params, b_opt):
    for i, (a, b) in enumerate(zip(a_params, b_params)):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), (i, int((a != b).sum()))
        sa, sb = a_opt.state[a], b_opt.state[b]
        assert float(sa["step"]) == float(sb["step"]), i
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(sa[key].view(torch.int16), sb[key].view(torch.int16)), (i, key)


@pytest.mark.parametrize("groups", [False, True])
def test_multi_tensor_is_bitwise_one_launch_per_weight(sr, monkeypatch, groups):
    multi, multi_opt = _run(sr, monkeypatch, True, groups = groups)
    single, single_opt = _run(sr, monkeypatch, False, groups = groups)
    if not sr._multi_ok(multi[0].device):
        pytest.skip("multi-tensor kernel unavailable on this device")
    _same(multi, multi_opt, single, single_opt)
    assert multi_opt.__dict__.get("_unsloth_sr_multi_tensor_launches", 0) > 0
    assert single_opt.__dict__.get("_unsloth_sr_multi_tensor_launches", 0) == 0
    assert (
        multi_opt.__dict__["_unsloth_sr_fused_steps"]
        == single_opt.__dict__["_unsloth_sr_fused_steps"]
    )


def test_multi_tensor_buckets_by_gradient_dtype(sr, monkeypatch):
    _, opt = _run(sr, monkeypatch, True, steps = 1)
    if not sr._multi_ok(torch.device("cuda")):
        pytest.skip("multi-tensor kernel unavailable on this device")
    # One launch for bf16 weights 1 and 3; lone fp32/fp16 buckets go per weight, empty needs none.
    assert opt.__dict__["_unsloth_sr_multi_tensor_launches"] == 1


def test_multi_tensor_resume_is_bitwise(sr, monkeypatch):
    whole, whole_opt = _run(sr, monkeypatch, True, steps = 5)
    half, half_opt = _run(sr, monkeypatch, True, steps = 2)
    state = {"weights": [p.detach().clone() for p in half], "optimizer": half_opt.state_dict()}
    resumed, resumed_opt = _run(sr, monkeypatch, True, steps = 3, state = state, start = 2)
    _same(whole, whole_opt, resumed, resumed_opt)


def test_multi_tensor_launch_failure_falls_back_bitwise(sr, monkeypatch, capsys):
    single, single_opt = _run(sr, monkeypatch, False)
    assert sr._multi_ok(single[0].device)

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("simulated compile failure")

            return launch

    sr._adamw_multi_kernel = Broken()
    multi, multi_opt = _run(sr, monkeypatch, True)
    _same(multi, multi_opt, single, single_opt)
    assert multi_opt.__dict__.get("_unsloth_sr_multi_tensor_launches", 0) == 0
    assert sr._MULTI_OK[str(multi[0].device)] is False
    assert "multi-tensor bfloat16 stochastic rounding failed" in capsys.readouterr().out


def test_multi_tensor_probe_compares_bits(sr):
    assert sr._multi_ok(torch.device("cuda")) is True


def test_per_weight_failure_keeps_multi_tensor_version_bumps(sr, monkeypatch, capsys):
    """Weights the multi-tensor launch stepped need a version bump even if a later launch fails."""
    monkeypatch.setenv("UNSLOTH_BF16_SR_MULTI_TENSOR", "1")
    g = torch.Generator().manual_seed(0)
    params = [
        torch.nn.Parameter((torch.randn(300, generator = g) * 0.05).to(torch.bfloat16).cuda())
        for _ in range(3)
    ]
    if hasattr(params[0], "grad_dtype"):
        params[0].grad_dtype = None
    opt = torch.optim.AdamW(params, lr = 1e-3)
    sr.enable_bf16_stochastic_rounding(opt, seed = 1, verbose = False)
    assert sr._triton_ok(params[0].device) and sr._multi_ok(
        params[0].device
    )  # probed before the break

    class Broken:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                raise RuntimeError("simulated compile failure")

            return launch

    sr._adamw_kernel = Broken()
    params[0].grad = (torch.randn(300, generator = g) * 1e-3).cuda()  # float32: a bucket of one
    for p in params[1:]:
        p.grad = (torch.randn(300, generator = g) * 1e-3).to(torch.bfloat16).cuda()
    before = [p._version for p in params]
    opt.step()
    assert opt.__dict__["_unsloth_sr_multi_tensor_launches"] == 1
    assert all(p._version > v for p, v in zip(params[1:], before[1:]))
    assert all(float(opt.state[p]["step"]) == 1 for p in params)
    assert "failed on" in capsys.readouterr().out


def test_multi_tensor_declines_under_a_dispatch_mode(sr, monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    class Passthrough(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    assert sr._tracing() is False
    with Passthrough():
        assert sr._tracing() is True
    monkeypatch.setattr(sr, "_tracing", lambda: True)
    monkeypatch.setattr(
        sr, "_multi_launch", lambda *a, **k: pytest.fail("table built under a mode")
    )
    monkeypatch.setattr(
        sr, "_round_cuda_", lambda *a, **k: pytest.fail("raw rounding launch under a mode")
    )
    multi, multi_opt = _run(sr, monkeypatch, True, steps = 3)
    assert multi_opt.__dict__.get("_unsloth_sr_multi_tensor_launches", 0) == 0
    assert multi_opt.__dict__.get("_unsloth_sr_fused_steps", 0) == 0
    for p in multi:
        assert p.dtype == torch.bfloat16 and torch.isfinite(p.float()).all()
        assert float(multi_opt.state[p]["step"]) > 0
