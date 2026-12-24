# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "kernels" / "cpu_rms_norm.py"


def _load():
    # By path: importing unsloth.kernels would import the GPU stack.
    spec = importlib.util.spec_from_file_location("_unsloth_cpu_rms_norm_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    # Registered as the CPU loader does: torch 2.6 Dynamo imports a traced function's module by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _norm_classes():
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    return LlamaRMSNorm, Qwen3RMSNorm


def _restore(m):
    import transformers.trainer as trainer
    trainer.DEFAULT_CALLBACKS[:] = [
        c for c in trainer.DEFAULT_CALLBACKS if c.__name__ != "UnslothCPUFusedRMSNormCallback"
    ]


@pytest.fixture
def fused(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_FUSED_RMS_NORM", "1")
    m = _load()
    yield m
    _restore(m)


def _require_kernels(m):
    if m._compiled(128) is False:
        pytest.skip(
            "this torch's Inductor drops the bf16 rounding points: the fused path stays off"
        )


def _model(
    cls,
    width = 128,
    dtype = torch.bfloat16,
    trainable = False,
):
    torch.manual_seed(0)
    model = torch.nn.Sequential(cls(width, eps = 1e-6), cls(width, eps = 1e-5))
    for norm in model:
        norm.weight.data = (1 + 0.1 * torch.randn(width)).to(dtype)
        norm.weight.requires_grad_(trainable)
    return model


def _reference(norm, x):
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + norm.variance_epsilon)
    return norm.weight * h.to(x.dtype)


def test_patches_standard_norms_only(fused):
    llama, qwen3 = _norm_classes()

    class OtherRMSNorm(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(n))
            self.variance_epsilon = 1e-6

        def forward(self, hidden_states):
            return hidden_states * (1 + self.weight)

    before = qwen3(8)
    model = torch.nn.Sequential(llama(8), qwen3(8), OtherRMSNorm(8))
    assert sorted(fused.patch_model_rms_norms(model)) == ["LlamaRMSNorm", "Qwen3RMSNorm"]
    assert getattr(model[0].forward, "_unsloth_cpu_fused_rms_norm", False)
    assert not getattr(model[2].forward, "_unsloth_cpu_fused_rms_norm", False)
    assert fused.patch_model_rms_norms(model) == []
    after = qwen3(8)
    for norm in (before, after):
        assert not getattr(norm.forward, "_unsloth_cpu_fused_rms_norm", False)
    assert not getattr(llama.forward, "_unsloth_cpu_fused_rms_norm", False)
    assert not getattr(qwen3.forward, "_unsloth_cpu_fused_rms_norm", False)


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_FUSED_RMS_NORM", "0")
    m = _load()
    llama, _ = _norm_classes()
    model = torch.nn.Sequential(llama(8))
    assert m.patch_model_rms_norms(model) == []
    assert not getattr(model[0].forward, "_unsloth_cpu_fused_rms_norm", False)


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("trainable", [False, True])
def test_matches_module_forward_and_backward(fused, dtype, trainable, autocast):
    _, qwen3 = _norm_classes()
    model = _model(qwen3, dtype = dtype, trainable = trainable)
    assert fused.patch_model_rms_norms(model) == ["Qwen3RMSNorm"]
    _require_kernels(fused)
    torch.manual_seed(1)
    x = torch.randn(2, 96, 4, 128).to(dtype)
    g = torch.randn(2, 4, 96, 128).to(dtype).transpose(1, 2)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    before = fused.ENGAGED[0]
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
        ya = model(xa)
        assert fused.ENGAGED[0] == before + 2
        yb = _reference(model[1], _reference(model[0], xb))
    assert ya.dtype == yb.dtype and ya.shape == yb.shape
    # bf16: rtol 1.6e-2 admits one ulp just above a power of two (2**-7 relative).
    tol = dict(atol = 1e-2, rtol = 1.6e-2) if dtype == torch.bfloat16 else dict(atol = 1e-5, rtol = 1e-5)
    torch.testing.assert_close(ya, yb, **tol)
    if (
        dtype == torch.bfloat16
    ):  # float32 is not checked: a one-ulp 1/rms difference changes most elements of a row
        assert (ya != yb).float().mean() < 1e-3
    ga = torch.autograd.grad(ya, [xa] + ([n.weight for n in model] if trainable else []), g)
    for norm in model:
        norm.weight.grad = None
    gb = torch.autograd.grad(yb, [xb] + ([n.weight for n in model] if trainable else []), g)
    torch.testing.assert_close(ga[0], gb[0], **tol)
    for a, b in zip(
        ga[1:], gb[1:]
    ):  # weight sums over 768 rows: bf16 reference rounds each product
        torch.testing.assert_close(
            a.float(), b.float(), atol = 0.5 if dtype == torch.bfloat16 else 1e-3, rtol = 2e-2
        )


def test_eager_until_planned_and_small_inputs(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_FUSED_RMS_NORM", raising = False)
    m = _load()
    _, qwen3 = _norm_classes()
    model = _model(qwen3)
    try:
        m.patch_model_rms_norms(model)
        model(torch.randn(4, 64, 128).to(torch.bfloat16))
        assert m.ENGAGED[0] == 0 and m.STATE[1] is None and m.STATE[0] > 0
        m.PLAN["compile"] = True
        model(torch.randn(1, 8, 128).to(torch.bfloat16))
        assert m.ENGAGED[0] == 0 and m.STATE[1] is None
        with torch.inference_mode():
            model(torch.randn(4, 64, 128).to(torch.bfloat16))
        assert m.ENGAGED[0] == 0
        _require_kernels(m)
        model(torch.randn(4, 64, 128).to(torch.bfloat16))
        assert m.ENGAGED[0] == 2
    finally:
        _restore(m)


def test_compile_planned_only_when_the_steps_left_repay_it(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_FUSED_RMS_NORM", raising = False)
    m = _load()
    cost = m._compile_seconds()

    def run(per_step, max_steps):
        m.STATE[:] = [0.0, None]
        m.PLAN.update(compile = False, last = 0.0, step = None)
        for step in range(1, max_steps + 1):
            m.STATE[0] += per_step * (3 if step == 1 else 1)  # step 1 pays warm-up: never measured
            m._step_end(step, max_steps)
            if m.PLAN["compile"]:
                return step
        return None

    per_step = 0.15
    steps = int(cost / (per_step * m._SAVED_PER_FORWARD_SECOND)) + 2
    assert run(per_step, steps + 2) == 2
    assert run(per_step, steps - 2) is None
    assert run(0.0, 10_000) is None
    monkeypatch.setenv("UNSLOTH_CPU_FUSED_RMS_NORM", "1")
    assert run(per_step, 3) is None


def test_every_trainer_gets_the_callback(fused):
    import transformers.trainer as trainer

    _, qwen3 = _norm_classes()
    fused.patch_model_rms_norms(_model(qwen3))
    fused.patch_model_rms_norms(_model(qwen3))
    names = [c.__name__ for c in trainer.DEFAULT_CALLBACKS]
    assert names.count("UnslothCPUFusedRMSNormCallback") == 1
    callback = trainer.DEFAULT_CALLBACKS[-1]()
    state = type("State", (), {"global_step": 2, "max_steps": 10_000})()
    monkeypatch_env = os.environ.pop("UNSLOTH_CPU_FUSED_RMS_NORM")
    try:
        fused.STATE[:] = [0.0, None]
        state.global_step = 0
        callback.on_train_begin(None, state, None)
        state.global_step = 2
        fused.STATE[0] = 0.2
        callback.on_step_end(None, state, None)
        assert fused.PLAN["compile"]
    finally:
        os.environ["UNSLOTH_CPU_FUSED_RMS_NORM"] = monkeypatch_env


def test_compile_failure_falls_back(fused, monkeypatch):
    _, qwen3 = _norm_classes()
    model = _model(qwen3)
    fused.patch_model_rms_norms(model)

    def broken(*args, **kwargs):
        raise RuntimeError("no C++ compiler")

    fused.STATE[1] = (broken, broken)
    x = torch.randn(2, 64, 128).to(torch.bfloat16).requires_grad_()
    y = model(x)
    assert fused.STATE[1] is False and fused.ENGAGED[0] == 0
    torch.testing.assert_close(y, _reference(model[1], _reference(model[0], x)), atol = 0, rtol = 0)


@pytest.mark.parametrize("name", ["_StopRecomputationError", "CheckpointError"])
def test_checkpoint_errors_are_not_kernel_failures(fused, name):
    _, qwen3 = _norm_classes()
    model = _model(qwen3)
    fused.patch_model_rms_norms(model)
    error = getattr(torch.utils.checkpoint, name)

    def stop(*args, **kwargs):
        raise error()

    fused.STATE[1] = (stop, stop)
    with pytest.raises(error):
        model(torch.randn(2, 64, 128).to(torch.bfloat16).requires_grad_())
    assert fused.STATE[1] == (stop, stop)


def test_cpu_loader_patches_after_load():
    source = (ROOT / "unsloth" / "_cpu_init.py").read_text(encoding = "utf-8")
    assert "_patch_cpu_rms_norms(model)" in source
    assert '"kernels", "cpu_rms_norm.py"' in source


def test_traced_calls_do_not_guard_on_the_kernel_state(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_FUSED_RMS_NORM", raising = False)
    import torch._dynamo
    from torch._dynamo.utils import counters

    m = _load()
    _, qwen3 = _norm_classes()
    model = _model(qwen3, dtype = torch.float32)
    try:
        m.patch_model_rms_norms(model)
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(model, backend = "eager")
        x = torch.randn(2, 64, 128)
        for state in (None, (None, None), False):
            m.STATE[1] = state
            compiled(x)
        assert counters["stats"]["unique_graphs"] == 1
        assert m.ENGAGED[0] == 0
    finally:
        torch._dynamo.reset()
        _restore(m)


def test_self_check_rejects_kernels_that_move_the_rounding(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CPU_FUSED_RMS_NORM", raising = False)
    m = _load()
    exact = (m._forward, m._backward)
    assert m._rounds_like_eager(exact) is exact

    def drifted(
        x, weight, eps
    ):  # the normalized value kept in float32: no rounding before the weight
        h = x.to(torch.float32)
        rstd = torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + eps)
        return (weight * (h * rstd)).to(x.dtype), rstd

    def broken(*args):
        raise RuntimeError("no C++ compiler")

    assert m._rounds_like_eager((drifted, m._backward)) is False
    assert m._rounds_like_eager((m._forward, broken)) is False


def test_compiler_setup_failure_keeps_the_module_forward(fused, monkeypatch):
    _, qwen3 = _norm_classes()
    model = _model(qwen3)
    fused.patch_model_rms_norms(model)

    def no_option(*args, **kwargs):
        raise RuntimeError("Unexpected optimization option emulate_precision_casts")

    monkeypatch.setattr(fused.torch, "compile", no_option)
    x = torch.randn(2, 64, 128).to(torch.bfloat16).requires_grad_()
    y = model(x)
    assert fused.STATE[1] is False and fused.ENGAGED[0] == 0
    torch.testing.assert_close(y, _reference(model[1], _reference(model[0], x)), atol = 0, rtol = 0)


@pytest.mark.parametrize("trainable", [False, True])
def test_double_backward_stays_differentiable(fused, trainable):
    _, qwen3 = _norm_classes()
    model = _model(qwen3, dtype = torch.float32, trainable = trainable)
    fused.patch_model_rms_norms(model)
    _require_kernels(fused)
    torch.manual_seed(2)
    x = torch.randn(2, 64, 128)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    before = fused.ENGAGED[0]
    ya = model(xa)
    assert fused.ENGAGED[0] == before + 2
    yb = _reference(model[1], _reference(model[0], xb))
    weights = [n.weight for n in model] if trainable else []
    ga = torch.autograd.grad(ya.square().sum(), [xa] + weights, create_graph = True)
    gb = torch.autograd.grad(yb.square().sum(), [xb] + weights, create_graph = True)
    assert all(g.requires_grad for g in ga)
    tol = dict(atol = 1e-4, rtol = 1e-4)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, **tol)
    ha = torch.autograd.grad(sum(g.square().sum() for g in ga), [xa] + weights)
    hb = torch.autograd.grad(sum(g.square().sum() for g in gb), [xb] + weights)
    for a, b in zip(
        ha, hb
    ):  # the fused forward's float32 row sums reorder: a few elements move further here
        torch.testing.assert_close(a, b, atol = 1e-2, rtol = 1e-2)


def test_real_calls_reuse_the_probed_graphs(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CPU_FUSED_RMS_NORM", "1")
    import torch._dynamo
    from torch._dynamo.utils import counters

    m = _load()
    _, qwen3 = _norm_classes()
    model = _model(qwen3, trainable = True)
    try:
        torch._dynamo.reset()
        counters.clear()
        m.patch_model_rms_norms(model)
        if m._compiled(128, 1e-6) is False:
            pytest.skip("this torch's Inductor drops the bf16 rounding points")
        graphs = counters["stats"]["unique_graphs"]
        x = torch.randn(2, 64, 128).to(torch.bfloat16).requires_grad_()
        model[0](x).float().sum().backward()
        with torch.no_grad():
            model[0](x)
        assert m.ENGAGED[0] == 2
        assert counters["stats"]["unique_graphs"] == graphs
        model[1](x).float().sum().backward()
        graphs = counters["stats"]["unique_graphs"]
        model[1](
            torch.randn(3, 96, 128).to(torch.bfloat16).requires_grad_()
        ).float().sum().backward()
        assert counters["stats"]["unique_graphs"] == graphs
    finally:
        torch._dynamo.reset()
        _restore(m)


def test_torch_before_2_13_skips_the_compile(fused, monkeypatch):
    calls = []
    monkeypatch.setattr(fused.torch, "__version__", "2.12.1+cpu")
    monkeypatch.setattr(fused.torch, "compile", lambda *a, **k: calls.append(a))
    assert fused._compiled() is False and calls == []


@pytest.mark.parametrize("gate_step", [None, 2, 3])
def test_no_plan_next_to_the_layer_compile(monkeypatch, gate_step):
    monkeypatch.delenv("UNSLOTH_CPU_FUSED_RMS_NORM", raising = False)
    # The layer gate's decide step comes from unsloth_zoo.cpu.trainer when it is imported (another test in this
    # worker may have), else 2. Pin it, so the plan step does not depend on test order.
    if gate_step is None:
        monkeypatch.delitem(sys.modules, "unsloth_zoo.cpu.trainer", raising = False)
    else:
        gate = type(sys)("unsloth_zoo.cpu.trainer")
        gate._COMPILE_DECIDE_STEP = gate_step
        monkeypatch.setitem(sys.modules, "unsloth_zoo.cpu.trainer", gate)
    decide = 2 if gate_step is None else gate_step
    m = _load()
    assert m._layer_decide_step() == decide
    model = torch.nn.Module()
    model.base_model = torch.nn.Module()

    def run(steps, **flags):
        vars(model.base_model).update(flags)
        m.STATE[:] = [0.0, None]
        m.PLAN.update(compile = False, last = 0.0, step = None)
        for step in range(1, steps + 1):
            m.STATE[0] += 1.0
            m._step_end(step, 100_000, model)
            if m.PLAN["compile"]:
                return step
        return None

    assert run(5, _unsloth_cpu_compiled = True, _unsloth_cpu_compile_pending = False) is None
    assert run(5, _unsloth_cpu_compiled = False, _unsloth_cpu_compile_pending = True) == decide + 1
    assert run(5, _unsloth_cpu_compiled = False, _unsloth_cpu_compile_pending = False) == 2
    m.PLAN["start"] = 500
    try:
        vars(model.base_model).update(
            _unsloth_cpu_compiled = False, _unsloth_cpu_compile_pending = True
        )
        m.STATE[:] = [0.0, None]
        m.PLAN.update(compile = False, last = 0.0, step = None)
        planned = None
        for step in range(501, 506):
            m.STATE[0] += 1.0
            m._step_end(step, 100_000, model)
            if m.PLAN["compile"]:
                planned = step
                break
        assert planned == 500 + decide + 1
    finally:
        m.PLAN["start"] = 0


@pytest.mark.parametrize("trainable", [False, True])
def test_non_reentrant_checkpoint_ending_in_a_norm(fused, trainable):
    # Glm4 / Exaone4 decoder layers end in a post-MLP RMSNorm: under non-reentrant checkpointing (the CPU
    # loader's default) the recompute stops inside that norm, and the stop signal must reach torch.
    from torch.utils.checkpoint import checkpoint

    llama, _ = _norm_classes()
    _require_kernels(fused)

    def build():
        torch.manual_seed(0)
        proj = torch.nn.Linear(128, 128, bias = False).to(torch.bfloat16)
        norm = llama(128, eps = 1e-6)
        norm.weight.data = (1 + 0.1 * torch.randn(128)).to(torch.bfloat16)
        norm.weight.requires_grad_(trainable)
        return proj, norm

    def layer(proj, norm, x):
        return x + norm(proj(x))

    torch.manual_seed(1)
    x = torch.randn(2, 96, 128).to(torch.bfloat16)
    g = torch.randn(2, 96, 128).to(torch.bfloat16)
    grads = []
    for patch in (False, True):
        proj, norm = build()
        if patch:
            assert fused.patch_model_rms_norms(torch.nn.Sequential(norm)) == ["LlamaRMSNorm"]
        before = fused.ENGAGED[0]
        xi = x.clone().requires_grad_()
        y = checkpoint(layer, proj, norm, xi, use_reentrant = False)
        y.backward(g)
        if patch:
            # The forward took the fused path (the recompute stops inside it), and the kernels stay enabled.
            assert fused.ENGAGED[0] == before + 1 and fused.STATE[1] is not False
        params = [xi, proj.weight] + ([norm.weight] if trainable else [])
        grads.append([p.grad.float() for p in params])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b, atol = 0.5, rtol = 2e-2)
