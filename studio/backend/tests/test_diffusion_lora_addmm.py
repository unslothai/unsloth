# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unfolded LoRA adapters add their delta in the B GEMM's epilogue; every other case keeps PEFT's own forward."""

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from core.inference import diffusion_lora_addmm as la  # noqa: E402


def _model(
    dtype = torch.float32,
    dropout = 0.0,
    adapters = ("a",),
    use_dora = False,
):
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(64, 96)).to(dtype)
    for i, name in enumerate(adapters):
        cfg = LoraConfig(
            r = 8,
            lora_alpha = 16 + 8 * i,
            lora_dropout = dropout,
            target_modules = ["0"],
            use_dora = use_dora,
        )
        m = inject_adapter_in_model(cfg, m, adapter_name = name)
        torch.nn.init.normal_(m[0].lora_B[name].weight)
    m[0].set_adapter(list(adapters))
    return m.eval()


def _stock(m, x):
    from peft.tuners.lora import layer as lora_layer
    patched = lora_layer.Linear.forward
    try:
        lora_layer.Linear.forward = patched._unsloth_original
        with torch.no_grad():
            return m(x)
    finally:
        lora_layer.Linear.forward = patched


@pytest.fixture(autouse = True)
def _installed(monkeypatch):
    from peft.tuners.lora import layer as lora_layer

    monkeypatch.delenv(la.LORA_ADDMM_ENV, raising = False)
    torch._dynamo.reset()  # past the recompile limit a compiled test silently runs eager
    # install() patches the PEFT class for the process; undo it so later files in this worker get PEFT's forward.
    monkeypatch.setattr(lora_layer.Linear, "forward", lora_layer.Linear.forward)
    assert la.install()
    la.CALLS[:] = [0, 0]


@pytest.mark.parametrize("adapters", [("a",), ("a", "b")])
def test_epilogue_matches_peft_fp32(adapters):
    m = _model(adapters = adapters)
    x = torch.randn(3, 5, 64)
    ref = _stock(m, x)
    with torch.no_grad():
        out = m(x)
    assert la.CALLS[0] == 1
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-5)


def test_epilogue_bf16_within_one_rounding():
    m = _model(dtype = torch.bfloat16)
    x = torch.randn(4, 64, dtype = torch.bfloat16)
    ref = _stock(m, x)
    with torch.no_grad():
        out = m(x)
    assert la.CALLS[0] == 1 and out.dtype == torch.bfloat16
    # one fp32 sum rounded once vs PEFT's three bf16 roundings: within a bf16 ulp of each other
    torch.testing.assert_close(out.float(), ref.float(), rtol = 2**-7, atol = 2**-6)


def test_base_output_not_written():
    m = _model()
    x = torch.randn(4, 64)
    base = m[0].base_layer
    held = []
    orig = base.forward

    def keep(inp):
        y = orig(inp)
        held.append(y)
        return y

    base.forward = keep
    with torch.no_grad():
        before = orig(x).clone()
        out = m(x)
    assert la.CALLS[0] == 1
    torch.testing.assert_close(held[0], before)
    assert out.data_ptr() != held[0].data_ptr()


@pytest.mark.parametrize("case", ["dropout", "dora", "grad", "disabled", "kill_switch", "kwargs"])
def test_other_cases_run_peft(case, monkeypatch):
    m = _model(dropout = 0.1 if case == "dropout" else 0.0, use_dora = case == "dora")
    x = torch.randn(4, 64)
    if case == "grad":
        x.requires_grad_(True)
        m(x).sum().backward()
        assert la.CALLS == [0, 1]
        return
    if case == "disabled":
        m[0].enable_adapters(False)
    if case == "kill_switch":
        monkeypatch.setenv(la.LORA_ADDMM_ENV, "0")
    ref = _stock(m, x)
    with torch.no_grad():
        out = m[0](x, adapter_names = ["a"] * 4) if case == "kwargs" else m(x)
    assert la.CALLS[0] == 0 and la.CALLS[1] == 1
    if case != "dropout":
        torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("where", ["pre_hook", "hf_hook", "diffusers_hook"])
def test_offloaded_adapters_run_peft(where):
    # Offload hooks onload adapter weights inside their forward, so PEFT's forward must run.
    m = _model()
    x = torch.randn(4, 64)
    ref = _stock(m, x)
    target = m[0].lora_B["a"]
    if where == "pre_hook":
        target.register_forward_pre_hook(lambda mod, inp: None)
    elif where == "hf_hook":
        target._hf_hook = object()
    else:
        target._diffusers_hook = object()
    with torch.no_grad():
        out = m(x)
    assert la.CALLS == [0, 1]
    torch.testing.assert_close(out, ref)


def test_adapter_weights_off_the_input_device_run_peft():
    # Weights left on another device (an offloaded leaf that has not been onloaded yet) never reach the epilogue.
    m = _model()
    assert la._plain_adapters(m[0], torch.randn(4, 64)) == ["a"]
    assert la._plain_adapters(m[0], torch.empty(4, 64, device = "meta")) is None


def test_install_idempotent():
    from peft.tuners.lora import layer as lora_layer

    first = lora_layer.Linear.forward
    assert la.install()
    assert lora_layer.Linear.forward is first


@pytest.mark.parametrize("scale_as_tensor", [False, True])
def test_compiled_forward_compiles_once(scale_as_tensor):
    # Float and pinned (0-d tensor) scales must not recompile on every call.
    from torch._dynamo.testing import CompileCounter

    m = _model(adapters = ("a", "b"))
    if scale_as_tensor:
        m[0].scaling = {k: torch.tensor(float(v)) for k, v in m[0].scaling.items()}
    x = torch.randn(4, 64)
    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(m, backend = counter)
    with torch.no_grad():
        for _ in range(3):
            torch.testing.assert_close(compiled(x), _stock(m, x))
    assert counter.frame_count == 1
    torch._dynamo.reset()


def test_compiled_forward_reads_no_environment(monkeypatch):
    # Make any traced env read graph-break on every torch (as on 2.4), so fullgraph proves none runs.
    m = _model()
    x = torch.randn(4, 64)
    real = la.enabled

    def env_reader():
        if torch.compiler.is_compiling():
            torch._dynamo.graph_break()
        return real()

    monkeypatch.setattr(la, "enabled", env_reader)
    torch._dynamo.reset()
    compiled = torch.compile(m, backend = "eager", fullgraph = True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), _stock(m, x))
    torch._dynamo.reset()
    # the kill switch still applies to eager calls, and to graphs traced after it is set
    monkeypatch.setenv(la.LORA_ADDMM_ENV, "0")
    la.CALLS[:] = [0, 0]
    with torch.no_grad():
        m(x)
    assert la.CALLS == [0, 1] and la._ENABLED == [False]


def _fixed_base(base_cls, dtype):
    from peft import LoraConfig, inject_adapter_in_model

    m = torch.nn.Sequential(base_cls(4, 4))
    cfg = LoraConfig(r = 2, lora_alpha = 2, lora_dropout = 0.0, target_modules = ["0"])
    layer = inject_adapter_in_model(cfg, m)[0].eval().to(dtype)
    with torch.no_grad():
        layer.lora_A["default"].weight.fill_(0.125)
        layer.lora_B["default"].weight.fill_(0.125)
    return layer


def test_autocast_to_another_dtype_keeps_the_base_output_dtype():
    # a base pinned to bf16 under fp16 autocast: addmm would autocast the base output to fp16 and overflow 70000
    class NoAutocastLinear(torch.nn.Linear):
        def forward(self, x):
            with torch.autocast(x.device.type, enabled = False):
                return super().forward(x)

    layer = _fixed_base(NoAutocastLinear, torch.bfloat16)
    with torch.no_grad():
        layer.base_layer.weight.zero_()
        layer.base_layer.bias.fill_(70000)
    x = torch.ones(2, 4, dtype = torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16):
        want = _stock(torch.nn.Sequential(layer), x)
        got = layer(x)
    assert want.dtype == torch.bfloat16 and torch.isfinite(want).all()
    assert got.dtype == want.dtype and torch.isfinite(got).all()
    torch.testing.assert_close(got, want)
    assert la.CALLS[0] == 0


def test_narrower_base_output_keeps_its_dtype():
    # a base returning bf16 from fp32 input: PEFT's sum is cast back to bf16
    class NarrowLinear(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x).bfloat16()

    layer = _fixed_base(NarrowLinear, torch.float32)
    x = torch.ones(2, 4)
    with torch.no_grad():
        want = _stock(torch.nn.Sequential(layer), x)
        got = layer(x)
    assert want.dtype == torch.bfloat16 and got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want)


def _pin(m):
    # what diffusion._pin_baked_lora_scales does on a resident denoiser
    m[0].scaling = {k: torch.tensor(float(v)) for k, v in m[0].scaling.items()}
    return m


@pytest.mark.parametrize("adapters", [("a",), ("a", "b")])
def test_pinned_tensor_scales_take_the_epilogue(adapters):
    m = _pin(_model(adapters = adapters))
    x = torch.randn(3, 5, 64)
    ref = _stock(m, x)
    with torch.no_grad():
        out = m(x)
    assert la.CALLS == [1, 0]
    torch.testing.assert_close(out, ref, rtol = 1e-5, atol = 1e-5)


def test_pinned_scale_change_keeps_the_compiled_graph():
    from torch._dynamo.testing import CompileCounter

    m = _pin(_model())
    x = torch.randn(4, 64)
    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(m, backend = counter)
    with torch.no_grad():
        for w in (1.0, 0.75, 0.5, 0.0, 0.85):
            m[0].scaling["a"].fill_(2.0 * w)
            torch.testing.assert_close(compiled(x), _stock(m, x), rtol = 1e-5, atol = 1e-5)
    assert counter.frame_count == 1
    torch._dynamo.reset()


@pytest.mark.parametrize("pinned", [False, True])
def test_stacked_adapters_add_in_one_epilogue_pass(monkeypatch, pinned):
    m = _model(dtype = torch.bfloat16, adapters = ("a", "b", "c"))
    if pinned:
        _pin(m)
    x = torch.randn(6, 64, dtype = torch.bfloat16)
    ref = _stock(m, x)
    with torch.no_grad():
        exact = m[0].base_layer(x).float()
        for name in ("a", "b", "c"):
            a = m[0].lora_A[name].weight.float()
            b = m[0].lora_B[name].weight.float()
            exact += (x.float() @ a.t()) @ b.t() * float(m[0].scaling[name])
    calls = []
    real = torch.addmm

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "addmm", counting)
    with torch.no_grad():
        out = m(x)
    assert la.CALLS == [1, 0] and out.dtype == torch.bfloat16
    assert len(calls) == 1
    err = float((out.float() - exact).norm() / exact.norm())
    peft_err = float((ref.float() - exact).norm() / exact.norm())
    # bf16 intermediates, one rounding of the summed delta: no further from the fp32 sum than PEFT's per-adapter adds
    assert err < 2**-8 and err <= peft_err, (err, peft_err)


@pytest.mark.parametrize("case", ["vector", "meta", "grad", "int"])
def test_other_tensor_scales_run_peft(case):
    m = _model()
    s = float(m[0].scaling["a"])
    m[0].scaling["a"] = {
        "vector": torch.tensor([s]),
        "meta": torch.tensor(s, device = "meta"),
        "grad": torch.tensor(s, requires_grad = True),
        "int": torch.tensor(2),
    }[case]
    assert la._plain_adapters(m[0], torch.randn(4, 64)) is None


@pytest.mark.parametrize("pinned", [False, True])
def test_fp16_scale_does_not_overflow_the_rank_intermediate(pinned):
    # x @ A^T fits fp16 and so does the scaled delta, but x @ A^T times the scale does not
    m = _model(dtype = torch.float16, adapters = ("a", "b"))
    with torch.no_grad():
        for name in ("a", "b"):
            m[0].lora_A[name].weight.fill_(0.5)
            m[0].lora_B[name].weight.fill_(2**-10)
            m[0].scaling[name] = 8.0
    if pinned:
        _pin(m)
    x = torch.full((2, 64), 1500.0, dtype = torch.float16)
    ref = _stock(m, x)
    with torch.no_grad():
        out = m(x)
    assert la.CALLS == [1, 0]
    assert torch.isfinite(ref).all() and torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref.float(), rtol = 2**-8, atol = 1.0)


def test_meta_tensors_run_peft_not_an_autocast_error():
    """meta has no autocast dispatch key: asking whether autocast is on for it raises, and the patch is global."""
    m = _model().to("meta")
    x = torch.empty(2, 64, device = "meta")
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 96) and y.device.type == "meta"


# Inductor's CPU code needs a C++ compiler, which Windows runners lack; the functionalised graph runs either way
_BACKEND = "aot_eager" if os.name == "nt" else "inductor"


def _radeon(monkeypatch):
    """The in-place sum as on Radeon, on this machine's CPU."""
    monkeypatch.setattr(la, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(la, "_OP", [None])
    assert la.install() and la._OP[0] is not None
    assert not la._in_place(torch.zeros(1))  # CPU layers of a ROCm build keep addmm
    monkeypatch.setattr(la, "_in_place", lambda out: True)


def _keeps(monkeypatch, base, kind):
    """Make ``base`` hand out a tensor something else still reads; what it reads."""
    kept = []
    if kind == "hook":
        base.register_forward_hook(lambda _m, _a, out: kept.append(out))
    elif kind == "global hook":
        keep = lambda m, _a, out: kept.append(out) if m is base else None  # noqa: E731
        monkeypatch.setattr(torch.nn.modules.module, "_global_forward_hooks", {0: keep})
    elif kind == "own forward":  # a shared buffer, returned as a view
        buf = base(torch.randn(6, 64)).detach()
        kept.append(buf)
        base.forward = lambda x: buf[: x.shape[0]]
    else:

        class Cached(type(base)):
            def forward(self, x):
                if not kept:
                    kept.append(super().forward(x))
                return kept[0]

        base.__class__ = Cached
    return kept


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("adapters", [("a",), ("a", "b")])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("compiled", [False, True])
def test_the_sum_runs_in_the_base_outputs_memory_with_the_same_bits(
    monkeypatch, dtype, adapters, pinned, compiled
):
    m = _model(dtype = dtype, adapters = adapters)
    if pinned:
        _pin(m)
    x = torch.randn(6, 64, dtype = dtype)
    with torch.no_grad():
        want = m(x)
    _radeon(monkeypatch)
    if compiled:
        writes = []
        real = torch.Tensor.addmm_
        spy = lambda out, *a, **k: writes.append(out.data_ptr()) or real(out, *a, **k)  # noqa: E731
        run = torch.compile(m, backend = _BACKEND)
        with torch.no_grad():
            run(x)
            monkeypatch.setattr(torch.Tensor, "addmm_", spy)
            got = run(x)
        assert writes == [got.data_ptr()]
    else:
        out = []
        linear = torch.nn.functional.linear
        monkeypatch.setattr(
            torch.nn.functional, "linear", lambda *a, **k: out.append(linear(*a, **k)) or out[-1]
        )
        with torch.no_grad():
            got = m(x)
        assert got.data_ptr() == out[0].data_ptr()
    assert torch.equal(got, want)


@pytest.mark.parametrize("kind", ["hook", "global hook", "own forward", "subclass"])
def test_a_base_output_with_another_reader_is_not_written(monkeypatch, kind):
    _radeon(monkeypatch)
    m = _model()
    x = torch.randn(6, 64)
    want_kept = _keeps(monkeypatch, m[0].base_layer, kind)
    with torch.no_grad():
        first = m(x)
        before = want_kept[0].clone()
        assert torch.equal(m(x), first)
    assert torch.equal(want_kept[0], before) and not torch.equal(before[:6], first)


def test_a_compiled_sum_copies_a_base_output_that_is_read_again_or_is_a_view(monkeypatch):
    _radeon(monkeypatch)

    class Reads(torch.nn.Module):
        def __init__(self, view):
            super().__init__()
            self.m, self.view = _model(), view
            self.register_buffer("buf", torch.randn(6, 96))

        def forward(self, x):
            layer = self.m[0]
            base = self.buf[: x.shape[0]] if self.view else layer.base_layer(x)
            return la.add_adapters(layer, x, base), base * 2

    for view in (False, True):
        mod, x = Reads(view), torch.randn(6, 64)
        buf = mod.buf.clone()
        with torch.no_grad():
            want = mod(x)
            got = torch.compile(mod, backend = _BACKEND)(x)
        assert all(torch.allclose(a, b, atol = 1e-5) for a, b in zip(got, want))
        assert torch.equal(mod.buf, buf)


@pytest.mark.parametrize("rocm", [False, True])
def test_only_a_radeon_card_adds_in_place(monkeypatch, rocm):
    monkeypatch.setattr(la, "is_rocm_torch", lambda _torch: rocm)
    monkeypatch.setattr(la, "_OP", [None])
    assert la.install()
    on = lambda device: la._in_place(types.SimpleNamespace(device = torch.device(device)))  # noqa: E731
    assert [on(d) for d in ("cuda", "cpu", "mps")] == [rocm, False, False]


@pytest.mark.parametrize("adapters", [("a",), ("a", "b")])
@pytest.mark.parametrize("compiled", [False, True])
def test_an_nvidia_or_cpu_layer_keeps_the_addmm(monkeypatch, adapters, compiled):
    monkeypatch.setattr(la, "is_rocm_torch", lambda _torch: False)
    monkeypatch.setattr(la, "_OP", [None])
    assert la.install()
    m, x, nodes, sums = _model(adapters = adapters), torch.randn(6, 64), [], []

    def graph(gm, _inputs):
        nodes.extend(str(n.target) for n in gm.graph.nodes)
        return gm

    real = torch.addmm
    monkeypatch.setattr(torch.Tensor, "addmm_", lambda *a, **k: pytest.fail("written in place"))
    if not compiled:
        monkeypatch.setattr(torch, "addmm", lambda *a, **k: sums.append(1) or real(*a, **k))
    with torch.no_grad():
        (torch.compile(m, backend = graph) if compiled else m)(x)
    if compiled:
        assert sum("addmm" in n for n in nodes) == 1, nodes
        assert not any("clone" in n or "lora_addmm_" in n for n in nodes)
    else:
        assert sums == [1]
