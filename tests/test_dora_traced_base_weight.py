# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")


def _load(monkeypatch, env = None):
    if env is None:
        monkeypatch.delenv("UNSLOTH_DORA_TRACED_DEQUANT", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DORA_TRACED_DEQUANT", env)
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_traced_nf4", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _QuantState:
    dtype = torch.float16


class _Packed(torch.nn.Parameter):
    pass


def _layer():
    layer = torch.nn.Module()
    weight = _Packed(torch.arange(8, dtype = torch.uint8).reshape(4, 2), requires_grad = False)
    weight.quant_state = _QuantState()
    layer.weight = weight
    return layer


def _stub_helpers(
    mod,
    eligible = True,
    trace = True,
):
    calls = {"dequant": 0}

    def fast_dequantize(weight, quant_state):
        calls["dequant"] += 1
        return weight.to(torch.float16) * 2

    O = types.SimpleNamespace(
        _TRACE = trace,
        _TRACE_BF16 = True,
        _float_packed_as_uint8 = lambda w: w,
        _eligible = lambda self, x, w, qs: eligible,
    )
    U = types.SimpleNamespace(fast_dequantize = fast_dequantize)
    mod._NF4 = (O, U)
    return calls


def _traced(mod, layer, x):
    out = {}

    def fn(x):
        w = mod._traced_base_weight(layer, x)
        out["none"] = w is None
        return x * 1 if w is None else x + w.sum()

    torch._dynamo.reset()
    torch.compile(fn, backend = "eager", fullgraph = True)(x)
    return out["none"]


def test_traced_call_takes_the_nf4_kernel(monkeypatch):
    mod = _load(monkeypatch)
    calls = _stub_helpers(mod)
    assert _traced(mod, _layer(), torch.ones(2)) is False
    assert calls["dequant"] == 1


def test_kill_switch_keeps_peft_dequant(monkeypatch):
    mod = _load(monkeypatch, env = "0")
    calls = _stub_helpers(mod)
    assert _traced(mod, _layer(), torch.ones(2)) is True
    assert calls["dequant"] == 0


def test_eager_and_ineligible_keep_peft_dequant(monkeypatch):
    mod = _load(monkeypatch)
    calls = _stub_helpers(mod)
    assert mod._traced_base_weight(_layer(), torch.ones(2)) is None
    _stub_helpers(mod, eligible = False)
    assert _traced(mod, _layer(), torch.ones(2)) is True
    _stub_helpers(mod, trace = False)
    assert _traced(mod, _layer(), torch.ones(2)) is True
    assert calls["dequant"] == 0


def test_unquantized_weight_is_used_as_is(monkeypatch):
    mod = _load(monkeypatch)
    calls = _stub_helpers(mod)
    plain = torch.nn.Linear(2, 4)
    assert _traced(mod, plain, torch.ones(2)) is False
    hqq = torch.nn.Linear(2, 4)
    hqq.W_q = torch.zeros(1)
    assert _traced(mod, hqq, torch.ones(2)) is True
    assert calls["dequant"] == 0
    mod = _load(monkeypatch, env = "0")
    assert _traced(mod, plain, torch.ones(2)) is True


@pytest.mark.parametrize(
    "dtype",
    [torch.int32, torch.uint8] + ([torch.float8_e4m3fn] if hasattr(torch, "float8_e4m3fn") else []),
)
def test_packed_or_fp8_plain_weight_keeps_peft_dequant(monkeypatch, dtype):
    # Packed int4 words (int32) and fp8 linears store a plain Parameter: it is not the dense weight.
    mod = _load(monkeypatch)
    calls = _stub_helpers(mod, eligible = False)
    layer = torch.nn.Linear(2, 4)
    layer.weight = torch.nn.Parameter(torch.zeros(4, 2).to(dtype), requires_grad = False)
    assert _traced(mod, layer, torch.ones(2)) is True
    assert calls["dequant"] == 0
    for dense in (torch.float16, torch.bfloat16, torch.float32):
        layer.weight = torch.nn.Parameter(torch.zeros(4, 2, dtype = dense), requires_grad = False)
        assert _traced(mod, layer, torch.ones(2)) is False


def test_standalone_keeps_peft_dequant(monkeypatch):
    mod = _load(monkeypatch)
    assert mod._nf4_helpers() is None
    assert mod._NF4 is None
    assert _traced(mod, _layer(), torch.ones(2)) is True


def _graph_breaks_of_dora_forward(monkeypatch, env):
    peft = pytest.importorskip("peft")
    from peft.tuners.lora import dora as peft_dora

    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    calls = []
    real_dequantize = peft_dora.dequantize_module_weight

    def dequantize(module):
        calls.append(1)
        return real_dequantize(module)

    monkeypatch.setattr(peft_dora, "dequantize_module_weight", dequantize)
    monkeypatch.delenv("UNSLOTH_DORA_FACTORED_NORM", raising = False)
    mod = _load(monkeypatch, env = env)
    assert mod.patch_peft_dora_factored_norm()

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(32, 48, bias = False)).to(torch.bfloat16)
    cfg = peft.LoraConfig(
        r = 4, lora_alpha = 8, use_dora = True, target_modules = ["0"], init_lora_weights = False
    )
    layer = peft.get_peft_model(net, cfg).to(torch.bfloat16).base_model.model[0]
    magnitude = layer.lora_magnitude_vector["default"]
    x = torch.randn(2, 32, dtype = torch.bfloat16)

    def fn(x):
        base = layer.base_layer(x)
        return magnitude(
            x,
            lora_A = layer.lora_A["default"],
            lora_B = layer.lora_B["default"],
            scaling = layer.scaling["default"],
            base_layer = layer.base_layer,
            base_result = base,
        )

    eager = fn(x)
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    calls.clear()
    traced = torch.compile(fn, backend = "eager")(x)
    torch.testing.assert_close(traced, eager)
    return sum(counters["graph_break"].values()), len(calls)


def test_traced_dora_forward_has_no_graph_break(monkeypatch):
    # The default reads the weight in the trace and never reaches PEFT's dequantize_module_weight.
    assert _graph_breaks_of_dora_forward(monkeypatch, None) == (0, 0)
    # Negative control: with the kill switch the compiled forward takes PEFT's dequantize. Whether that breaks the
    # graph on a plain Linear depends on the torch version (torch 2.10 traces it), so the route is what is asserted.
    _, calls = _graph_breaks_of_dora_forward(monkeypatch, "0")
    assert calls > 0
