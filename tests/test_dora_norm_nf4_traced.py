# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A traced DoRA forward over an NF4 base hands the packed weight to the norm op: nothing is unpacked in the graph,
and the op unpacks once per optimizer step. The norm equals the one of the unpacked weight."""

import importlib.util
import os
import sys
import types

import pytest
import torch

peft = pytest.importorskip("peft")
bnb = pytest.importorskip("bitsandbytes")
import unsloth  # noqa: E402, F401
from peft.tuners.lora import dora as peft_dora  # noqa: E402

from unsloth.kernels import utils  # noqa: E402

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "kernels", "dora.py"
)
OUT, IN, R = 48, 64, 4


class _Packed(torch.nn.Parameter):
    pass


@pytest.fixture
def dora_mod(monkeypatch):
    original = peft_dora.DoraLinearLayer.forward
    original = getattr(original, "_unsloth_original", original)
    monkeypatch.setattr(peft_dora.DoraLinearLayer, "forward", original)
    for name in ("FACTORED_NORM", "NORM_CACHE", "TRACED_DEQUANT"):
        monkeypatch.delenv("UNSLOTH_DORA_" + name, raising = False)
    ops = torch.ops.unsloth.__dict__
    monkeypatch.setitem(ops, "_dora_norm_impl", ops.get("_dora_norm_impl"))
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_nf4", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if not mod._HAS_NORM_OP:
        pytest.skip(reason = "torch without the cudagraph_unsafe tag registers no op")
    calls = {"op": 0, "graph": 0}

    def fast_dequantize(weight, quant_state):
        if torch.compiler.is_compiling():
            calls["graph"] += 1
            return bnb.functional.dequantize_4bit(weight, quant_state)
        calls["op"] += 1
        return utils.fast_dequantize(weight, quant_state)

    helpers = types.SimpleNamespace(
        _TRACE = True,
        _TRACE_BF16 = True,
        _float_packed_as_uint8 = lambda w: w.view(torch.uint8),
        _eligible = lambda layer, x, w, qs: True,
    )
    mod._NF4 = (
        helpers,
        types.SimpleNamespace(
            fast_dequantize = fast_dequantize,
            _unpack_quant_state = utils._unpack_quant_state,
            bnb_functional = bnb.functional,
        ),
    )
    assert mod.patch_peft_dora_factored_norm()
    yield mod, calls
    torch._dynamo.reset()


def _base(nested = True, storage = None):
    dense = torch.randn(OUT, IN, generator = torch.Generator().manual_seed(0)).to(torch.bfloat16)
    packed, state = bnb.functional.quantize_4bit(
        dense, compress_statistics = nested, quant_type = "nf4", blocksize = 64
    )
    state.dtype = torch.bfloat16
    bytes_ = packed
    if storage is not None:
        packed = packed.reshape(-1).view(storage).unsqueeze(-1)
    layer = torch.nn.Module()
    layer.weight = _Packed(packed, requires_grad = False)
    layer.weight.quant_state = state
    layer.bias = None
    unpacked = bnb.functional.dequantize_4bit(bytes_, state).to(torch.bfloat16)
    return layer, unpacked


def _dora():
    torch.manual_seed(1)
    lora_A = torch.nn.Linear(IN, R, bias = False)
    lora_B = torch.nn.Linear(R, OUT, bias = False)
    layer = peft_dora.DoraLinearLayer(fan_in_fan_out = False)
    layer.weight = torch.nn.Parameter(torch.rand(OUT) + 1)
    return layer, lora_A, lora_B


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("nested, storage", [(True, None), (False, None), (True, torch.bfloat16)])
def test_forward_unpacks_once_per_optimizer_step(dora_mod, nested, storage, backend):
    mod, calls = dora_mod
    base, unpacked = _base(nested, storage)
    dora, lora_A, lora_B = _dora()
    x = torch.randn(3, IN)
    params = [lora_A.weight, lora_B.weight, dora.weight]

    def forward(x):
        kwargs = dict(lora_A = lora_A, lora_B = lora_B, scaling = 2.0, base_layer = base)
        return dora(x, base_result = torch.nn.functional.linear(x, unpacked.float()), **kwargs)

    def expected(x):
        norm = mod.factored_dora_weight_norm(
            unpacked, lora_A.weight, lora_B.weight, 2.0, torch.float32
        )
        scale = dora.weight / norm
        return (scale - 1) * (x @ unpacked.float().t()) + scale * lora_B(lora_A(x)) * 2.0

    compiled = torch.compile(forward, backend = backend, fullgraph = True)
    opt = torch.optim.SGD(params, lr = 0.1)
    for step in range(3):
        for _ in range(2):
            out, ref = compiled(x), expected(x)
            torch.testing.assert_close(out, ref)
            grads = torch.autograd.grad(out.square().sum(), params)
            for g, r in zip(grads, torch.autograd.grad(ref.square().sum(), params)):
                torch.testing.assert_close(g, r)
        assert calls == {"op": step + 1, "graph": 0}
        for p, g in zip(params, grads):
            p.grad = g
        opt.step()


def test_dropout_reads_the_weight_but_the_op_unpacks_its_own(dora_mod):
    mod, calls = dora_mod
    base, unpacked = _base()
    dora, lora_A, lora_B = _dora()
    x = torch.randn(3, IN)
    seen = []

    def backend(gm, inputs):
        seen.extend(n for n in gm.graph.nodes if "dora_cached_weight_norm" in str(n.target))
        return gm

    # Without base_result (dropout), PEFT multiplies x with the weight itself.
    fn = torch.compile(
        lambda x: dora(x, lora_A = lora_A, lora_B = lora_B, scaling = 2.0, base_layer = base),
        backend = backend,
        fullgraph = True,
    )
    norm = mod.factored_dora_weight_norm(unpacked, lora_A.weight, lora_B.weight, 2.0, torch.float32)
    scale = dora.weight / norm
    ref = (scale - 1) * (x @ unpacked.float().t()) + scale * lora_B(lora_A(x)) * 2.0
    torch.testing.assert_close(fn(x), ref)
    assert calls["op"] == 1
    assert [n.args[0] for n in seen] == [None]


def test_other_cases_keep_the_weight(dora_mod):
    mod, _ = dora_mod
    base, _ = _base()
    _, lora_A, lora_B = _dora()
    x = torch.randn(3, IN)
    seen = {}

    @torch.compile(backend = "eager", fullgraph = True)
    def probe(x, half):
        args = (base, x, lora_A.weight, lora_B.weight, 2.0)
        seen[half] = mod._traced_nf4_norm(*args, half) is None
        return x * 1

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        probe(x, dtype)
    # float16 inputs over a bfloat16 weight: the norm casts the weight first.
    assert seen == {torch.float32: False, torch.bfloat16: False, torch.float16: True}
    assert mod._traced_nf4_norm(base, x, lora_A.weight, lora_B.weight, 2.0, torch.bfloat16) is None
