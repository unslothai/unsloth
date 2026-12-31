# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import types

import numpy as np
import pytest
import torch
import unsloth  # noqa: F401

peft = pytest.importorskip("peft")

from unsloth.kernels import fast_lora as FL  # noqa: E402
from unsloth.kernels import gguf_reference as ref  # noqa: E402
from unsloth.models import gguf_packed as gp  # noqa: E402
from unsloth_zoo import compiler  # noqa: E402

N = K = 256
SMALL = 0.0002


@pytest.fixture(autouse = True)
def _unsloth_peft_forwards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "UNSLOTH_GGUF_FUSED_LORA", "1"
    )  # on the packed blocks too: the CPU has no int8 kernels
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})
    FL.PACKED_GGUF_LORA_STATS.clear()
    yield
    for cls, forward in saved:
        if forward is not None:
            cls.forward = forward


def _gguf(name, seed = 0):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(seed).integers(0, 256, size = (N * K // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in {"Q4_K": (0, 2), "Q6_K": (208,), "IQ4_XS": (0,)}[name]:
        raw[:, offset : offset + 2] = scale
    packed = torch.from_numpy(raw.reshape(N, ref.row_bytes(t, K)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, K, N, compute_dtype = torch.bfloat16)


BASES = {n: (lambda n = n: _gguf(n)) for n in ("Q4_K", "Q6_K", "IQ4_XS")}


def _dense(base):
    if isinstance(base, gp.UnslothGGUFLinear):
        return base.dequantize_weight(torch.bfloat16)
    return base.weight.detach()


def _lora(
    base,
    enable = True,
    **config,
):
    torch.manual_seed(0)
    model = peft.get_peft_model(
        torch.nn.Sequential(base),
        peft.LoraConfig(r = 8, lora_alpha = 8, target_modules = ["0"], **config),
    )
    layer = model.base_model.model[0]
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    with torch.no_grad():
        b.normal_()
        b.mul_(SMALL * _dense(base).float().norm() / (b @ a).norm())
    if enable:
        assert gp.mark_gguf_fused_lora(model) == 1
    return model.train(), layer


def _run(call, x, dy):
    x = x.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        y = call(x)
    y.backward(dy)
    return y.detach(), x.grad


def _data(rows = 4096):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, rows, K, generator = g).to(torch.bfloat16)
    return x, (torch.randn(1, rows, N, generator = g) * 1e-3).to(torch.bfloat16)


def _share(change, exact):
    return float((change.double() * exact.double()).sum() / exact.double().square().sum())


def _shares(layer, call, x, dy):
    a = layer.lora_A["default"].weight.detach().to(torch.bfloat16).float()
    b = layer.lora_B["default"].weight.detach().to(torch.bfloat16).float()
    y, dx = _run(call, x, dy)
    kept = layer.lora_B["default"].weight.detach().clone()
    with torch.no_grad():
        layer.lora_B["default"].weight.zero_()
    y0, dx0 = _run(call, x, dy)
    with torch.no_grad():
        layer.lora_B["default"].weight.copy_(kept)
    return (
        _share(y.float() - y0.float(), (x.float() @ a.t()) @ b.t()),
        _share(dx.float() - dx0.float(), (dy.float() @ b) @ a),
    )


@pytest.mark.parametrize("name", list(BASES))
def test_a_small_lora_keeps_its_effect(name):
    model, layer = _lora(BASES[name]())
    x, dy = _data()
    for share in _shares(layer, model, x, dy):
        assert 0.9 < share < 1.1
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 2


@pytest.mark.parametrize("name", list(BASES))
def test_peft_order_drops_most_of_it(name, monkeypatch):
    # Base first, then the LoRA: what PEFT does, and what GRPO with vLLM asks for.
    monkeypatch.setattr("unsloth.kernels.utils.LORA_FUSED_PASSES", False)
    model, layer = _lora(BASES[name](), enable = False)
    x, dy = _data()
    for share in _shares(layer, model, x, dy):
        assert share < 0.3


@pytest.mark.parametrize("name", list(BASES))
def test_peft_forward_keeps_a_small_lora_in_the_output(name):
    model, layer = _lora(BASES[name](), enable = False)
    assert 0.9 < _shares(layer, model, *_data())[0] < 1.1
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 0  # not the fused operator: PEFT's own forward


@pytest.mark.parametrize("reordered", [False, True])
@pytest.mark.parametrize("name", list(BASES))
@torch.no_grad()
def test_peft_eval_and_prefill_keep_the_training_rounding(name, reordered):
    base = BASES[name]()
    if reordered:
        order = torch.randperm(K, generator = torch.Generator().manual_seed(2))
        base = gp.UnslothGGUFLinear.from_packed(
            base.weight_packed,
            base.ggml_type,
            K,
            N,
            input_permutation = order,
            compute_dtype = torch.bfloat16,
        )
    model, _ = _lora(base, enable = False)
    for rows in (2, 4, 8, 16, 300):
        x, _ = _data(rows)
        with torch.autocast("cpu", dtype = torch.bfloat16):
            expected = model.train()(x)
            actual = model.eval()(x)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("name", list(BASES))
def test_as_a_dense_base_of_the_same_weight(name):
    model, layer = _lora(BASES[name]())
    x, dy = _data(300)
    y, dx = _run(model, x, dy)
    A, B = (layer.lora_A["default"].weight, layer.lora_B["default"].weight)
    w = _dense(layer.base_layer)
    x2 = x.clone().requires_grad_(True)
    grads = A.grad.clone(), B.grad.clone()
    A.grad = B.grad = None
    plain = FL._apply(FL.LoRA_W, x2, w, None, A, B, 1.0)
    plain.backward(dy)
    for got, want in ((y, plain), (dx, x2.grad), (grads[0], A.grad), (grads[1], B.grad)):
        assert torch.equal(got, want)


@pytest.mark.parametrize("why", ["dropout", "bias", "eval", "dora", "disabled", "two_adapters"])
def test_other_layers_keep_peft_forward(why):
    x, _ = _data(16)

    def output(enable):
        config = {
            "dropout": dict(lora_dropout = 0.1),
            "bias": dict(lora_bias = True),
            "dora": dict(use_dora = True),
        }
        model, layer = _lora(_gguf("Q4_K"), enable = enable, **config.get(why, {}))
        if why == "eval":
            model.eval()
        if why == "two_adapters":
            model.add_adapter("second", peft.LoraConfig(r = 4, target_modules = ["0"]))
            model.base_model.set_adapter(["default", "second"])
        torch.manual_seed(3)
        context = model.disable_adapter() if why == "disabled" else contextlib.nullcontext()
        with context, torch.autocast("cpu", dtype = torch.bfloat16):
            return model(x)

    assert torch.equal(output(True), output(False))
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 0


def test_the_automatic_int8_base_covers_marked_layers(monkeypatch):
    model, layer = _lora(_gguf("Q4_K"))
    assert gp._gguf_int8_fused_bases(model) == set()
    assert gp._marked_gguf_bases(model) == {id(layer.base_layer)}
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED_LORA", "0")
    assert gp.mark_gguf_fused_lora(model) == 0
    assert gp._marked_gguf_bases(model) == set()


@pytest.mark.parametrize("name", list(BASES))
def test_compiled(name):
    if not FL.TRACE_LORA_FUNCTIONS:
        pytest.skip("LoRA functions are traced from torch 2.11 on")
    model, layer = _lora(BASES[name]())
    x, dy = _data(512)
    y, dx = _run(model, x, dy)
    torch._dynamo.reset()
    cy, cdx = _run(torch.compile(layer, backend = "aot_eager"), x, dy)
    assert _share(cdx.float(), dx.float()) == pytest.approx(1, abs = 1e-3)
    assert torch.allclose(cy.float(), y.float(), rtol = 0.02, atol = 1e-2)
    for share in _shares(layer, torch.compile(layer, backend = "aot_eager"), *_data()):
        assert 0.9 < share < 1.1


def test_by_default_only_an_int8_base_takes_the_fused_op(monkeypatch):
    x, dy = _data(300)
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED_LORA", "auto")
    model, layer = _lora(_gguf("Q4_K"))
    plain, _ = _lora(_gguf("Q4_K"), enable = False)
    for got, want in zip(_run(model, x, dy), _run(plain, x, dy)):
        assert torch.equal(got, want)
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 0
    layer.base_layer.__dict__["_unsloth_gguf_int8_codes"] = ()
    _run(model, x, dy)
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 1


def test_the_state_of_a_gguf_base_adds_the_lora_first():
    base = _gguf("Q4_K").train()
    state, w = base.mxfp4_quant_state(), base.dequantize_weight(torch.bfloat16)
    g = torch.Generator().manual_seed(2)
    x, xa = (torch.randn(300, n, generator = g).to(torch.bfloat16) for n in (K, 8))
    bt = torch.randn(8, N, generator = g).to(torch.bfloat16)
    packed = base.weight_packed
    first = torch.empty(300, N, dtype = torch.bfloat16).addmm_(xa, bt, alpha = 0.5, beta = 0)
    assert torch.equal(state.lora_first(x, packed, xa, bt, 0.5), torch.addmm(first, x, w.t()))
    assert torch.equal(state.dgrad_accum(x, packed, first.clone()), torch.addmm(first, x, w))
    assert torch.equal(state.dgrad(x, packed), x @ w)
    base.eval()
    # Outside training the packed kernels, which take no LoRA term, keep short prompts.
    plain = state.matmul(x, packed).addmm_(xa, bt, alpha = 0.5)
    assert torch.equal(state.lora_first(x, packed, xa, bt, 0.5), plain)


def _chain(depth = 5):
    model = torch.nn.Sequential(*[_gguf("Q4_K", seed) for seed in range(depth)])
    targets = [str(i) for i in range(depth)]
    model = peft.get_peft_model(model, peft.LoraConfig(r = 8, target_modules = targets))
    assert gp.mark_gguf_fused_lora(model) == depth
    for layer in model.base_model.model:
        layer.base_layer.__dict__["_unsloth_gguf_int8_codes"] = ()
    return model.train()


def test_every_int8_layer_of_a_chain_takes_the_fused_op(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED_LORA", "auto")
    model = _chain()
    _run(model, *_data(16))
    assert dict(FL.PACKED_GGUF_LORA_STATS) == {"fused": 5}


def test_a_layer_the_active_adapter_does_not_target_runs_its_base(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED_LORA", "auto")
    model = _chain()
    model.add_adapter("second", peft.LoraConfig(r = 4, target_modules = ["1", "3"]))
    model.set_adapter("second")
    x, dy = _data(16)
    y, dx = _run(model, x, dy)
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 2
    assert y.isfinite().all() and dx.isfinite().all()
    first = model.base_model.model[0]
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert torch.equal(first(x), first.base_layer(x))


@pytest.mark.parametrize("name", list(BASES))
@torch.no_grad()
def test_one_token_steps_of_generate_keep_a_small_lora(name):
    from unsloth.kernels import gguf_generic_decode as gd

    model, layer = _lora(BASES[name](), enable = False)
    model.eval()
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    x = _data(2048)[0].transpose(0, 1)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        y = gd._lora_first(layer.base_layer, x, a, b, layer.scaling["default"])
        y0 = gd._lora_first(layer.base_layer, x, a, torch.zeros_like(b), layer.scaling["default"])
    assert y.shape == (2048, 1, N)
    exact = (x.float() @ a.bfloat16().float().t()) @ b.bfloat16().float().t()
    assert 0.9 < _share(y.float() - y0.float(), exact) < 1.1


@pytest.mark.parametrize("mode", ["auto", "1"])
def test_offloaded_layers_share_the_graphs_of_those_on_the_card(monkeypatch, mode):
    if not FL.TRACE_LORA_FUNCTIONS:
        pytest.skip("LoRA functions are traced from torch 2.11 on")
    monkeypatch.setenv("UNSLOTH_GGUF_FUSED_LORA", mode)
    layers = torch.nn.ModuleList(
        [torch.nn.ModuleDict({"proj": _gguf("Q4_K", seed)}) for seed in range(3)]
    )
    model = peft.get_peft_model(
        torch.nn.ModuleDict({"layers": layers}), peft.LoraConfig(r = 8, target_modules = ["proj"])
    ).train()
    layers.__dict__["_unsloth_block_swap"] = types.SimpleNamespace(indices = [1])
    projs = [layer["proj"] for layer in layers]
    on_card = {id(proj.base_layer) for proj in (projs[0], projs[2])}
    gp.mark_gguf_fused_lora(model)
    assert gp._marked_gguf_bases(model) == on_card
    if mode == "1":
        # This forward reads the packed blocks itself: only for layers on the card.
        assert "_unsloth_fused_lora_forward" not in projs[1].base_layer.__dict__
        return
    torch._dynamo.reset()
    counter = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
    # As in a decoder layer: one function, the module an argument.
    compiled = torch.compile(lambda proj, x: proj(x), backend = counter)
    x, dy = _data(64)
    for proj in projs:
        for got, want in zip(_run(lambda x: compiled(proj, x), x, dy), _run(proj, x, dy)):
            assert torch.equal(got, want)
    assert counter.frame_count == 1
    # Layers may change places between the card and host RAM during a run.
    layers.__dict__["_unsloth_block_swap"].indices = [0, 2]
    gp.mark_gguf_fused_lora(model)
    assert gp._marked_gguf_bases(model) == {id(projs[1].base_layer)}
    for proj in projs:
        _run(lambda x: compiled(proj, x), x, dy)
    assert counter.frame_count == 1
    assert FL.PACKED_GGUF_LORA_STATS["fused"] == 0
