# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed GGUF under PEFT's LoRA forward (FastModel) rounds base + LoRA once."""

import types

import numpy as np
import pytest
import torch
import unsloth  # noqa: F401
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

BF16 = torch.bfloat16
N, K, M = 192, 256, 2048


def _gguf(
    name,
    permute = False,
    bias = False,
):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(0).integers(0, 256, size = (N * K // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in {"Q4_K": (0, 2), "Q6_K": (208,)}[name]:
        raw[:, offset : offset + 2] = scale
    packed = torch.from_numpy(raw.reshape(N, ref.row_bytes(t, K)).copy())
    g = torch.Generator().manual_seed(3)
    return gp.UnslothGGUFLinear.from_packed(
        packed,
        t,
        K,
        N,
        bias = torch.randn(N, generator = g).to(BF16) if bias else None,
        input_permutation = torch.randperm(K, generator = g) if permute else None,
        compute_dtype = BF16,
    ).train()


def _tensors(layer):
    g = torch.Generator().manual_seed(1)
    w = layer.dequantize_weight(BF16)
    x = torch.randn(M, K, generator = g).to(BF16)
    exact = x.float() @ w.float().t()
    # Under half a bf16 step of base output.
    delta = (torch.randn(M, N, generator = g) * exact.abs().mean() * 4e-4).to(BF16)
    return w, x, delta, exact, torch.randn(M, N, generator = g).to(BF16)


def _kept(y, exact, delta):
    """Share of the LoRA term left in y."""
    term = delta.float()
    return float(((y.float() - exact.to(BF16).float()) * term).sum() / term.square().sum())


def _check(call, w, x, delta, exact, dy):
    x, start = x.clone().requires_grad_(True), delta.clone().requires_grad_(True)
    y = call(x, start * 1)
    dx, dd = torch.autograd.grad(y, (x, start), dy)
    assert 0.8 < _kept(y.detach(), exact, delta) < 1.2
    assert _kept(exact.to(BF16) + delta, exact, delta) < 0.6  # the order it replaces
    assert torch.equal(dd, dy)
    assert (dx.float() - dy.float() @ w.float()).norm() < 0.01 * dx.float().norm()
    y = call(x.detach(), start * 1)
    assert torch.equal(torch.autograd.grad(y, start, dy)[0], dy)


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("name, permute", [("Q4_K", False), ("Q6_K", False), ("Q4_K", True)])
def test_the_lora_term_is_added_before_the_rounding(name, permute, recompute, monkeypatch):
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [recompute])
    layer = _gguf(name, permute, bias = True)
    # bias is already in delta.
    _check(lambda x, delta: layer._unsloth_lora_add(x)(delta), *_tensors(layer))


@pytest.mark.parametrize("recompute", [False, True])
def test_compiled(recompute, monkeypatch):
    monkeypatch.setattr(gp, "_IN_CHECKPOINT_RECOMPUTE", [recompute])
    layer = _gguf("Q4_K")
    add = torch.compile(
        lambda x, delta: layer._unsloth_lora_add(x)(delta), backend = "aot_eager", fullgraph = True
    )
    _check(add, *_tensors(layer))


def test_int8_codes(monkeypatch):
    layer = _gguf("Q4_K")
    w, x, delta, exact, dy = _tensors(layer)
    layer.__dict__["_unsloth_gguf_int8_ok"] = True
    monkeypatch.setattr(gp.GgufInt8PackedState, "_int8", lambda self, X: True)
    monkeypatch.setattr(gp.GgufInt8PackedState, "_codes", lambda self: (w, w[:, 0]))
    kernels, calls = gp._int8_kernels(), []
    monkeypatch.setattr(
        kernels,
        "int8_lora_fwd",
        lambda x, wq, ws, delta = None: calls.append(1) or torch.addmm(delta, x, w.t()),
    )
    monkeypatch.setattr(kernels, "int8_lora_dgrad", lambda dy, *rest: dy @ w)
    _check(lambda x, delta: layer._unsloth_lora_add(x)(delta), w, x, delta, exact, dy)
    assert len(calls) == 2


@pytest.mark.parametrize("after_eval", [False, True])
def test_a_tensor_parallel_shard(after_eval):
    from peft import LoraConfig, inject_adapter_in_model
    from unsloth.models import tp_native as tp

    model = torch.nn.Sequential(_gguf("Q4_K"))
    layer = inject_adapter_in_model(LoraConfig(r = 8, target_modules = ["0"]), model)[0].train()
    base = layer.base_layer

    def build(base, shard):
        return gp.UnslothGGUFLinear.from_packed(shard, base.ggml_type, K, N, compute_dtype = BF16)

    tp._set_local_base(base, "weight_packed", build)
    layer._unsloth_tp_style = tp.COLWISE
    w, x, _, exact, dy = _tensors(base)
    A, B = (lora["default"].weight for lora in (layer.lora_A, layer.lora_B))
    with torch.no_grad():
        for p in (A, B):
            p.data = p.data.to(BF16)
        g = torch.Generator().manual_seed(5)
        A.normal_(generator = g)
        B.normal_(generator = g)
        # Under half a bf16 step of the base output.
        B.mul_(
            4e-4 * exact.abs().mean() / ((x.float() @ A.float().t()) @ B.float().t()).abs().mean()
        )
        if after_eval:
            tp._tp_projection_compute(layer.eval(), x)
            layer.train()
    term = ((x.float() @ A.float().t()) @ B.float().t() * layer.scaling["default"]).detach()
    x = x.clone().requires_grad_(True)
    y = tp._tp_projection_compute(layer, x)
    assert 0.8 < _kept(y.detach(), exact, term) < 1.2
    assert _kept(exact.to(BF16) + term.to(BF16), exact, term) < 0.6
    dx = torch.autograd.grad(y, x, dy)[0]
    assert (dx.float() - dy.float() @ w.float()).norm() < 0.02 * dx.float().norm()


def test_declines_what_it_cannot_do():
    layer = _gguf("Q4_K")
    assert layer._unsloth_lora_add(torch.zeros(4, K // 2, dtype = BF16)) is None
    assert layer._unsloth_lora_add(torch.zeros(4, K, dtype = BF16, device = "meta")) is None


@pytest.mark.parametrize("training", [False, True])
def test_eval_declines_on_radeon_and_with_an_older_zoo(training, monkeypatch):
    layer = _gguf("Q4_K").train(training)
    x = types.SimpleNamespace(shape = (4, K), dtype = BF16, device = torch.device("cpu"), is_cuda = True)
    ops = types.SimpleNamespace(**vars(gp.gguf_ops()))
    ops.fused_bias_per_value = True
    monkeypatch.setattr(gp, "gguf_ops", lambda: ops)
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    assert layer._unsloth_lora_add(x) is not None
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    for timed in (False, True):
        monkeypatch.setattr(gp, "_eval_joins_lora", lambda device, timed = timed: timed)
        assert (layer._unsloth_lora_add(x) is not None) == (training or timed)
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    ops.fused_bias_per_value = False
    assert (layer._unsloth_lora_add(x) is not None) == training


@pytest.mark.parametrize(
    "arch, rocm, switch, joins",
    [
        ("gfx1201", True, None, True),
        ("gfx1201:xnack-", True, "1", True),
        ("gfx1151", True, None, True),
        ("gfx1200", True, None, True),
        ("gfx1201", True, "0", False),
        ("gfx1100", True, None, False),
        ("", False, None, False),
    ],
)
def test_which_cards_join_in_evaluation(arch, rocm, switch, joins, monkeypatch):
    monkeypatch.setattr(gp, "_ON_ROCM", rocm)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(gcnArchName = arch)
    )
    monkeypatch.delenv("UNSLOTH_GGUF_EVAL_LORA_FIRST", raising = False)
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_GGUF_EVAL_LORA_FIRST", switch)
    gp._timed_radeon.cache_clear()
    assert gp._eval_joins_lora.__wrapped__(torch.device("cuda", 0)) is joins
    assert gp._eval_joins_lora.__wrapped__(torch.device("cpu")) is False
    gp._timed_radeon.cache_clear()


@pytest.mark.parametrize("permute", [False, True])
@pytest.mark.parametrize("timed", [False, True])
def test_fused_kernels_outside_training(timed, permute, monkeypatch):
    layer = _gguf("Q4_K", permute).eval()
    monkeypatch.setattr(gp, "_eval_joins_lora", lambda device: timed)
    joined, dense = [], gp._cached_weight
    monkeypatch.setattr(gp, "_cached_weight", lambda *args: joined.append(1) or dense(*args))
    _, x, _, exact, dy = _tensors(layer)
    g = torch.Generator().manual_seed(2)
    XA, Bt = (torch.randn(*s, generator = g) for s in ((M, 8), (8, N)))
    delta = XA @ Bt
    XA = (XA * exact.abs().mean() * 4e-4 / delta.std()).to(BF16)
    delta = XA.float() @ Bt.float()
    state, W = layer.mxfp4_quant_state(), layer.weight_packed
    with torch.no_grad():
        y = state.lora_first(x, W, XA, Bt.to(BF16), 1.0)
        out = torch.empty_like(y)
        assert state.lora_first(x, W, XA, Bt.to(BF16), 1.0, out = out) is out and torch.equal(out, y)
    assert len(joined) == (2 if timed else 0)
    kept = _kept(y, exact, delta)
    assert (0.8 < kept < 1.2) if timed else kept < 0.6
    with torch.no_grad():
        state.lora_first(dy, W.t(), XA, torch.randn(8, K).to(BF16), 1.0)
    state.lora_first(x, W, XA, Bt.to(BF16), 1.0)
    assert len(joined) == (2 if timed else 0)


class _OnCard(torch.Tensor):
    is_cuda = True


@pytest.mark.parametrize("timed", [False, True])
def test_every_layer_of_a_chain_joins_and_compiled_ones_do_not(timed, monkeypatch, tmp_path):
    peft = pytest.importorskip("peft")
    from unsloth_zoo import compiler

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    asked, bias_rows, real = [], [], gp.UnslothGGUFLinear._packed_forward
    monkeypatch.setattr(gp, "_eval_joins_lora", lambda device: asked.append(1) or timed)
    monkeypatch.setattr(
        gp.UnslothGGUFLinear,
        "_packed_forward",
        lambda self, x, bias: bias_rows.append(bias is not None) or real(self, x, bias),
    )
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})
    try:
        model = torch.nn.Sequential()
        for _ in range(4):
            model.append(_gguf("Q4_K"))
            model.append(torch.nn.Linear(N, K, bias = False, dtype = BF16))
        config = peft.LoraConfig(r = 8, target_modules = ["0", "2", "4", "6"], lora_dropout = 0.0)
        model = peft.get_peft_model(model, config, autocast_adapter_dtype = False).to(BF16).eval()
        x = torch.randn(1, 300, K, generator = torch.Generator().manual_seed(1)).to(BF16)
        for mode in (torch.inference_mode, torch.no_grad):
            bias_rows.clear()
            with mode():
                model(x.as_subclass(_OnCard))
            assert bias_rows == [timed] * 4
        asked.clear(), bias_rows.clear()
        monkeypatch.setattr(gp, "_compiling", lambda: True)
        with torch.no_grad():
            model(x.as_subclass(_OnCard))
        assert bias_rows == [False] * 4 and not asked
    finally:
        for cls, forward in saved:
            if forward is not None:
                cls.forward = forward


def test_compiled_evaluation_does_not_ask_for_the_card(monkeypatch):
    layer = _gguf("Q4_K").eval()
    asked = []
    monkeypatch.setattr(gp, "_eval_joins_lora", lambda device: asked.append(1) or True)
    _, x, _, _, _ = _tensors(layer)
    g = torch.Generator().manual_seed(2)
    XA, Bt = (torch.randn(*s, generator = g).to(BF16) for s in ((M, 8), (8, N)))
    state, W = layer.mxfp4_quant_state(), layer.weight_packed
    run = torch.compile(
        lambda x, XA, Bt: state.lora_first(x, W, XA, Bt, 1.0), backend = "aot_eager", fullgraph = True
    )
    with torch.no_grad():
        y = run(x, XA, Bt)
        assert not asked
        assert torch.equal(y, state.matmul(x, W).addmm_(XA, Bt))
        state.lora_first(x, W, XA, Bt, 1.0)
    assert asked


def test_peft_forward_uses_it(tmp_path, monkeypatch):
    peft = pytest.importorskip("peft")
    from unsloth_zoo import compiler

    monkeypatch.chdir(tmp_path)
    saved = [(cls, cls.__dict__.get("forward")) for cls, _, _ in compiler.get_lora_layer_modules()]
    compiler.patch_lora_forwards({})
    calls, real = [], gp.UnslothGGUFLinear._unsloth_lora_add
    monkeypatch.setattr(
        gp.UnslothGGUFLinear, "_unsloth_lora_add", lambda self, x: calls.append(1) or real(self, x)
    )
    try:
        torch.manual_seed(0)
        layer = _gguf("Q4_K", bias = True)
        w, x, _, exact, dy = _tensors(layer)
        model = peft.get_peft_model(
            torch.nn.Sequential(layer),
            peft.LoraConfig(r = 8, lora_alpha = 8, target_modules = ["0"], lora_dropout = 0.0),
        ).train()
        lora = model.base_model.model[0]
        a, b = (getattr(lora, n)["default"].weight for n in ("lora_A", "lora_B"))
        with torch.no_grad():
            b.normal_()
            b.mul_(3e-4 * w.float().norm() / (b @ a).norm())
        x = x.unsqueeze(0).requires_grad_(True)
        with torch.autocast("cpu", dtype = BF16):
            y = model(x)
        y.backward(dy.unsqueeze(0))
        full = exact + layer.bias.float()
        term = (x.detach()[0].to(BF16).float() @ a.detach().to(BF16).float().t()) @ b.detach().to(
            BF16
        ).float().t()
        assert calls and 0.8 < _kept(y.detach()[0], full, term) < 1.2
        assert (
            all(p.grad is not None and p.grad.abs().sum() > 0 for p in (a, b))
            and x.grad is not None
        )
    finally:
        for cls, forward in saved:
            if forward is not None:
                cls.forward = forward
