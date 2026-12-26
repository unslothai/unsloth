# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token steps of PEFT's LoRA layers on Radeon (FastModel): which layers get a one-launch kernel (anywhere), and
whole layers against float32 (on a Radeon it supports)."""

import pytest
import torch
from peft import LoraConfig, get_peft_model

import unsloth  # noqa: F401
from unsloth.kernels import hip_runtime as H
from unsloth.kernels import nf4_generic_decode as D
from unsloth.kernels import nf4_lora_rows_hip as NF4
from unsloth.kernels import radeon_generic_decode as R

IN, OUT = 256, 128


class _Block(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer

    def forward(self, x):
        return self.proj(x)


def _gguf(
    ggml_type = 12,
    N = OUT,
    K_ = IN,
):
    from unsloth.models import gguf_packed as P

    testing = pytest.importorskip("unsloth_zoo.gguf_kernels.testing")
    packed = testing.random_packed(ggml_type, N, K_, seed = 1, special = False)
    return P.UnslothGGUFLinear.from_packed(packed, ggml_type, K_, N)


def _peft(base, dropout = 0.0):
    model = get_peft_model(
        _Block(base), LoraConfig(r = 8, target_modules = ["proj"], lora_dropout = dropout)
    )
    layer = model.base_model.model.proj
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(std = 0.02)
    return model.eval(), layer


@pytest.fixture
def kernels(monkeypatch):
    calls = []

    def kernel(name):
        def run(x, *args):
            calls.append((name, x.shape[0]))
            return torch.zeros(x.shape[0], 1, OUT, dtype = x.dtype)

        return run

    monkeypatch.setattr(R.K, "_gguf_lora_linear", kernel("gguf"), raising = False)
    monkeypatch.setattr(R.K, "_fp8_lora_linear", kernel("fp8"), raising = False)
    monkeypatch.setattr(R.K, "_rocm_skinny_decode_linear", kernel("16bit"), raising = False)
    monkeypatch.setattr(R.K, "_rocm_skinny_supported", lambda device: True, raising = False)
    monkeypatch.setattr(R.K, "_ROCM_SKINNY_LINEAR", True)
    monkeypatch.setattr(R.K, "_fast_lora_weights", lambda A, B, dtype: (A.to(dtype), B.to(dtype)))
    # A CPU tensor stands for a Radeon's.
    monkeypatch.setattr(
        D,
        "lora_step",
        lambda layer, x: (
            layer.base_layer,
            layer.lora_A["default"].weight,
            layer.lora_B["default"].weight,
            layer.scaling["default"],
        ),
    )
    return calls


def _fp8(scale = "weight_scale"):
    layer = torch.nn.Linear(IN, OUT, bias = False)
    layer.weight = torch.nn.Parameter(
        torch.zeros(OUT, IN, dtype = torch.float8_e4m3fn), requires_grad = False
    )
    setattr(layer, scale, torch.nn.Parameter(torch.ones(OUT, 1), requires_grad = False))
    return layer


def test_each_kind_of_layer_takes_its_kernel(kernels):
    x = torch.zeros(4, 1, IN, dtype = torch.bfloat16)
    plain = torch.nn.Linear(IN, OUT).to(torch.bfloat16)
    plain.bias.data.fill_(2.0)
    layers = {"16bit": plain, "gguf": _gguf(), "fp8": _fp8("weight_scale_inv")}
    for kind, base in layers.items():
        assert R._kind(base) == kind
        _, layer = _peft(base)
        out = R._with_lora(layer, x)
        assert out.shape == (4, 1, OUT) and (out == (2 if kind == "16bit" else 0)).all()
        assert (
            R._with_lora(layer, x[:1].expand(17, 1, IN)) is None
        )  # more rows than the kernels take
        assert R._with_lora(layer, x.expand(4, 2, IN)) is None  # a prompt
    assert kernels == [("16bit", 4), ("gguf", 4), ("fp8", 4)]


def test_a_step_that_trains_keeps_pefts_forward(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_cuda", True, raising = False)
    monkeypatch.setattr(D, "_PLAIN_EAGER", [lambda x: True])
    x = torch.zeros(4, 1, IN, dtype = torch.bfloat16)
    for bias in (True, False):
        _, layer = _peft(torch.nn.Linear(IN, OUT, bias = bias).to(torch.bfloat16))
        for p in layer.parameters():
            p.requires_grad_(False)
        weights = [layer.lora_A["default"].weight, layer.lora_B["default"].weight]
        with torch.enable_grad():
            base, A, B, scale = D.lora_step(layer, x)  # gradients on, but nothing to train
            assert base is layer.base_layer and A is weights[0] and B is weights[1] and scale == 1
            for t in weights + ([base.bias] if bias else []):
                t.requires_grad_(True)
                assert D.lora_step(layer, x) is None
                with torch.no_grad():
                    assert D.lora_step(layer, x) is not None
                t.requires_grad_(False)


def test_other_layers_keep_pefts_forward(kernels):
    x = torch.zeros(4, 1, IN, dtype = torch.bfloat16)
    for base in (torch.nn.Linear(IN, OUT), torch.nn.Conv1d(IN, OUT, 1)):
        assert R._kind(base) is None
    _, layer = _peft(torch.nn.Linear(IN, OUT).to(torch.float16))
    assert R._with_lora(layer, x) is None  # the input has another dtype
    assert kernels == []


def test_compiled_blocks_step_aside_for_one_token_only(kernels, monkeypatch):
    monkeypatch.setattr(D, "_on_cuda", lambda x: True)
    monkeypatch.setattr(R, "_on_a_measured_card", lambda index: True)
    model, _ = _peft(torch.nn.Linear(IN, OUT, bias = False).to(torch.bfloat16))
    block, x = model.base_model.model, torch.zeros(4, 1, IN, dtype = torch.bfloat16)
    aside = R._compiled_forward_steps_aside
    assert not aside((block, x), {})  # training
    with torch.no_grad():
        assert aside((block, x), {}) and aside((block,), {"hidden_states": x, "mask": None})
        assert not aside((block, x.expand(4, 3, IN)), {})
        assert not aside((block, x[:1].expand(32, 1, IN)), {})
        assert not aside((_Block(torch.nn.Linear(IN, OUT)), x), {})  # no LoRA
        monkeypatch.setattr(R, "_on_a_measured_card", lambda index: False)
        assert not aside((block, x), {})


def test_only_a_radeon_installs_it(monkeypatch):
    monkeypatch.setattr(R.K, "_is_rocm_torch", lambda torch_: False)
    assert R.install_radeon_lora_decode() is False
    monkeypatch.setattr(R.K, "_is_rocm_torch", lambda torch_: True)
    monkeypatch.setenv("UNSLOTH_GENERIC_NF4_DECODE", "0")
    assert R.install_radeon_lora_decode() is False


def _radeon():
    return torch.version.hip is not None and torch.cuda.is_available() and NF4.runs_on(0)


gpu = pytest.mark.skipif(not _radeon(), reason = "needs a Radeon the kernels were timed on")


@gpu
@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("kind", ["16bit", "gguf", "nf4"])
def test_layers_are_closer_to_float32_than_pefts(kind, rows):
    torch.manual_seed(0)
    if kind == "nf4":
        bnb = pytest.importorskip("bitsandbytes")
        base = bnb.nn.Linear4bit(
            1024, 512, bias = False, compute_dtype = torch.bfloat16, quant_type = "nf4"
        )
    else:
        base = _gguf(N = 512, K_ = 1024) if kind == "gguf" else torch.nn.Linear(1024, 512)
    if kind == "16bit":
        base = base.to(torch.bfloat16)
    model, layer = _peft(base)
    model = model.cuda()
    x = torch.randn(rows, 1, 1024, device = "cuda", dtype = torch.bfloat16)
    if kind == "gguf":
        weight = base.dequantize_weight(torch.float32)
    elif kind == "nf4":
        weight = bnb.functional.dequantize_4bit(base.weight.data, base.weight.quant_state)
    else:
        weight = base.weight
    A, B = (m["default"].weight.float() for m in (layer.lora_A, layer.lora_B))
    want = x.float() @ (weight.float() + layer.scaling["default"] * B @ A).t()
    if base.bias is not None:
        want = want + base.bias.float()
    assert R.install_radeon_lora_decode() and D.install_lora_decode()
    stats = D.GENERIC_NF4_DECODE_STATS if kind == "nf4" else R.RADEON_GENERIC_DECODE_STATS
    before = stats["lora"]
    with torch.no_grad():
        ours = layer(x)
        assert stats["lora"] == before + 1
        stats["lora"], peft = before, type(layer).forward.__wrapped__(layer, x)
    off = lambda y: ((y.float() - want).norm() / want.norm()).item()
    assert ours.shape == want.shape and off(ours) <= 1.05 * off(peft)
