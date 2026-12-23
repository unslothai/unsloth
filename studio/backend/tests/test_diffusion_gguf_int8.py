# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto runs a 4-bit GGUF denoiser through the INT8 ConvRot kernels when no hosted INT8 file is on disk."""

import copy
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchao")
gguf = pytest.importorskip("gguf")
pytest.importorskip("diffusers.quantizers.gguf.utils")
from torch import nn

import core.inference.diffusion_gguf_int8 as gi8
import core.inference.diffusion_transformer_quant as tq
from core.inference.diffusion_convrot import CONVROT_ATTR, is_rotated_linear

FAMILY = "flux.3-klein"


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(gi8.GGUF_INT8_ENV, raising = False)
    monkeypatch.delenv(tq.INT8_CONVROT_ENV, raising = False)


class _Attn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_q = nn.Linear(dim, dim, bias = False)
        self.to_k = nn.Linear(dim, dim, bias = False)
        self.to_v = nn.Linear(dim, dim, bias = True)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias = False)])


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = _Attn(dim)
        self.norm_mod = nn.Linear(dim, dim, bias = False)  # excluded by name: stays dense

    def forward(self, x):
        a = self.attn
        h = a.to_out[0](a.to_q(x) * a.to_k(x).sigmoid() + a.to_v(x))
        return x + h + self.norm_mod(x)


class _Tiny(nn.Module):
    def __init__(self, dim = 512):
        super().__init__()
        self.small = nn.Linear(dim, 64, bias = False)
        self.transformer_blocks = nn.ModuleList([_Block(dim) for _ in range(2)])

    def forward(self, x):
        for b in self.transformer_blocks:
            x = b(x)
        return self.small(x)


def _packed_and_dense():
    """The same weights twice: packed Q4_0 GGUFLinears, and their dequantised bf16 values."""
    from diffusers.quantizers.gguf.utils import (
        GGUFLinear,
        GGUFParameter,
        dequantize_gguf_tensor,
    )

    torch.manual_seed(0)
    packed = _Tiny().to(torch.bfloat16).eval()
    dense = copy.deepcopy(packed)
    q4 = gguf.GGMLQuantizationType.Q4_0
    for name, module in list(packed.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        raw = gguf.quants.quantize(module.weight.detach().float().numpy(), q4)
        layer = GGUFLinear(
            module.in_features,
            module.out_features,
            bias = module.bias is not None,
            compute_dtype = torch.bfloat16,
            device = "meta",
        )
        layer.weight = GGUFParameter(torch.from_numpy(raw.copy()), quant_type = q4)
        if module.bias is not None:
            layer.bias = nn.Parameter(module.bias.detach().clone(), requires_grad = False)
        parent, _, leaf = name.rpartition(".")
        setattr(packed.get_submodule(parent), leaf, layer)
        dense.get_submodule(name).weight = nn.Parameter(
            dequantize_gguf_tensor(layer.weight).as_subclass(torch.Tensor).to(torch.bfloat16),
            requires_grad = False,
        )
    return packed, dense


@pytest.fixture
def _int8_on_cpu(monkeypatch):
    monkeypatch.setattr(tq, "native_quant_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "fp16_card_native_scheme", lambda *a, **k: None)
    monkeypatch.setattr(tq, "select_transformer_quant_scheme", lambda *a, **k: "int8")
    return types.SimpleNamespace(device = "cpu", torch_device = "cpu", dtype = torch.bfloat16)


def _quantize(model, target, **kwargs):
    pipe = types.SimpleNamespace(transformer = model)
    return tq.quantize_transformer(pipe, target, mode = "int8", family = FAMILY, **kwargs)


def test_the_gguf_build_equals_int8_built_from_the_same_dense_weights(_int8_on_cpu):
    packed, dense = _packed_and_dense()
    assert _quantize(dense, _int8_on_cpu) == "int8"
    assert _quantize(packed, _int8_on_cpu, from_gguf = True) == "int8"
    x = torch.randn(1, 32, 512, dtype = torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(packed(x), dense(x))
    ours = {n: type(m.weight).__name__ for n, m in packed.named_modules() if hasattr(m, "weight")}
    theirs = {n: type(m.weight).__name__ for n, m in dense.named_modules() if hasattr(m, "weight")}
    assert ours == theirs
    turned = [n for n, m in packed.named_modules() if is_rotated_linear(m)]
    assert turned == [n for n, m in dense.named_modules() if is_rotated_linear(m)]
    assert len(turned) == getattr(packed, CONVROT_ATTR)["linears"] == 8
    assert type(packed.transformer_blocks[0].norm_mod) is nn.Linear


def test_no_packed_linear_is_left_and_the_build_is_never_cached(_int8_on_cpu, tmp_path):
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

    from core.inference import diffusion_prequant_cache as cache

    packed, _dense = _packed_and_dense()
    _quantize(packed, _int8_on_cpu, from_gguf = True)
    assert not any(isinstance(m, GGUFLinear) for m in packed.modules())
    assert not any(isinstance(p, GGUFParameter) for p in packed.parameters())
    said = []
    log = types.SimpleNamespace(info = lambda *a: said.append(a), warning = lambda *a: said.append(a))
    fam = types.SimpleNamespace(name = FAMILY, base_repo = "x/y")
    assert cache.save_runtime_quant(packed, fam, base_repo = "x/y", logger = log) is None
    assert "built from a GGUF" in str(said)


def test_a_cancelled_build_reports_no_scheme(_int8_on_cpu):
    packed, _dense = _packed_and_dense()

    def stop():
        raise RuntimeError("cancelled")

    assert _quantize(packed, _int8_on_cpu, from_gguf = True, cancel_check = stop) is None


def _target(**kwargs):
    base = {"device": "cuda", "backend": "cuda", "dtype": torch.bfloat16}
    return types.SimpleNamespace(**{**base, **kwargs})


@pytest.mark.parametrize(
    "gguf_name, taken",
    [
        ("m-Q4_K_M.gguf", True),
        ("m-UD-Q4_K_XL.gguf", True),
        ("m-Q3_K_M.gguf", True),
        ("m-UD-Q2_K_XL.gguf", True),
        ("m-Q5_K_M.gguf", False),
        ("m-Q6_K.gguf", False),
        ("m-Q8_0.gguf", False),
        ("m-BF16.gguf", False),
        ("m.gguf", False),
    ],
)
def test_only_four_bits_and_narrower(gguf_name, taken):
    fam = types.SimpleNamespace(name = FAMILY)
    assert gi8.takes(fam, "int8", _target(), gguf_name) is taken


def test_every_other_card_format_and_family_keeps_the_gguf(monkeypatch):
    name, fam = "m-Q4_K_M.gguf", types.SimpleNamespace(name = FAMILY)
    assert gi8.takes(fam, "int8", _target(), name)
    assert not gi8.takes(fam, "fp8", _target(), name)
    assert not gi8.takes(fam, None, _target(), name)
    assert not gi8.takes(fam, "int8", _target(backend = "rocm"), name)
    assert not gi8.takes(fam, "int8", _target(device = "mps"), name)
    assert not gi8.takes(fam, "int8", _target(dtype = torch.float16), name)
    assert not gi8.takes(types.SimpleNamespace(name = "sdxl"), "int8", _target(), name)
    monkeypatch.setenv(gi8.GGUF_INT8_ENV, "0")
    assert not gi8.takes(fam, "int8", _target(), name)


@pytest.mark.parametrize(
    "total, kept",
    [(12282, False), (24564, True)],
)
def test_int8_only_where_the_text_encoder_stays_on_the_card_too(monkeypatch, total, kept):
    """FLUX.3 klein as INT8 (5822 MiB) with its int8 encoder and VAE (5707 MiB), through the real planner."""
    from core.inference import diffusion as d
    from core.inference import diffusion_memory as dm
    from core.inference.diffusion_families import detect_family

    monkeypatch.setattr(gi8, "load_is_prepared", lambda *a: True)
    monkeypatch.setattr(d, "_planned_quant_scheme", lambda *a, **k: "int8")
    monkeypatch.setattr(d, "auto_bf16_when_resident_cap_reason", lambda *a, **k: None)
    fam = detect_family("black-forest-labs/flux-3-image-klein")
    memory = dm.DeviceMemory("cuda", "cuda", "discrete_vram", total - 600, total)

    def plan_for(_sized):
        return dm.plan_diffusion_memory(
            target = _target(supports_model_cpu_offload = True),
            model_dense_mib = 5822 + 5707,
            runtime_headroom_mib = 8192,
            companion_dense_mib = 5707,
            text_encoder_dense_mib = 5516,
            device_memory = memory,
        )

    plan = d.DiffusionBackend._gguf_int8_plan(
        fam,
        _target(),
        None,
        "m-UD-Q4_K_XL.gguf",
        base = "black-forest-labs/flux-3-image-klein",
        prequant_path = None,
        speed_mode = None,
        plan_for = plan_for,
    )
    assert (plan is not None) is kept
