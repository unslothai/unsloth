# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import functools
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")

from core.inference import diffusion  # noqa: F401 - patches the torchao dispatcher of peft
from core.inference import diffusion_lora_dora as dora

DIM, ROWS, RANK = 512, 256, 4


def _weight():
    g = torch.Generator().manual_seed(0)
    return torch.randn(ROWS, DIM, generator = g) @ torch.diag(torch.logspace(0, -1.5, DIM))


def _dense(weight, bias = None):
    layer = torch.nn.Linear(DIM, ROWS, bias = bias is not None)
    layer.weight = torch.nn.Parameter(weight.clone(), requires_grad = False)
    if bias is not None:
        layer.bias = torch.nn.Parameter(bias.clone(), requires_grad = False)
    return layer


def _to_int8_(layer, rotated):
    pytest.importorskip("torchao")
    from core.inference.diffusion_comfy_quant import _int8_tensor
    from core.inference.diffusion_convrot import _install_rotation, quantize_convrot_int8_weight

    weight = layer.weight.detach().clone()
    if rotated:
        codes, scale = quantize_convrot_int8_weight(weight, 256)
    else:
        scale = weight.abs().amax(1, keepdim = True) / 127
        codes = (weight / scale).round().to(torch.int8)
    data = _int8_tensor("layer.weight", codes, scale, torch.float32)
    layer.weight = torch.nn.Parameter(data, requires_grad = False)
    if rotated:
        _install_rotation(layer, 256)
    return layer


def _gguf(
    weight,
    bias,
    kind = "Q8_0",
):
    gguf = pytest.importorskip("gguf")
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

    kind = getattr(gguf.GGMLQuantizationType, kind)
    packed = torch.from_numpy(gguf.quants.quantize(weight.numpy(), kind).copy())
    layer = GGUFLinear(DIM, ROWS, bias = bias is not None, compute_dtype = torch.float32)
    layer.weight = GGUFParameter(packed, quant_type = kind)
    if bias is not None:
        layer.bias = torch.nn.Parameter(bias.clone(), requires_grad = False)
    return layer


def _fp8(weight, bias):
    quant = pytest.importorskip("torchao.quantization")
    layer = _dense(weight, bias)
    try:
        quant.quantize_(layer, quant.Float8WeightOnlyConfig(set_inductor_config = False, version = 2))
    except (AttributeError, TypeError) as exc:
        pytest.skip(reason = f"this torchao has no such fp8 weight: {exc}")
    return layer


BUILDS = {
    "int8": lambda w, b: _to_int8_(_dense(w, b), False),
    "rotated int8": lambda w, b: _to_int8_(_dense(w, b), True),
    "gguf q8": _gguf,
    "fp8": _fp8,
}


def _attach(
    layer,
    weight,
    use_dora,
    prepare = True,
):
    """The adapter points along the weights, as a trained one partly does: the norm then needs their cross term."""
    model = torch.nn.Sequential()
    model.add_module("layer", layer)
    config = peft.LoraConfig(r = RANK, lora_alpha = RANK, target_modules = ["layer"], use_dora = use_dora)
    model = peft.inject_adapter_in_model(config, model)
    lora = model.layer
    q = torch.linalg.svd(weight, full_matrices = False)[2][:RANK]
    with torch.no_grad():
        lora.lora_A["default"].weight.copy_(q)
        lora.lora_B["default"].weight.copy_(0.5 * weight @ q.T)
        if use_dora:
            full = weight + 0.5 * weight @ q.T @ q
            lora.lora_magnitude_vector["default"].weight.copy_(1.1 * full.norm(dim = 1))
    if use_dora and prepare:
        assert dora.prepare([model], "default") == 1
    return lora.eval().requires_grad_(False)


def _x():
    return torch.randn(64, DIM, generator = torch.Generator().manual_seed(1))


def _off(got, want):
    return float((got - want).norm() / want.norm())


@pytest.fixture(autouse = True)
def _installed():
    assert dora.install()


@pytest.mark.parametrize("strength", [1.0, 0.4, 2.0])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("build", BUILDS)
def test_a_dora_is_as_close_to_16_bits_as_a_plain_lora(build, bias, strength):
    weight, x = _weight(), _x()
    offset = torch.randn(ROWS) if bias else None
    off = {}
    for use_dora in (False, True):
        want = _attach(_dense(weight, offset), weight, use_dora)
        got = _attach(BUILDS[build](weight, offset), weight, use_dora)
        for layer in (want, got):
            layer.scaling["default"] = strength
        off[use_dora] = _off(got(x), want(x))
    assert off[True] <= 2 * off[False] + 1e-4, off


def _native_(layer, act_int8):
    from core.inference import diffusion_native_quant as nq

    host = torch.nn.Sequential(layer.base_layer)
    linear = lambda module, _name: isinstance(module, torch.nn.Linear)  # noqa: E731
    assert nq.apply_native_weight_quant(host, "int8", filter_fn = linear, act_int8 = act_int8) == 1
    layer.base_layer = host[0]


def _padded_(layer):
    from core.inference.diffusion_quant_pad import PadToMinM
    _to_int8_(layer.base_layer, True)
    layer.base_layer = PadToMinM(layer.base_layer, pad_to = 32)


QUANTIZERS = {
    "padded rotated int8": _padded_,
    "int8": lambda layer: _to_int8_(layer.base_layer, False),
    "rotated int8": lambda layer: _to_int8_(layer.base_layer, True),
    "native int8": lambda layer: _native_(layer, False),
    "native w8a8": lambda layer: _native_(layer, True),
}


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("kind", QUANTIZERS)
def test_a_dora_attached_before_the_layer_is_quantized(kind, prepared):
    weight, x = _weight(), _x()
    off = {}
    for use_dora in (False, True):
        want = _attach(_dense(weight), weight, use_dora)
        got = _attach(_dense(weight), weight, use_dora, prepare = prepared)
        QUANTIZERS[kind](got)
        off[use_dora] = _off(got(x), want(x))
    assert off[True] <= 2 * off[False] + 1e-4, off


def test_a_cast_of_the_whole_model_keeps_the_norms():
    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True)
    vector = layer.lora_magnitude_vector["default"]
    before = vector.unsloth_dora_parts.clone()
    vector.to(torch.float16)
    assert torch.equal(vector.unsloth_dora_parts, before)


def test_group_offload_takes_the_norms_along():
    from diffusers.hooks import apply_group_offloading

    from core.inference.diffusion_lora_files import _refresh_group_offload

    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True, prepare = False)
    want = copy.deepcopy(layer)
    dora.prepare([want], "default")
    model = torch.nn.Sequential(layer)
    cpu = torch.device("cpu")
    apply_group_offloading(model, cpu, cpu, offload_type = "leaf_level")
    dora.prepare([model], "default")
    _refresh_group_offload([model])
    torch.testing.assert_close(model(x), want(x))


def test_sequential_offload_is_refused_by_name():
    accelerate = pytest.importorskip("accelerate")

    weight = _weight()
    model = torch.nn.Sequential(_attach(_dense(weight), weight, True, prepare = False))
    accelerate.cpu_offload(model, torch.device("cpu"))
    with pytest.raises(ValueError, match = "sequential offload"):
        dora.prepare([model], "default")


def test_load_adapter_makes_the_norms(monkeypatch):
    from core.inference import diffusion_lora_files as files

    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True, prepare = False)
    model = torch.nn.Sequential(layer)
    monkeypatch.setattr(files, "_load_adapter", lambda *_a: None)
    monkeypatch.setattr(files, "_lora_components", lambda _pipe: [model])
    files.load_adapter(object(), "file", "default", None)
    assert "unsloth_dora_parts" in layer.lora_magnitude_vector["default"]._buffers


def test_16_bit_layers_and_plain_loras_keep_pefts_own_bits():
    from peft.tuners.lora.dora import DoraLinearLayer
    weight, x = _weight(), _x()
    for use_dora in (False, True):
        layer = _attach(_dense(weight), weight, use_dora)
        ours = layer(x)
        stock = copy.deepcopy(layer)
        patched, DoraLinearLayer.forward = (
            DoraLinearLayer.forward,
            DoraLinearLayer.forward._unsloth_original,
        )
        try:
            assert torch.equal(ours, stock(x))
        finally:
            DoraLinearLayer.forward = patched


def test_the_weights_are_read_once_not_at_every_call(monkeypatch):
    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True)
    monkeypatch.setattr(dora, "plain_weight", lambda *_a: pytest.fail("the weight was read again"))
    first = layer(x)
    layer.scaling["default"] = torch.tensor(0.4)
    assert not torch.equal(layer(x), first)


@pytest.mark.parametrize("build", ["rotated int8", "gguf q8"])
def test_it_traces_without_a_graph_break(build):
    """Studio compiles the blocks around these layers."""
    weight, x = _weight(), _x()
    layer = _attach(BUILDS[build](weight, None), weight, True)
    want = layer(x)
    got = torch.compile(layer, backend = "eager", fullgraph = True)(x)
    torch.testing.assert_close(got, want)


def test_a_4_bit_weight_is_not_taken_for_a_gguf_one():
    module = SimpleNamespace(weight = SimpleNamespace(quant_type = "nf4"))
    assert dora.plain_weight(module, lambda _module: "peft") == "peft"


@pytest.mark.parametrize("core_first", [True, False])
def test_it_stays_in_front_of_unsloths_own_dora_patch(monkeypatch, core_first):
    from peft.tuners.lora.dora import DoraLinearLayer

    stock, calls = DoraLinearLayer.forward._unsloth_original, []

    def wrap(inner):
        @functools.wraps(inner)
        def core(self, *args, **kwargs):
            calls.append(1)
            return inner(self, *args, **kwargs)

        core._unsloth_factored_norm, core._unsloth_original = True, inner
        return core

    monkeypatch.setattr(DoraLinearLayer, "forward", wrap(stock) if core_first else stock)
    dora.install()
    if not core_first:
        DoraLinearLayer.forward = wrap(DoraLinearLayer.forward)
        dora.install()
    front = DoraLinearLayer.forward
    dora.install()
    assert DoraLinearLayer.forward is front
    weight, x = _weight(), _x()
    _attach(BUILDS["rotated int8"](weight, None), weight, True)(x)
    assert not calls
    _attach(_dense(weight), weight, True)(x)
    assert calls


def _unsloths_own_patch():
    # By its path: the package needs unsloth_zoo.
    path = Path(__file__).resolve().parents[3] / "unsloth/kernels/dora.py"
    spec = importlib.util.spec_from_file_location("unsloths_own_dora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("build", ["int8", "rotated int8"])
def test_a_chat_model_loaded_later_leaves_the_picture_layers_alone(monkeypatch, build):
    """It imports unsloth, whose DoRA patch then lies over the one of the pictures."""
    core = _unsloths_own_patch()
    from peft.tuners.lora import dora as peft_dora

    DoraLinearLayer = peft_dora.DoraLinearLayer
    stock = getattr(DoraLinearLayer.forward, "_unsloth_original", DoraLinearLayer.forward)
    monkeypatch.setattr(DoraLinearLayer, "forward", stock)
    dora.install()
    weight, x = _weight(), _x()
    layer = _attach(BUILDS[build](weight, None), weight, True)
    want = layer(x)
    layer.scaling["default"], on = 0.0, layer.scaling["default"]
    off = layer(x)
    assert core.patch_peft_dora_factored_norm()
    assert getattr(DoraLinearLayer.forward, "_unsloth_factored_norm", False)
    unpacked, read = [], peft_dora.dequantize_module_weight
    monkeypatch.setattr(
        peft_dora, "dequantize_module_weight", lambda module: unpacked.append(1) or read(module)
    )
    assert torch.equal(layer(x), off)
    layer.scaling["default"] = on
    assert torch.equal(layer(x), want)
    compiled = torch.compile(layer, backend = "eager", fullgraph = True)
    torch.testing.assert_close(compiled(x), want)
    assert not unpacked


def test_a_plain_picture_layer_gets_unsloths_faster_norm_after_a_chat_model(monkeypatch):
    core = _unsloths_own_patch()
    from peft.tuners.lora.dora import DoraLinearLayer

    forward = DoraLinearLayer.forward
    monkeypatch.setattr(DoraLinearLayer, "forward", getattr(forward, "_unsloth_original", forward))
    dora.install()
    weight = _weight().to(torch.bfloat16)
    layer = _attach(_dense(weight), weight.float(), True).to(torch.bfloat16)
    assert "unsloth_dora_parts" in layer.lora_magnitude_vector["default"]._buffers
    assert core.patch_peft_dora_factored_norm()
    before = dict(core.STATS)
    layer(_x().to(torch.bfloat16))
    assert core.STATS["factored"] == before["factored"] + 1
    assert core.STATS["fallback"] == before["fallback"]


@pytest.mark.parametrize("tensor", [False, True])
def test_strength_0_beside_another_adapter_is_off(tensor):
    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True)
    model = torch.nn.Sequential()
    model.add_module("layer", layer)
    config = peft.LoraConfig(r = RANK, init_lora_weights = "gaussian", target_modules = ["layer"])
    peft.inject_adapter_in_model(config, model, adapter_name = "plain")
    layer.eval().requires_grad_(False)
    with torch.no_grad():
        layer.lora_B["plain"].weight.copy_(0.1 * weight[:, :RANK])
    layer.set_adapter(["plain"])
    want = layer(x)
    layer.set_adapter(["default", "plain"])
    assert not torch.equal(layer(x), want)
    layer.scaling["default"] = torch.tensor(0.0) if tensor else 0.0
    assert torch.equal(layer(x), want)


def test_a_new_strength_compiles_nothing_new():
    weight, x = _weight(), _x()
    layer = _attach(BUILDS["rotated int8"](weight, None), weight, True)
    layer.scaling["default"] = scale = torch.tensor(1.0)
    graphs = []
    compiled = torch.compile(
        layer, backend = lambda graph, _inputs: graphs.append(1) or graph, fullgraph = True
    )
    for strength in (1.0, 0.4, 0.0, 2.0):
        scale.fill_(strength)
        torch.testing.assert_close(compiled(x), layer(x))
    assert len(graphs) == 1


def test_a_dora_refusal_keeps_its_own_words(monkeypatch, tmp_path):
    """The file's names alone would get the sentence about lora_down names."""
    accelerate = pytest.importorskip("accelerate")
    from safetensors.torch import save_file

    from core.inference import diffusion_lora_files as files
    from core.inference.diffusion_lora import LoraSelectionError

    path = tmp_path / "dora.safetensors"
    save_file({"transformer.layer.lora_down.weight": torch.ones(1, 1)}, path)
    weight = _weight()
    model = torch.nn.Sequential(_attach(_dense(weight), weight, True, prepare = False))
    accelerate.cpu_offload(model, torch.device("cpu"))
    monkeypatch.setattr(files, "_load_adapter", lambda *_a: None)
    monkeypatch.setattr(files, "_lora_components", lambda _pipe: [model])
    with pytest.raises(LoraSelectionError, match = "^A DoRA file does not work with sequential"):
        files.load_adapter(object(), str(path), "default", None)
