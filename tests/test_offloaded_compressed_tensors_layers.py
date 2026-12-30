# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Compressed-tensors layers that do not fit on the GPU must answer as if they did."""

import json
import os
import sys
from importlib.metadata import version

import pytest
import torch

compressors = pytest.importorskip("compressed_tensors.compressors")
if not hasattr(compressors, "decompress_module"):
    pytest.skip("needs compressed-tensors 0.15", allow_module_level = True)
transformers = pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import (  # noqa: E402
    _FP4,
    _FP8_ACT,
    _FP8_W,
    fp8_channel_tensors,
    nvfp4_tensors,
)

import unsloth  # noqa: E402, F401
from unsloth.models.loader_utils import (  # noqa: E402
    _leave_compressed_tensors_out,
    _prepare_compressed_tensors_model,
)

ONE_LAYER = dict.fromkeys(
    ("model.embed_tokens", "model.layers.0", "model.norm", "model.rotary_emb", "lm_head"), "cpu"
)
ONE_LAYER["model.layers.1"] = "disk"
FORMATS = {
    "fp8": "float-quantized",
    "nvfp4": "nvfp4-pack-quantized",
    "int8": "int-quantized",
    "int4": "pack-quantized",
}
INT = {
    kind: {
        "num_bits": bits,
        "type": "int",
        "strategy": strategy,
        "group_size": size,
        "symmetric": True,
        "dynamic": False,
    }
    for kind, bits, strategy, size in (("int8", 8, "channel", None), ("int4", 4, "group", 32))
}


def _int_tensors(weight, kind):
    from compressed_tensors.compressors import BaseCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    args = INT[kind]
    groups = weight.reshape(weight.shape[0], -1, args["group_size"] or weight.shape[1])
    scale = groups.abs().amax(-1) / (2 ** (args["num_bits"] - 1) - 1)
    scheme = QuantizationScheme(targets = ["Linear"], weights = QuantizationArgs(**args))
    compressor = BaseCompressor.get_value_from_registry(FORMATS[kind])
    return compressor.compress({"weight": weight, "weight_scale": scale}, scheme)


def _checkpoint(folder, kind):
    from safetensors.torch import save_file

    config = transformers.Qwen2Config(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    tensors = {}
    for name, value in transformers.Qwen2ForCausalLM(config).state_dict().items():
        stem = name.removesuffix("weight")
        if not name.endswith("_proj.weight"):
            tensors[name] = value.contiguous().clone()
        elif kind == "fp8":
            tensors[name], tensors[f"{stem}weight_scale"] = fp8_channel_tensors(value)
        elif kind in INT:
            tensors.update({stem + k: v.contiguous() for k, v in _int_tensors(value, kind).items()})
        else:
            keys = ("weight_packed", "weight_scale", "weight_global_scale")
            tensors.update({stem + k: v.contiguous() for k, v in zip(keys, nvfp4_tensors(value))})
            tensors[f"{stem}input_global_scale"] = torch.ones(1)
    save_file(tensors, str(folder / "model.safetensors"), metadata = {"format": "pt"})
    form = FORMATS[kind]
    group = {"targets": ["Linear"], "format": form}
    if kind == "fp8":
        group.update(weights = _FP8_W, input_activations = _FP8_ACT)
    elif kind in INT:
        group.update(weights = INT[kind])
    else:
        group.update(
            weights = dict(_FP4, observer = "memoryless_minmax"),
            input_activations = dict(_FP4, dynamic = "local", observer = "static_minmax"),
        )
    saved = config.to_dict()
    saved["architectures"] = ["Qwen2ForCausalLM"]
    saved["quantization_config"] = {
        "config_groups": {"group_0": group},
        "format": form,
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    (folder / "config.json").write_text(json.dumps(saved))
    return str(folder)


def _load(path, dtype, **kwargs):
    return transformers.AutoModelForCausalLM.from_pretrained(path, dtype = dtype, **kwargs)


def _logits(model):
    _prepare_compressed_tensors_model(model)
    with torch.no_grad():
        return model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits.float()


def _converts_offloading(kind):
    from compressed_tensors.compressors import ModelCompressor
    names = ModelCompressor.decompress_model.__code__.co_names
    return kind != "nvfp4" and "from_accelerate" in names


def _offload_to_host_memory(layer, **kwargs):
    """What a device_map with "cpu" does."""
    from accelerate.hooks import attach_align_device_hook
    from accelerate.utils import OffloadedWeightsLoader

    store = OffloadedWeightsLoader(state_dict = dict(layer.state_dict()))
    attach_align_device_hook(
        layer, execution_device = "cpu", offload = True, weights_map = store, **kwargs
    )


def _is_an_ordinary_offloaded_layer(layer, dtype):
    module = layer.self_attn.q_proj
    weight = module._parameters["weight"]
    assert type(module._parameters) is dict and weight.device.type == "meta"
    assert weight.dtype == dtype and module._hf_hook.weights_map["weight"].dtype == dtype
    assert "weight_packed" not in module._parameters


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "int4"])
def test_a_layer_on_disk_answers_like_one_in_memory(tmp_path, kind, dtype):
    if kind == "nvfp4" and int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip(
            "transformers 4 rounds the global scale of the layer in memory, so the two differ"
        )
    if kind == "nvfp4" and dtype == torch.float16:
        pytest.skip("plain transformers unpacks NVFP4 to bf16 only")
    path = _checkpoint(tmp_path, kind)
    want = _logits(_load(path, dtype))
    model = _load(path, dtype, device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload"))
    assert torch.equal(_logits(model), want)
    if not _converts_offloading(kind):
        _is_an_ordinary_offloaded_layer(model.model.layers[1], dtype)
        assert model.hf_device_map["model.layers.1"] == "disk"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
@pytest.mark.parametrize("kind", ["fp8", "nvfp4", "int4", "int8"])
def test_a_layer_in_host_memory_answers_like_one_on_the_card(tmp_path, kind, dtype):
    if kind == "nvfp4" and dtype == torch.float16:
        pytest.skip("plain transformers unpacks NVFP4 to bf16 only")
    path = _checkpoint(tmp_path, kind)
    want = _logits(_load(path, dtype))
    model = _load(path, dtype)
    _offload_to_host_memory(model.model.layers[1])
    assert torch.equal(_logits(model), want)
    if not _converts_offloading(kind):
        _is_an_ordinary_offloaded_layer(model.model.layers[1], dtype)


@pytest.mark.skipif(_converts_offloading("fp8"), reason = "compressed-tensors unpacks these itself")
def test_no_packed_copy_of_a_tied_weight_stays_behind(tmp_path):
    model = _load(_checkpoint(tmp_path, "fp8"), torch.bfloat16)
    layer = model.model.layers[1]
    first, second = layer.self_attn.q_proj, layer.self_attn.k_proj
    second.weight, second.weight_scale = first.weight, first.weight_scale
    tied = {first.weight.data_ptr(): {}, first.weight_scale.data_ptr(): {}}
    _offload_to_host_memory(layer, tied_params_map = tied)
    _prepare_compressed_tensors_model(model)
    assert tied and not any(tied.values())
    assert torch.equal(first._hf_hook.weights_map["weight"], second._hf_hook.weights_map["weight"])


def test_an_nvfp4_layer_left_in_16_bit_can_lose_its_offloading(tmp_path):
    from accelerate.hooks import remove_hook_from_submodules

    model = _load(_checkpoint(tmp_path, "nvfp4"), torch.bfloat16)
    layer = model.model.layers[1]
    _offload_to_host_memory(layer)
    _prepare_compressed_tensors_model(model)
    for module in layer.modules():
        if hasattr(module, "quantization_scheme"):
            _leave_compressed_tensors_out(module)
    want = _logits(model)
    remove_hook_from_submodules(layer)
    assert layer.self_attn.q_proj.weight.device.type == "cpu"
    assert torch.equal(_logits(model), want)


@pytest.mark.skipif(
    not _converts_offloading("int4"),
    reason = "LoRA cannot train on accelerate's own offloading",
)
def test_lora_trains_on_a_layer_on_disk_as_on_one_in_memory(tmp_path):
    peft = pytest.importorskip("peft")
    path = _checkpoint(tmp_path, "int4")
    ids = torch.tensor([[1, 2, 3, 4]])

    def losses(**kwargs):
        model = _load(path, torch.bfloat16, **kwargs)
        _prepare_compressed_tensors_model(model)
        torch.manual_seed(0)
        model = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = ["q_proj"]))
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.5)
        out = []
        for _ in range(3):
            loss = model(input_ids = ids, labels = ids).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            out.append(loss.item())
        return out

    want = losses()
    assert want[2] < want[0]
    assert losses(device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload")) == want


def _trainable(model):
    """The marks on the tensors themselves: a layer on disk hands out copies."""
    for name, module in model.named_modules():
        tensors = getattr(module._parameters, "offloaded_values", module._parameters)
        yield from (
            f"{name}.{key}" for key, t in tensors.items() if t is not None and t.requires_grad
        )


@pytest.mark.skipif(not _converts_offloading("int4"), reason = "needs layers on disk to be DiskCache")
@pytest.mark.parametrize("full_finetuning", [False, True], ids = ["lora", "full"])
def test_only_lora_on_019_freezes_and_only_layers_on_disk(tmp_path, full_finetuning):
    path = _checkpoint(tmp_path, "int4")
    in_memory = _load(path, torch.bfloat16)
    _prepare_compressed_tensors_model(in_memory, full_finetuning = full_finetuning)
    want = set(_trainable(in_memory))
    on_disk = {name for name in want if name.startswith("model.layers.1.")}
    assert on_disk and want - on_disk
    model = _load(
        path, torch.bfloat16, device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload")
    )
    _prepare_compressed_tensors_model(model, full_finetuning = full_finetuning)
    if version("compressed-tensors").startswith("0.19.") and not full_finetuning:
        want -= on_disk
    assert set(_trainable(model)) == want


@pytest.mark.parametrize("wrapped", [False, True], ids = ["one_hook", "two_hooks"])
def test_an_offloaded_packed_mxfp4_layer_stays_packed(wrapped):
    from accelerate import cpu_offload
    from accelerate.hooks import ModelHook, add_hook_to_module

    from unsloth.models.mxfp4_compressed_linear import Mxfp4PackedLinear, make_mxfp4_packed_linear

    layer = make_mxfp4_packed_linear(64, 32, dtype = torch.bfloat16)
    torch.manual_seed(0)
    layer.weight_packed.data.random_(0, 256)
    layer.weight_scale.data.random_(118, 122)
    model = torch.nn.Sequential(layer)
    x = torch.randn(3, 64, dtype = torch.bfloat16)
    with torch.no_grad():
        want = model(x)
        cpu_offload(model, execution_device = "cpu")
        if wrapped:
            add_hook_to_module(layer, ModelHook(), append = True)
        _prepare_compressed_tensors_model(model)
        assert type(layer) is Mxfp4PackedLinear
        assert layer._parameters["weight_packed"].device.type == "meta"
        assert torch.equal(model(x), want)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids = ["bf16", "fp16"])
def test_an_nvfp4_layer_on_disk_keeps_its_small_weights(tmp_path, monkeypatch, dtype):
    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip(
            "transformers 4 rounds the global scale of the layer in memory, so the two differ"
        )
    monkeypatch.setitem(
        globals(), "nvfp4_tensors", lambda weight, _real = nvfp4_tensors: _real(weight * 0.2)
    )
    path = _checkpoint(tmp_path, "nvfp4")
    model = _load(path, dtype)
    assert model.model.layers[1].self_attn.q_proj.weight_global_scale.item() > 65504
    _prepare_compressed_tensors_model(model)
    want = model.model.layers[1].self_attn.q_proj.weight.to(dtype)
    model = _load(path, dtype, device_map = ONE_LAYER, offload_folder = str(tmp_path / "offload"))
    _prepare_compressed_tensors_model(model)
    got = model.model.layers[1].self_attn.q_proj._hf_hook.weights_map["weight"]
    assert want.abs().max() > 0 and torch.equal(got, want)


def test_a_packed_layer_already_cast_on_disk_is_refused(tmp_path):
    from accelerate.utils import OffloadedWeightsLoader

    model = _load(_checkpoint(tmp_path, "nvfp4"), torch.bfloat16)
    layer = model.model.layers[1].self_attn.q_proj
    _offload_to_host_memory(layer)
    cast = {"weight_packed": {"dtype": "bfloat16", "shape": list(layer.weight_packed.shape)}}
    layer._hf_hook.weights_map = OffloadedWeightsLoader(index = cast, save_folder = str(tmp_path))
    with pytest.raises(RuntimeError, match = "its values are lost"):
        _prepare_compressed_tensors_model(model)
