# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import types

import pytest
import torch

pytest.importorskip("compressed_tensors")
disk = pytest.importorskip("unsloth_zoo.block_swap_disk")
block_swap = pytest.importorskip("unsloth_zoo.block_swap")
if disk.disk_tier_reason() is not None:
    pytest.skip(reason = "no disk tier here", allow_module_level = True)

import transformers
from compressed_tensors import compressors

if not hasattr(compressors, "decompress_module"):
    pytest.skip(reason = "needs compressed-tensors 0.15", allow_module_level = True)
from compressed_tensors.compressors import BaseCompressor
from compressed_tensors.quantization import QuantizationConfig
from compressed_tensors.quantization.utils import calculate_qparams
from safetensors.torch import save_file

from unsloth.models import _utils, loader_utils
from unsloth.models.loader_utils import (
    _prepare_compressed_tensors_model,
    unpack_compressed_tensors_while_loading,
)

from ._roomy_host import pin_roomy_host

LAYERS = 4


@pytest.fixture(autouse = True)
def _little_ram(tmp_path, monkeypatch):
    pin_roomy_host(monkeypatch)
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    disk._SPILL[:] = []
    yield
    disk._SPILL[:] = []


def _weights(bits, kind, strategy, **more):
    return {
        "num_bits": bits,
        "type": kind,
        "strategy": strategy,
        "symmetric": True,
        "dynamic": False,
    } | more


def _dynamic(kind):
    return {
        "num_bits": 8,
        "type": kind,
        "strategy": "token",
        "symmetric": True,
        "dynamic": True,
    }


FORMATS = {
    "int4": ("pack-quantized", _weights(4, "int", "group", group_size = 32), None),
    "int8": ("int-quantized", _weights(8, "int", "channel"), _dynamic("int")),
    "mxfp4": (
        "mxfp4-pack-quantized",
        _weights(
            4,
            "float",
            "group",
            group_size = 32,
            scale_dtype = "torch.uint8",
            zp_dtype = "torch.uint8",
        ),
        None,
    ),
    "fp8": ("float-quantized", _weights(8, "float", "channel"), _dynamic("float")),
    "nvfp4": (
        "nvfp4-pack-quantized",
        _weights(4, "float", "tensor_group", group_size = 16, scale_dtype = "torch.float8_e4m3fn"),
        None,
    ),
}


def _scales(name, weight, args, scheme):
    size = args.get("group_size")
    groups = weight.reshape(weight.shape[0], -1, size or weight.shape[1])
    top = groups.abs().amax(-1)
    if name == "mxfp4":
        return {"weight_scale": 2.0 ** (torch.floor(torch.log2(top)) - 2)}
    if name == "nvfp4":
        whole = 448 * 6 / weight.abs().max()
        scale = (top / 6 * whole).to(torch.float8_e4m3fn).float()
        return {"weight_scale": scale, "weight_global_scale": whole.reshape(1)}
    if name == "fp8":
        return {"weight_scale": (top / 448).to(torch.bfloat16)}
    scale, _ = calculate_qparams(groups.amin(-1), groups.amax(-1), scheme.weights)
    return {"weight_scale": scale.to(torch.bfloat16)}


def _write(path, arch, name):
    kwargs = dict(
        hidden_size = 64,
        num_hidden_layers = LAYERS,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        intermediate_size = 128,
        vocab_size = 96,
        tie_word_embeddings = False,
    )
    if arch == "qwen3":
        config = transformers.Qwen3Config(**kwargs)
        cls = transformers.Qwen3ForCausalLM
    else:
        if not hasattr(transformers, "Gemma4ForCausalLM"):
            pytest.skip(reason = "this transformers has no Gemma 4")
        kinds = ["sliding_attention", "full_attention"] * (LAYERS // 2)
        config = transformers.Gemma4TextConfig(
            **kwargs, layer_types = kinds, hidden_size_per_layer_input = 0, num_kv_shared_layers = 0
        )
        cls = transformers.Gemma4ForCausalLM
    torch.manual_seed(0)
    model = cls(config).to(torch.bfloat16)
    fmt, args, inputs = FORMATS[name]
    quantization = {
        "quant_method": "compressed-tensors",
        "format": fmt,
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": args,
                "input_activations": inputs,
                "output_activations": None,
                "format": fmt,
            }
        },
    }
    try:
        scheme = QuantizationConfig.model_validate(quantization).config_groups["group_0"]
        compressor = BaseCompressor.get_value_from_registry(fmt)
    except Exception as e:
        pytest.skip(reason = f"this compressed-tensors has no {name}: {e}")
    linears = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)} - {"lm_head"}
    state = {}
    for key, value in model.state_dict().items():
        module = key[: -len(".weight")]
        if module not in linears:
            state[key] = value.contiguous().clone()
            continue
        weight = value.float()
        packed = compressor.compress(
            {"weight": weight} | _scales(name, weight, args, scheme), scheme
        )
        try:
            compressor.decompress(dict(packed), scheme)
        except NotImplementedError:
            pytest.skip(reason = f"this compressed-tensors cannot decode {name}")
        state |= {f"{module}.{k}": v.contiguous() for k, v in packed.items()}
    os.makedirs(path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    saved = json.loads(config.to_json_string(use_diff = False)) | {
        "architectures": [cls.__name__],
        "quantization_config": quantization,
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(saved, f)
    return str(path)


def _plain(path):
    model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    _prepare_compressed_tensors_model(model)
    return model


def _offloaded(path, unpack = True):
    with block_swap.load_layers_to_host(range(LAYERS)) as state:
        if unpack:
            unpack_compressed_tensors_while_loading(state)
        model = transformers.AutoModelForCausalLM.from_pretrained(path, dtype = torch.bfloat16)
    _prepare_compressed_tensors_model(model)
    return model, state


def _value(p):
    ref = disk.disk_ref(p) if getattr(p, "_unsloth_disk", None) is not None else None
    if ref is None:
        return p.data, False
    data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
    return data.clone().view(ref.dtype).view(ref.shape), True


def _same_weights(model, plain):
    got, on_disk = dict(model.named_parameters()), set()
    for name, want in plain.named_parameters():
        if name not in got:
            assert name.endswith("scale"), name
            continue
        value, from_disk = _value(got[name])
        if from_disk:
            on_disk.add(int(name.split("layers.")[1].split(".")[0]))
        assert value.dtype == want.dtype and torch.equal(value, want.data), name
    return on_disk


@pytest.mark.parametrize("arch", ["qwen3", "gemma4"])
@pytest.mark.parametrize("name", list(FORMATS))
def test_a_layer_on_disk_keeps_its_weights(tmp_path, monkeypatch, arch, name):
    path = _write(tmp_path / "model", arch, name)
    plain = _plain(path)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    model, state = _offloaded(path)
    _utils.check_layers_on_disk(state)
    assert _same_weights(model, plain) == set(range(LAYERS))
    status = lambda m: m.hf_quantizer.compressor.quantization_config.quantization_status
    assert status(model) == status(plain)
    assert not hasattr(model, "ct_decompress_hook")


def test_layers_in_host_ram_keep_their_weights(tmp_path):
    path = _write(tmp_path / "model", "qwen3", "int4")
    model, state = _offloaded(path)
    assert not state.disk
    _utils.check_layers_on_disk(state)
    assert not _same_weights(model, _plain(path))
    ids = torch.arange(12)[None]
    with torch.no_grad():
        assert torch.equal(model(ids).logits, _plain(path)(ids).logits)


def test_lost_weights_stop_the_load(tmp_path, monkeypatch):
    path = _write(tmp_path / "model", "qwen3", "fp8")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    model, state = _offloaded(path, unpack = False)
    assert not model.model.layers[0].self_attn.q_proj.weight.any()
    with pytest.raises(RuntimeError, match = "put layer 0 on disk"):
        _utils.check_layers_on_disk(state)


def test_one_lost_weight_stops_the_load(tmp_path, monkeypatch):
    path = _write(tmp_path / "model", "qwen3", "fp8")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    model, state = _offloaded(path)
    layers = model.model.layers
    _utils.check_layers_on_disk(state)
    layers[1].mlp.shared = layers[2].mlp.shared = torch.nn.Parameter(
        torch.ones(4, 4), requires_grad = False
    )
    _utils.check_layers_on_disk(state)
    layers[2].mlp.up_proj.weight = torch.nn.Parameter(
        torch.zeros_like(layers[2].mlp.up_proj.weight), requires_grad = False
    )
    with pytest.raises(RuntimeError, match = "layer 2 on disk.*mlp.up_proj.weight"):
        _utils.check_layers_on_disk(state)


@pytest.mark.parametrize("name", list(FORMATS))
def test_the_ram_forecast_counts_unpacked_layers(tmp_path, monkeypatch, name):
    if transformers.__version__ < "5":
        pytest.skip(reason = "Transformers 4 loads a whole file before the first layer leaves")
    path = _write(tmp_path / "model", "qwen3", name)
    forecasts = []
    to_come = block_swap._HostLoad._layers_to_come

    def record(self, size, ref):
        out = to_come(self, size, ref)
        forecasts.append(sum(out) / len(out))
        return out

    monkeypatch.setattr(block_swap._HostLoad, "_layers_to_come", record)
    model, _ = _offloaded(path)
    layer = sum(p.nbytes for p in model.model.layers[0].parameters())
    assert all(0.99 * layer < forecast < 1.2 * layer for forecast in forecasts)


def test_a_load_that_fails_while_unpacking_can_be_repeated(tmp_path, monkeypatch):
    path = _write(tmp_path / "model", "qwen3", "fp8")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    decompress, calls = compressors.decompress_module, []

    def fails_in_the_second_layer(module, *args, **kwargs):
        calls.append(module)
        if len(calls) == 10:
            raise torch.cuda.OutOfMemoryError("no room")
        return decompress(module, *args, **kwargs)

    monkeypatch.setattr(compressors, "decompress_module", fails_in_the_second_layer)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _offloaded(path)
    monkeypatch.setattr(compressors, "decompress_module", decompress)
    plain = _plain(path)
    model, state = _offloaded(path)
    _utils.check_layers_on_disk(state)
    assert _same_weights(model, plain) == set(range(LAYERS))


def test_an_unpacked_nvfp4_layer_is_named_in_the_saved_config(tmp_path, monkeypatch):
    path = _write(tmp_path / "model", "qwen3", "nvfp4")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    model, _ = _offloaded(path)
    ignored = model.config.quantization_config.quantization_config.ignore
    assert "model.layers.0.self_attn.q_proj" in ignored


def test_other_models_keep_the_plain_path():
    layer = torch.nn.Linear(2, 2)
    model = torch.nn.ModuleList([layer])
    calls = []
    state = types.SimpleNamespace(
        layers = [layer],
        done = set(),
        model_ref = lambda: model,
        evict = lambda i, force = False: calls.append((i, force)),
    )
    evict = state.evict
    unpack_compressed_tensors_while_loading(state)
    state.evict(0, force = True)
    assert calls == [(0, True)] and state.evict is evict


@pytest.mark.parametrize("old_zoo", [False, True])
def test_a_layer_that_waits_for_its_experts_is_unpacked_before_it_leaves_the_card(
    monkeypatch, old_zoo
):
    layer = torch.nn.Sequential(torch.nn.Linear(2, 2))
    layer[0].quantization_status = types.SimpleNamespace(value = "compressed")
    stack = torch.nn.Parameter(torch.empty(1, device = "meta"))
    layer.register_parameter("unsloth_packed_down_proj_codes", stack)
    calls = []
    monkeypatch.setattr(
        loader_utils, "_compressed_tensors_unpacker", lambda model: lambda m: calls.append("unpack")
    )
    state = types.SimpleNamespace(layers = [layer], done = set(), waiting = set())
    state.model_ref = lambda: layer

    if old_zoo:
        del state.waiting

    def evict(i, force = False):
        calls.append("leave")
        if not old_zoo:
            state.waiting.add(i)

    state.evict = evict
    unpack_compressed_tensors_while_loading(state)
    state.evict(0)
    assert calls == (["leave"] if old_zoo else ["unpack", "leave"])
    calls.clear()
    del layer._parameters["unsloth_packed_down_proj_codes"]
    state.evict(0)
    assert calls == (["unpack", "leave"] if old_zoo else ["leave"])
