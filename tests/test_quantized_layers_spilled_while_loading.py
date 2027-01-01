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
if not hasattr(block_swap, "_finish_loading"):
    pytest.skip(reason = "needs a newer unsloth_zoo", allow_module_level = True)

import transformers
from safetensors.torch import save_file

from ._roomy_host import pin_roomy_host
from .test_modelopt_nvfp4_loading import _quantize, _ws2
from .test_modelopt_nvfp4_with_mxfp8 import _load, _mxfp8


@pytest.fixture(autouse = True)
def _little_ram(tmp_path, monkeypatch):
    pin_roomy_host(monkeypatch)
    spill = tmp_path / "spill"
    spill.mkdir()
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(spill))
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    disk._SPILL[:] = []
    yield
    disk._SPILL[:] = []


def _fp8(weight):
    scale = (weight.float().abs().max() / 448).reshape(1)
    return {
        "weight": (weight.float() / scale).to(torch.float8_e4m3fn),
        "weight_scale": scale,
    }


def _nvfp4(weight):
    scale = _ws2([weight]).reshape(1)
    return _quantize(weight, scale) | {"weight_scale_2": scale}


def _write(path, formats):
    config = transformers.LlamaConfig(
        vocab_size = 96,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    makers = {
        "FP8": (_fp8, {"quant_algo": "FP8"}),
        "MXFP8": (lambda w: _mxfp8(w)[0], {"quant_algo": "MXFP8", "group_size": 32}),
        "MXFP8_SCALE": (lambda w: _mxfp8(w, "weight_scale")[0], {"quant_algo": "MXFP8"}),
        "NVFP4": (_nvfp4, {"quant_algo": "NVFP4", "group_size": 16}),
    }
    state, layers = {}, {}
    for name, value in model.state_dict().items():
        module = name[: -len(".weight")]
        kind = next((v for k, v in formats.items() if module.endswith(k)), None)
        if kind is None:
            state[name] = value.contiguous()
            continue
        make, layers[module] = makers[kind]
        state |= {f"{module}.{suffix}": t.contiguous() for suffix, t in make(value).items()}
    os.makedirs(path)
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = config.to_dict()
    config.update(
        architectures = ["LlamaForCausalLM"],
        quantization_config = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": layers,
        },
    )
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return path


def _bytes(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def _same_after_the_spill(model, plain):
    on_disk = 0
    want = dict(plain.model.layers.named_parameters())
    got = dict(model.model.layers.named_parameters())
    assert set(got) == set(want)
    for name, p in got.items():
        ref = disk.disk_ref(p)
        if ref is None:
            assert block_swap._stays_in_ram(p), f"{name} lost its place on disk"
            data = p.data
        else:
            on_disk += 1
            data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
            assert (ref.dtype, ref.shape) == (want[name].dtype, tuple(want[name].shape)), name
        assert torch.equal(_bytes(data), _bytes(want[name])), name
    assert on_disk
    left = [k for k in model.__dict__ if k.startswith("_unsloth_modelopt") or "spill" in k]
    assert not left, left


NVFP4 = {name: "NVFP4" for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")}


@pytest.mark.parametrize(
    "formats",
    [
        NVFP4 | {"o_proj": "NVFP4", "down_proj": "NVFP4"},
        NVFP4 | {"o_proj": "MXFP8", "down_proj": "MXFP8"},
        NVFP4 | {"o_proj": "MXFP8_SCALE", "down_proj": "MXFP8_SCALE"},
        NVFP4 | {"o_proj": "FP8", "down_proj": "FP8"},
    ],
    ids = ["nvfp4", "mxfp8", "mxfp8_scale", "fp8"],
)
def test_a_modelopt_checkpoint_loads_the_same_through_the_disk(tmp_path, formats, capsys):
    path = _write(str(tmp_path / "model"), formats)
    plain, _ = _load(path)
    said = capsys.readouterr().out
    with block_swap.load_layers_to_host(range(2)):
        model, info = _load(path)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    _same_after_the_spill(model, plain)
    assert capsys.readouterr().out == said


@pytest.mark.parametrize("on_disk", [True, False], ids = ["disk", "ram"])
@pytest.mark.parametrize("packed", [True, False], ids = ["packed", "unpacked"])
@pytest.mark.parametrize("other", ["NVFP4", "MXFP8", "MXFP8_SCALE", "FP8"])
def test_a_modelopt_checkpoint_loads_the_same_through_the_loader(
    tmp_path, monkeypatch, other, packed, on_disk
):
    from unsloth.models import _utils, loader_utils

    if not on_disk:
        monkeypatch.delenv("UNSLOTH_OFFLOAD_HOST_LIMIT")
    # Without a GPU no layer is routed to the NVFP4 kernels.
    monkeypatch.setattr(
        loader_utils,
        "_nvfp4_module_routable",
        lambda m: packed and "weight_packed" in m._parameters,
    )
    path = _write(str(tmp_path / "model"), NVFP4 | {"o_proj": other, "down_proj": other})
    plain, _ = _load(path)
    loader_utils._prepare_compressed_tensors_model(plain)
    with block_swap.load_layers_to_host(range(2)) as state:
        loader_utils.unpack_compressed_tensors_while_loading(state)
        model, info = _load(path)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    loader_utils._prepare_compressed_tensors_model(model)
    _utils.check_layers_on_disk(state)
    want = dict(plain.model.layers.named_parameters())
    got = dict(model.model.layers.named_parameters())
    # A normal load leaves the scales on the layers it unpacks.
    left = set(want) - set(got)
    assert set(got) <= set(want) and all(name.endswith("scale") for name in left)
    assert not (packed and left)
    assert any(name.endswith("weight_packed") for name in got) == packed
    assert bool(state.disk) == on_disk
    for name, p in got.items():
        ref = disk.disk_ref(p)
        data = p.data if ref is None else disk.read_bytes(ref.store, ref.offset, ref.nbytes)[0]
        assert torch.equal(_bytes(data), _bytes(want[name])), name
    for i, layer in enumerate(model.model.layers):
        weights = {n for n, p in layer.named_parameters() if n.endswith(("weight", "_packed"))}
        assert weights <= state.owned_names[i] and weights <= set(state.decl[i])


def test_mxfp4_experts_of_remote_code_are_stacked_before_the_spill(tmp_path, monkeypatch):
    from unsloth.models.mxfp4_compressed_linear import install_compressed_tensors_keep_packed
    from unsloth_zoo.mxfp4_stacked_experts import Mxfp4StackedExperts

    from . import test_k3_mxfp4_stacked_experts as k3

    if not k3.HAS_CONVERTERS:
        pytest.skip(reason = "needs the transformers 5.8+ loader")
    monkeypatch.delenv("UNSLOTH_MXFP4_KEEP_PACKED", raising = False)
    assert install_compressed_tensors_keep_packed()
    path, _ = k3._write_checkpoint(str(tmp_path / "model"))

    def load():
        return transformers.AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code = True, dtype = torch.bfloat16
        )

    plain = load()
    with block_swap.load_layers_to_host(range(2)):
        model = load()
    for layer, want in zip(model.layers, plain.layers):
        assert isinstance(layer.mlp.experts, Mxfp4StackedExperts)
        for name in ("gate_up_proj", "down_proj"):
            got, stack = getattr(layer.mlp.experts, name), getattr(want.mlp.experts, name)
            ref = disk.disk_ref(got)
            assert ref is not None, f"{name} lost its place on disk"
            data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
            assert torch.equal(data.view(stack.shape), stack.data)
            assert torch.equal(got.mxfp4_scales, stack.mxfp4_scales)


def _int4_layer(words):
    from unsloth.models.compressed_tensors_int4 import Int4PackedLinear

    layer = Int4PackedLinear.__new__(Int4PackedLinear)
    torch.nn.Module.__init__(layer)
    layer.in_features, layer.out_features = 128, 64
    layer._int4_bits, layer._int4_group_size = 4, 128
    scale = torch.ones(64, 1, dtype = torch.bfloat16)
    layer.register_parameter("weight_packed", torch.nn.Parameter(words, requires_grad = False))
    layer.register_parameter("weight_scale", torch.nn.Parameter(scale, requires_grad = False))
    return layer


def test_packed_int4_words_on_disk_are_not_repacked(monkeypatch):
    from unsloth.kernels import int4_packed
    from unsloth.models.compressed_tensors_int4 import finalize_int4_packed_linears

    layer = _int4_layer(torch.randint(1, 9, (64, 16), dtype = torch.int32))
    words = layer._parameters["weight_packed"]
    disk.spill_params([words], [0], disk.ALIGN)
    calls = []
    monkeypatch.setattr(int4_packed, "int4_repack_", lambda *args: calls.append(args))
    assert finalize_int4_packed_linears(torch.nn.ModuleList([layer]), torch.bfloat16) == 1
    assert not calls and disk.disk_ref(words) is not None


@pytest.mark.parametrize("grown", [False, True], ids = ["attached", "grown"])
def test_layers_offloaded_later_are_saved_in_the_checkpoints_order(monkeypatch, grown):
    from unsloth.kernels import int4_packed
    from unsloth.models import _utils
    from unsloth.models.compressed_tensors_int4 import adapter_only_state_dict

    words = torch.arange(64 * 16, dtype = torch.int32).view(64, 16)
    layers = torch.nn.ModuleList(
        [torch.nn.Sequential(_int4_layer(words.flip(0))) for _ in range(3)]
    )
    for layer in layers:
        layer[0].__dict__["_int4_layout"] = "marlin"
    unpacked = []

    def unpack(packed, qs):
        assert packed.shape == words.shape and qs.shape == (64, 128) and qs.layout == "marlin"
        unpacked.append(packed)
        return packed.flip(0)

    monkeypatch.setattr(int4_packed, "int4_unpack", unpack)
    host = {i: layers[i][0]._parameters["weight_packed"].data for i in (1, 2)}

    class Swapper:
        device = "cpu"

        def __init__(self, layers, n, *args, **kwargs):
            self.handles = []
            self.take(n)

        def take(self, indices):
            for handle in self.handles:
                handle.remove()
            self.indices, self.handles = indices, []
            for i in indices:
                layers[i][0]._parameters["weight_packed"].data = torch.empty(0, dtype = torch.int32)

                def put(
                    layer,
                    state_dict,
                    prefix,
                    local_metadata,
                    i = i,
                ):
                    state_dict[prefix + "0.weight_packed"] = host[i]

                self.handles.append(layers[i]._register_state_dict_hook(put))

    monkeypatch.setattr(_utils, "BlockSwap", Swapper)
    _utils._new_block_swap(layers, [1], 2, placement = "spread").take([])
    swapper = _utils._new_block_swap(layers, [1], 2, placement = "spread")
    layers._unsloth_block_swap = swapper
    if grown:
        swapper.take([1, 2])
    model = torch.nn.Module()
    model.layers = layers
    saved = model.state_dict()
    assert len(unpacked) == 3
    assert all(torch.equal(saved[f"layers.{i}.0.weight_packed"], words) for i in range(3))
    with adapter_only_state_dict():
        model.state_dict()
    assert len(unpacked) == 3
    for i in swapper.indices:
        layers[i][0]._parameters["weight_packed"].data = host[i]
    for handle in swapper.handles:
        handle.remove()
    swapper.handles = []
    saved = model.state_dict()
    assert len(unpacked) == 6
    assert all(torch.equal(saved[f"layers.{i}.0.weight_packed"], words) for i in range(3))
