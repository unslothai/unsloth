# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""FP8 checkpoints with one tensor per expert, for a model whose experts transformers cannot join (Gemma 4 26B-A4B)."""

import json
import os
import sys

import pytest
import torch

pytest.importorskip("compressed_tensors")
pytest.importorskip("unsloth_zoo.packed_experts")
if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("needs FP8 tensors", allow_module_level = True)

import transformers
from safetensors.torch import load_file, save_file

from unsloth.models import packed_expert_loader as loader

if int(transformers.__version__.split(".")[0]) < 5:
    pytest.skip("fused expert stacks are transformers 5", allow_module_level = True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _nvfp4_fixtures import (
    _FP4,
    _FP8_ACT,
    _FP8_W,
    dequant_nvfp4_reference,
    fp8_channel_tensors,
    nvfp4_tensors,
)

E, H, I = 4, 64, 32
SIZES = dict(
    vocab_size = 96,
    hidden_size = H,
    intermediate_size = 64,
    moe_intermediate_size = I,
    num_hidden_layers = 2,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    head_dim = 32,
    tie_word_embeddings = False,
)


def _gemma4():
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    config = transformers.Gemma4TextConfig(
        **SIZES,
        num_experts = E,
        top_k_experts = 2,
        enable_moe_block = True,
        vocab_size_per_layer_input = 96,
        hidden_size_per_layer_input = 0,
    )
    return transformers.Gemma4ForCausalLM(config)


def _qwen3():
    config = transformers.Qwen3MoeConfig(**SIZES, num_experts = E, num_experts_per_tok = 2)
    return transformers.Qwen3MoeForCausalLM(config)


def _mixtral():
    sizes = {k: v for k, v in SIZES.items() if k != "moe_intermediate_size"}
    config = transformers.MixtralConfig(
        **{**sizes, "intermediate_size": I}, num_local_experts = E, num_experts_per_tok = 2
    )
    return transformers.MixtralForCausalLM(config)


def _minimax_m2():
    if not hasattr(transformers, "MiniMaxM2Config"):
        pytest.skip("this transformers has no MiniMax M2")
    sizes = {k: v for k, v in SIZES.items() if k != "moe_intermediate_size"}
    config = transformers.MiniMaxM2Config(
        **{**sizes, "intermediate_size": I}, num_local_experts = E, num_experts_per_tok = 2
    )
    return transformers.MiniMaxM2ForCausalLM(config)


def _names_of_mixtral(path):
    """The names in Mixtral and MiniMax M2 checkpoints, which transformers renames when it loads them."""
    file = os.path.join(path, "model.safetensors")
    leaves = {".gate_proj.": ".w1.", ".down_proj.": ".w2.", ".up_proj.": ".w3."}
    state = {}
    for name, value in load_file(file).items():
        name = name.replace(".mlp.", ".block_sparse_moe.")
        for ours, theirs in leaves.items() if ".experts." in name else ():
            name = name.replace(ours, theirs)
        state[name] = value
    assert any(".block_sparse_moe.experts.0.w1.weight_scale" in name for name in state)
    save_file(state, file, metadata = {"format": "pt"})


def _write(
    model,
    path,
    nvfp4 = False,
):
    model = model.to(torch.bfloat16)
    state, want = {}, {}
    for name, value in model.state_dict().items():
        head, _, stack = name.rpartition(".experts.")
        if stack not in ("gate_up_proj", "down_proj"):
            state[name] = value.contiguous()
            continue
        want[name] = torch.empty_like(value)
        projs = ("gate_proj", "up_proj") if stack == "gate_up_proj" else ("down_proj",)
        for e in range(E):
            values = []
            for proj, w in zip(projs, value[e].chunk(len(projs))):
                key = f"{head}.experts.{e}.{proj}"
                if nvfp4:
                    parts = nvfp4_tensors(w)
                    for kind, part in zip(("packed", "scale", "global_scale"), parts):
                        state[f"{key}.weight_{kind}"] = part.contiguous()
                    values.append(dequant_nvfp4_reference(*parts))
                    continue
                codes, scale = fp8_channel_tensors(w)
                state[f"{key}.weight"], state[f"{key}.weight_scale"] = codes, scale
                values.append((codes.float() * scale.float()).to(value.dtype))
            want[name][e] = torch.cat(values)
    assert want
    save_file(state, os.path.join(path, "model.safetensors"), metadata = {"format": "pt"})
    config = model.config.to_dict()
    config["architectures"] = [type(model).__name__]
    act = dict(_FP4, dynamic = "local", observer = "static_minmax")
    kind = "nvfp4-pack-quantized" if nvfp4 else "float-quantized"
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "targets": ["re:.*experts\\.\\d+\\..*"],
                "weights": _FP4 if nvfp4 else _FP8_W,
                "input_activations": act if nvfp4 else _FP8_ACT,
                "format": kind,
            }
        },
        "format": kind,
        "ignore": ["lm_head"],
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
    }
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f)
    return want


def _load(model_class, path, **kwargs):
    loader.install_packed_expert_loading()
    return model_class.from_pretrained(
        path, dtype = torch.bfloat16, output_loading_info = True, **kwargs
    )


@pytest.mark.parametrize("packed", ["1", "0"])
def test_gemma4_fp8_experts_are_the_checkpoints(tmp_path, monkeypatch, packed):
    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, packed)
    source = _gemma4()
    want = _write(source, str(tmp_path))
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        if packed == "1":
            assert got.dtype == torch.uint8, name
            got = got.dequantize(torch.bfloat16)
        assert torch.equal(got, values), name
    logits = model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()


def _plan_of(experts):
    stacks = {"gate_up_proj": (experts, 64, 64), "down_proj": (experts, 64, 32)}
    module = torch.nn.Module()
    for name, shape in stacks.items():
        weight = torch.empty(shape, dtype = torch.bfloat16, device = "meta")
        module.register_parameter(name, torch.nn.Parameter(weight))
    item = {"runs_packed": True, "stacks": tuple(stacks), "module": module, "transposed": False}
    item["entries"] = {(e, "up_proj", "weight"): None for e in range(experts)}
    return [item], module


@pytest.mark.parametrize("room", ["for 16 bit", "for packed", "for neither"])
@pytest.mark.parametrize(
    "capability,experts", [((8, 6), 128), ((8, 9), 128), ((12, 0), 128), ((8, 9), 8), ((7, 5), 8)]
)
def test_experts_transformers_can_join_stay_packed_where_that_is_better(
    monkeypatch, capability, experts, room
):
    from unsloth_zoo.temporary_patches import moe_fp8_grouped

    from unsloth.models import _utils

    plan, model = _plan_of(experts)
    dense, packed = loader._sizes_in_16bit_and_packed(plan, model)
    assert dense == 2 * experts * 64 * 96 and packed == experts * (64 * 96 + 4 * 128)
    free = {"for 16 bit": 1.3 * dense, "for packed": 1.3 * packed, "for neither": packed}[room]
    monkeypatch.delenv(loader.PACKED_EXPERTS_ENV, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(moe_fp8_grouped, "fp8_fused_enabled", lambda device: capability >= (8, 0))
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(_utils, "usable_cuda_bytes", lambda device: int(free))
    stay = lambda device_map, plan = plan: loader._fp8_rows_stay_packed(plan, model, device_map)

    faster = experts == 128 and capability in ((8, 9), (12, 0))
    runs = capability >= (8, 0)
    assert stay({"": 0}) == stay({"": "cuda:0"}) == (runs and (faster or room != "for 16 bit"))
    assert stay("sequential") == (
        runs and room != "for neither" and (faster or room == "for packed")
    )
    elsewhere = (None, {"": "cpu"}, {"": "mps"}, {"model.layers.0": 0, "model.layers.1": "disk"})
    assert not any(stay(device_map) for device_map in elsewhere)
    assert not stay({"": 0}, [dict(plan[0], runs_packed = False)])
    for name, p in list(model.named_parameters()):
        model.register_parameter(name, torch.nn.Parameter(p.to(torch.float16)))
    assert stay({"": 0}) == (runs and room != "for 16 bit"), "the fused kernel is bf16"
    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, "1")
    assert stay({"": 0}) and stay("sequential")
    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, "0")
    assert not stay({"": 0}) and not stay("sequential")


@pytest.mark.parametrize("stay", [True, False])
@pytest.mark.parametrize("build", ["_qwen3", "_mixtral"])
def test_packed_and_joined_experts_hold_the_same_values(tmp_path, monkeypatch, build, stay):
    if not loader._transformers_scales_experts():
        pytest.skip("this transformers cannot join them, so they are always packed")
    monkeypatch.setattr(loader, "_fp8_rows_stay_packed", lambda *args: stay)
    source = globals()[build]()
    want = _write(source, str(tmp_path))
    if build == "_mixtral":
        _names_of_mixtral(str(tmp_path))
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"], info["missing_keys"]
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        assert (got.dtype == torch.uint8) == stay, name
        got = got.dequantize(torch.bfloat16) if stay else got
        assert torch.allclose(got.float(), values.float(), rtol = 1e-2, atol = 1e-6), name


@pytest.mark.parametrize("packed", ["1", "0"])
@pytest.mark.parametrize("build", ["_qwen3", "_mixtral"])
def test_saved_experts_have_the_names_of_the_checkpoint(tmp_path, monkeypatch, build, packed):
    from unsloth.models.quantized_base_export import dense_state_dict, saved_as_dense

    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, packed)
    monkeypatch.setattr(loader, "_fp8_rows_stay_packed", lambda *args: True)
    source = globals()[build]()
    path, saved = str(tmp_path / "fp8"), str(tmp_path / "saved")
    os.mkdir(path)
    _write(source, path)
    if build == "_mixtral":
        _names_of_mixtral(path)
    model, _ = _load(type(source), path)
    loader.restore_expert_merges(model)
    state = dense_state_dict(model) if packed == "1" else None
    with saved_as_dense(model, state):
        model.save_pretrained(saved, state_dict = state)
    got = load_file(os.path.join(saved, "model.safetensors"))
    want = load_file(os.path.join(path, "model.safetensors"))
    scales = {k: want.pop(k) for k in list(want) if k.endswith("weight_scale")}
    if build == "_mixtral":
        assert any(".block_sparse_moe.experts.0.w1.weight" in name for name in got)
    assert got.keys() == want.keys()
    for name, value in want.items():
        scale = scales.get(f"{name}_scale")
        value = value.float() * scale.float() if scale is not None else value.float()
        assert torch.allclose(got[name].float(), value, rtol = 1e-2, atol = 1e-6), name


@pytest.mark.parametrize("build", ["_qwen3", "_mixtral"])
def test_an_automatic_map_that_offloads_layers_loads_as_transformers_does(
    tmp_path, monkeypatch, build
):
    if not loader._transformers_scales_experts():
        pytest.skip("this transformers cannot join them")
    source = globals()[build]()
    want = _write(source, str(tmp_path))
    if build == "_mixtral":
        _names_of_mixtral(str(tmp_path))
    layer = sum(p.nbytes for p in source.model.layers[0].parameters())
    outside = sum(p.nbytes for p in source.parameters()) - 2 * layer
    ids = torch.tensor([[1, 2, 3, 4]])
    results = []
    for stay in (False, True):
        monkeypatch.setattr(loader, "_fp8_rows_stay_packed", lambda *args, stay = stay: stay)
        model, info = _load(
            type(source),
            str(tmp_path),
            device_map = "auto",
            max_memory = {"cpu": outside + layer + layer // 4},
            offload_folder = str(tmp_path / f"offload{stay}"),
        )
        assert not info["missing_keys"] and not info["unexpected_keys"], info
        assert "disk" in model.hf_device_map.values()
        assert not any(
            ".experts." in n and p.dtype == torch.uint8 for n, p in model.named_parameters()
        )
        with torch.no_grad():
            results.append((model.hf_device_map, model(input_ids = ids).logits))
    assert results[0][0] == results[1][0] and torch.equal(results[0][1], results[1][1])
    for name, values in want.items():
        head, _, stack = name.rpartition(".")
        source.get_submodule(head)._parameters[stack] = torch.nn.Parameter(values)
    with torch.no_grad():
        right = source(input_ids = ids).logits
    assert torch.allclose(results[1][1].float(), right.float(), atol = 2e-2)


@pytest.mark.parametrize("device_map", ["sequential", "auto"])
def test_an_automatic_map_on_the_cards_keeps_every_layer_packed(tmp_path, monkeypatch, device_map):
    if not loader._transformers_scales_experts():
        pytest.skip("this transformers cannot join them")
    monkeypatch.setattr(loader, "_fp8_rows_stay_packed", lambda *args: True)
    made = []
    monkeypatch.setattr(loader, "_target_cards", lambda places: made.append(places) or [0])
    source = _qwen3()
    want = _write(source, str(tmp_path))
    model, _ = _load(type(source), str(tmp_path), device_map = device_map)
    stacks = dict(model.named_parameters())
    assert made and len(want) == 4 and all(stacks[name].dtype == torch.uint8 for name in want)


@pytest.mark.parametrize("nvfp4", [False, True])
@pytest.mark.parametrize("build", ["_qwen3", "_mixtral"])
def test_experts_joined_in_16bit_can_be_saved(tmp_path, monkeypatch, build, nvfp4):
    if not loader._transformers_scales_experts():
        pytest.skip("this transformers cannot join them")
    monkeypatch.setattr(loader, "_fp8_rows_stay_packed", lambda *args: False)
    source = globals()[build]()
    path, saved = str(tmp_path / "packed"), str(tmp_path / "saved")
    os.mkdir(path)
    want = _write(source, path, nvfp4 = nvfp4)
    if build == "_mixtral":
        _names_of_mixtral(path)
    model, _ = _load(type(source), path)
    model.save_pretrained(saved)
    kinds = (".weight_scale", ".weight_global_scale")
    names = load_file(os.path.join(path, "model.safetensors"))
    names = {k.replace(".weight_packed", ".weight") for k in names if not k.endswith(kinds)}
    assert load_file(os.path.join(saved, "model.safetensors")).keys() == names
    again, info = type(source).from_pretrained(
        saved, dtype = torch.bfloat16, output_loading_info = True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    assert getattr(again.config, "quantization_config", None) is None
    stacks = dict(again.named_parameters())
    for name, values in want.items():
        assert torch.allclose(stacks[name].float(), values.float(), rtol = 1e-2, atol = 1e-6), name


def test_experts_transformers_can_join_have_their_scales(tmp_path, monkeypatch):
    source = _qwen3()
    want = _write(source, str(tmp_path))
    if loader._transformers_scales_experts():
        monkeypatch.setattr(
            loader, "_fill", lambda *args: pytest.fail("transformers joins these experts")
        )
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"], info["missing_keys"]
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        if got.dtype == torch.uint8:
            got = got.dequantize(torch.bfloat16)
        assert torch.allclose(got.float(), values.float(), rtol = 1e-2, atol = 1e-6), name
    logits = model(input_ids = torch.tensor([[1, 2, 3, 4]])).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("packed", ["1", "0"])
@pytest.mark.parametrize("build", [_mixtral, _minimax_m2])
def test_experts_in_a_layer_that_transformers_renames_have_their_scales(
    tmp_path, monkeypatch, build, packed
):
    monkeypatch.setenv(loader.PACKED_EXPERTS_ENV, packed)
    source = build()
    want = _write(source, str(tmp_path))
    _names_of_mixtral(str(tmp_path))
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"], info["missing_keys"]
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        if got.dtype == torch.uint8:
            got = got.dequantize(torch.bfloat16)
        assert torch.allclose(got.float(), values.float(), rtol = 1e-2, atol = 1e-6), name
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        logits = model(input_ids = ids).logits
        for name, values in want.items():
            head, _, stack = name.rpartition(".")
            source.get_submodule(head)._parameters[stack] = torch.nn.Parameter(values)
        assert torch.allclose(logits.float(), source(input_ids = ids).logits.float(), atol = 2e-2)


def test_nvfp4_experts_in_a_renamed_layer_are_the_checkpoints(tmp_path):
    source = _mixtral()
    want = _write(source, str(tmp_path), nvfp4 = True)
    _names_of_mixtral(str(tmp_path))
    right_without_us = loader._transformers_release() >= (5, 13)
    model, info = _load(type(source), str(tmp_path))
    assert not info["missing_keys"], info["missing_keys"]
    stacks = dict(model.named_parameters())
    for name, values in want.items():
        got = stacks[name]
        assert (got.dtype == torch.uint8) != right_without_us, name
        if got.dtype == torch.uint8:
            got = got.dequantize(torch.bfloat16)
        assert torch.allclose(got.float(), values.float(), rtol = 1e-2, atol = 1e-6), name


def test_offloaded_nvfp4_experts_in_a_renamed_layer(tmp_path):
    source = _mixtral()
    want = _write(source, str(tmp_path), nvfp4 = True)
    _names_of_mixtral(str(tmp_path))
    offload = dict(device_map = {"": "disk"}, offload_folder = str(tmp_path / "offload"))
    if loader._transformers_release() < (5, 13):
        with pytest.raises(RuntimeError, match = "would be random"):
            _load(type(source), str(tmp_path), **offload)
        return
    model, _ = _load(type(source), str(tmp_path), **offload)
    ids = torch.tensor([[1, 2, 3, 4]])
    for name, values in want.items():
        head, _, stack = name.rpartition(".")
        source.get_submodule(head)._parameters[stack] = torch.nn.Parameter(values)
    with torch.no_grad():
        got, right = model(input_ids = ids).logits, source(input_ids = ids).logits
    assert torch.allclose(got.float(), right.float(), atol = 2e-2)


def test_a_renamed_layer_is_matched_by_its_number_only():
    files = ["model.layers.1.block_sparse_moe", "model.layers.11.block_sparse_moe"]
    assert loader._match_prefix("model.layers.1.mlp.experts", files) == files[0]
    assert loader._match_prefix("model.layers.2.mlp.experts", files) is None
    two = ["model.layers.1.block_sparse_moe", "model.layers.1.other_moe"]
    assert loader._match_prefix("model.layers.1.mlp.experts", two) is None


def test_a_renamed_layer_is_not_taken_from_another_tower():
    text, vision, mtp = (f"{m}.layers.1.block_sparse_moe" for m in ("model", "visual", "mtp"))
    match = loader._match_prefix
    assert match("model.layers.1.mlp.experts", [text, vision, mtp]) == text
    assert match("model.visual.layers.1.mlp.experts", [text, vision, mtp]) == vision
    assert match("mtp.layers.1.mlp.experts", [text, vision, mtp]) == mtp
    assert match("model.language_model.layers.1.mlp.experts", [text, mtp]) == text
    assert match("model.language_model.layers.1.mlp.experts", [text, vision]) is None
    assert match("model.layers.1.mlp.experts", [mtp]) is None
    nested = ["model.layers.0.blocks.1.moe", "model.layers.1.blocks.1.moe"]
    assert match("model.layers.1.blocks.1.mlp.experts", nested) == nested[1]
    assert match("model.layers.1.mlp.experts", nested) is None


@pytest.mark.skipif(loader._transformers_release() >= (5, 13), reason = "transformers scales them")
def test_renamed_experts_that_are_not_read_here_are_refused(tmp_path, monkeypatch):
    source = _mixtral()
    _write(source, str(tmp_path))
    _names_of_mixtral(str(tmp_path))
    monkeypatch.setattr(loader, "_plan", lambda *args: None)
    monkeypatch.setattr(loader, "_match_prefix", lambda *args: None)
    with pytest.raises(RuntimeError, match = "drops the scales"):
        _load(type(source), str(tmp_path))


def test_offloaded_experts_are_refused_instead_of_random(tmp_path):
    source = _gemma4()
    _write(source, str(tmp_path))
    device_map = {"model.layers.1": "disk", "": "cpu"}
    with pytest.raises(RuntimeError, match = "would be random"):
        _load(type(source), str(tmp_path), device_map = device_map, offload_folder = str(tmp_path))
