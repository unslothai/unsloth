# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""`save_method = "mxfp4"` of a GPT-OSS model is the merge into its packed base, not llm-compressor's MXFP4."""

import json

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
save = pytest.importorskip("unsloth.save")

from safetensors.torch import load_file, save_file


def _base(folder, packed = True):
    config = transformers.GptOssConfig(
        vocab_size = 64,
        hidden_size = 64,
        intermediate_size = 96,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
        head_dim = 32,
        num_local_experts = 3,
        num_experts_per_tok = 2,
        layer_types = ["sliding_attention", "full_attention"],
        pad_token_id = 0,
    )
    torch.manual_seed(0)
    model = transformers.GptOssForCausalLM(config).to(torch.bfloat16)
    for x in (folder, folder.parent / "dense"):
        model.save_pretrained(x)
    if not packed:
        return
    tensors = load_file(folder / "model.safetensors")
    for name in [x for x in tensors if x.endswith((".gate_up_proj", ".down_proj"))]:
        experts, cols, rows = tensors.pop(name).shape
        tensors[f"{name}_blocks"] = torch.randint(
            0, 256, (experts, rows, cols // 32, 16), dtype = torch.uint8
        )
        tensors[f"{name}_scales"] = torch.full((experts, rows, cols // 32), 120, dtype = torch.uint8)
    save_file(tensors, folder / "model.safetensors", {"format": "pt"})
    config = json.loads((folder / "config.json").read_text())
    keep = [
        "model.layers.*.self_attn",
        "model.layers.*.mlp.router",
        "model.embed_tokens",
        "lm_head",
    ]
    config["quantization_config"] = {"quant_method": "mxfp4", "modules_to_not_convert": keep}
    (folder / "config.json").write_text(json.dumps(config))


def _trained(folder, **more):
    # Not the packed files: with a kernel for the CPU, Transformers keeps their experts in a class without these weights.
    model = transformers.GptOssForCausalLM.from_pretrained(
        folder.parent / "dense", dtype = torch.bfloat16
    )
    model.config._name_or_path = str(folder)
    model = peft.get_peft_model(model, peft.LoraConfig(r = 2, target_modules = ["q_proj"], **more))
    for name, x in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(x, std = 0.1)
    return model


@pytest.fixture
def exported(monkeypatch):
    """The schemes handed to llm-compressor."""
    seen = []
    monkeypatch.setattr(
        save, "_unsloth_save_compressed_tensors", lambda **kwargs: seen.append(kwargs["scheme"])
    )
    return seen


def test_the_lora_is_merged_into_the_packed_base(tmp_path, monkeypatch, exported):
    monkeypatch.setattr("unsloth_zoo.saving_utils.DEVICE_TYPE", "cpu")
    _base(tmp_path / "base")
    model = _trained(tmp_path / "base")
    save.unsloth_generic_save_pretrained_merged(model, str(tmp_path / "out"), save_method = "mxfp4")
    assert not exported and not (tmp_path / "out-mxfp4").exists()
    before, after = (load_file(tmp_path / x / "model.safetensors") for x in ("base", "out"))
    assert before.keys() == after.keys()
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {f"model.layers.{i}.self_attn.q_proj.weight" for i in range(2)}
    lora = model.base_model.model.model.layers[0].self_attn.q_proj
    want = (
        before["model.layers.0.self_attn.q_proj.weight"].float()
        + lora.get_delta_weight("default").float().cpu()
    )
    got = after["model.layers.0.self_attn.q_proj.weight"].float()
    assert (got - want).abs().max() < 1e-2 * want.abs().max()
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["quantization_config"]["quant_method"] == "mxfp4"


@pytest.mark.parametrize("case", ["experts", "base in 16 bits"])
def test_what_that_format_cannot_hold_is_saved_in_16_bits(tmp_path, monkeypatch, exported, case):
    monkeypatch.setattr("unsloth_zoo.saving_utils.DEVICE_TYPE", "cpu")
    _base(tmp_path / "base", packed = case != "base in 16 bits")
    more = {"target_parameters": ["mlp.experts.gate_up_proj"]} if case == "experts" else {}
    model = _trained(tmp_path / "base", **more)
    save.unsloth_generic_save_pretrained_merged(model, str(tmp_path / "out"), save_method = "mxfp4")
    tensors = load_file(tmp_path / "out" / "model.safetensors")
    assert (
        not exported and tensors["model.layers.0.mlp.experts.gate_up_proj"].dtype == torch.bfloat16
    )
    assert "quantization_config" not in json.loads((tmp_path / "out" / "config.json").read_text())


@pytest.mark.parametrize("case", ["no adapter", "fp8"])
def test_other_saves_still_go_to_llm_compressor(tmp_path, exported, case):
    _base(tmp_path / "base")
    model = _trained(tmp_path / "base")
    if case == "no adapter":
        model = model.merge_and_unload()
    method = "fp8" if case == "fp8" else "mxfp4"
    save.unsloth_generic_save_pretrained_merged(model, str(tmp_path / "out"), save_method = method)
    assert exported == ["FP8_DYNAMIC" if case == "fp8" else "MXFP4"]


def test_the_push_takes_the_same_way(tmp_path, monkeypatch, exported):
    _base(tmp_path / "base")
    seen = {}
    monkeypatch.setattr(save, "unsloth_generic_save", lambda **kwargs: seen.update(kwargs))
    push = save.unsloth_generic_push_to_hub_merged
    push(_trained(tmp_path / "base"), "someone/model", save_method = "mxfp4", token = "x")
    assert not exported and seen["save_method"] == "mxfp4" and seen["push_to_hub"]
    assert not [name for name in seen if name.startswith("_")]
