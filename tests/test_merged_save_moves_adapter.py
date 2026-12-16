# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A merged save into a folder holding an earlier `save_pretrained` adapter moves that adapter into a subfolder,
so a reload reads the merged weights and not the adapter."""

import json

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("transformers")

from unsloth import save as unsloth_save  # noqa: E402
from unsloth._gguf_load import ADAPTER_GGUF_RECORD  # noqa: E402

_IDS = [[3, 4, 5, 6]]


def _tiny_lora(tmp_path):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(tmp_path / "base")
    base = AutoModelForCausalLM.from_pretrained(tmp_path / "base", dtype = torch.float32)
    return peft.get_peft_model(
        base,
        peft.LoraConfig(
            r = 4, lora_alpha = 8, target_modules = ["q_proj", "v_proj"], init_lora_weights = False
        ),
    )


def _reload(folder):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(folder, dtype = torch.float32, local_files_only = True)
    with torch.no_grad():
        return model, model(input_ids = torch.tensor(_IDS)).logits


def test_merged_16bit_save_moves_an_earlier_adapter_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    model = _tiny_lora(tmp_path)
    with torch.no_grad():
        live = model(input_ids = torch.tensor(_IDS)).logits
    out = tmp_path / "out"
    model.save_pretrained(out)
    (out / ADAPTER_GGUF_RECORD).write_text(json.dumps({"gguf_file": "m.gguf"}))
    adapter = (out / "adapter_model.safetensors").read_bytes()

    unsloth_save.unsloth_generic_save(
        model, None, str(out), save_method = "merged_16bit", dtype = torch.float32
    )

    merged, logits = _reload(out)
    assert not getattr(merged, "_hf_peft_config_loaded", False)
    torch.testing.assert_close(logits, live, rtol = 1e-4, atol = 1e-4)
    moved = out / "lora_adapter_before_merge"
    for name in ("adapter_config.json", "adapter_model.safetensors", ADAPTER_GGUF_RECORD):
        assert not (out / name).exists(), name
        assert (moved / name).is_file(), name
    assert (moved / "adapter_model.safetensors").read_bytes() == adapter


def test_a_second_merged_save_keeps_the_first_moved_adapter(tmp_path):
    out = tmp_path / "out"
    (out / "lora_adapter_before_merge").mkdir(parents = True)
    (out / "adapter_config.json").write_text("{}")
    target = unsloth_save._move_aside_lora_adapter(out)
    assert target.endswith("lora_adapter_before_merge_2")
    assert (out / "lora_adapter_before_merge_2" / "adapter_config.json").is_file()
    assert unsloth_save._move_aside_lora_adapter(out) is None
    assert unsloth_save._move_aside_lora_adapter(tmp_path / "missing") is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"save_method": "lora"},
        {"save_method": "merged_16bit", "is_main_process": False},
    ],
    ids = ["lora", "not_main_process"],
)
def test_adapter_stays_for_lora_saves_and_other_processes(tmp_path, monkeypatch, kwargs):
    import unsloth_zoo.saving_utils as zoo_saving_utils

    monkeypatch.setattr(zoo_saving_utils, "merge_and_overwrite_lora", lambda *a, **k: None)
    monkeypatch.setattr(unsloth_save, "_prewarm_base_model_hub_cache", lambda *a, **k: None)
    model = _tiny_lora(tmp_path)
    out = tmp_path / "out"
    model.save_pretrained(out)
    unsloth_save.unsloth_generic_save(model, None, str(out), **kwargs)
    assert (out / "adapter_config.json").is_file()
    assert not (out / "lora_adapter_before_merge").exists()


def test_full_finetune_save_moves_an_earlier_adapter_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    model = _tiny_lora(tmp_path)
    out = tmp_path / "out"
    model.save_pretrained(out)
    full = model.merge_and_unload()
    with torch.no_grad():
        live = full(input_ids = torch.tensor(_IDS)).logits
    unsloth_save.unsloth_generic_save(full, None, str(out), save_method = "merged_16bit")
    merged, logits = _reload(out)
    assert not getattr(merged, "_hf_peft_config_loaded", False)
    assert (out / "lora_adapter_before_merge" / "adapter_config.json").is_file()
    # merged_16bit casts the float32 model to a 16-bit dtype.
    torch.testing.assert_close(logits, live, rtol = 2e-2, atol = 2e-2)
