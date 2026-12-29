# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A model loaded with `subfolder = "checkpoint-1"` merges into that checkpoint, not into the one at the repo root."""

import os

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

import unsloth.save as save

REPO, COMMIT, SUB = "someone/finetune", "a" * 40, "checkpoint-1"


def _tiny(seed):
    torch.manual_seed(seed)
    config = transformers.Qwen3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        tie_word_embeddings = False,
    )
    return transformers.Qwen3ForCausalLM(config).to(torch.bfloat16)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """The cache after an offline load: final weights at the root, an earlier checkpoint below."""
    for name in ("UNSLOTH_USE_MODELSCOPE", "UNSLOTH_PREWARM_HUB_CACHE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")
    folder = tmp_path / "hub" / ("models--" + REPO.replace("/", "--"))
    snapshot = folder / "snapshots" / COMMIT
    (folder / "refs").mkdir(parents = True)
    (folder / "refs" / "main").write_text(COMMIT)
    _tiny(0).save_pretrained(snapshot)
    _tiny(1).save_pretrained(snapshot / SUB)
    return snapshot


def _lora(
    repo,
    local,
    subfolder = SUB,
):
    folder = repo / subfolder if subfolder else repo
    model = transformers.AutoModelForCausalLM.from_pretrained(folder, dtype = torch.bfloat16)
    model.config._name_or_path = str(repo) if local else REPO
    model.config._commit_hash = None if local else COMMIT
    if subfolder:
        model._unsloth_hub_subfolder = subfolder
    model._unsloth_hub_cache_dir = str(repo.parents[2])
    torch.manual_seed(2)
    model = get_peft_model(model, LoraConfig(r = 2, lora_alpha = 2, target_modules = ["q_proj"]))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.data.normal_()
    return model


@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("subfolder", [SUB, None])
def test_the_merge_reads_the_checkpoint_that_was_loaded(repo, tmp_path, local, subfolder):
    model = _lora(repo, local, subfolder)
    out = str(tmp_path / "out")
    save.unsloth_generic_save(model, None, out, save_method = "merged_16bit")
    got = load_file(os.path.join(out, "model.safetensors"))
    want = model.merge_and_unload().state_dict()
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert torch.allclose(got[name].float(), value.float(), atol = 2e-2), name


@pytest.mark.parametrize("local", [True, False])
def test_a_missing_checkpoint_is_refused_before_anything_is_written(repo, tmp_path, local):
    model = _lora(repo, local)
    (repo / SUB / "model.safetensors").unlink()
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match = SUB):
        save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert not list(out.glob("*.safetensors"))


def test_files_that_left_the_cache_come_back_at_the_loaded_commit(repo, monkeypatch):
    model = _lora(repo, False)
    calls = []

    def snapshot_download(name, **kwargs):
        calls.append((name, kwargs))
        return str(repo)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    assert save._subfolder_merge_base(model, "token")() == str(repo / SUB)
    ((name, kwargs),) = calls
    assert (name, kwargs["revision"], kwargs["token"]) == (REPO, COMMIT, "token")
    assert f"{SUB}/*.safetensors" in kwargs["allow_patterns"]
    # Trainer checkpoints also hold optimizer states, twice the size of the model.
    assert not any(pattern.endswith((".pt", "*")) for pattern in kwargs["allow_patterns"])
