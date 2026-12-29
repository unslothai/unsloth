# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A folder can hold two saves of a model. GGUF export and merge read the one that was loaded."""

import json
import os
import shutil
import tempfile

import pytest
import torch
import transformers
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

import unsloth.save as save

REPO, COMMIT = "someone/finetune", "a" * 40
KEY = "model.layers.1.mlp.down_proj.weight"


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


OTHER, LOADED = _tiny(0), _tiny(1)


@pytest.fixture(autouse = True)
def _offline(monkeypatch, tmp_path):
    for name in ("UNSLOTH_USE_MODELSCOPE", "UNSLOTH_PREWARM_HUB_CACHE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args, **kwargs: "cpu")


def _checkpoint(kind, folder):
    """Both saves in one folder. Returns what the load is asked for."""
    small = dict(max_shard_size = "10KB")
    OTHER.save_pretrained(folder, **({} if kind in ("variant", "named") else small))
    if kind == "two saves":
        LOADED.save_pretrained(folder / "x")
        shutil.move(folder / "x" / "model.safetensors", folder / "model.safetensors")
        shutil.rmtree(folder / "x")
    elif kind == "named":
        os.rename(folder / "model.safetensors", folder / "aside")
        LOADED.save_pretrained(folder)
        os.rename(folder / "model.safetensors", folder / "named.safetensors")
        os.rename(folder / "aside", folder / "model.safetensors")
        config = json.loads((folder / "config.json").read_text())
        (folder / "config.json").write_text(
            json.dumps({**config, "transformers_weights": "named.safetensors"})
        )
    else:
        LOADED.save_pretrained(
            folder, variant = "fp16", **(small if kind == "sharded variant" else {})
        )
        return "fp16"


def _load(
    folder,
    variant,
    hub = False,
):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, dtype = torch.bfloat16, variant = variant
    )
    assert torch.equal(model.state_dict()[KEY], LOADED.state_dict()[KEY])
    model.config._name_or_path = REPO if hub else str(folder)
    if hub:
        model.config._commit_hash = COMMIT
        model._unsloth_hub_cache_dir = str(folder.parents[2])
    if variant:
        model._unsloth_hub_variant = variant
    return model


def _tokenizer():
    from tokenizers import Tokenizer, models
    words = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}, unk_token = "t0"))
    return transformers.PreTrainedTokenizerFast(tokenizer_object = words, unk_token = "t0")


def _files(folder):
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


KINDS = ["two saves", "variant", "sharded variant", "named"]


@pytest.mark.parametrize("links", ["links", "no links"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_gguf_converter_sees_only_the_loaded_weights(tmp_path, monkeypatch, kind, links):
    folder = tmp_path / "base"
    model = _load(folder, _checkpoint(kind, folder))
    before, seen = _files(folder), {}
    if links == "no links":

        def refused(*args, **kwargs):
            raise OSError("no right to make links")

        monkeypatch.setattr(os, "link", refused)
        monkeypatch.setattr(os, "symlink", refused)
        copied = save._staged_checkpoint_copy_bytes(model, str(tmp_path / "out"))
        both = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
        assert 0 < copied < 0.6 * both

    def convert(model_directory, **kwargs):
        names = {n for n in os.listdir(model_directory) if "safetensors" in n}
        seen["weights"] = {n for n in names if n.endswith(".safetensors")}
        index = os.path.join(model_directory, "model.safetensors.index.json")
        seen["index"] = (
            set(json.load(open(index))["weight_map"].values()) if os.path.exists(index) else None
        )
        seen["others"] = names - seen["weights"] - {"model.safetensors.index.json"}
        for name in seen["weights"]:
            seen.update(load_file(os.path.join(model_directory, name)))
        return [os.path.join(str(tmp_path), "x.gguf")], False, False

    monkeypatch.setattr(save, "save_to_gguf", convert)
    save.unsloth_save_pretrained_gguf(
        model, str(tmp_path / "out"), tokenizer = _tokenizer(), quantization_method = "f16"
    )
    assert torch.equal(seen[KEY], LOADED.state_dict()[KEY])
    assert not seen["others"]
    if kind == "sharded variant":
        assert seen["index"] == seen["weights"] and len(seen["weights"]) > 1
        assert not any("fp16" in name for name in seen["weights"])
    else:
        assert seen["weights"] == {"model.safetensors"} and seen["index"] is None
    assert _files(folder) == before


@pytest.mark.parametrize("where", ["folder", "hub"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_merge_reads_the_loaded_weights(tmp_path, kind, where):
    folder = tmp_path / "base"
    if where == "hub":
        repo = tmp_path / "hub" / ("models--" + REPO.replace("/", "--"))
        folder = repo / "snapshots" / COMMIT
        (repo / "refs").mkdir(parents = True)
        (repo / "refs" / "main").write_text(COMMIT)
    model = _load(folder, _checkpoint(kind, folder), hub = where == "hub")
    before = _files(folder)
    model = get_peft_model(model, LoraConfig(r = 2, lora_alpha = 2, target_modules = ["q_proj"]))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            param.data.normal_()
    out = tmp_path / "out"
    save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert _files(folder) == before and not list((tmp_path / "scratch").iterdir())
    assert not any("fp16" in path.name for path in out.iterdir())
    got = transformers.AutoModelForCausalLM.from_pretrained(out, dtype = torch.bfloat16)
    want = model.merge_and_unload().state_dict()
    for name, value in got.state_dict().items():
        assert torch.allclose(value.float(), want[name].float(), atol = 2e-2), name


def test_a_merge_into_the_folder_of_two_saves_is_refused(tmp_path):
    folder = tmp_path / "base"
    model = _load(folder, _checkpoint("variant", folder))
    model = get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"]))
    before = _files(folder)
    with pytest.raises(RuntimeError, match = "Save to another folder"):
        save.unsloth_generic_save(model, None, str(folder), save_method = "merged_16bit")
    assert _files(folder) == before


def test_a_variant_without_safetensors_is_refused_before_anything_is_written(tmp_path):
    folder, out = tmp_path / "base", tmp_path / "out"
    model = _load(folder, _checkpoint("variant", folder))
    os.rename(folder / "model.fp16.safetensors", folder / "pytorch_model.fp16.bin")
    model = get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"]))
    with pytest.raises(RuntimeError, match = "loaded with `fp16`"):
        save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert not list(out.glob("*.safetensors"))


def test_a_folder_with_one_save_is_left_as_it_is(tmp_path):
    from unsloth._loaded_weights import loaded_weights

    for size in ("5GB", "10KB"):
        folder = tmp_path / size
        LOADED.save_pretrained(folder, max_shard_size = size)
        (folder / "model-extra.safetensors").touch()
        (folder / "tokenizer.model").touch()
        assert loaded_weights(LOADED, str(folder)) is None
    model = _load(tmp_path / "5GB", None)
    model.vllm_engine = object()
    OTHER.save_pretrained(tmp_path / "5GB", variant = "fp16")
    assert loaded_weights(model, str(tmp_path / "5GB")) is None
