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
        _no_links(monkeypatch)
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


def test_a_file_named_in_the_config_wins_over_the_variant(tmp_path):
    folder, name = tmp_path / "base", "model.safetensors.index.json"
    LOADED.save_pretrained(folder, max_shard_size = "10KB")
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "transformers_weights": name}))
    model = get_peft_model(_load(folder, "fp16"), LoraConfig(r = 2, target_modules = ["q_proj"]))
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    OTHER.save_pretrained(folder, variant = "fp16")
    save.unsloth_generic_save(model, None, str(tmp_path / "two"), save_method = "merged_16bit")
    for out in ("out", "two"):
        got = {}
        for path in (tmp_path / out).glob("*.safetensors"):
            got.update(load_file(path))
        assert torch.equal(got[KEY], LOADED.state_dict()[KEY])


def _variant_lora(folder):
    return get_peft_model(
        _load(folder, _checkpoint("variant", folder)), LoraConfig(r = 2, target_modules = ["q_proj"])
    )


def _no_links(monkeypatch):
    def refused(*args, **kwargs):
        raise OSError("no right to make links")

    monkeypatch.setattr(os, "link", refused)
    monkeypatch.setattr(os, "symlink", refused)


def _merges(monkeypatch, then):
    """Calls `then(folder)` in place of the zoo's merge."""
    monkeypatch.setattr(
        "unsloth_zoo.saving_utils.merge_and_overwrite_lora",
        lambda resolver, **kwargs: then(resolver("", load_in_4bit = False)),
    )


def test_a_merge_without_links_copies_beside_the_output(tmp_path, monkeypatch):
    folder, out, seen = tmp_path / "base", tmp_path / "disk" / "out", []
    model = _variant_lora(folder)
    (tmp_path / "disk").mkdir()
    (folder / "optimizer.pt").touch()
    before = _files(folder)
    _no_links(monkeypatch)
    _merges(monkeypatch, lambda path: seen.append((path, set(os.listdir(path)))))
    save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    ((path, names),) = seen
    assert os.path.dirname(os.path.dirname(path)) == str(tmp_path / "disk")
    assert "model.safetensors" in names and "optimizer.pt" not in names
    assert not list((tmp_path / "disk").iterdir()) and _files(folder) == before

    monkeypatch.setattr(save, "free_bytes", lambda path: 1000)
    with pytest.raises(RuntimeError, match = "Nothing was written"):
        save.unsloth_generic_save(model, None, str(out), save_method = "merged_16bit")
    assert len(seen) == 1 and not list((tmp_path / "disk").iterdir())


@pytest.mark.parametrize("other_drive", [False, True])
def test_a_merge_with_hard_links_alone_copies_nothing(tmp_path, monkeypatch, other_drive):
    """Windows without the right to make symbolic links, where the temporary folder can be on another drive."""
    folder, link, seen = tmp_path / "base", os.link, []
    model = _variant_lora(folder)

    def hard_link(source, target):
        if other_drive and str(target).startswith(str(tmp_path / "scratch")):
            raise OSError("another drive")
        link(source, target)

    def refused(*args, **kwargs):
        raise OSError("no right to make symbolic links")

    monkeypatch.setattr(os, "link", hard_link)
    monkeypatch.setattr(os, "symlink", refused)

    def look(path):
        assert (str(tmp_path / "scratch") in path) != other_drive
        weights = os.path.join(path, "model.safetensors")
        assert os.path.samefile(weights, folder / "model.fp16.safetensors")
        for name in os.listdir(folder):
            copy = os.path.join(path, name)
            if name.endswith(".json") and os.path.exists(copy):
                assert not os.path.samefile(copy, folder / name)
                seen.append(name)

    _merges(monkeypatch, look)
    save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    assert "config.json" in seen and not list(tmp_path.rglob(".unsloth_loaded*"))


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_the_links_are_gone_after_an_error(tmp_path, monkeypatch, error):
    folder, seen = tmp_path / "base", []
    model = _variant_lora(folder)
    before = _files(folder)

    def fails(path):
        seen.append(path)
        raise error("stop")

    _merges(monkeypatch, fails)
    with pytest.raises(error) as kept:  # as a notebook keeps the last error and its frames
        save.unsloth_generic_save(model, None, str(tmp_path / "out"), save_method = "merged_16bit")
    assert kept.value is not None and not os.path.exists(seen[0])
    assert not list((tmp_path / "scratch").iterdir()) and _files(folder) == before


def test_checks_before_a_merge_make_no_folder(tmp_path, monkeypatch):
    model = _variant_lora(tmp_path / "base")
    monkeypatch.setattr(tempfile, "mkdtemp", None)
    assert os.path.samefile(save._subfolder_merge_base(model)(), tmp_path / "base")


def test_a_push_may_have_the_name_of_the_folder(tmp_path, monkeypatch):
    model, seen = _variant_lora(tmp_path / "me" / "base"), []
    model.config._name_or_path = "me/base"
    monkeypatch.chdir(tmp_path)
    _merges(monkeypatch, seen.append)
    save.unsloth_generic_save(
        model, None, "me/base", save_method = "merged_16bit", push_to_hub = True, token = "x"
    )
    assert len(seen) == 1


def test_the_other_files_of_an_index_that_names_the_loaded_file_stay(tmp_path):
    from unsloth._loaded_weights import loaded_weights

    LOADED.save_pretrained(tmp_path / "base")
    index = {"weight_map": {KEY: "model.safetensors", "mtp.weight": "mtp.safetensors"}}
    (tmp_path / "base" / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "base" / "mtp.safetensors").touch()
    assert loaded_weights(LOADED, str(tmp_path / "base")) is None
    OTHER.save_pretrained(tmp_path / "base", variant = "fp16")
    files, index, others = loaded_weights(LOADED, str(tmp_path / "base"))
    assert files.keys() == {"model.safetensors", "mtp.safetensors"}
    assert index == "model.safetensors.index.json" and others == {"model.fp16.safetensors"}


def test_an_inkling2_merge_reads_the_loaded_weights(tmp_path):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from tests.test_inkling2_support import _tiny as tiny
    from unsloth.models.inkling2 import save_inkling2_merged_16bit

    folder = tmp_path / "base"
    tiny().to(torch.bfloat16).save_pretrained(folder)
    loaded = tiny().to(torch.bfloat16)
    for param in loaded.parameters():
        param.data.mul_(2)
    loaded.save_pretrained(folder, variant = "fp16")
    want = load_file(folder / "model.fp16.safetensors")
    loaded.config._name_or_path, loaded._unsloth_hub_variant = str(folder), "fp16"
    model = get_peft_model(loaded, LoraConfig(r = 2, target_modules = ["q_proj.linear"]))
    before = _files(folder)
    with pytest.raises(RuntimeError, match = "Save to another folder"):
        save_inkling2_merged_16bit(model, None, str(folder))
    assert _files(folder) == before
    save_inkling2_merged_16bit(model, None, str(tmp_path / "out"))
    got = {}
    for path in (tmp_path / "out").glob("*.safetensors"):
        got.update(load_file(path))
    assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)
    assert not list((tmp_path / "scratch").iterdir())


@pytest.mark.parametrize("vllm", [False, True])
def test_an_inkling2_merge_of_two_saves_follows_the_index_only_for_vllm(tmp_path, vllm):
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
    from tests.test_inkling2_support import _tiny as tiny
    from unsloth.models.inkling2 import save_inkling2_merged_16bit

    folder, saves = tmp_path / "base", {}
    base = tiny().to(torch.bfloat16)
    for size in ("10KB", "5GB"):
        base.save_pretrained(tmp_path / size, max_shard_size = size)
        saves[size] = {}
        for path in (tmp_path / size).glob("*.safetensors"):
            saves[size].update(load_file(path))
        shutil.copytree(tmp_path / size, folder, dirs_exist_ok = True)
        for param in base.parameters():
            param.data.mul_(2)
    base.config._name_or_path = str(folder)
    model = get_peft_model(base, LoraConfig(r = 2, target_modules = ["q_proj.linear"]))
    if vllm:
        model.vllm_engine = object()
    save_inkling2_merged_16bit(model, None, str(tmp_path / "out"))
    want, got = saves["10KB" if vllm else "5GB"], {}
    for path in (tmp_path / "out").glob("*.safetensors"):
        got.update(load_file(path))
    assert got.keys() == want.keys() and all(torch.equal(got[k], want[k]) for k in want)


def test_a_folder_with_one_save_is_left_as_it_is(tmp_path, monkeypatch):
    import builtins

    from unsloth._loaded_weights import loaded_weights

    def no_read(*args, **kwargs):
        raise AssertionError(f"read {args}")

    for size in ("5GB", "10KB"):
        folder = tmp_path / size
        LOADED.save_pretrained(folder, max_shard_size = size)
        (folder / "model-extra.safetensors").touch()
        (folder / "tokenizer.model").touch()
        with monkeypatch.context() as patched:
            patched.setattr(builtins, "open", no_read)
            assert loaded_weights(LOADED, str(folder)) is None
    model = _load(tmp_path / "5GB", None)
    model.vllm_engine = object()
    OTHER.save_pretrained(tmp_path / "5GB", variant = "fp16")
    assert loaded_weights(model, str(tmp_path / "5GB")) is None
