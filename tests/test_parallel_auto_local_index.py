# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARALLEL=auto sizes only the safetensors files the load reads, also offline and in a Hub subfolder."""

import json
import os
import sys
import types

import pytest
import torch
from huggingface_hub.utils import EntryNotFoundError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_auto import _auto_env, clean  # noqa: E402, F401  (fixture)

_KEYS = ("model.layers.0.mlp.up_proj.weight", "model.layers.0.mlp.down_proj.weight")


def _write_checkpoint(root, layout):
    """Two 1024 x 1024 bf16 linears (4 MiB) as `layout`: "indexed" (two shards + index), "single" (model.safetensors),
    each with a consolidated.safetensors copy of the same weights beside it."""
    from safetensors.torch import save_file

    os.makedirs(root, exist_ok = True)
    tensors = {k: torch.zeros(1024, 1024, dtype = torch.bfloat16) for k in _KEYS}
    if layout == "indexed":
        weight_map = {}
        for i, key in enumerate(_KEYS):
            shard = f"model-0000{i + 1}-of-00002.safetensors"
            save_file({key: tensors[key]}, os.path.join(root, shard))
            weight_map[key] = shard
        with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f)
    else:
        save_file(tensors, os.path.join(root, "model.safetensors"))
    save_file(tensors, os.path.join(root, "consolidated.safetensors"))
    return root


def _bytes(auto, tensors):
    return auto.checkpoint_estimate(tensors, dtype_bytes = 2)[0]


@pytest.mark.parametrize("layout", ["indexed", "single"])
def test_local_folder_sizes_only_the_loaded_files(clean, tmp_path, layout):
    _, _, auto = clean
    root = _write_checkpoint(str(tmp_path / "ckpt"), layout)
    tensors = auto._checkpoint_tensors(root)
    assert sorted(k for k, _, _ in tensors) == sorted(_KEYS), tensors
    assert _bytes(auto, tensors) == 4 * 2**20


def test_local_subfolder_uses_its_index(clean, tmp_path):
    _, _, auto = clean
    _write_checkpoint(str(tmp_path / "repo" / "text"), "indexed")
    tensors = auto._checkpoint_tensors(str(tmp_path / "repo"), subfolder = "text")
    assert _bytes(auto, tensors) == 4 * 2**20


def test_local_folder_without_index_or_with_a_missing_shard_sizes_every_file(clean, tmp_path):
    """An adapter dir (adapter_model.safetensors) and an incomplete index keep the glob: never an undercount."""
    from safetensors.torch import save_file

    _, _, auto = clean
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    save_file({"a": torch.zeros(4, 4096)}, str(adapter / "adapter_model.safetensors"))
    assert [k for k, _, _ in auto._checkpoint_tensors(str(adapter))] == ["a"]
    root = _write_checkpoint(str(tmp_path / "broken"), "indexed")
    os.remove(os.path.join(root, "model-00002-of-00002.safetensors"))
    # shard 1 (2 MiB) + consolidated (4 MiB): the glob, as before.
    assert _bytes(auto, auto._checkpoint_tensors(root)) == 6 * 2**20


def _hub_cache(
    cache_dir,
    repo,
    layout,
    subfolder = "",
):
    """A huggingface_hub cache holding `repo`'s snapshot (refs/main -> snapshots/<sha>)."""
    sha = "0" * 40
    base = os.path.join(cache_dir, "models--" + repo.replace("/", "--"))
    os.makedirs(os.path.join(base, "refs"), exist_ok = True)
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write(sha)
    _write_checkpoint(os.path.join(base, "snapshots", sha, subfolder), layout)


def _no_network(*args, **kwargs):
    raise OSError("offline: the network is not reachable")


@pytest.mark.parametrize("layout", ["indexed", "single"])
def test_local_files_only_sizes_the_cached_snapshot(clean, tmp_path, layout):
    mp, _, auto = clean
    import huggingface_hub

    mp.setattr(huggingface_hub, "get_safetensors_metadata", _no_network)
    cache = str(tmp_path / "cache")
    _hub_cache(cache, "org/model", layout)
    tensors = auto._checkpoint_tensors("org/model", cache_dir = cache, local_files_only = True)
    assert _bytes(auto, tensors) == 4 * 2**20


_ADAPTER_KEY = "base_model.model.model.layers.0.mlp.up_proj.lora_A.weight"


def test_local_files_only_sizes_a_cached_hub_adapter(clean, tmp_path):
    """A PEFT adapter repo holds adapter_model.safetensors only: sized, not "could not size"."""
    from safetensors.torch import save_file

    _, _, auto = clean
    cache = str(tmp_path / "cache")
    base = os.path.join(cache, "models--org--adapter")
    snap = os.path.join(base, "snapshots", "0" * 40)
    os.makedirs(snap)
    os.makedirs(os.path.join(base, "refs"))
    with open(os.path.join(base, "refs", "main"), "w") as f:
        f.write("0" * 40)
    save_file({_ADAPTER_KEY: torch.zeros(4, 4096)}, os.path.join(snap, "adapter_model.safetensors"))
    tensors = auto._checkpoint_tensors("org/adapter", cache_dir = cache, local_files_only = True)
    assert [k for k, _, _ in tensors] == [_ADAPTER_KEY]


def test_hub_adapter_is_sized_from_adapter_model(clean):
    """get_safetensors_metadata refuses a repo without model.safetensors or its index."""
    mp, _, auto = clean
    import huggingface_hub

    files = {"adapter_model.safetensors", "adapter_config.json"}

    def file_exists(self, repo_id, filename, **kwargs):
        return filename in files

    mp.setattr(huggingface_hub.HfApi, "file_exists", file_exists)

    def parse_safetensors_file_metadata(repo, filename, **kwargs):
        assert (repo, filename) == ("org/adapter", "adapter_model.safetensors")
        info = types.SimpleNamespace(dtype = "F32", shape = [4, 4096])
        return types.SimpleNamespace(tensors = {_ADAPTER_KEY: info})

    mp.setattr(huggingface_hub, "parse_safetensors_file_metadata", parse_safetensors_file_metadata)
    tensors = auto._checkpoint_tensors("org/adapter")
    assert [k for k, _, _ in tensors] == [_ADAPTER_KEY]


def test_hub_subfolder_is_sized_from_its_index(clean, tmp_path):
    mp, _, auto = clean
    import huggingface_hub

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {k: f"s{i}.safetensors" for i, k in enumerate(_KEYS)}})
    )
    asked = []

    def hf_hub_download(
        repo,
        filename,
        subfolder = None,
        **kwargs,
    ):
        assert (repo, filename, subfolder) == ("org/model", "model.safetensors.index.json", "text")
        return str(index)

    def parse_safetensors_file_metadata(repo, filename, **kwargs):
        asked.append(filename)
        if filename == "text/model.safetensors":
            raise EntryNotFoundError("404")
        key = _KEYS[int(filename[-len("0.safetensors")])]
        info = types.SimpleNamespace(dtype = "BF16", shape = [1024, 1024])
        return types.SimpleNamespace(tensors = {key: info})

    mp.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    mp.setattr(huggingface_hub, "parse_safetensors_file_metadata", parse_safetensors_file_metadata)
    mp.setattr(huggingface_hub, "get_safetensors_metadata", _no_network)
    tensors = auto._checkpoint_tensors("org/model", subfolder = "text")
    assert asked == ["text/model.safetensors", "text/s0.safetensors", "text/s1.safetensors"]
    assert _bytes(auto, tensors) == 4 * 2**20


def test_hub_subfolder_prefers_the_single_file(clean, tmp_path):
    """A stale index beside model.safetensors is not read: transformers loads the single file."""
    mp, _, auto = clean
    import huggingface_hub

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"stale": "s0.safetensors"}}))
    asked = []

    def parse_safetensors_file_metadata(repo, filename, **kwargs):
        asked.append(filename)
        info = types.SimpleNamespace(dtype = "BF16", shape = [1024, 1024])
        return types.SimpleNamespace(tensors = {k: info for k in _KEYS})

    def hf_hub_download(*args, **kwargs):
        return str(index)

    mp.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    mp.setattr(huggingface_hub, "parse_safetensors_file_metadata", parse_safetensors_file_metadata)
    tensors = auto._checkpoint_tensors("org/model", subfolder = "text")
    assert asked == ["text/model.safetensors"]
    assert _bytes(auto, tensors) == 4 * 2**20


def test_local_variant_sizes_the_variant_files(clean, tmp_path):
    """variant="fp32": model.fp32.safetensors is sized, not the default model.safetensors beside it."""
    from safetensors.torch import save_file

    _, _, auto = clean
    root = _write_checkpoint(str(tmp_path / "ckpt"), "single")
    save_file(
        {k: torch.zeros(1024, 1024, dtype = torch.float32) for k in _KEYS},
        os.path.join(root, "model.fp32.safetensors"),
    )
    assert _bytes(auto, auto._checkpoint_tensors(root)) == 4 * 2**20
    tensors = auto._checkpoint_tensors(root, variant = "fp32")
    assert {dt for _, dt, _ in tensors} == {"F32"}
    assert _bytes(auto, tensors) == 4 * 2**20


def test_config_transformers_weights_keeps_the_glob(clean, tmp_path):
    """config.json transformers_weights loads another file: every file is sized, never only the default ones."""
    _, _, auto = clean
    root = _write_checkpoint(str(tmp_path / "ckpt"), "single")
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump({"transformers_weights": "consolidated.safetensors"}, f)
    assert _bytes(auto, auto._checkpoint_tensors(root)) == 8 * 2**20


def test_load_with_a_consolidated_copy_keeps_ddp(clean, tmp_path):
    """End to end: a 16-bit LoRA load of the indexed folder fits 9 MiB; sizing the consolidated copy too did not."""
    mp, _, auto = clean
    mp.setenv("UNSLOTH_PARALLEL_AUTO_EP", "0")
    root = _write_checkpoint(str(tmp_path / "ckpt"), "indexed")
    _auto_env(mp, auto, budget_mib = 9)

    def from_pretrained(
        model_name = "x",
        load_in_4bit = True,
        load_in_16bit = False,
        **kwargs,
    ):
        return model_name

    got = auto.resolve_for_load(
        from_pretrained, (root,), {"load_in_4bit": False, "load_in_16bit": True}
    )
    assert got == "ddp", auto._STATE["reason"]
    assert "weights 4.2 MiB" in auto._STATE["reason"], auto._STATE["reason"]
