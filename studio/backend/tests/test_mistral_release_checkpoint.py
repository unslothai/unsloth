# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Mistral 5 release (params.json, consolidated-* shards, no config.json) through the listing and load checks."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import numpy as np
import pytest
from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import RemoteEntryNotFoundError
from safetensors.numpy import save_file

from core.inference import local_model_resolver, mlx_memory, mlx_speculative
from hub.services.models import cache_inventory, local_inventory
from hub.utils import hf_cache_state
from routes import inference as inference_route
from utils import hardware
from utils.checkpoint_config import mistral_release_config, read_checkpoint_config
from utils.models import model_config
from utils.utils import snapshot_is_loadable

COMMIT = "a" * 40
SHARDS = [f"consolidated-0000{i}-of-00002.safetensors" for i in (1, 2)]
INDEX = "consolidated.safetensors.index.json"
USUAL = {
    "model_type": "mistral",
    "architectures": ["MistralForCausalLM"],
    "max_position_embeddings": 512,
}


def _convert(path):
    """Stands in for unsloth_zoo's converter, which needs mlx-vlm."""
    params = json.loads((Path(path) / "params.json").read_text())
    if "vision_encoder" not in params:
        return {}
    text = {
        "model_type": "mistral5_text",
        "max_position_embeddings": params["max_position_embeddings"],
    }
    return {
        "model_type": "mistral5",
        "text_config": text,
        "vision_config": params["vision_encoder"],
    }


@pytest.fixture
def host(monkeypatch):
    """Choose the device and whether unsloth_zoo can convert a release."""

    def choose(device = "MLX", converts = True):
        loader = ModuleType("unsloth_zoo.mlx.loader")
        if converts:
            loader._mistral5_params_config = _convert
        monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.loader", loader)
        kind = getattr(hardware.DeviceType, device)
        monkeypatch.setattr(hardware, "get_device", lambda: kind)
        monkeypatch.setattr(local_model_resolver, "_host_has_a_non_gguf_backend", lambda: True)

    choose()
    return choose


def _release(folder):
    folder.mkdir(parents = True)
    for i, shard in enumerate(SHARDS):
        save_file({f"layers.{i}.w": np.zeros((8, 8), np.float32)}, folder / shard)
    weight_map = {f"layers.{i}.w": shard for i, shard in enumerate(SHARDS)}
    (folder / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    params = {"max_position_embeddings": 4096, "vision_encoder": {"hidden_size": 8}}
    (folder / "params.json").write_text(json.dumps(params))
    (folder / "tekken.json").write_text("{}")
    return folder


def _shard_bytes(folder, names):
    return sum((folder / name).stat().st_size for name in names)


def _cached_release(hub):
    repo = hub / "models--mistralai--Release"
    (repo / "blobs").mkdir(parents = True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    return _release(repo / "snapshots" / COMMIT)


@pytest.fixture(params = ["folder", "cache"])
def listed(request, tmp_path):
    """A release and the scan that lists it, as a plain folder and as a Hugging Face cache snapshot."""
    if request.param == "folder":
        return _release(tmp_path / "models" / "release"), lambda: local_inventory._scan_models_dir(
            tmp_path / "models"
        )
    hub = tmp_path / "hub"
    return _cached_release(hub), lambda: local_inventory._scan_hf_cache(hub)


def test_a_release_is_listed_as_a_complete_chat_model(host, listed):
    folder, scan = listed
    (row,) = scan()
    assert (row.model_format, row.partial) == ("safetensors", False) and row.capabilities.can_chat
    assert row.size_bytes == _shard_bytes(folder, SHARDS)
    assert local_model_resolver.local_servable_model(row)
    assert not row.capabilities.can_train and row.capabilities.train_block_reason
    # Asked only before a transformers or SentenceTransformers load, which cannot open a release.
    assert not snapshot_is_loadable(folder, "mistralai/Release")


def test_a_cached_release_pins_the_snapshot_it_loads(host, tmp_path):
    folder = _cached_release(tmp_path)
    (repo,) = scan_cache_dir(tmp_path).repos
    assert cache_inventory._repo_non_gguf_model_payload(repo).payload_snapshot == folder
    fields = cache_inventory._cache_inventory_fields(
        "mistralai/Release", "safetensors", snapshot_path = folder
    )
    assert fields["capabilities"]["can_chat"] and not fields["capabilities"]["can_train"]


def test_a_release_missing_a_shard_is_not_loadable(host, listed):
    folder, scan = listed
    (folder / SHARDS[1]).unlink()
    (folder / SHARDS[1]).symlink_to(folder / "interrupted")
    (row,) = scan()
    assert row.partial and not local_model_resolver.local_servable_model(row)
    config = SimpleNamespace(path = str(folder), identifier = str(folder), is_local = True)
    assert inference_route._local_mlx_model_dir(config) is None


@pytest.mark.parametrize("left", ["nothing", "lone file", "dangling links"])
def test_a_release_without_numbered_shards_is_not_offered(host, tmp_path, left):
    folder = _release(tmp_path / "models" / "release")
    for name in SHARDS:
        (folder / name).unlink()
        if left == "dangling links":
            (folder / name).symlink_to(folder / "interrupted")
    if left == "lone file":
        save_file({"w": np.zeros((4, 4), np.float32)}, folder / "consolidated.safetensors")
    assert not any(r.capabilities.can_chat for r in local_inventory._scan_models_dir(folder.parent))
    # A direct lookup by path carries no scan verdict.
    row = SimpleNamespace(id = "release", path = str(folder))
    assert not local_model_resolver.local_servable_model(row)


def test_a_release_reads_as_its_converted_config(host, tmp_path):
    path = str(_release(tmp_path / "release"))
    assert mlx_memory._snapshot_config(path)["model_type"] == "mistral5"
    assert mlx_speculative._read_config(path)["model_type"] == "mistral5"
    assert inference_route._local_config_context_length(path) == 4096
    assert model_config.is_vision_model(path, local_files_only = True)
    shards = mlx_memory.mlx_shard_files(path, vision = True)
    assert sorted(Path(shard).name for shard in shards) == SHARDS
    config = SimpleNamespace(path = path, identifier = path, is_local = True)
    assert inference_route._local_mlx_model_dir(config) == path


def test_a_cached_release_is_read_from_its_repo_id(host, monkeypatch, tmp_path):
    folder = _release(tmp_path / "release")
    monkeypatch.setattr(
        model_config,
        "_current_cached_snapshot",
        lambda *a, **k: (folder, {p.name for p in folder.iterdir()}),
    )
    config = model_config._read_raw_config_json("mistralai/Release")
    assert config["architectures"][0].endswith("ForConditionalGeneration")


@pytest.mark.parametrize("published", [["params.json"], []])
def test_a_404_the_absence_probe_missed_still_reads_the_release(
    host, monkeypatch, tmp_path, published
):
    folder = _release(tmp_path / "release")
    missing = RemoteEntryNotFoundError(
        "404", response = httpx.Response(404, request = httpx.Request("GET", "http://hub"))
    )

    def fetch(filename, *args):
        if filename not in published:
            raise missing
        return folder / filename

    monkeypatch.setattr(model_config, "_repo_json_path", fetch)
    assert bool(model_config.read_mistral_release_config("org/repo")) == bool(published)
    with nullcontext() if published else pytest.raises(RemoteEntryNotFoundError):
        assert model_config._read_raw_config_json("org/repo")["model_type"] == "mistral5"


def test_a_cached_release_is_found_by_its_snapshot(host, monkeypatch, tmp_path):
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [tmp_path])
    folder = _cached_release(tmp_path)
    find = partial(
        hf_cache_state.latest_snapshot_from_cache_path, str(folder), "model", "mistralai/Release"
    )
    config, weights = ("config.json", "adapter_config.json"), ("model.safetensors",)
    assert find(config) == str(folder)
    # Training asks for both, and cannot start from a release.
    assert find(required_groups = (config, weights)) is None
    assert find(("adapter_config.json",)) is None
    assert hf_cache_state.repo_cache_has_usable_snapshot("model", "mistralai/Release", config)
    host(converts = False)
    assert find(config) is None
    host()
    # Mid-download, as with an ordinary config.json.
    for shard in SHARDS:
        (folder / shard).unlink()
    assert find(config) == str(folder)


def test_a_cached_release_is_refused_to_a_caller_without_access(host, monkeypatch, tmp_path):
    _cached_release(tmp_path)
    monkeypatch.setattr(model_config, "_current_cached_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(model_config, "active_hf_hub_cache", lambda: str(tmp_path))
    read = partial(model_config.read_mistral_release_config, "mistralai/Release", None, True)
    monkeypatch.setattr(model_config, "cached_read_refused", lambda *a, **k: False)
    assert read()["model_type"] == "mistral5"
    monkeypatch.setattr(model_config, "cached_read_refused", lambda *a, is_cached, **k: is_cached())
    assert read() is None


def test_the_config_route_describes_a_release(host, tmp_path):
    from routes.models import get_model_config

    folder = _release(tmp_path / "release")
    details = asyncio.run(
        get_model_config(
            str(folder),
            hf_token = None,
            header_hf_token = None,
            allow_ambient_token = False,
            current_subject = "unsloth",
            via_api_key = False,
        )
    )
    assert (details.is_vision, details.max_position_embeddings) == (True, 4096)


@pytest.mark.parametrize("backend", [{"device": "CUDA"}, {"converts": False}])
def test_a_host_that_cannot_load_a_release_does_not_offer_it(host, backend, tmp_path):
    host(**backend)
    folder = _release(tmp_path / "models" / "release")
    (row,) = local_inventory._scan_models_dir(folder.parent)
    assert (row.model_format, row.capabilities.can_chat) == ("unknown", False)
    assert read_checkpoint_config(folder) is None
    assert not model_config.is_vision_model(str(folder), local_files_only = True)


def test_a_repo_with_both_layouts_uses_the_usual_one(host, tmp_path):
    folder = _release(tmp_path / "models" / "both")
    save_file({"w": np.zeros((4, 4), np.float32)}, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(USUAL))
    (row,) = local_inventory._scan_models_dir(folder.parent)
    assert (row.model_format, row.partial) == ("safetensors", False) and row.capabilities.can_chat
    assert row.capabilities.can_train
    assert read_checkpoint_config(folder) == USUAL and not mistral_release_config(folder)
    assert inference_route._local_config_context_length(str(folder)) == 512
    assert not model_config.is_vision_model(str(folder), local_files_only = True)
    shards = mlx_memory.mlx_shard_files(str(folder), vision = False)
    assert [Path(shard).name for shard in shards] == ["model.safetensors"]
    # transformers cannot parse a byte order mark either.
    (folder / "config.json").write_text(json.dumps(USUAL), encoding = "utf-8-sig")
    with pytest.raises(ValueError):
        read_checkpoint_config(folder)
