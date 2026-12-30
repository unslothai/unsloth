# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from unsloth import save as unsloth_save  # noqa: E402

REPO = "TheDrummer/Orion-26B-A4B-v1"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
SHARDS = [f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)]


def _offloaded_model(meta = True):
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.language_model = torch.nn.Module()
    layers = torch.nn.ModuleList()
    for index in range(13):
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        device = "meta" if meta and index >= 12 else "cpu"
        layer.self_attn.q_proj = torch.nn.Linear(4, 4, bias = False, device = device)
        layers.append(layer)
    model.model.language_model.layers = layers
    model.config = types.SimpleNamespace(_name_or_path = REPO, _commit_hash = COMMIT)
    return model


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    import huggingface_hub.constants as constants

    cache = tmp_path / "hub"
    repo = cache / ("models--" + REPO.replace("/", "--"))
    snapshot = repo / "snapshots" / COMMIT
    snapshot.mkdir(parents = True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    (snapshot / "config.json").write_text("{}")
    weight_map = {
        f"model.language_model.layers.{i}.self_attn.q_proj.weight": SHARDS[i % 3] for i in range(13)
    }
    (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for shard in SHARDS:
        (snapshot / shard).write_bytes(b"\0" * 8)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return snapshot


def test_offloaded_hub_model_converts_its_cached_snapshot(hub_cache):
    model = _offloaded_model()
    assert unsloth_save._gguf_reuses_loaded_checkpoint(model)
    assert not unsloth_save._gguf_writes_16bit_checkpoint(model)
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(hub_cache)


def test_a_missing_shard_falls_back_to_saving(hub_cache):
    (hub_cache / SHARDS[1]).unlink()
    assert not unsloth_save._gguf_reuses_loaded_checkpoint(_offloaded_model())


def test_a_resident_hub_model_still_saves_as_before(hub_cache):
    assert not unsloth_save._gguf_reuses_loaded_checkpoint(_offloaded_model(meta = False))


def test_an_uncached_offloaded_model_still_saves_as_before(tmp_path, monkeypatch):
    import huggingface_hub.constants as constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not unsloth_save._gguf_reuses_loaded_checkpoint(_offloaded_model())


def _bin_snapshot(hub_cache, sharded):
    for name in [*SHARDS, "model.safetensors.index.json"]:
        (hub_cache / name).unlink()
    if not sharded:
        (hub_cache / "pytorch_model.bin").write_bytes(b"\0" * 8)
        return []
    shards = [f"pytorch_model-0000{i}-of-00002.bin" for i in (1, 2)]
    weight_map = {
        f"model.language_model.layers.{i}.self_attn.q_proj.weight": shards[i % 2] for i in range(13)
    }
    (hub_cache / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": weight_map}))
    for shard in shards:
        (hub_cache / shard).write_bytes(b"\0" * 8)
    return shards


def test_an_offloaded_hub_model_with_a_single_bin_converts_its_snapshot(hub_cache):
    _bin_snapshot(hub_cache, sharded = False)
    assert unsloth_save._gguf_reused_checkpoint_dir(_offloaded_model()) == str(hub_cache)


def test_an_offloaded_hub_model_with_sharded_bins_converts_its_snapshot(hub_cache):
    shards = _bin_snapshot(hub_cache, sharded = True)
    assert unsloth_save._gguf_reused_checkpoint_dir(_offloaded_model()) == str(hub_cache)
    (hub_cache / shards[0]).unlink()
    assert unsloth_save._gguf_reused_checkpoint_dir(_offloaded_model()) is None


def test_an_offloaded_model_loaded_with_a_custom_cache_dir_finds_its_snapshot(
    hub_cache, tmp_path, monkeypatch
):
    import huggingface_hub.constants as constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "default-empty"))
    model = _offloaded_model()
    assert unsloth_save._gguf_reused_checkpoint_dir(model) is None
    model._unsloth_hub_cache_dir = str(hub_cache.parents[2])
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(hub_cache)


def test_the_loader_records_only_an_explicit_cache_dir_subfolder_and_variant(tmp_path):
    from unsloth.models.loader import _record_hub_location

    model = types.SimpleNamespace()
    _record_hub_location(model, None, None, None)
    assert not hasattr(model, "_unsloth_hub_cache_dir")
    assert not hasattr(model, "_unsloth_hub_subfolder")
    assert not hasattr(model, "_unsloth_hub_variant")
    _record_hub_location(model, tmp_path, "text", "fp16")
    assert model._unsloth_hub_cache_dir == str(tmp_path)
    assert model._unsloth_hub_subfolder == "text"
    assert model._unsloth_hub_variant == "fp16"


def test_an_offloaded_model_loaded_from_a_subfolder_converts_that_subfolder(hub_cache):
    """The repo root holds other weights: converting them would silently export the wrong model."""
    sub = hub_cache / "text"
    sub.mkdir()
    (sub / "config.json").write_text("{}")
    (sub / "model.safetensors").write_bytes(b"\0" * 8)
    model = _offloaded_model()
    model._unsloth_hub_subfolder = "text"
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(sub)
    (sub / "model.safetensors").unlink()
    assert unsloth_save._gguf_reused_checkpoint_dir(model) is None


def test_a_local_folder_loaded_from_a_subfolder_converts_that_subfolder(tmp_path):
    folder = tmp_path / "checkpoint"
    (folder / "text").mkdir(parents = True)
    model = _offloaded_model(meta = False)
    model.config._name_or_path = str(folder)
    model._unsloth_hub_subfolder = "text"
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(folder / "text")


@pytest.mark.parametrize("rows, reused", [(10, True), (12, False)])
def test_a_resized_vocabulary_is_saved_not_read_from_the_snapshot(hub_cache, rows, reused):
    (hub_cache / "config.json").write_text(json.dumps({"vocab_size": 10}))
    model = _offloaded_model()
    model.embed_tokens = torch.nn.Embedding(rows, 4)
    model.get_input_embeddings = lambda: model.embed_tokens
    expected = str(hub_cache) if reused else None
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == expected


def test_a_resized_vocabulary_is_saved_not_read_from_the_loaded_folder(tmp_path):
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 10}}))
    model = _offloaded_model(meta = False)
    model.config._name_or_path = str(folder)
    model.embed_tokens = torch.nn.Embedding(12, 4)
    model.get_input_embeddings = lambda: model.embed_tokens
    assert unsloth_save._gguf_reused_checkpoint_dir(model) is None


def _variant_snapshot(snapshot):
    for path in snapshot.iterdir():
        if path.name != "config.json":
            path.unlink()
    shards = [f"model.fp16-0000{i}-of-00002.safetensors" for i in (1, 2)]
    weight_map = {f"w{i}": shards[i % 2] for i in range(4)}
    (snapshot / "model.safetensors.index.fp16.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    for shard in shards:
        (snapshot / shard).write_bytes(b"\0" * 8)
    return shards


def test_an_offloaded_variant_load_converts_its_variant_snapshot(hub_cache):
    _variant_snapshot(hub_cache)
    model = _offloaded_model()
    assert unsloth_save._gguf_reused_checkpoint_dir(model) is None
    model._unsloth_hub_variant = "fp16"
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(hub_cache)


def test_a_single_file_variant_load_converts_its_variant_snapshot(hub_cache):
    _variant_snapshot(hub_cache)
    for path in hub_cache.glob("model*"):
        path.unlink()
    (hub_cache / "model.fp16.safetensors").write_bytes(b"\0" * 8)
    model = _offloaded_model()
    model._unsloth_hub_variant = "fp16"
    assert unsloth_save._gguf_reused_checkpoint_dir(model) == str(hub_cache)


def test_a_snapshot_holding_another_variants_weights_is_not_converted(hub_cache):
    (hub_cache / "model.fp16-00001-of-00001.safetensors").write_bytes(b"\0" * 8)
    assert unsloth_save._gguf_reused_checkpoint_dir(_offloaded_model()) is None


def test_a_model_without_its_load_commit_is_not_matched_to_a_cached_snapshot(hub_cache):
    model = _offloaded_model()
    model.config._commit_hash = None
    assert unsloth_save._offloaded_hub_snapshot(model, REPO) is None
