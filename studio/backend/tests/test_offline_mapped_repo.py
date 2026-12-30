# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model whose Unsloth copy (the repo the loader really reads) is downloaded starts without the Hub."""

import asyncio
import contextlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from hub.utils import hf_cache_state
from models.training import TrainingStartRequest
from utils.models import unsloth_mirror

PLAIN = "unsloth/Qwen3-0.6B"
BNB = "unsloth/Qwen3-0.6B-unsloth-bnb-4bit"
VLM, VLM_BNB = "unsloth/Qwen2.5-VL-3B-Instruct", "unsloth/Qwen2.5-VL-3B-Instruct-unsloth-bnb-4bit"


@pytest.fixture(autouse = True)
def _offline_cuda_host(monkeypatch, tmp_path):
    # A lookup made while another test had a fake unsloth in place is remembered as "no tables".
    unsloth_mirror._mapper_tables.cache_clear()
    unsloth_mirror._bad_mappings.cache_clear()
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda **kw: [tmp_path])
    monkeypatch.setattr("utils.models.model_config.active_hf_hub_cache", lambda: str(tmp_path))
    monkeypatch.setattr(
        "core.training.training.should_use_mlx_training_backend", lambda **kw: False
    )
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising = False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _load_route_module(name):
    path = Path(__file__).resolve().parent.parent / "routes" / "training.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._hub_unreachable = lambda: False
    return module


def _request(**overrides):
    fields = {
        "model_name": PLAIN,
        "training_type": "LoRA/QLoRA",
        "format_type": "alpaca",
        "hf_dataset": "org/dataset",
    }
    return TrainingStartRequest(**{**fields, **overrides})


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


def _cache(
    root,
    repo,
    *,
    config = None,
    weights = ("model.safetensors",),
    index = None,
):
    repo_dir = root / ("models--" + repo.replace("/", "--"))
    snapshot = repo_dir / "snapshots" / "rev"
    snapshot.mkdir(parents = True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("rev")
    (snapshot / "config.json").write_text(json.dumps(config or {"model_type": "qwen3"}))
    for name in weights:
        (snapshot / name).write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ")
    if index:
        (snapshot / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {str(i): n for i, n in enumerate(index)}})
        )
    return str(snapshot.resolve())


def _no_internet(route, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE")
    route._hub_unreachable = lambda: True


def _preflight(route, **overrides):
    with patch.object(
        route, "_remote_untrainable_model_format", side_effect = AssertionError("asked the Hub")
    ):
        return route._reject_untrainable_model_request(_request(**overrides))


def _refusal(route, **overrides):
    with pytest.raises(HTTPException) as info:
        _preflight(route, **overrides)
    return info.value


@pytest.mark.parametrize("switch", ["HF_HUB_OFFLINE", "no internet"])
@pytest.mark.parametrize("training_type", ["LoRA/QLoRA", "DPO", "ORPO", "KTO", "GRPO"])
def test_a_plain_name_trains_from_its_downloaded_4bit_repo(
    monkeypatch, tmp_path, switch, training_type
):
    route = _load_route_module("training_route_offline_mapped_4bit")
    snapshot = _cache(tmp_path, BNB)
    if switch != "HF_HUB_OFFLINE":
        _no_internet(route, monkeypatch)
    grpo = {"grpo": {"rewards": [{"type": "numeric_match"}]}} if training_type == "GRPO" else {}
    result = _preflight(route, load_in_4bit = True, training_type = training_type, **grpo)
    assert result.model_name == PLAIN
    assert result.cached_model_pin == (BNB, snapshot)


def test_leftover_metadata_of_the_picked_repo_does_not_hide_the_download(tmp_path):
    route = _load_route_module("training_route_offline_mapped_leftover")
    _cache(tmp_path, PLAIN, weights = ())
    snapshot = _cache(tmp_path, BNB)
    result = _preflight(route, model_name = PLAIN, load_in_4bit = True)
    assert result.cached_model_pin == (BNB, snapshot)


def test_an_interrupted_update_does_not_hide_the_complete_revision(tmp_path):
    route = _load_route_module("training_route_offline_mapped_interrupted")
    snapshot = _cache(tmp_path, BNB)
    newer = Path(snapshot).parent / "newer"
    newer.mkdir()
    (newer / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (Path(snapshot).parents[1] / "refs" / "main").write_text("newer")
    result = _preflight(route, model_name = PLAIN, load_in_4bit = True)
    assert result.cached_model_pin == (BNB, snapshot)


def test_the_picked_repo_wins_when_it_is_downloaded_itself(tmp_path):
    route = _load_route_module("training_route_offline_mapped_picked")
    snapshot = _cache(tmp_path, PLAIN)
    _cache(tmp_path, BNB)
    result = _preflight(route, model_name = PLAIN, load_in_4bit = True)
    assert result.cached_model_pin == (PLAIN, snapshot)


@pytest.mark.parametrize("switch", ["HF_HUB_OFFLINE", "no internet"])
def test_a_16bit_run_never_takes_the_4bit_repo(monkeypatch, tmp_path, switch):
    route = _load_route_module("training_route_offline_mapped_16bit")
    _cache(tmp_path, BNB)
    if switch != "HF_HUB_OFFLINE":
        _no_internet(route, monkeypatch)
    error = _refusal(route, model_name = PLAIN, load_in_4bit = False)
    assert error.detail["code"] == "hf_model_not_cached_offline"
    assert f"{PLAIN} is missing" in error.detail["message"]
    assert "internet" in error.detail["message"]
    snapshot = _cache(tmp_path, PLAIN)
    for name in (PLAIN, BNB, "Qwen/Qwen3-0.6B", "unsloth/Qwen3-0.6B-FP8"):
        result = _preflight(route, model_name = name, load_in_4bit = False)
        assert result.cached_model_pin == (PLAIN, snapshot)


@pytest.mark.parametrize("switch", ["HF_HUB_OFFLINE", "no internet"])
@pytest.mark.parametrize("cached", ["nothing", "short a shard"])
def test_a_model_that_is_not_downloaded_says_what_is_missing(monkeypatch, tmp_path, switch, cached):
    route = _load_route_module("training_route_offline_mapped_missing")
    if cached != "nothing":
        shards = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        _cache(tmp_path, BNB, weights = shards[:1], index = shards)
    if switch != "HF_HUB_OFFLINE":
        _no_internet(route, monkeypatch)
    error = _refusal(route, model_name = PLAIN, load_in_4bit = True)
    assert error.status_code == (409 if switch == "HF_HUB_OFFLINE" else 503)
    assert error.detail["code"] == "hf_model_not_cached_offline"
    assert BNB in error.detail["message"] and "internet" in error.detail["message"]


@pytest.mark.parametrize("status_code", [401, 403, 404, 422])
def test_a_hub_that_refuses_the_repo_is_not_answered_from_its_copy(
    monkeypatch, tmp_path, status_code
):
    monkeypatch.delenv("HF_HUB_OFFLINE")
    route = _load_route_module("training_route_offline_mapped_refused")
    _cache(tmp_path, BNB)
    refused = HTTPException(status_code = status_code, detail = "refused")
    with patch.object(route, "_remote_untrainable_model_format", side_effect = refused):
        with pytest.raises(HTTPException) as info:
            route._reject_untrainable_model_request(_request(model_name = PLAIN))
    assert info.value is refused


def test_access_is_asked_for_the_repo_that_is_read(tmp_path):
    route = _load_route_module("training_route_offline_mapped_access")
    _cache(tmp_path, BNB)
    asked = []

    def refuse(_token, *, repo_id, is_cached, **_kw):
        asked.append(repo_id)
        return is_cached()

    with patch.object(route, "cached_read_refused", side_effect = refuse):
        error = _refusal(route, model_name = PLAIN, load_in_4bit = True)
    assert error.detail["code"] == "hf_model_access_denied"
    assert asked == [BNB]


def test_embedding_runs_never_take_the_copy(tmp_path):
    route = _load_route_module("training_route_offline_mapped_embedding")
    _cache(tmp_path, BNB)
    error = _refusal(route, model_name = PLAIN, load_in_4bit = True, is_embedding = True)
    assert f"{PLAIN} is missing" in error.detail["message"]


def test_apple_silicon_never_takes_the_copy(monkeypatch, tmp_path):
    route = _load_route_module("training_route_offline_mapped_mlx")
    _cache(tmp_path, BNB)
    monkeypatch.setattr("core.training.training.should_use_mlx_training_backend", lambda **kw: True)
    error = _refusal(route, model_name = PLAIN, load_in_4bit = True)
    assert f"{PLAIN} is missing" in error.detail["message"]


def test_an_online_start_does_not_look_for_the_copy(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE")
    route = _load_route_module("training_route_online_mapped")
    _cache(tmp_path, BNB)
    with (
        patch.object(route, "_remote_untrainable_model_format", return_value = None) as probe,
        patch(
            "core.training.training._resolve_model_snapshot",
            side_effect = AssertionError("searched the cache"),
        ),
    ):
        result = route._reject_untrainable_model_request(_request(model_name = PLAIN))
    assert result.cached_model_pin is None
    probe.assert_called_once()


def test_the_worker_loads_and_scans_the_downloaded_copy(tmp_path):
    from core.training import worker
    from core.training.training import _apply_cache_pins, _build_training_worker_config

    route = _load_route_module("training_route_offline_mapped_worker")
    snapshot = _cache(tmp_path, BNB)
    captured: dict = {}
    backend = SimpleNamespace(
        current_job_id = None,
        is_training_active = lambda: False,
        start_training = lambda **kwargs: captured.update(kwargs) or True,
    )
    with (
        patch.object(route, "get_training_backend", return_value = backend),
        patch.object(route, "_preflight_hf_dataset_request", return_value = None),
        patch.object(route, "load_model_defaults", return_value = {}),
        patch.object(route.asyncio, "to_thread", _inline_to_thread),
        patch("utils.transformers_version.latest_tier_active_for", return_value = False),
        patch(
            "core.inference.get_inference_backend",
            return_value = SimpleNamespace(active_model_name = None),
        ),
        patch(
            "core.export.get_export_backend",
            return_value = SimpleNamespace(current_checkpoint = None),
        ),
    ):
        response = asyncio.run(
            route.start_training(_request(load_in_4bit = True), current_subject = "test-user")
        )
    assert response.status == "queued"
    config = _build_training_worker_config(captured)
    _apply_cache_pins(config)
    assert worker._verify_config_pins(config, SimpleNamespace(put = pytest.fail)) is True
    assert (config["model_name"], config["actual_model_repo_id"]) == (PLAIN, BNB)
    assert config["model_snapshot_path"] == snapshot

    # The malware check reads the copy's own files: a pickle there still stops the load.
    assert worker._model_load_security_error(config, snapshot, None) is None
    (Path(snapshot) / "model.safetensors").rename(Path(snapshot) / "pytorch_model.bin")
    assert "pickle" in worker._model_load_security_error(config, snapshot, None)["error"]


@pytest.mark.parametrize("folder", ["active", "previous"])
def test_a_vision_model_is_seen_as_one_from_its_copy(monkeypatch, tmp_path, folder):
    from utils.models import model_config

    vlm = {"model_type": "qwen2_5_vl", "vision_config": {"depth": 2}}
    snapshot = _cache(tmp_path, VLM_BNB, config = vlm)
    if folder == "previous":
        monkeypatch.setattr(model_config, "active_hf_hub_cache", lambda: str(tmp_path / "new"))
    monkeypatch.setattr(model_config, "_vision_detection_cache", {})
    with patch.object(model_config, "cache_reads_authorized", return_value = True):
        assert model_config.is_vision_model(VLM) is True
        # Online the picked repo itself answers.
        assert model_config._offline_metadata_target(VLM) == snapshot
        _cache(tmp_path / "new" if folder == "previous" else tmp_path, VLM, config = vlm)
        assert model_config._offline_metadata_target(VLM) == VLM


@pytest.mark.parametrize("why", ["no access to the copy", "internet"])
def test_a_copy_is_not_read_without_access_or_with_internet(monkeypatch, tmp_path, why):
    from utils.models import model_config

    _cache(tmp_path, VLM_BNB, config = {"model_type": "qwen2_5_vl", "vision_config": {"depth": 2}})
    if why == "internet":
        monkeypatch.delenv("HF_HUB_OFFLINE")
    monkeypatch.setattr(model_config, "_vision_detection_cache", {})
    read = []

    def allowed(_token, *, repo_id, **_kw):
        return why == "internet" or repo_id != VLM_BNB

    with (
        patch.object(model_config, "cache_reads_authorized", side_effect = allowed),
        patch.object(
            model_config,
            "_is_vision_model_uncached",
            side_effect = lambda name, *a, **k: read.append(name) or False,
        ),
    ):
        assert model_config.is_vision_model(VLM, local_files_only = True) is False
    assert read == [VLM]


def test_the_model_page_describes_a_vision_model_and_names_its_copies(monkeypatch, tmp_path):
    from routes import models as models_route
    from utils.models import model_config

    vlm = {"model_type": "qwen2_5_vl", "vision_config": {"depth": 2}}
    _cache(tmp_path, VLM_BNB, config = {**vlm, "quantization_config": {"load_in_4bit": True}})
    monkeypatch.setattr(
        "core.inference.llama_cpp._hf_offline_if_unreachable", contextlib.nullcontext
    )
    monkeypatch.setattr(models_route, "_get_model_size_bytes", lambda *a: None)
    with patch.object(model_config, "cache_reads_authorized", return_value = True):
        details = asyncio.run(
            models_route.get_model_config(
                VLM,
                hf_token = None,
                header_hf_token = None,
                allow_ambient_token = True,
                current_subject = "test-user",
                via_api_key = False,
            )
        )
    assert details.is_vision is True and details.bnb_4bit is False
    assert (details.load_repo_4bit, details.load_repo_16bit) == (VLM_BNB, None)
