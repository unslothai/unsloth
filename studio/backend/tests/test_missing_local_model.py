# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local model that was moved or deleted is refused before the running model is unloaded."""

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

import routes.inference as inf
from models.inference import LoadRequest, ValidateModelRequest
from utils.models import ModelConfig
from utils.paths import is_local_path, path_utils

_SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse = True)
def offline(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def _model(folder, **config):
    folder.mkdir(parents = True, exist_ok = True)
    (folder / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], **config})
    )
    return folder


def _adapter(folder, base):
    folder.mkdir(parents = True)
    (folder / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(base), "peft_type": "LORA"})
    )
    (folder / "adapter_model.safetensors").write_bytes(b"")
    return folder


def _validate(path):
    request = ValidateModelRequest(model_path = str(path))
    return asyncio.run(inf.validate_model(request, None, "owner"))


def _refusal(call, path):
    with pytest.raises(inf.HTTPException) as refused:
        call(path)
    assert refused.value.status_code == 400, refused.value.detail
    return refused.value.detail


@pytest.mark.parametrize(
    "missing, named",
    [
        ("outputs/my_run", "Model folder 'my_run'"),
        ("outputs/my_run/checkpoint-60", "Model folder 'my_run/checkpoint-60'"),
        ("exports/tiny/tiny-Q4_K_M.gguf", "Model file 'tiny-Q4_K_M.gguf'"),
        (f"hub/models--unsloth--Tiny/snapshots/{_SHA}", "Model folder 'unsloth/Tiny'"),
    ],
)
def test_validate_refuses_a_deleted_model(tmp_path, missing, named):
    detail = _refusal(_validate, tmp_path / missing)
    assert detail.startswith(f"{named} was not found. It may have been moved or deleted")
    assert str(tmp_path) not in detail


def test_validate_follows_a_folder_that_is_deleted_and_comes_back(tmp_path):
    folder = _model(tmp_path / "merged")
    assert _validate(folder).valid
    folder.rename(tmp_path / "elsewhere")
    _refusal(_validate, folder)
    (tmp_path / "elsewhere").rename(folder)
    assert _validate(folder).valid


def test_adapter_whose_base_folder_was_deleted(tmp_path):
    base = _model(tmp_path / "my_base")
    adapter = _adapter(tmp_path / "my_adapter", base)
    assert _validate(adapter).is_lora
    base.rename(tmp_path / "elsewhere")
    detail = _refusal(_validate, adapter)
    assert "needs its base model 'my_base', which was not found" in detail
    assert str(tmp_path) not in detail
    # Listing and training pages still learn that the folder is an adapter.
    config = ModelConfig.from_identifier(str(adapter))
    assert config.is_lora and config.base_model == str(base)


@pytest.mark.parametrize("deleted", ["model", "adapter base"])
def test_load_keeps_the_running_model(tmp_path, monkeypatch, deleted):
    target = tmp_path / "my_run"
    if deleted == "adapter base":
        _adapter(target, tmp_path / "my_base")

    def unloaded(*args, **kwargs):
        raise AssertionError("the running model was unloaded")

    monkeypatch.setattr(inf.LlamaCppBackend, "unload_model", unloaded)
    monkeypatch.setattr(inf, "_unload_primary", unloaded)
    monkeypatch.setattr(inf, "_unload_llama_before_standard_load", unloaded)

    def load(path):
        app = SimpleNamespace(state = SimpleNamespace())
        request = SimpleNamespace(app = app, state = SimpleNamespace(), headers = {}, client = None)
        asyncio.run(inf.load_model(LoadRequest(model_path = str(path)), request, "owner"))

    assert "was not found. It may have been moved" in _refusal(load, target)


def test_only_a_certain_answer_refuses(tmp_path, monkeypatch):
    """No permission or a stalled network share says nothing about the folder."""
    real_stat = os.stat
    folder = tmp_path / "share" / "model"

    def stat(path, *args, **kwargs):
        if os.fspath(path) == str(folder):
            raise PermissionError(13, "denied")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(path_utils.os, "stat", stat)
    assert path_utils.local_path_is_missing(str(folder)) is False
    assert path_utils.local_path_is_missing(str(tmp_path / "gone")) is True


def test_home_paths_are_expanded(tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    _model(tmp_path / "models" / "tiny")
    assert path_utils.local_path_is_missing("~/models/tiny") is False
    assert path_utils.local_path_is_missing("~/models/gone") is True


@pytest.mark.parametrize("path", ["Q:/gone", "Q:\\gone", "Q:\\models\\gone", "Q:/gone.gguf"])
def test_a_drive_path_is_local_and_reported_missing(path):
    assert is_local_path(path)
    with pytest.raises(ValueError, match = "'gone(.gguf)?' was not found"):
        ModelConfig.from_identifier(path)


@pytest.mark.parametrize("repo", ["unsloth/Qwen3-4B", "unsloth/Qwen3-4B-GGUF:Q4_K_M"])
def test_repo_ids_are_not_paths(repo):
    assert not is_local_path(repo)
