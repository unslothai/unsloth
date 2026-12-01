# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from huggingface_hub import constants as hf_constants
from peft import LoraConfig, get_peft_model

from core.export import export as export_mod
from core.inference.worker import _resolve_lora_4bit

BASE = "Qwen/Qwen1.5-0.5B-Chat"
KEYS = ("unsloth_training_method", "unsloth_load_in_4bit")


def _peft_model():
    config = transformers.LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = transformers.LlamaForCausalLM(config)
    model.name_or_path = BASE
    return get_peft_model(model, LoraConfig(r = 2, target_modules = ["q_proj"]))


def _trained_adapter(directory, model, stamp):
    model.save_pretrained(str(directory))
    config_path = directory / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config.update(stamp)
    config_path.write_text(json.dumps(config, indent = 2))
    return directory


def _backend(monkeypatch, tmp_path, model, checkpoint):
    monkeypatch.setattr(export_mod, "_IS_MLX", False)
    monkeypatch.setattr(export_mod, "_export_runtime_available", lambda: True)
    monkeypatch.setattr(export_mod, "resolve_export_write_dir", lambda p: Path(p))
    backend = export_mod.ExportBackend.__new__(export_mod.ExportBackend)
    backend.current_model = model
    backend.current_tokenizer = MagicMock()
    backend.current_checkpoint = str(checkpoint)
    backend._checkpoint_token = None
    backend.is_peft = True
    return backend


def _chat_4bit(adapter_dir):
    mc = SimpleNamespace(is_lora = True, path = str(adapter_dir), base_model = BASE)
    return _resolve_lora_4bit(mc, True)


STAMPS = [
    {"unsloth_training_method": "qlora", "unsloth_load_in_4bit": True},
    {"unsloth_training_method": "lora", "unsloth_load_in_4bit": False},
    {"unsloth_training_method": "CPT", "unsloth_load_in_4bit": True},
]


@pytest.mark.parametrize("stamp", STAMPS)
def test_lora_only_export_keeps_training_precision(tmp_path, monkeypatch, stamp):
    model = _peft_model()
    source = _trained_adapter(tmp_path / "run", model, stamp)
    backend = _backend(monkeypatch, tmp_path, model, source)
    out = tmp_path / "export"

    for _ in range(2):
        ok, message, _ = backend.export_lora_adapter(str(out))
        assert ok, message
        exported = json.loads((out / "adapter_config.json").read_text())
        assert {k: exported.get(k) for k in KEYS} == stamp
        assert exported["base_model_name_or_path"] == BASE
        assert _chat_4bit(out) is _chat_4bit(source) is stamp["unsloth_load_in_4bit"]


def test_lora_only_export_of_unstamped_adapter_adds_nothing(tmp_path, monkeypatch):
    model = _peft_model()
    source = _trained_adapter(tmp_path / "run", model, {})
    backend = _backend(monkeypatch, tmp_path, model, source)
    out = tmp_path / "export"

    ok, message, _ = backend.export_lora_adapter(str(out))

    assert ok, message
    exported = json.loads((out / "adapter_config.json").read_text())
    assert not any(k in exported for k in KEYS)


def test_lora_only_export_of_cached_hub_adapter_keeps_training_precision(tmp_path, monkeypatch):
    model = _peft_model()
    stamp = STAMPS[0]
    cache = tmp_path / "hub"
    sha = "a" * 40
    repo = cache / "models--owner--adapter"
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text(sha)
    _trained_adapter(repo / "snapshots" / sha, model, stamp)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    backend = _backend(monkeypatch, tmp_path, model, "owner/adapter")
    backend._checkpoint_local_files_only = True
    out = tmp_path / "export"

    ok, message, _ = backend.export_lora_adapter(str(out))

    assert ok, message
    exported = json.loads((out / "adapter_config.json").read_text())
    assert {k: exported.get(k) for k in KEYS} == stamp


class _FakeHub:
    def __init__(self, root):
        self.root = root

    def hf_hub_download(
        self,
        repo_id,
        filename,
        local_dir = None,
        **kwargs,
    ):
        target = os.path.join(local_dir, filename)
        shutil.copy(self.root / repo_id / filename, target)
        return target

    def upload_file(
        self,
        path_or_fileobj,
        path_in_repo,
        repo_id,
        repo_type = None,
        **kwargs,
    ):
        shutil.copy(path_or_fileobj, self.root / repo_id / path_in_repo)


@pytest.mark.parametrize("save_directory", ["", "export"])
def test_lora_hub_push_keeps_training_precision(tmp_path, monkeypatch, save_directory):
    model = _peft_model()
    stamp = STAMPS[0]
    source = _trained_adapter(tmp_path / "run", model, stamp)
    hub = _FakeHub(tmp_path / "hub")
    monkeypatch.setattr(export_mod, "HfApi", lambda token = None: hub)
    monkeypatch.setattr(export_mod, "_open_hub_repo", lambda hf_api, repo_id, private: repo_id)
    monkeypatch.setattr(export_mod, "_publish_unsloth_model_card", lambda *a: None)
    monkeypatch.setattr(
        model,
        "push_to_hub",
        lambda repo_id, **kwargs: model.save_pretrained(str(hub.root / repo_id)),
        raising = False,
    )
    backend = _backend(monkeypatch, tmp_path, model, source)
    backend._push_drafter_lora_manifest = lambda *a: None
    out = str(tmp_path / save_directory) if save_directory else ""

    ok, message, _ = backend.export_lora_adapter(
        out, push_to_hub = True, repo_id = "owner/adapter", hf_token = "t"
    )

    assert ok, message
    pushed = hub.root / "owner/adapter"
    config = json.loads((pushed / "adapter_config.json").read_text())
    assert {k: config.get(k) for k in KEYS} == stamp
    assert _chat_4bit(pushed) is _chat_4bit(source) is True


def test_lora_only_export_reads_precision_from_loaded_hub_revision(tmp_path, monkeypatch):
    model = _peft_model()
    loaded, newer = "a" * 40, "b" * 40
    cache = tmp_path / "hub"
    repo = cache / "models--owner--adapter"
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text(newer)
    _trained_adapter(repo / "snapshots" / loaded, model, STAMPS[0])
    _trained_adapter(repo / "snapshots" / newer, model, STAMPS[1])
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(cache))
    backend = _backend(monkeypatch, tmp_path, model, "owner/adapter")
    backend._checkpoint_local_files_only = True
    backend._adapter_commit = ("owner/adapter", loaded)
    out = tmp_path / "export"

    ok, message, _ = backend.export_lora_adapter(str(out))

    assert ok, message
    exported = json.loads((out / "adapter_config.json").read_text())
    assert {k: exported.get(k) for k in KEYS} == STAMPS[0]
