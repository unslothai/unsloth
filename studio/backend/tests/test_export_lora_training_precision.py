# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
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


@pytest.mark.parametrize("save_directory", ["", "export"])
def test_lora_hub_push_keeps_training_precision(tmp_path, monkeypatch, save_directory):
    model = _peft_model()
    stamp = STAMPS[0]
    source = _trained_adapter(tmp_path / "run", model, stamp)
    pushed = tmp_path / "hub"
    pushed.mkdir()
    (pushed / "README.md").write_text("existing card")

    def upload_folder(folder_path, repo_id, repo_type, ignore_patterns):
        assert repo_id == "owner/adapter"
        config = json.loads((Path(folder_path) / "adapter_config.json").read_text())
        assert {k: config.get(k) for k in KEYS} == stamp
        assert (Path(folder_path) / "adapter_model.safetensors").is_file()
        assert (Path(folder_path) / "tokenizer.json").is_file()
        shutil.copytree(
            folder_path, pushed, dirs_exist_ok = True, ignore = shutil.ignore_patterns(*ignore_patterns)
        )

    monkeypatch.setattr(
        export_mod, "HfApi", lambda token = None: SimpleNamespace(upload_folder = upload_folder)
    )
    monkeypatch.setattr(export_mod, "_open_hub_repo", lambda hf_api, repo_id, private: repo_id)
    monkeypatch.setattr(export_mod, "_publish_unsloth_model_card", lambda *a: None)
    backend = _backend(monkeypatch, tmp_path, model, source)
    backend.current_tokenizer.save_pretrained.side_effect = lambda directory: (
        Path(directory) / "tokenizer.json"
    ).write_text("{}")
    out = str(tmp_path / save_directory) if save_directory else ""

    ok, message, _ = backend.export_lora_adapter(
        out, push_to_hub = True, repo_id = "owner/adapter", hf_token = "t"
    )

    assert ok, message
    assert (pushed / "README.md").read_text() == "existing card"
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


@pytest.mark.parametrize("save_directory", ["", "export"])
def test_lora_export_of_a_gguf_run_names_its_base_only_locally(
    tmp_path, monkeypatch, save_directory
):
    from utils.models.gguf_training import gguf_training_base

    model = _peft_model()
    source = _trained_adapter(tmp_path / "run", model, STAMPS[1])
    base = tmp_path / "base" / "Qwen3-0.6B-Q4_K_M.gguf"
    base.parent.mkdir()
    base.write_bytes(b"GGUF")
    pushed = []

    def upload_folder(folder_path, repo_id, repo_type, ignore_patterns):
        pushed.append(json.loads((Path(folder_path) / "adapter_config.json").read_text()))

    monkeypatch.setattr(
        export_mod, "HfApi", lambda token = None: SimpleNamespace(upload_folder = upload_folder)
    )
    monkeypatch.setattr(export_mod, "_open_hub_repo", lambda hf_api, repo_id, private: repo_id)
    monkeypatch.setattr(export_mod, "_publish_unsloth_model_card", lambda *a: None)
    backend = _backend(monkeypatch, tmp_path, model, source)
    backend._gguf_base = str(base)
    out = tmp_path / save_directory if save_directory else None

    ok, message, _ = backend.export_lora_adapter(
        str(out) if out else "", push_to_hub = True, repo_id = "owner/adapter", hf_token = "t"
    )

    assert ok, message
    assert pushed and "unsloth_gguf_file" not in pushed[0]
    if out:
        assert gguf_training_base(str(out)) == str(base)


def test_hub_uploads_skip_the_local_gguf_lora_record():
    from utils.models.gguf_training import GGUF_LORA_RECORD
    assert GGUF_LORA_RECORD in export_mod._HUB_UPLOAD_IGNORE


@pytest.mark.parametrize("offload_layers, expected", [("auto", None), (6, 6)])
def test_export_reload_of_a_gguf_run_forwards_a_fixed_offload_count(
    tmp_path, monkeypatch, offload_layers, expected
):
    import sys

    calls = []

    class _FastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            calls.append(kwargs)
            return MagicMock(), MagicMock()

    monkeypatch.setitem(
        sys.modules, "unsloth", SimpleNamespace(FastLanguageModel = _FastLanguageModel)
    )
    monkeypatch.setattr(export_mod, "_IS_MLX", False)
    monkeypatch.setattr(export_mod, "_gguf_training_base", lambda _p: str(tmp_path / "base.gguf"))
    monkeypatch.setattr(export_mod, "_checkpoint_load_refusal", lambda *a: None)
    monkeypatch.setattr(export_mod, "_multi_gpu_device_map_kwargs", lambda: {})
    monkeypatch.setattr("core.export.decision.decision_kind", lambda _p: None)
    backend = export_mod.ExportBackend.__new__(export_mod.ExportBackend)
    backend.cleanup_memory = lambda: None

    ok, message = backend.load_checkpoint(str(tmp_path), offload_layers = offload_layers)

    assert ok, message
    assert calls[0]["gguf_packed"] is True
    assert calls[0].get("offload_layers") == expected
