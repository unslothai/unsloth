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
from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard
from core.inference.worker import _resolve_lora_4bit

# peft imports a class torchao 0.18 removed.
install_peft_torchao_dispatch_guard()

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


@pytest.mark.parametrize("stamp", STAMPS)
def test_export_of_an_older_runs_checkpoint_keeps_the_runs_training_precision(
    tmp_path, monkeypatch, stamp
):
    model = _peft_model()
    run = _trained_adapter(tmp_path / "run", model, stamp)
    source = _trained_adapter(run / "checkpoint-2", model, {})
    backend = _backend(monkeypatch, tmp_path, model, source)
    out = tmp_path / "export"

    ok, message, _ = backend.export_lora_adapter(str(out))

    assert ok, message
    exported = json.loads((out / "adapter_config.json").read_text())
    assert {k: exported.get(k) for k in KEYS} == stamp
    assert _chat_4bit(out) is _chat_4bit(source) is stamp["unsloth_load_in_4bit"]


@pytest.mark.parametrize("background", [False, True])
def test_checkpoints_of_a_4bit_run_record_it(tmp_path, monkeypatch, background):
    pytest.importorskip("unsloth_zoo")
    from unsloth.models import _async_checkpoint as core
    import torch
    from core.training import trainer as trainer_mod

    monkeypatch.setenv("UNSLOTH_ASYNC_CHECKPOINT", str(int(background)))
    monkeypatch.setattr(trainer_mod, "_bitsandbytes_allows_4bit", lambda: True)
    owner = trainer_mod.UnslothTrainer()
    owner.load_in_4bit = True
    owner.trainer = transformers.Trainer(
        model = _peft_model(),
        args = transformers.TrainingArguments(
            output_dir = str(tmp_path / "run"),
            per_device_train_batch_size = 1,
            max_steps = 3,
            save_steps = 2,
            use_cpu = True,
            report_to = "none",
        ),
        train_dataset = [{"input_ids": torch.arange(4), "labels": torch.arange(4)}] * 3,
        callbacks = [owner._create_progress_callback()],
    )
    core.install_async_checkpoint(owner.trainer)
    deferred = core.ASYNC_CHECKPOINT_STATS["deferred_saves"]
    owner._run_trainer({}, "Test", 3)
    owner.trainer.state.global_step = 4
    owner.tokenizer = MagicMock()
    owner.should_stop = owner.save_on_stop = True
    owner._finalize_training(str(tmp_path / "run"))

    assert core.ASYNC_CHECKPOINT_STATS["deferred_saves"] - deferred == int(background)
    for step in (2, 4):
        folder = tmp_path / "run" / f"checkpoint-{step}"
        config = json.loads((folder / "adapter_config.json").read_text())
        assert {k: config.get(k) for k in KEYS} == STAMPS[0], step
        assert _chat_4bit(folder) is True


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


def _gguf_run_after_cache_move(tmp_path):
    """A GGUF run whose adapter names the HF cache it was trained from; that cache is gone (moved)."""
    old = tmp_path / "old_hub" / "models--org--Model-GGUF" / "snapshots" / "rev1"
    run = tmp_path / "run"
    run.mkdir()
    (run / "adapter_model.safetensors").write_bytes(b"weights")
    (run / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": str(old),
                "unsloth_gguf_file": str(old / "Model-Q4_K_M.gguf"),
                "peft_type": "LORA",
            }
        )
    )
    return run


def _gguf_reload(monkeypatch, gguf_base):
    import sys

    calls = []

    class _FastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            folder = Path(kwargs["model_name"])
            config = json.loads((folder / "adapter_config.json").read_text())
            calls.append(
                {
                    **kwargs,
                    "base": config["base_model_name_or_path"],
                    "gguf_found": (
                        Path(config["base_model_name_or_path"]) / kwargs["gguf_file"]
                    ).is_file(),
                    "weights": (folder / "adapter_model.safetensors").read_bytes(),
                }
            )
            return MagicMock(), MagicMock()

    monkeypatch.setitem(
        sys.modules, "unsloth", SimpleNamespace(FastLanguageModel = _FastLanguageModel)
    )
    monkeypatch.setattr(export_mod, "_IS_MLX", False)
    monkeypatch.setattr(export_mod, "_gguf_training_base", lambda _p: gguf_base)
    monkeypatch.setattr(export_mod, "_checkpoint_load_refusal", lambda *a: None)
    monkeypatch.setattr(export_mod, "_multi_gpu_device_map_kwargs", lambda: {})
    monkeypatch.setattr("core.export.decision.decision_kind", lambda _p: None)
    backend = export_mod.ExportBackend.__new__(export_mod.ExportBackend)
    backend.cleanup_memory = lambda: None
    return backend, calls


def test_export_reload_of_a_gguf_run_loads_the_base_from_the_moved_cache(tmp_path, monkeypatch):
    run = _gguf_run_after_cache_move(tmp_path)
    moved = tmp_path / "new_hub" / "models--org--Model-GGUF" / "snapshots" / "rev1"
    moved.mkdir(parents = True)
    (moved / "Model-Q4_K_M.gguf").write_bytes(b"GGUF")
    backend, calls = _gguf_reload(monkeypatch, str(moved / "Model-Q4_K_M.gguf"))
    before = (run / "adapter_config.json").read_text()

    ok, message = backend.load_checkpoint(str(run))

    assert ok, message
    assert calls[0]["gguf_found"] and calls[0]["base"] == str(moved)
    assert calls[0]["weights"] == b"weights"
    assert backend._gguf_base == str(moved / "Model-Q4_K_M.gguf")
    assert backend.current_checkpoint == str(run)
    # The run folder itself is left as training wrote it; the staged copy is gone after the load.
    assert (run / "adapter_config.json").read_text() == before
    assert not Path(calls[0]["model_name"]).exists()


def test_export_reload_of_a_gguf_run_keeps_the_run_folder_when_its_base_is_current(
    tmp_path, monkeypatch
):
    run = _gguf_run_after_cache_move(tmp_path)
    old = Path(json.loads((run / "adapter_config.json").read_text())["base_model_name_or_path"])
    old.mkdir(parents = True)
    (old / "Model-Q4_K_M.gguf").write_bytes(b"GGUF")
    backend, calls = _gguf_reload(monkeypatch, str(old / "Model-Q4_K_M.gguf"))

    ok, message = backend.load_checkpoint(str(run))

    assert ok, message
    assert calls[0]["model_name"] == str(run)


def test_export_reload_of_a_gguf_run_downloads_a_base_gone_from_the_cache(tmp_path, monkeypatch):
    import huggingface_hub

    run = _gguf_run_after_cache_move(tmp_path)
    fetched = []
    new = tmp_path / "new_hub" / "models--org--Model-GGUF" / "snapshots" / "rev1"

    def hf_hub_download(
        repo,
        filename,
        revision = None,
        token = None,
    ):
        fetched.append((repo, filename, revision))
        new.mkdir(parents = True, exist_ok = True)
        (new / filename).write_bytes(b"GGUF")
        return str(new / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: False)
    backend, calls = _gguf_reload(monkeypatch, None)

    ok, message = backend.load_checkpoint(str(run))

    assert ok, message
    assert fetched == [("org/Model-GGUF", "Model-Q4_K_M.gguf", "rev1")]
    assert calls[0]["gguf_found"] and calls[0]["base"] == str(new)


def test_export_reload_of_a_gguf_run_offline_names_the_missing_base(tmp_path, monkeypatch):
    run = _gguf_run_after_cache_move(tmp_path)
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: True)
    backend, calls = _gguf_reload(monkeypatch, None)

    ok, message = backend.load_checkpoint(str(run))

    assert not ok and not calls
    assert "Model-Q4_K_M.gguf from org/Model-GGUF" in message and "no longer" in message


def test_split_gguf_base_downloads_every_shard(tmp_path, monkeypatch):
    import huggingface_hub

    run = _gguf_run_after_cache_move(tmp_path)
    config = json.loads((run / "adapter_config.json").read_text())
    config["unsloth_gguf_file"] = config["unsloth_gguf_file"].replace(
        "Model-Q4_K_M.gguf", "Q4_K_M/Model-Q4_K_M-00001-of-00003.gguf"
    )
    (run / "adapter_config.json").write_text(json.dumps(config))
    fetched = []
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda repo, filename, revision = None, token = None: fetched.append(filename)
        or str(tmp_path / filename),
    )
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: False)
    monkeypatch.setattr("utils.models.gguf_training.gguf_training_base", lambda _p: None)

    base, refusal = export_mod._refetch_gguf_training_base(str(run), None)

    assert refusal is None and base == str(tmp_path / fetched[0])
    assert fetched == [f"Q4_K_M/Model-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)]


def test_export_reload_of_a_split_gguf_run_fetches_shards_an_interrupted_download_missed(
    tmp_path, monkeypatch
):
    import huggingface_hub

    run = _gguf_run_after_cache_move(tmp_path)
    config = json.loads((run / "adapter_config.json").read_text())
    config["unsloth_gguf_file"] = config["unsloth_gguf_file"].replace(
        "Model-Q4_K_M.gguf", "Model-Q4_K_M-00001-of-00002.gguf"
    )
    (run / "adapter_config.json").write_text(json.dumps(config))
    snap = tmp_path / "new_hub" / "models--org--Model-GGUF" / "snapshots" / "rev1"
    snap.mkdir(parents = True)
    (snap / "Model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
    fetched = []

    def hf_hub_download(
        repo,
        filename,
        revision = None,
        token = None,
        force_download = False,
    ):
        fetched.append(filename)
        (snap / filename).write_bytes(b"GGUF")
        return str(snap / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: False)
    backend, calls = _gguf_reload(monkeypatch, str(snap / "Model-Q4_K_M-00001-of-00002.gguf"))

    ok, message = backend.load_checkpoint(str(run))

    assert ok, message
    assert fetched == ["Model-Q4_K_M-00001-of-00002.gguf", "Model-Q4_K_M-00002-of-00002.gguf"]
    assert calls[0]["gguf_found"] and calls[0]["base"] == str(snap)


def test_refetch_replaces_a_cached_base_that_is_not_the_trained_on_file(tmp_path, monkeypatch):
    import huggingface_hub

    run = _gguf_run_after_cache_move(tmp_path)
    good = b"GGUF" * 4
    cached = tmp_path / "Model-Q4_K_M.gguf"
    cached.write_bytes(b"GG")  # truncated copy at the pinned revision
    forced = []

    def hf_hub_download(
        repo,
        filename,
        revision = None,
        token = None,
        force_download = False,
    ):
        forced.append(force_download)
        if force_download:
            cached.write_bytes(good)
        return str(cached)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: False)
    monkeypatch.setattr("utils.models.gguf_training.gguf_training_base", lambda _p: None)
    monkeypatch.setattr(export_mod, "_trained_on_size", lambda _p: len(good))

    base, refusal = export_mod._refetch_gguf_training_base(str(run), None)
    assert refusal is None and base == str(cached) and forced == [False, True]

    # Still not the trained-on file after a fresh download: refuse instead of loading it.
    monkeypatch.setattr(export_mod, "_trained_on_size", lambda _p: len(good) + 1)
    forced.clear()
    base, refusal = export_mod._refetch_gguf_training_base(str(run), None)
    assert base is None and "does not match" in refusal and forced == [False, True]


def test_refetch_of_missing_shards_loads_the_complete_set_not_the_recorded_first_shard(
    tmp_path, monkeypatch
):
    import huggingface_hub

    run = _gguf_run_after_cache_move(tmp_path)
    old = Path(json.loads((run / "adapter_config.json").read_text())["base_model_name_or_path"])
    old.mkdir(parents = True)
    (old / "Model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"GGUF")
    config = json.loads((run / "adapter_config.json").read_text())
    config["unsloth_gguf_file"] = str(old / "Model-Q4_K_M-00001-of-00002.gguf")
    (run / "adapter_config.json").write_text(json.dumps(config))
    new = tmp_path / "new_hub" / "models--org--Model-GGUF" / "snapshots" / "rev1"
    new.mkdir(parents = True)

    def hf_hub_download(
        repo,
        filename,
        revision = None,
        token = None,
        force_download = False,
    ):
        (new / filename).write_bytes(b"GGUF")
        return str(new / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    monkeypatch.setattr(export_mod, "_hf_offline", lambda *a: False)
    monkeypatch.setattr(export_mod, "_trained_on_size", lambda _p: None)

    base, refusal = export_mod._refetch_gguf_training_base(str(run), None)

    assert refusal is None and base == str(new / "Model-Q4_K_M-00001-of-00002.gguf")


def test_staged_adapter_skips_trainer_state_and_gguf_exports(tmp_path, monkeypatch):
    run = _gguf_run_after_cache_move(tmp_path)
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "rng_state_0.pth",
        "Model-lora-q8_0.gguf",
        "tokenizer.json",
    ):
        (run / name).write_bytes(b"x")
    moved = tmp_path / "new_hub" / "snap"
    moved.mkdir(parents = True)
    (moved / "Model-Q4_K_M.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(
        export_mod.os, "symlink", lambda *a: (_ for _ in ()).throw(OSError("no rights"))
    )
    with export_mod._adapter_on_gguf_base(str(run), str(moved / "Model-Q4_K_M.gguf")) as staged:
        names = sorted(p.name for p in Path(staged).iterdir())
    assert names == ["adapter_config.json", "adapter_model.safetensors", "tokenizer.json"]
