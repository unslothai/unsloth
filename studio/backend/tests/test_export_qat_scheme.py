# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A LoRA checkpoint of a Studio QAT run exports in the scheme it trained with: the export looks the scheme up
in the run's stored config, applies QAT again as get_peft_model does, and saves with save_pretrained_torchao."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import allow_ambient_hf_token, get_current_subject
from models import ExportRunRequest
from routes import export as export_routes
from storage.studio_db import create_run
from utils.models import checkpoints

_SPEC = importlib.util.spec_from_file_location(
    "export_qat_hub_push_cases", Path(__file__).with_name("test_export_hub_push.py")
)
_CASES = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CASES)


def _run(tmp_path, name, **config):
    output_dir = tmp_path / name
    (output_dir / "checkpoint-20").mkdir(parents = True)
    create_run(
        id = name,
        model_name = "unsloth/Qwen3-0.6B",
        dataset_name = "data",
        config_json = json.dumps({"model_name": "unsloth/Qwen3-0.6B", "use_lora": True, **config}),
        started_at = "2026-12-14T00:00:00",
        total_steps = 20,
        output_dir = str(output_dir),
    )
    return output_dir


class _Backend:
    def __init__(self, checkpoint):
        self.current_checkpoint = str(checkpoint)
        self.calls = []

    def export_merged_model(self, **kwargs):
        self.calls.append(kwargs)
        return True, "ok", None


async def _supported(*_args, **_kwargs):
    pass


def _post_merged(monkeypatch, backend, **body):
    monkeypatch.setattr(export_routes, "_ensure_export_supported", _supported)
    monkeypatch.setattr(export_routes, "get_export_backend", lambda: backend)
    monkeypatch.setattr(export_routes, "_export_details", lambda *a, **k: None)
    app = FastAPI()
    app.include_router(export_routes.router, prefix = "/api/export")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    app.dependency_overrides[allow_ambient_hf_token] = lambda: True
    return TestClient(app).post("/api/export/export/merged", json = {"save_directory": "out", **body})


@pytest.mark.parametrize("checkpoint", ["final", "checkpoint-20"])
def test_qat_export_route_passes_the_runs_trained_scheme(tmp_path, monkeypatch, checkpoint):
    run_dir = _run(tmp_path, "qat_run", qat_scheme = "int8-int4", qat_distill = 0.5)
    loaded = run_dir if checkpoint == "final" else run_dir / checkpoint
    backend = _Backend(loaded)

    response = _post_merged(monkeypatch, backend, compressed_method = "qat")

    assert response.status_code == 200, response.text
    (call,) = backend.calls
    assert call["compressed_method"] == "qat"
    assert call["qat_scheme"] == "int8-int4"
    assert call["qat_distill"] == 0.5
    # Exported only while the checkpoint whose run was looked up is still loaded.
    assert call["expected_checkpoint"] == str(loaded)


@pytest.mark.parametrize(
    ("stored", "sent"), [(0, False), (0.0, False), (None, None), ("0.25", 0.25)]
)
def test_qat_export_passes_distill_as_training_did(tmp_path, monkeypatch, stored, sent):
    run_dir = _run(tmp_path, "qat_run", qat_scheme = "int8-int4", qat_distill = stored)
    backend = _Backend(run_dir)

    response = _post_merged(monkeypatch, backend, compressed_method = "qat")

    assert response.status_code == 200, response.text
    sent_value = backend.calls[0]["qat_distill"]
    assert sent_value == sent and type(sent_value) is type(sent)


def test_qat_export_of_a_run_without_qat_is_refused(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, "plain_run", qat_scheme = None)
    backend = _Backend(run_dir)

    response = _post_merged(monkeypatch, backend, compressed_method = "qat")

    assert response.status_code == 400
    assert "not trained with QAT" in response.json()["detail"]
    assert backend.calls == []


def test_other_merged_exports_carry_no_qat_scheme(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, "qat_run", qat_scheme = "int4")
    backend = _Backend(run_dir)

    response = _post_merged(monkeypatch, backend, compressed_method = "torchao_int8")

    assert response.status_code == 200, response.text
    assert "qat_scheme" not in backend.calls[0]
    assert backend.calls[0]["expected_checkpoint"] is None


def test_checkpoint_listing_names_the_qat_scheme(tmp_path):
    run_dir = _run(tmp_path, "qat_run", qat_scheme = "int4")
    assert checkpoints.qat_training_run(str(run_dir / "checkpoint-20")) == ("int4", None)
    assert checkpoints.qat_training_run(str(tmp_path / "elsewhere")) is None


def test_export_run_loads_16bit_and_makes_the_qat_export_last(monkeypatch):
    seen = {"loads": [], "exports": []}

    async def load(request, subject, allow_ambient):
        seen["loads"].append(request)

    async def merged(body, subject, allow_ambient):
        seen["exports"].append(body.compressed_method)
        return types.SimpleNamespace(details = None)

    async def gguf(body, subject, allow_ambient):
        seen["exports"].append("gguf")
        return types.SimpleNamespace(details = None)

    async def lora(body, subject, allow_ambient):
        seen["exports"].append("lora")
        return types.SimpleNamespace(details = None)

    async def cleanup(subject):
        pass

    backend = types.SimpleNamespace(
        start_run = lambda op_id, steps, summary: seen.setdefault(
            "run", {"outputs": [], "steps_done": 0, "summary": summary}
        ),
        get_last_op = lambda: None,
    )
    monkeypatch.setattr(export_routes, "get_export_backend", lambda: backend)
    monkeypatch.setattr(export_routes, "load_checkpoint", load)
    monkeypatch.setattr(export_routes, "export_merged_model", merged)
    monkeypatch.setattr(export_routes, "export_gguf", gguf)
    monkeypatch.setattr(export_routes, "export_lora_adapter", lora)
    monkeypatch.setattr(export_routes, "cleanup_export_memory", cleanup)
    request = ExportRunRequest(
        op_id = "op",
        load = {"checkpoint_path": "/runs/qat_run"},
        merged = [
            {"save_directory": "out", "compressed_method": "qat"},
            {"save_directory": "out"},
        ],
        gguf = {"save_directory": "out-gguf"},
        lora = {"save_directory": "out-lora"},
        summary = {"outputLabels": ["QAT", "16-bit", "GGUF", "LoRA"]},
    )

    run, failure = asyncio.run(export_routes._drive_export_run(request, "alice", True))

    assert failure is None and run["phase"] == "success"
    # The QAT export rounds the base in place, so it runs after GGUF and adapter exports too.
    assert seen["exports"] == [None, "gguf", "lora", "qat"]
    # The page labels outputs by position, so the labels follow the new order.
    assert run["summary"]["outputLabels"] == ["16-bit", "GGUF", "LoRA", "QAT"]
    (load_request,) = seen["loads"]
    assert load_request.load_in_4bit is False
    assert "load_in_4bit" in load_request.model_fields_set


class _QatModel(_CASES._Model):
    def modules(self):
        return []

    def save_pretrained_torchao(
        self,
        save_directory,
        tokenizer = None,
        torchao_config = None,
        token = None,
    ):
        self.token = token
        self.merges.append(("torchao", getattr(self, "qat", None), torchao_config))
        output = Path(f"{save_directory}-torchao")
        output.mkdir(parents = True, exist_ok = True)
        (output / "model.safetensors").write_bytes(b"quantized")


def _qat_backend(monkeypatch, calls):
    backend = _CASES._non_mlx_backend(monkeypatch, "test_export_qat_backend", calls, {})
    backend.is_peft = True
    backend.current_model = model = _QatModel()
    module_globals = type(backend).export_merged_model.__globals__
    monkeypatch.setitem(module_globals, "_torchao_runtime_unavailable", lambda: False)
    monkeypatch.setitem(module_globals, "_torchao_too_old", lambda: None)

    applied = []

    def prepare(
        model,
        qat_scheme,
        lora_mode = None,
        lora_default = "base",
        lora_merged = None,
    ):
        applied.append((qat_scheme, lora_mode, lora_default, model._qat_distill))
        model.qat = qat_scheme
        return model

    def set_qat_distill(model, value):
        model._qat_distill = value

    models_pkg = types.ModuleType("unsloth.models")
    models_pkg.__path__ = []
    utils = types.ModuleType("unsloth.models._utils")
    utils._prepare_model_for_qat = prepare
    distill = types.ModuleType("unsloth.models._qat_distill")
    distill.set_qat_distill = set_qat_distill
    monkeypatch.setitem(sys.modules, "unsloth.models", models_pkg)
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", utils)
    monkeypatch.setitem(sys.modules, "unsloth.models._qat_distill", distill)
    return backend, model, applied


def test_backend_applies_qat_then_saves_with_the_qat_config(tmp_path, monkeypatch):
    calls: list = []
    backend, model, applied = _qat_backend(monkeypatch, calls)

    success, message, output_path = backend.export_merged_model(
        str(tmp_path / "export"),
        hf_token = "hf_base",
        compressed_method = "qat",
        qat_scheme = "int4",
        qat_distill = False,
    )

    assert success is True, message
    # get_peft_model's QAT defaults: qat_lora_mode unset, "auto" default.
    assert applied == [("int4", None, "auto", False)]
    # No torchao_config: Core quantizes with the attached QAT config.
    assert model.merges == [("torchao", "int4", None)]
    # The caller's credential reaches the merge, which may fetch a gated base.
    assert model.token == "hf_base"
    assert output_path == str((tmp_path / "export-torchao").resolve())
    assert calls == []
    # The base is rounded in place now: a second QAT export needs a fresh load.
    again = backend.export_merged_model(
        str(tmp_path / "again"), compressed_method = "qat", qat_scheme = "int4"
    )
    assert again[0] is False


def test_qat_hub_upload_replaces_stale_remote_weights(monkeypatch):
    calls: list = []
    backend, _model, _applied = _qat_backend(monkeypatch, calls)
    api = sys.modules[type(backend).__module__].HfApi
    uploads = []
    real_upload = api.upload_folder

    def record(self, **kwargs):
        uploads.append(kwargs)
        return real_upload(self, **kwargs)

    monkeypatch.setattr(api, "upload_folder", record)

    success, message, _ = backend.export_merged_model(
        "",
        push_to_hub = True,
        repo_id = "model",
        hf_token = "hf_fake",
        compressed_method = "qat",
        qat_scheme = "int4",
    )

    assert success is True, message
    (upload,) = uploads
    # The QAT folder holds pytorch_model.bin; old safetensors weights in the repo would shadow it.
    assert "model.safetensors" in upload["delete_patterns"]


def test_qat_export_is_refused_with_reap_before_any_work():
    from pydantic import ValidationError
    from models.export import ExportMergedModelRequest

    reap = {"sparsity": 0.25}
    with pytest.raises(ValidationError, match = "REAP"):
        ExportMergedModelRequest(save_directory = "out", compressed_method = "qat", reap = reap)
    with pytest.raises(ValidationError, match = "REAP"):
        ExportRunRequest(
            op_id = "op",
            load = {"checkpoint_path": "/runs/qat_run"},
            merged = [{"save_directory": "out", "compressed_method": "qat"}],
            gguf = {"save_directory": "out-gguf", "reap": reap},
        )
    # REAP alone, and QAT alone, stay valid.
    ExportMergedModelRequest(save_directory = "out", reap = reap)
    ExportMergedModelRequest(save_directory = "out", compressed_method = "qat")
