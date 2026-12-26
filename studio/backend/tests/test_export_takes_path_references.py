# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With an API key /api/train/status names a run's folder as ``ref:...``: every export route takes that name."""

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.models as model_routes
from auth.authentication import get_current_subject
from hub.utils.host_paths import cache_reference
from models.export import ExportGGUFRequest, ExportMergedModelRequest

from .test_export_decision_routes import _clef, _client


@pytest.fixture
def run_folder(tmp_path):
    return _clef(tmp_path / "outputs" / "my-run")


def _backend(folder, loads = True):
    backend = MagicMock()
    backend.load_checkpoint.return_value = (
        loads,
        f"{'Loaded' if loads else 'No model in'} {folder}",
    )
    backend.export_gguf.return_value = (True, "Saved", None)
    backend.start_run.return_value = {"id": "op", "steps_done": 0, "steps_total": 1, "outputs": []}
    backend.cleanup_memory.return_value = True
    backend.get_last_op.return_value = None
    return backend


@pytest.mark.parametrize("loads", [True, False])
def test_load_checkpoint_opens_the_folder_and_answers_with_the_reference(
    monkeypatch, run_folder, loads
):
    backend, reference = _backend(run_folder, loads), cache_reference(run_folder)
    response = _client(monkeypatch, backend).post(
        "/api/export/load-checkpoint", json = {"checkpoint_path": reference}
    )
    assert response.status_code == (200 if loads else 400), response.text
    assert backend.load_checkpoint.call_args.kwargs["checkpoint_path"] == str(run_folder)
    assert reference in response.text and "my-run" not in response.text


def test_a_run_loads_the_folder_and_ties_its_exports_to_it(monkeypatch, run_folder):
    backend = _backend(run_folder)
    response = _client(monkeypatch, backend).post(
        "/api/export/run",
        json = {
            "op_id": "op",
            "load": {"checkpoint_path": cache_reference(run_folder)},
            "gguf": {"save_directory": "out"},
        },
    )
    assert response.status_code == 200, response.text
    assert backend.load_checkpoint.call_args.kwargs["checkpoint_path"] == str(run_folder)
    assert backend.export_gguf.call_args.kwargs["expected_checkpoint"] == str(run_folder)


def test_a_failed_run_names_the_reference(monkeypatch, run_folder):
    backend, reference = _backend(run_folder, loads = False), cache_reference(run_folder)
    run = backend.start_run.return_value
    response = _client(monkeypatch, backend).post(
        "/api/export/run",
        json = {
            "op_id": "op",
            "load": {"checkpoint_path": reference},
            "gguf": {"save_directory": "out"},
        },
    )
    assert response.status_code == 400
    for text in (response.text, run["error"]):
        assert reference in text and "my-run" not in text


def test_the_pages_that_look_at_a_checkpoint_take_it_too(monkeypatch, run_folder):
    client, reference = _client(monkeypatch), cache_reference(run_folder)
    info = client.get("/api/export/decision-info", params = {"checkpoint_path": reference})
    assert info.status_code == 200 and info.json()["decision"]["layout"] == "clef"
    assert info.json()["checkpoint_path"] == reference and "my-run" not in info.text
    seen = []

    def moe_export_info(model, token, local, **_kwargs):
        seen.append((model, local))
        return {"num_experts": 8}

    monkeypatch.setattr("core.export.reap.moe_export_info", moe_export_info)
    moe = client.get("/api/export/moe-info", params = {"model": reference})
    assert moe.status_code == 200 and seen == [(str(run_folder), True)]
    assert moe.json()["model"] == reference and moe.json()["num_experts"] == 8


@pytest.mark.parametrize("body", [ExportMergedModelRequest, ExportGGUFRequest])
def test_two_calls_can_be_tied_by_the_reference(run_folder, body):
    request = body(save_directory = "out", expected_checkpoint = cache_reference(run_folder))
    assert request.expected_checkpoint == str(run_folder)
    assert body(save_directory = "out").expected_checkpoint is None


@pytest.mark.parametrize("name", ["ref:" + "0" * 32, "unsloth/Qwen3-0.6B", "outputs/my-run"])
def test_any_other_name_arrives_as_written(monkeypatch, tmp_path, name):
    backend = _backend(tmp_path)
    _client(monkeypatch, backend).post(
        "/api/export/load-checkpoint", json = {"checkpoint_path": name}
    )
    assert backend.load_checkpoint.call_args.kwargs["checkpoint_path"] == name


@pytest.mark.parametrize("kind", ["merged", "base", "gguf", "lora"])
def test_a_failed_export_of_a_tied_checkpoint_names_the_reference(monkeypatch, run_folder, kind):
    backend, reference = _backend(run_folder), cache_reference(run_folder)
    method = {
        "merged": "export_merged_model",
        "base": "export_base_model",
        "gguf": "export_gguf",
        "lora": "export_lora_adapter",
    }[kind]
    getattr(backend, method).return_value = (False, f"No tokenizer in {run_folder}", None)
    response = _client(monkeypatch, backend).post(
        f"/api/export/export/{kind}",
        json = {"save_directory": "out", "expected_checkpoint": reference},
    )
    assert response.status_code == 400, response.text
    assert getattr(backend, method).call_args.kwargs["expected_checkpoint"] == str(run_folder)
    assert reference in response.text and "my-run" not in response.text


@pytest.mark.parametrize("sizable", [True, False])
def test_the_size_estimate_takes_it_too(monkeypatch, run_folder, sizable):
    sized = []

    def estimate(model, _token):
        sized.append(model)
        return 200, 100, "safetensors"

    monkeypatch.setattr(model_routes, "_is_sizable_local_path", lambda _path: sizable)
    monkeypatch.setattr(model_routes, "_export_size_cached", estimate)
    app = FastAPI()
    app.include_router(model_routes.router, prefix = "/api/models")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    reference = cache_reference(run_folder)
    response = TestClient(app).get("/api/models/export-size", params = {"model": reference})
    assert response.status_code == 200, response.text
    assert sized == ([str(run_folder)] if sizable else [])
    assert response.json()["model"] == reference
    assert response.json()["fp16_bytes"] == (200 if sizable else None)


def test_the_q4nx_conversion_takes_it_for_the_gguf_and_the_base_model(monkeypatch, run_folder):
    from core.export import q4nx
    from utils import q4nx_export_gate

    gguf = run_folder / "model.gguf"
    gguf.write_bytes(b"GGUF")
    seen = []

    def convert(source, base_model, _out, token):
        seen.append((str(source), base_model))
        raise ValueError(f"Cannot read {source}")

    monkeypatch.setattr(q4nx_export_gate, "q4nx_export_allowed", lambda: True)
    monkeypatch.setattr(q4nx, "require_converter_deps", lambda: None)
    monkeypatch.setattr(q4nx, "convert_existing_gguf", convert)
    response = _client(monkeypatch).post(
        "/api/export/convert/q4nx",
        json = {
            "save_directory": "out",
            "gguf_path": cache_reference(gguf),
            "base_model": cache_reference(run_folder),
        },
    )
    assert seen == [(str(gguf), str(run_folder))]
    assert response.status_code == 400
    assert cache_reference(gguf) in response.text and "my-run" not in response.text
