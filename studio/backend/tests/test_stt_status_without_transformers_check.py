# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Audio page asks /audio/stt/status without the Transformers check, which imports torch and transformers."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.inference as inf
from auth.authentication import get_current_subject
from core.inference import stt_sidecar

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_ROUTE = "/api/inference/audio/stt/status"

_FIRST_READ = r"""
import sys
from fastapi import FastAPI
from fastapi.testclient import TestClient
import routes.inference as inf
from auth.authentication import get_current_subject

app = FastAPI()
app.include_router(inf.studio_router, prefix = "/api/inference")
app.dependency_overrides[get_current_subject] = lambda: "admin"
client = TestClient(app)
for query in ("", "&model=owner/whisper-custom"):
    answer = client.get("/api/inference/audio/stt/status?check_transformers=false" + query)
    assert answer.status_code == 200, answer.text
    assert answer.json()["transformers"]["available"] is None
for name in ("torch", "transformers", "av"):
    assert name not in sys.modules, name + " was imported"
print("STAYS_LIGHT")
"""


def test_a_read_without_the_check_imports_no_ml_library(tmp_path):
    env = {
        **os.environ,
        "UNSLOTH_HOME": str(tmp_path / "unsloth"),
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "unsloth" / "studio"),
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "hf" / "hub"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg"),
        "HF_HUB_OFFLINE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", _FIRST_READ],
        cwd = _BACKEND_DIR,
        env = env,
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr[-5000:]}"
    assert "STAYS_LIGHT" in result.stdout


@pytest.mark.parametrize("works", [True, False])
@pytest.mark.parametrize("model", [None, "small", "owner/whisper-custom"])
def test_only_the_flag_leaves_the_check_out(monkeypatch, works, model):
    asked = []
    monkeypatch.setattr(
        stt_sidecar, "is_available", lambda model = None: asked.append(model) or works
    )
    monkeypatch.setattr(
        stt_sidecar, "is_model_downloaded", lambda model: model in ("tiny", "owner/whisper-custom")
    )
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "admin"
    client = TestClient(app)
    params = {"model": model} if model else {}

    full = client.get(_ROUTE, params = params)
    assert asked == [model]
    assert full.json()["available"] is works
    assert full.json()["transformers"]["available"] is works
    assert client.get(_ROUTE, params = {**params, "check_transformers": "true"}).text == full.text
    assert asked == [model, model]

    light = client.get(_ROUTE, params = {**params, "check_transformers": "false"}).json()
    assert asked == [model, model]
    expected = full.json()
    expected["available"] = expected["transformers"]["available"] = None
    assert light == expected


def test_resident_only_reports_what_is_held_without_looking_at_the_disk(monkeypatch):
    from core.inference import stt_audiocpp_sidecar, stt_ggml_sidecar, stt_mtmd_sidecar

    held = {
        stt_sidecar: ("get_stt_sidecar", "small", "cuda", False),
        stt_mtmd_sidecar: ("get_mtmd_stt_sidecar", None, None, True),
        stt_ggml_sidecar: ("get_ggml_stt_sidecar", None, None, False),
        stt_audiocpp_sidecar: ("get_audio_cpp_stt_sidecar", "parakeet", "audio.cpp", False),
    }
    for module, (getter, model, device, loading) in held.items():
        fake = SimpleNamespace(
            loaded_model = model,
            loaded_variant = None,
            device = device,
            yielded_gpu = False,
            keep_alive_seconds = 60,
            is_loading = lambda loading = loading: loading,
        )
        monkeypatch.setattr(module, getter, lambda fake = fake: fake)
    app = FastAPI()
    app.include_router(inf.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "admin"
    client = TestClient(app)
    full = client.get(_ROUTE, params = {"check_transformers": "false"}).json()

    def no_disk(*_args, **_kwargs):
        raise AssertionError("looked at the disk")

    for module in held:
        monkeypatch.setattr(module, "is_model_downloaded", no_disk, raising = False)
    monkeypatch.setattr(stt_audiocpp_sidecar, "downloaded_model_ids", no_disk)
    monkeypatch.setattr(inf, "_audio_cpp_runtime_status", no_disk)
    light = client.get(
        _ROUTE, params = {"check_transformers": "false", "resident_only": "true"}
    ).json()
    fields = ("loaded_model", "loading", "device")
    assert {k: light[k] for k in fields} == {k: full[k] for k in fields}
    for engine in ("transformers", "mtmd", "gguf", "audiocpp"):
        assert light[engine] == {k: full[engine][k] for k in fields}
