# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Audio page asks /audio/stt/status without the Transformers check, which imports torch and transformers."""

import os
import subprocess
import sys
from pathlib import Path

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
    # Nothing but the unchecked value differs: downloads, residency and the other engines are the same.
    expected = full.json()
    expected["available"] = expected["transformers"]["available"] = None
    assert light == expected
