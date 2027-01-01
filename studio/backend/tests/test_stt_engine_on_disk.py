# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Audio page downloads Whisper for whisper.cpp by default."""

from __future__ import annotations

import base64

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import routes.inference as routes_module
from auth.authentication import get_current_subject
from core.inference import stt_ggml_sidecar, stt_sidecar
from utils.api_errors import install_api_error_handlers


class _Studio:
    def __init__(self):
        self.whisper_cpp: set[str] = set()
        self.transformers: set[str] = set()
        self.problem = None
        self.runs: list[tuple] = []
        self.downloads: list[tuple] = []


@pytest.fixture()
def studio(monkeypatch, tmp_path):
    state = _Studio()
    # Only the disk, the runtimes and the two inference calls are faked; routes and sidecars are real.
    monkeypatch.setattr(stt_ggml_sidecar, "unavailable_reason", lambda: state.problem)
    monkeypatch.setattr(stt_ggml_sidecar, "ensure_engine_available", lambda: "whisper-server")
    monkeypatch.setattr(
        stt_ggml_sidecar,
        "_cached_model_path",
        lambda size, **kwargs: f"/{size}.bin" if size in state.whisper_cpp else None,
    )
    monkeypatch.setattr(
        stt_ggml_sidecar, "_decode_audio_bounded", lambda audio, cancel = None: b"\1\0"
    )
    monkeypatch.setattr(stt_ggml_sidecar, "_pcm_to_wav_bytes", lambda decoded: b"wav")
    monkeypatch.setattr(stt_ggml_sidecar, "_known_whisper_languages", lambda: None)
    monkeypatch.setattr(
        stt_sidecar,
        "_find_complete_cached_snapshot",
        lambda model: tmp_path
        if stt_sidecar.resolve_model_id(model) in state.transformers
        else None,
    )
    monkeypatch.setattr(stt_sidecar, "ensure_stt_available", lambda **kwargs: None)

    ggml = stt_ggml_sidecar.GgmlSttSidecar()
    monkeypatch.setattr(type(ggml), "loaded_model", property(lambda self: self._model_id))

    def ggml_load(
        model = None,
        request_cancel_event = None,
        device = None,
    ):
        size = stt_ggml_sidecar.resolve_ggml_model_id(model)
        ggml._ensure_model_downloaded(size)
        ggml._model_id = size

    def ggml_infer(
        wav,
        lang,
        fast,
        cancel_event = None,
        timestamps = False,
        **kwargs,
    ):
        state.runs.append(("gguf", ggml._model_id, bool(kwargs.get("translate"))))
        return {"text": "from whisper.cpp"}

    monkeypatch.setattr(ggml, "load", ggml_load)
    monkeypatch.setattr(ggml, "_post_inference", ggml_infer)
    monkeypatch.setattr(ggml, "unload", lambda **kwargs: None)
    monkeypatch.setattr(stt_ggml_sidecar, "get_ggml_stt_sidecar", lambda: ggml)

    whisper = stt_sidecar.WhisperSttSidecar()

    def whisper_transcribe(
        audio,
        model = None,
        language = None,
        fast = False,
        cancel_event = None,
        *,
        task = "transcribe",
    ):
        size = stt_sidecar.resolve_model_id(model)
        state.runs.append(("transformers", size, task == "translate"))
        return {"text": "from Transformers", "language": language, "duration": 1.0, "model": size}

    monkeypatch.setattr(
        whisper,
        "load",
        lambda model = None, **kwargs: whisper._ensure_model_downloaded(model),
    )
    monkeypatch.setattr(whisper, "transcribe", whisper_transcribe)
    monkeypatch.setattr(stt_sidecar, "get_stt_sidecar", lambda: whisper)

    for module in (stt_ggml_sidecar, stt_sidecar):
        monkeypatch.setattr(
            module, "start_model_download", lambda *args, **kwargs: state.downloads.append(args)
        )

    app = FastAPI()
    install_api_error_handlers(app)
    app.include_router(routes_module.router, prefix = "/v1")
    app.include_router(routes_module.studio_router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    state.client = TestClient(app)
    state.ggml = ggml
    return state


def _v1(
    studio,
    route = "transcriptions",
    **data,
):
    return studio.client.post(
        f"/v1/audio/{route}", files = {"file": ("clip.wav", b"RIFF", "audio/wav")}, data = data
    )


NAMES = [
    None,
    "whisper-1",
    "small",
    "whisper-small",
    "openai/whisper-small",
    "unsloth/whisper-small",
    "unslothai/whisper-small-GGUF",
]


@pytest.mark.parametrize("name", NAMES)
def test_v1_transcriptions_runs_the_copy_the_page_downloaded(studio, name):
    studio.whisper_cpp = {"small"}
    response = _v1(studio, **({"model": name} if name else {}))
    assert response.status_code == 200, response.text
    assert response.json() == {"text": "from whisper.cpp"}
    assert studio.runs == [("gguf", "small", False)]
    assert studio.downloads == []


def test_v1_translations_run_on_whisper_cpp_and_ask_it_for_english(studio):
    studio.whisper_cpp = {"small"}
    response = _v1(studio, "translations", response_format = "verbose_json")
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "from whisper.cpp"
    assert response.json()["language"] == "english"
    assert studio.runs == [("gguf", "small", True)]


@pytest.mark.parametrize("route", ["json", "raw", "stream"])
def test_the_studio_routes_without_an_engine_do_the_same(studio, route):
    studio.whisper_cpp = {"small"}
    base = "/api/inference/audio/transcribe"
    if route == "json":
        body = {"audio": base64.b64encode(b"RIFF").decode(), "model": "small"}
        response = studio.client.post(base, json = body)
    else:
        params = {"model": "small", **({"stream": "true"} if route == "stream" else {})}
        response = studio.client.post(f"{base}/raw", params = params, content = b"RIFF")
    assert response.status_code == 200, response.text
    assert "from whisper.cpp" in response.text
    assert studio.runs == [("gguf", "small", False)]


def test_a_load_without_an_engine_warms_the_copy_on_the_disk(studio):
    studio.whisper_cpp = {"small"}
    response = studio.client.post("/api/inference/audio/stt/load", json = {"model": "small"})
    assert response.status_code == 200, response.text
    assert response.json()["loaded_model"] == "small"
    assert studio.ggml.loaded_model == "small"


def test_a_copy_in_both_keeps_transformers_unless_whisper_cpp_already_runs_it(studio):
    studio.whisper_cpp = studio.transformers = {"small", "tiny"}
    assert _v1(studio).json() == {"text": "from Transformers"}
    studio.ggml._model_id = "tiny"
    assert _v1(studio).json() == {"text": "from Transformers"}
    studio.ggml._model_id = "small"
    assert _v1(studio).json() == {"text": "from whisper.cpp"}


def test_a_transformers_copy_that_cannot_run_does_not_win(studio, monkeypatch):
    studio.whisper_cpp = studio.transformers = {"small"}
    monkeypatch.setattr(stt_sidecar, "is_available", lambda model = None: False)
    assert _v1(studio).json() == {"text": "from whisper.cpp"}


def test_a_named_engine_always_wins(studio):
    studio.whisper_cpp = {"small"}
    response = studio.client.post(
        "/api/inference/audio/transcribe/raw",
        params = {"model": "small", "engine": "transformers"},
        content = b"RIFF",
    )
    assert response.status_code == 409
    assert response.json()["detail"] == "STT model 'small' is not downloaded yet."
    studio.transformers = {"small"}
    response = studio.client.post(
        "/api/inference/audio/transcribe/raw",
        params = {"model": "small", "engine": "gguf"},
        content = b"RIFF",
    )
    assert response.json()["text"] == "from whisper.cpp"


@pytest.mark.parametrize("problem", ["not_installed", "incomplete", "failed"])
def test_a_whisper_cpp_that_cannot_run_keeps_the_old_answer(studio, problem):
    studio.whisper_cpp = {"small"}
    studio.problem = problem
    response = _v1(studio)
    assert response.status_code == 409
    assert "STT model 'small' is not downloaded yet." in response.text
    studio.transformers = {"small"}
    assert _v1(studio).json() == {"text": "from Transformers"}
    assert studio.downloads == []


def test_a_model_no_engine_holds_still_says_not_downloaded(studio):
    studio.whisper_cpp = {"tiny"}
    response = _v1(studio, model = "small")
    assert response.status_code == 409
    assert "STT model 'small' is not downloaded yet." in response.text
    assert studio.runs == [] and studio.downloads == []


def test_names_of_other_models_are_not_taken_for_a_whisper_size():
    for name in ("owner/whisper-small", "openai/whisper-small.en", "whisper-large-v2", "whisper-"):
        with pytest.raises(stt_sidecar.SttModelIdError):
            stt_ggml_sidecar.resolve_ggml_model_id(name)
    assert not stt_ggml_sidecar.is_model_downloaded("owner/whisper-small")


def test_status_names_a_whisper_cpp_copy_by_the_id_it_was_asked_for(studio):
    studio.whisper_cpp = {"small"}
    status = studio.client.get(
        "/api/inference/audio/stt/status", params = {"model": "unsloth/whisper-small"}
    ).json()
    assert status["gguf"]["downloaded_models"] == ["small", "unsloth/whisper-small"]


def test_whisper_cpp_is_asked_to_translate_only_for_a_translation(monkeypatch):
    sent = []

    class _Connection:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body, headers):
            sent.append(body)
            raise ConnectionError

        def close(self):
            pass

    monkeypatch.setattr(stt_ggml_sidecar.http.client, "HTTPConnection", _Connection)
    monkeypatch.setattr(stt_ggml_sidecar, "note_runtime_inference_failure", lambda reason: None)
    sidecar = stt_ggml_sidecar.GgmlSttSidecar()
    for kwargs in ({}, {"translate": True}):
        with pytest.raises(stt_ggml_sidecar.SttEngineUnavailableError):
            sidecar._post_inference(b"wav", None, False, **kwargs)
    field = b'name="translate"\r\n\r\ntrue\r\n'
    assert [field in body for body in sent] == [False, True]


def test_whisper_cpp_waits_longer_for_a_longer_file(monkeypatch):
    waits = []

    class _Connection:
        def __init__(self, *args, timeout, **kwargs):
            waits.append(timeout)

        def request(self, *args, **kwargs):
            raise ConnectionError

        def close(self):
            pass

    monkeypatch.setattr(stt_ggml_sidecar.http.client, "HTTPConnection", _Connection)
    monkeypatch.setattr(stt_ggml_sidecar, "note_runtime_inference_failure", lambda reason: None)
    sidecar = stt_ggml_sidecar.GgmlSttSidecar()
    for duration in (None, 30.0, 20 * 60.0):
        with pytest.raises(stt_ggml_sidecar.SttEngineUnavailableError):
            sidecar._post_inference(b"wav", None, False, duration = duration)
    assert waits == [600.0, 600.0, 7200.0]
