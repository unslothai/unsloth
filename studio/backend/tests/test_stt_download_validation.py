# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A custom Transformers repo must pass a metadata-only Whisper check before the download starts."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

import core.inference.stt_ggml_sidecar as ggml_module  # noqa: E402
import core.inference.stt_sidecar as stt_module  # noqa: E402
import routes.inference as ri  # noqa: E402
from core.inference.stt_sidecar import SttModelCompatibilityError  # noqa: E402
from models.inference import SttLoadRequest  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


def test_custom_non_whisper_repo_is_rejected_before_download(monkeypatch):
    started: list = []
    validated: list = []

    def fake_validate(model, hf_token = None):
        validated.append(model)
        raise SttModelCompatibilityError(
            f"STT model '{model}' is not a compatible Transformers Whisper model."
        )

    def fake_download(model, hf_token = None):
        started.append(model)

    monkeypatch.setattr(stt_module, "validate_remote_model", fake_validate)
    monkeypatch.setattr(stt_module, "start_model_download", fake_download)

    with pytest.raises(HTTPException) as excinfo:
        _run(
            ri.stt_download(
                SttLoadRequest(model = "owner/chat-model", engine = "transformers"),
                current_subject = "tester",
                hf_token = None,
            )
        )

    assert excinfo.value.status_code == 422
    assert validated == ["owner/chat-model"]
    assert started == []


def test_validated_transformers_repo_downloads(monkeypatch):
    started: list = []
    revision = "a" * 40

    monkeypatch.setattr(
        stt_module,
        "validate_remote_model",
        lambda model, hf_token = None: {"model": model, "revision": revision},
    )
    monkeypatch.setattr(
        stt_module,
        "start_model_download",
        lambda model, hf_token = None, revision = None: started.append((model, revision)),
    )
    monkeypatch.setattr(stt_module, "download_status", lambda: {"downloading": True})

    resp = _run(
        ri.stt_download(
            SttLoadRequest(model = "owner/real-whisper", engine = "transformers"),
            current_subject = "tester",
            hf_token = None,
        )
    )

    assert resp.status_code == 200
    assert started == [("owner/real-whisper", revision)]


def test_gguf_engine_skips_the_transformers_repo_check(monkeypatch):
    started: list = []

    def fail_if_called(model, hf_token = None):
        raise AssertionError("GGUF downloads must not run the Transformers repo check")

    monkeypatch.setattr(ggml_module, "is_available", lambda: True)
    monkeypatch.setattr(stt_module, "validate_remote_model", fail_if_called)
    monkeypatch.setattr(
        ggml_module, "start_model_download", lambda model, hf_token = None: started.append(model)
    )
    monkeypatch.setattr(ggml_module, "download_status", lambda: {"downloading": True})

    resp = _run(
        ri.stt_download(
            SttLoadRequest(model = "small", engine = "gguf"),
            current_subject = "tester",
            hf_token = None,
        )
    )

    assert resp.status_code == 200
    assert started == ["small"]


def test_resolve_serving_stt_engine_falls_back_when_whisper_server_absent(monkeypatch):
    monkeypatch.setattr(ggml_module, "is_available", lambda: False)
    assert ri._resolve_serving_stt_engine("gguf") == "transformers"
    monkeypatch.setattr(ggml_module, "is_available", lambda: True)
    assert ri._resolve_serving_stt_engine("gguf") == "gguf"
    monkeypatch.setattr(ggml_module, "is_available", lambda: False)
    assert ri._resolve_serving_stt_engine("transformers") == "transformers"


@pytest.mark.parametrize("whisper_cpp_runs", [False, True])
def test_a_transcription_logs_when_transformers_replaces_whisper_cpp(monkeypatch, whisper_cpp_runs):
    warned: list[str] = []
    monkeypatch.setattr(ri.logger, "warning", lambda message, *args: warned.append(message % args))
    binary = "whisper-server" if whisper_cpp_runs else None
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: binary)
    monkeypatch.setattr(ggml_module, "slim_runtime_intact", lambda binary: True)
    served: list[str] = []

    class Sidecar:
        loaded_model = None

        def transcribe(self, *args, **kwargs):
            return {"text": "hello"}

    monkeypatch.setattr(ri, "_stt_sidecar_for", lambda engine: served.append(engine) or Sidecar())
    monkeypatch.setattr(ri, "_stt_lifecycle", lambda: (lambda *a, **k: None, None))

    result = asyncio.run(
        ri._transcribe_audio_result(b"audio", "small", None, fast = False, engine = "gguf")
    )

    assert result == {"text": "hello"}
    if whisper_cpp_runs:
        assert (served, warned) == (["gguf"], [])
    else:
        assert served == ["transformers"]
        assert len(warned) == 1
        assert "not_installed" in warned[0] and "Transformers instead" in warned[0]


@pytest.mark.parametrize(
    "reason, folder, shown",
    [
        ("not_installed", Path("whisper.cpp"), "pending"),
        ("not_installed", None, "not_installed"),
        ("incomplete", Path("whisper.cpp"), "incomplete"),
        (None, Path("whisper.cpp"), None),
    ],
)
def test_settings_promises_an_install_only_when_studio_will_do_it(
    monkeypatch, reason, folder, shown
):
    from utils import whisper_cpp_update

    monkeypatch.setattr(ggml_module, "unavailable_reason", lambda: reason)
    monkeypatch.setattr(whisper_cpp_update, "first_install_dir", lambda: folder)
    assert ri._whisper_cpp_problem() == shown


def test_unavailable_reason_names_what_is_wrong(monkeypatch):
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: None)
    assert ggml_module.unavailable_reason() == "not_installed"
    monkeypatch.setattr(ggml_module, "find_whisper_server_binary", lambda: "whisper-server")
    monkeypatch.setattr(ggml_module, "slim_runtime_intact", lambda binary: False)
    assert ggml_module.unavailable_reason() == "incomplete"
    monkeypatch.setattr(ggml_module, "slim_runtime_intact", lambda binary: True)
    monkeypatch.setattr(ggml_module, "runtime_inference_failure", lambda: "crashed")
    assert ggml_module.unavailable_reason() == "failed"
    monkeypatch.setattr(ggml_module, "runtime_inference_failure", lambda: None)
    assert ggml_module.unavailable_reason() is None


def test_gguf_download_falls_back_to_transformers_when_server_absent(monkeypatch):
    """Without whisper-server, the default downloads via Transformers, not a GGUF dead end."""
    gguf_started: list = []
    tf_started: list = []

    monkeypatch.setattr(ggml_module, "is_available", lambda: False)
    monkeypatch.setattr(
        stt_module, "validate_remote_model", lambda model, hf_token = None: {"model": model}
    )
    monkeypatch.setattr(
        stt_module,
        "start_model_download",
        lambda model, hf_token = None, revision = None: tf_started.append(model),
    )
    monkeypatch.setattr(stt_module, "download_status", lambda: {"downloading": True})
    monkeypatch.setattr(
        ggml_module,
        "start_model_download",
        lambda model, hf_token = None: gguf_started.append(model),
    )

    resp = _run(
        ri.stt_download(
            SttLoadRequest(model = "small", engine = "gguf"),
            current_subject = "tester",
            hf_token = None,
        )
    )

    assert resp.status_code == 200
    assert tf_started == ["small"]
    assert gguf_started == []


@pytest.fixture
def no_torch(monkeypatch):
    from core.inference import torch_free
    for module in (torch_free, stt_module):
        monkeypatch.setattr(module, "torch_absent", lambda: True)


@pytest.mark.parametrize("whisper_cpp_runs", [True, False])
def test_without_torch_speech_to_text_defaults_to_whisper_cpp(
    no_torch, monkeypatch, whisper_cpp_runs
):
    monkeypatch.setattr(ggml_module, "is_available", lambda: whisper_cpp_runs)
    for model in (None, "small", "openai/whisper-tiny"):
        # Nothing is on disk: with PyTorch this answers Transformers.
        assert ri._resolve_serving_stt_engine(ri._default_stt_engine(model)) == "gguf"
    # No GGML build of it: Transformers runs an MLX one on a Mac and names PyTorch elsewhere.
    assert ri._default_stt_engine("owner/whisper-finetune") == "transformers"


def test_without_torch_a_transformers_pick_is_refused_with_the_upgrade(no_torch, monkeypatch):
    from core.inference import stt_mlx

    monkeypatch.setattr(stt_mlx, "mlx_stt_available", lambda: False)
    monkeypatch.setattr(stt_module, "start_model_download", lambda *a, **k: pytest.fail("started"))
    monkeypatch.setattr(stt_module, "validate_remote_model", lambda *a, **k: pytest.fail("asked"))
    for model in ("small", "owner/whisper-finetune"):
        request = SttLoadRequest(model = model, engine = "transformers")
        with pytest.raises(ri.HTTPException) as refused:
            _run(ri.stt_download(request, current_subject = "tester", hf_token = None))
        assert refused.value.status_code == 400
        assert "needs PyTorch, which this install does not have" in refused.value.detail
        assert "Upgrade to the full install" in refused.value.detail


def test_without_torch_a_transformers_load_is_a_400(no_torch, monkeypatch):
    http = SimpleNamespace(is_disconnected = None)

    async def connected():
        return False

    http.is_disconnected = connected
    request = SttLoadRequest(model = "small", engine = "transformers")
    with pytest.raises(ri.HTTPException) as refused:
        _run(ri.stt_load(request, http, current_subject = "tester"))
    assert refused.value.status_code == 400
    assert "needs PyTorch, which this install does not have" in refused.value.detail
