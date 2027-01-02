# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dictation on the NPU: the real flm_host.py over a fake FastFlowLM, a shell script, so POSIX only."""

from __future__ import annotations

import io
import json
import sys
import threading
import time
import wave
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException

from core.inference import flm_host
from core.inference import npu_backend as nb
from core.inference import npu_context, stt_capabilities, stt_registry
from core.inference import stt_npu_sidecar as sns
from core.inference.stt_sidecar import (
    SttModelBusyError,
    SttModelNotDownloadedError,
    SttTranscriptionCancelledError,
)

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "shell-script flm stand-in")

CHAT, ASR = "qwen3-0.6b-FLM", "qwen3-asr-1.7b-FLM"
ASR_TAG = "qwen3-asr:1.7b"
_FAKE = Path(__file__).parent / "fixtures" / "fake_flm.py"


class _Installer:
    def installed_lemond(self, root):
        return Path(flm_host.__file__)

    def install(
        self,
        root,
        cancel = None,
    ):
        return Path(flm_host.__file__)


class _State:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def flag(self, name: str) -> None:
        (self.folder / name).touch()

    def clear(self, name: str) -> None:
        (self.folder / name).unlink()

    def rows(self, kind: str) -> list:
        path = self.folder / "requests.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return [row[kind] for row in map(json.loads, lines) if kind in row]


@pytest.fixture
def npu(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    (state / "installed.json").write_text(json.dumps(["qwen3:0.6b", "qwen3-asr:1.7b"]))
    monkeypatch.setenv("FAKE_FLM_RECORD", str(state))
    monkeypatch.setattr(nb, "_installer_module", lambda: _Installer())
    monkeypatch.setattr(nb, "_pinned_flm_version", lambda: "1.0.18")
    monkeypatch.setattr(
        nb, "detect_amd_npu", lambda: {"present": True, "supported": True, "family": "XDNA2"}
    )
    monkeypatch.setattr(nb.host_memory, "usable_host_ram_mib", lambda: 64 * 1024)
    monkeypatch.setattr(nb.npu_memory, "system_ram_gb", lambda: 64.0)
    backend = nb.LemonadeNpuBackend(root = tmp_path / "npu")
    monkeypatch.setattr(nb, "_backend", backend)

    flm = backend.root / "cache" / "bin" / "flm" / "npu" / "flm"
    flm.parent.mkdir(parents = True)
    flm.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{_FAKE}" "$@"\n')
    flm.chmod(0o755)
    url = "https://huggingface.co/FastFlowLM/Qwen3-ASR-1.7B-NPU2"
    entry = {"name": "Qwen3-ASR-1.7B-NPU2", "url": url, "files": ["model.q4nx"]}
    listing = {"model_path": "models", "models": {"qwen3-asr": {"1.7b": entry}}}
    (flm.parent / "model_list.json").write_text(json.dumps(listing))
    files = [{"path": "model.q4nx", "size": 4, "oid": "x"}]
    (flm.parent / "model_info.json").write_text(json.dumps({"qwen3-asr:1.7b": files}))
    weights = backend._flm_model_dir / "models" / "Qwen3-ASR-1.7B-NPU2" / "model.q4nx"
    weights.parent.mkdir(parents = True)
    weights.write_bytes(b"data")
    backend.weights = weights
    backend.fake = _State(state)
    backend.enable()
    yield backend
    (state / "release").touch()
    backend.shutdown()


def _wav(seconds: float = 1.0) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\0\0" * int(16000 * seconds))
    return out.getvalue()


def _chat(npu) -> httpx.Response:
    upstream = npu.upstream()
    return httpx.post(
        f"{upstream.base_url}/chat/completions",
        json = {"model": upstream.model, "messages": []},
        headers = {"Authorization": f"Bearer {upstream.api_key}"},
        timeout = 60,
        trust_env = False,
    )


def _wait_until(condition) -> None:
    for _ in range(400):
        if condition():
            return
        time.sleep(0.05)
    pytest.fail("the condition never held")


def test_dictation_runs_without_a_chat_model(npu):
    result = sns.NpuSttSidecar().transcribe(_wav(), language = "de-DE", prompt = "Vocabulary: Unsloth.")
    assert result == {
        "text": "Hello from the NPU.", "language": "en", "duration": 1.0, "model": sns.NPU_STT_MODEL,
    }  # fmt: skip
    (serve,) = npu.fake.rows("serve")
    assert serve[0] == "--port" and serve[-2:] == ["--asr", "qwen3-asr:1.7b"]
    assert npu.fake.rows("transcription") == [
        {"model": "qwen3-asr:1.7b", "language": "German", "prompt": "Vocabulary: Unsloth.",
         "response_format": "verbose_json"}
    ]  # fmt: skip
    assert npu.fake.rows("wav") == [True]
    assert not npu.is_loaded


def test_a_language_the_model_does_not_know_is_detected_instead(npu):
    sns.NpuSttSidecar().transcribe(_wav(), language = "uk-UA")
    assert npu.fake.rows("transcription")[0]["language"] is None


def test_loading_dictation_keeps_the_chat_model_its_context_and_its_settings(npu):
    npu.load(CHAT, 4096, "--pmode turbo")
    before = npu.resident()
    npu.load_speech(ASR_TAG)
    alone, beside = npu.fake.rows("serve")
    assert "--asr" not in alone and beside[beside.index("--asr") + 1] == "qwen3-asr:1.7b"
    without_ports = [[a for i, a in enumerate(s) if s[i - 1] != "--port"] for s in (alone, beside)]
    assert [a for a in without_ports[1] if a not in ("--asr", "qwen3-asr:1.7b")] == without_ports[0]
    assert beside[-4:] == ["--ctx-len", "4096", "--pmode", "turbo"]
    assert npu.resident() == before and _chat(npu).json() == {"model": "qwen3:0.6b"}

    npu.unload_speech("asr")
    assert "--asr" not in npu.fake.rows("serve")[-1]
    assert "asr" not in npu.loaded_speech() and npu.resident() == before
    assert _chat(npu).json() == {"model": "qwen3:0.6b"}


def test_dictation_stays_when_the_chat_model_is_loaded_reloaded_and_unloaded(npu):
    npu.load_speech(ASR_TAG)
    npu.load(CHAT, 4096)
    npu.load(CHAT, 8192)
    assert npu.loaded_speech()["asr"].id == ASR
    assert all("--asr" in serve for serve in npu.fake.rows("serve"))
    # A reload starts one server, not one for each step.
    assert len(npu.fake.rows("serve")) == 3
    npu.unload()
    assert npu.loaded_speech()["asr"].id == ASR and not npu.is_loaded
    assert npu.fake.rows("serve")[-1][0] == "--port"


def test_a_failed_dictation_load_brings_the_chat_model_back(npu):
    npu.load(CHAT, 4096)
    before = npu.resident()
    npu.fake.flag("asr_fails")
    with pytest.raises(nb.NpuError, match = "out of NPU memory") as failure:
        npu.load_speech(ASR_TAG)
    assert "could not be loaded again" not in str(failure.value)
    assert "asr" not in npu.loaded_speech() and npu.resident() == before
    assert _chat(npu).json() == {"model": "qwen3:0.6b"}


def test_losing_the_chat_model_is_said_out_loud(npu):
    npu.load(CHAT, 4096)
    npu.fake.flag("chat_fails")
    with pytest.raises(nb.NpuError, match = "could not be loaded again either"):
        npu.load_speech(ASR_TAG)
    assert not npu.is_loaded


def test_a_running_reply_is_never_cut_off(npu):
    npu.load(CHAT, 4096)
    npu.fake.flag("hold_chat")
    replies: list = []
    chat = threading.Thread(target = lambda: replies.append(_chat(npu)), daemon = True)
    chat.start()
    _wait_until(lambda: npu.fake.rows("chat"))
    with pytest.raises(SttModelBusyError, match = "answering a request"):
        sns.NpuSttSidecar().load()
    assert len(npu.fake.rows("serve")) == 1
    npu.fake.flag("release")
    chat.join(30)
    assert replies[0].status_code == 200


def test_cancelling_a_recording_frees_the_npu_at_once(npu):
    """FastFlowLM answers one request at a time, so an abandoned clip would hold the next chat."""
    npu.load(CHAT, 4096)
    npu.load_speech(ASR_TAG)
    npu.fake.flag("hold_asr")
    cancel, failures = threading.Event(), []

    def run():
        try:
            sns.NpuSttSidecar().transcribe(_wav(), cancel_event = cancel)
        except Exception as exc:  # noqa: BLE001 - asserted below
            failures.append(exc)

    worker = threading.Thread(target = run, daemon = True)
    worker.start()
    _wait_until(lambda: npu.fake.rows("transcription"))
    cancel.set()
    worker.join(30)
    assert isinstance(failures[0], SttTranscriptionCancelledError)
    _wait_until(lambda: npu.fake.rows("cancelled"))
    assert not (npu.fake.folder / "release").exists()


def test_a_dead_server_is_started_again_with_both_models(npu):
    npu.load(CHAT, 4096)
    npu.load_speech(ASR_TAG)
    import psutil

    host = psutil.Process(npu._server.pid)
    for child in host.children(recursive = True):
        child.kill()
    sidecar = sns.NpuSttSidecar()
    with pytest.raises(SttModelBusyError):
        sidecar.transcribe(_wav())
    assert sidecar.transcribe(_wav())["text"] == "Hello from the NPU."
    assert _chat(npu).json() == {"model": "qwen3:0.6b"}


def test_memory_is_checked_before_the_chat_model_is_restarted(npu, monkeypatch):
    npu.load(CHAT, 4096)
    monkeypatch.setattr(nb.host_memory, "usable_host_ram_mib", lambda: 3 * 1024)
    with pytest.raises(nb.NpuError, match = "beside the models the NPU already runs and only 3.0 GB"):
        npu.load_speech(ASR_TAG)
    monkeypatch.setattr(nb.host_memory, "usable_host_ram_mib", lambda: 64 * 1024)
    monkeypatch.setattr(nb.npu_memory, "npu_memory_window_gb", lambda *a: 5.0)
    with pytest.raises(nb.NpuError, match = "together they need"):
        npu.load_speech(ASR_TAG)
    assert len(npu.fake.rows("serve")) == 1 and npu.is_loaded


def test_auto_context_leaves_room_for_dictation(tmp_path, monkeypatch):
    config = {
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(npu_context, "_available_mib", lambda: 14 * 1024)
    monkeypatch.setattr(npu_context, "_npu_window_gb", lambda: None)
    model = nb.NpuModel("m", "m:1b", 4.0, True, ("chat",), 131072)
    files = nb.FlmModelFiles(folder = tmp_path, files = ())
    alone = npu_context.plan_context(model, files, None).fits
    assert npu_context.plan_context(model, files, None, 3.6).fits < alone


def test_the_model_downloads_through_the_dictation_route_state(npu, monkeypatch):
    npu.weights.unlink()
    assert sns.downloaded_model_ids() == []
    with pytest.raises(SttModelNotDownloadedError):
        sns.NpuSttSidecar().load()
    started: list[str] = []

    def download(model_id, cancel = None):
        started.append(model_id)
        yield {"event": "progress", "bytes_downloaded": 2, "bytes_total": 4, "percent": 50}
        npu.weights.write_bytes(b"data")

    monkeypatch.setattr(npu, "download", download)
    monkeypatch.setattr(sns, "_download_state", sns._NpuDownloadState())
    download_id = sns.start_model_download(sns.NPU_STT_MODEL)
    _wait_until(lambda: not sns.download_status()["downloading"])
    status = sns.download_status()
    assert started == [ASR] and status["error"] is None
    assert status["completed_download_ids"] == [download_id]
    assert sns.downloaded_model_ids() == [sns.NPU_STT_MODEL]


def test_a_loaded_or_downloading_dictation_model_is_not_deleted(npu):
    npu.load_speech(ASR_TAG)
    with pytest.raises(nb.NpuError, match = "Unload the speech-to-text model"):
        npu.delete(ASR)
    npu.unload_speech("asr")
    npu._downloading.append(ASR)
    with pytest.raises(nb.NpuBusy, match = "Cancel the download"):
        npu.delete(ASR)


def test_the_chat_catalog_never_lists_the_dictation_model(npu):
    assert [model.id for model in npu.catalog()] == [CHAT]


def test_it_is_offered_only_on_an_enabled_supported_npu(npu, monkeypatch):
    import routes.inference as ri

    section = ri._npu_stt_status()
    assert section["available"] and section["models"] == [sns.NPU_STT_MODEL]
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: True)
    section = ri._npu_stt_status()
    assert not section["available"] and section["models"] == []
    with pytest.raises(HTTPException) as refused:
        ri._resolve_stt_engine("npu")
    assert refused.value.status_code == 403
    monkeypatch.setattr(ri.account_access, "managed_account", lambda: False)
    # Lemonade's own daemon takes no speech model beside the chat model.
    monkeypatch.setattr(_Installer, "installed_lemond", lambda self, root: Path("/opt/lemond"))
    assert "without Lemonade" in ri._npu_stt_status()["unavailable_reason"]
    monkeypatch.setattr(npu, "_hardware", {"present": False, "supported": False})
    assert not ri._npu_stt_status()["available"]


def test_the_engine_is_found_from_the_model_name():
    import routes.inference as ri

    for name in (sns.NPU_STT_MODEL, ASR, "qwen3-asr:1.7b"):
        assert ri._stt_engine_for_model(name) == "npu"
        assert ri._stt_repo_reference(name, "npu") == sns.NPU_STT_MODEL
        assert ri._stt_resolved_model_id(name, "npu") == sns.NPU_STT_MODEL
    # llama.cpp's build of the same model keeps its own id.
    assert ri._stt_engine_for_model("qwen3-asr-1.7b") == "mtmd"
    assert isinstance(stt_registry.sidecar_for("npu"), sns.NpuSttSidecar)
    caps = stt_capabilities.capabilities_for(sns.NPU_STT_MODEL, None)
    assert caps["engine"] == "npu" and caps["vocabulary"] and caps["accent_hint"]
    # FastFlowLM returns one segment for the whole file.
    assert caps["timestamps"] == "unsupported" and not caps["speakers"]
