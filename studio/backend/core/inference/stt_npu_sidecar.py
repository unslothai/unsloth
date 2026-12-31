# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speech-to-text on an AMD NPU, served by the same FastFlowLM process as the NPU chat model."""

from __future__ import annotations

import http.client
import json
import secrets
import threading
import time
from typing import Optional

from core.inference.npu_backend import (
    NPU_ASR_CHECKPOINT,
    NpuBusy,
    NpuDownloadCancelled,
    NpuError,
    get_npu_backend,
    peek_npu_backend,
    speech_model_id,
)
from core.inference.stt_ggml_sidecar import _pcm_to_wav_bytes
from core.inference.stt_sidecar import (
    QWEN3_ASR_LANGUAGE_NAMES,
    SttAudioDecodeError,
    SttModelBusyError,
    SttModelIdError,
    SttModelNotDownloadedError,
    SttTranscriptionCancelledError,
    SttUnavailableError,
    _close_connection_on_cancel,
    _decode_audio_bounded,
    _SttDownloadState,
    _TARGET_SAMPLE_RATE,
    normalize_whisper_language,
    plain_wav,
)
from loggers import get_logger

logger = get_logger(__name__)

NPU_STT_MODEL = "FastFlowLM/Qwen3-ASR-1.7B-NPU2"
NPU_STT_MODELS = (NPU_STT_MODEL,)
_ALIASES = {
    name.lower()
    for name in (NPU_STT_MODEL, NPU_ASR_CHECKPOINT, speech_model_id(NPU_ASR_CHECKPOINT))
}
_TRANSCRIBE_TIMEOUT_SECONDS = 600.0
_UNLOAD_WAIT_SECONDS = 30.0


class SttNpuError(SttUnavailableError):
    # 501 tells the page to run `unsloth studio update`, which would not help here.
    http_status = 400


def is_npu_stt_model(model: Optional[str]) -> bool:
    return (model or "").strip().lower() in _ALIASES


def resolve_npu_model_id(model: Optional[str]) -> str:
    if model and not is_npu_stt_model(model):
        raise SttModelIdError(f"'{model}' is not a speech-to-text model for the AMD NPU.")
    return NPU_STT_MODEL


def unavailable_reason() -> Optional[str]:
    return get_npu_backend().speech_problem()


def is_available() -> bool:
    return unavailable_reason() is None


def is_model_downloaded(model: Optional[str] = None) -> bool:
    return (model is None or is_npu_stt_model(model)) and get_npu_backend().asr_downloaded()


def downloaded_model_ids() -> list[str]:
    return [NPU_STT_MODEL] if is_model_downloaded() else []


class _NpuDownloadState(_SttDownloadState):
    _label = "NPU STT"

    def __init__(self) -> None:
        super().__init__()
        self._cancel_event = threading.Event()
        self._bytes_done: Optional[int] = None

    def start(self) -> str:
        problem = unavailable_reason()
        if problem is not None:
            raise SttNpuError(problem)
        return self._start(NPU_STT_MODEL)

    def status(self) -> dict:
        status = super().status()
        status["bytes_done"] = self._bytes_done if status["downloading"] else None
        return status

    def cancel(
        self,
        model_id: Optional[str] = None,
        download_id: Optional[str] = None,
    ) -> bool:
        cancelled = super().cancel(model_id, download_id)
        if cancelled:
            self._cancel_event.set()
        return cancelled

    def _run(self) -> None:
        self._bytes_done = None
        with self._lock:
            # A cancel that came before this thread ran must not be lost.
            if not self._cancelled:
                self._cancel_event.clear()
        try:
            events = get_npu_backend().download(
                speech_model_id(NPU_ASR_CHECKPOINT), cancel = self._cancel_event
            )
            for event in events:
                if isinstance(event.get("bytes_total"), int):
                    with self._lock:
                        self._total_bytes = event["bytes_total"]
                    self._bytes_done = event.get("bytes_downloaded")
            self._mark_completed()
        except NpuDownloadCancelled:
            pass
        except NpuError as exc:
            logger.warning("Downloading %s failed: %s", NPU_STT_MODEL, exc)
            with self._lock:
                self._error = str(exc)
        except Exception as exc:  # noqa: BLE001 - reported by the status route
            self._fail(NPU_STT_MODEL, exc)


_download_state = _NpuDownloadState()


def start_model_download(model: Optional[str] = None, hf_token: Optional[str] = None) -> str:
    resolve_npu_model_id(model)
    return _download_state.start()


def download_status() -> dict:
    return _download_state.status()


def cancel_model_download(model: Optional[str] = None, download_id: Optional[str] = None) -> bool:
    if model is not None and not is_npu_stt_model(model):
        return False
    return _download_state.cancel(NPU_STT_MODEL if model else None, download_id)


def _multipart(fields: dict[str, str], wav: bytes) -> tuple[bytes, str]:
    boundary = secrets.token_hex(16)
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode()
    )
    return b"".join([*parts, wav, f"\r\n--{boundary}--\r\n".encode()]), boundary


class NpuSttSidecar:
    # No idle unload: dropping the model restarts FastFlowLM, and with it the chat model.
    keep_alive_seconds = 0.0
    yielded_gpu = False

    def __init__(self) -> None:
        self._load_lock = threading.Lock()
        self._loading = False

    @property
    def loaded_model(self) -> Optional[str]:
        npu = peek_npu_backend()
        return NPU_STT_MODEL if npu is not None and npu.loaded_asr() is not None else None

    @property
    def device(self) -> Optional[str]:
        return "npu" if self.loaded_model else None

    def is_loading(self) -> bool:
        return self._loading

    def load(
        self,
        model: Optional[str] = None,
        request_cancel_event: Optional[threading.Event] = None,
        device: Optional[str] = None,
    ) -> None:
        """``device`` is ignored: this model only runs on the NPU."""
        resolve_npu_model_id(model)
        npu = get_npu_backend()
        with self._load_lock:
            if request_cancel_event is not None and request_cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            if npu.loaded_asr() is not None:
                return
            problem = npu.speech_problem()
            if problem is not None:
                raise SttNpuError(problem)
            if not npu.asr_downloaded():
                raise SttModelNotDownloadedError(
                    f"STT model '{NPU_STT_MODEL}' is not downloaded yet."
                )
            self._loading = True
            try:
                npu.load_asr()
            except NpuBusy as exc:
                raise SttModelBusyError(str(exc)) from exc
            except NpuError as exc:
                raise SttNpuError(str(exc)) from exc
            finally:
                self._loading = False

    def unload(
        self,
        wait: bool = True,
        expected_model: Optional[str] = None,
    ) -> None:
        if expected_model is not None and not is_npu_stt_model(expected_model):
            return
        npu = peek_npu_backend()
        if npu is None or npu.loaded_asr() is None:
            return
        deadline = time.monotonic() + (_UNLOAD_WAIT_SECONDS if wait else 0.0)
        while True:
            try:
                npu.unload_asr()
                return
            except NpuBusy:
                if time.monotonic() >= deadline:
                    if wait:
                        raise
                    return
            time.sleep(0.25)

    def cancel_transcription(self, cancel_event: threading.Event) -> bool:
        already_cancelled = cancel_event.is_set()
        cancel_event.set()
        return not already_cancelled

    def transcribe(
        self,
        audio: bytes,
        model: Optional[str] = None,
        language: Optional[str] = None,
        fast: bool = False,
        cancel_event: Optional[threading.Event] = None,
        *,
        prompt: Optional[str] = None,
    ) -> dict:
        """``fast`` has no effect: decoding is greedy."""
        resolve_npu_model_id(model)
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        # FastFlowLM reads wav, flac, mp3 and ogg; browsers record webm and mp4.
        pcm = plain_wav(audio)
        if pcm is None:
            pcm = _decode_audio_bounded(audio, cancel_event)
        if len(pcm) < _TARGET_SAMPLE_RATE // 1000:
            raise SttAudioDecodeError("Audio is too short (min 1 ms).")
        self.load(model, request_cancel_event = cancel_event)
        fields = {"model": NPU_ASR_CHECKPOINT, "response_format": "verbose_json"}
        # A language the model does not know is refused, so it detects that one instead.
        name = QWEN3_ASR_LANGUAGE_NAMES.get(normalize_whisper_language(language) or "")
        if name:
            fields["language"] = name
        if prompt and prompt.strip():
            fields["prompt"] = prompt.strip()
        reply = self._post(*_multipart(fields, _pcm_to_wav_bytes(pcm)), cancel_event)
        if not isinstance(reply, dict) or not isinstance(reply.get("text"), str):
            raise RuntimeError("FastFlowLM returned no transcript.")
        return {
            "text": reply["text"].strip(),
            "language": normalize_whisper_language(reply.get("language") or language),
            "duration": len(pcm) / _TARGET_SAMPLE_RATE,
            "model": NPU_STT_MODEL,
        }

    def _post(
        self, body: bytes, boundary: str, cancel_event: Optional[threading.Event]
    ) -> Optional[dict]:
        npu = get_npu_backend()
        try:
            port, api_key, _tag = npu.speech_endpoint()
        except NpuError as exc:
            raise SttModelBusyError(f"{exc} Try again.") from exc
        connection = http.client.HTTPConnection(
            "127.0.0.1", port, timeout = _TRANSCRIBE_TIMEOUT_SECONDS
        )
        done = threading.Event()
        if cancel_event is not None:
            threading.Thread(
                target = _close_connection_on_cancel,
                args = (connection, cancel_event, done),
                daemon = True,
            ).start()
        try:
            connection.request(
                "POST",
                "/v1/audio/transcriptions",
                body = body,
                headers = {
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Authorization": f"Bearer {api_key}",
                },
            )
            response = connection.getresponse()
            status, raw = response.status, response.read()
        except (OSError, http.client.HTTPException) as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.") from exc
            npu.forget_asr()
            raise SttModelBusyError("The NPU runtime stopped answering. Try again.") from exc
        finally:
            done.set()
            connection.close()
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
        if status == 200:
            return payload
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        if status in (502, 503):
            # flm serve died: forget it, so the next recording starts it again.
            npu.forget_asr()
            raise SttModelBusyError("The NPU speech-to-text model stopped. Try again.")
        if 400 <= status < 500:
            raise SttAudioDecodeError(message or "FastFlowLM refused this recording.")
        raise RuntimeError(f"FastFlowLM transcription returned HTTP {status}.")


_sidecar = NpuSttSidecar()


def get_npu_stt_sidecar() -> NpuSttSidecar:
    return _sidecar
