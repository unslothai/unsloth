# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Speech-to-text on an AMD NPU, served by the same FastFlowLM process as the NPU chat model."""

from __future__ import annotations

import json
import secrets
import threading
import time
from typing import Optional

from core.inference import npu_backend, npu_speech
from core.inference.npu_backend import (
    NPU_ASR_CHECKPOINT,
    NpuBusy,
    NpuDownloadCancelled,
    NpuError,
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
    return npu_backend.get_npu_backend().speech_problem()


def is_available() -> bool:
    return unavailable_reason() is None


def is_model_downloaded(model: Optional[str] = None) -> bool:
    return (
        model is None or is_npu_stt_model(model)
    ) and npu_backend.get_npu_backend().speech_downloaded(NPU_ASR_CHECKPOINT)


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
            events = npu_backend.get_npu_backend().download(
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
        npu = npu_backend.peek_npu_backend()
        return NPU_STT_MODEL if npu is not None and "asr" in npu.loaded_speech() else None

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
        npu = npu_backend.get_npu_backend()
        with self._load_lock:
            if request_cancel_event is not None and request_cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            if "asr" in npu.loaded_speech():
                return
            problem = npu.speech_problem()
            if problem is not None:
                raise SttNpuError(problem)
            if not npu.speech_downloaded(NPU_ASR_CHECKPOINT):
                raise SttModelNotDownloadedError(
                    f"STT model '{NPU_STT_MODEL}' is not downloaded yet."
                )
            self._loading = True
            try:
                npu.load_speech(NPU_ASR_CHECKPOINT)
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
        npu = npu_backend.peek_npu_backend()
        if npu is None or "asr" not in npu.loaded_speech():
            return
        deadline = time.monotonic() + (_UNLOAD_WAIT_SECONDS if wait else 0.0)
        while True:
            try:
                npu.unload_speech("asr")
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

    @staticmethod
    def _post(body: bytes, boundary: str, cancel_event: Optional[threading.Event]) -> dict:
        try:
            reply = npu_speech.post(
                "asr",
                "/v1/audio/transcriptions",
                body,
                f"multipart/form-data; boundary={boundary}",
                cancel_event,
            )
        except npu_speech.SpeechCancelled as exc:
            raise SttTranscriptionCancelledError("Transcription cancelled.") from exc
        except npu_speech.SpeechRefused as exc:
            raise SttAudioDecodeError(str(exc)) from exc
        except NpuBusy as exc:
            raise SttModelBusyError(str(exc)) from exc
        except NpuError as exc:
            raise RuntimeError(str(exc)) from exc
        return json.loads(reply.content)


_sidecar = NpuSttSidecar()


def get_npu_stt_sidecar() -> NpuSttSidecar:
    return _sidecar
