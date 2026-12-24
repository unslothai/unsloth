# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import tempfile
import threading
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from core.inference import audio_cpp_files
from core.inference.audio_cpp_models import (
    AUDIO_CPP_REPO,
    AudioCppModel,
    AudioCppModelError,
    parse_identifier,
    require_runnable,
    resolve,
    split_variant_ref,
)
from core.inference.audio_cpp_server import (
    AudioCppServer,
    AudioCppUnavailableError,
    find_audio_cpp_server_binary,
)
from loggers import get_logger

logger = get_logger(__name__)

DEFAULT_VAD_MODEL = f"{AUDIO_CPP_REPO}/PulseVAD-GGUF"
_RUN_PATH = "/v1/tasks/run"
_DETECT_TIMEOUT_SECONDS = 30.0
MAX_CLIP_BYTES = 16 * 1024 * 1024


class VadError(Exception):
    """A request-shaped failure (bad model id, not downloaded); the route maps it to a 4xx."""


class VadModelNotDownloadedError(VadError):
    pass


class VadUnavailableError(VadError):
    """The audio runtime cannot run VAD here."""


def resolve_vad_model(
    model: Optional[str],
    *,
    network: bool = False,
    hf_token: Optional[str] = None,
) -> AudioCppModel:
    identifier = (model or "").strip() or DEFAULT_VAD_MODEL
    base, variant = split_variant_ref(identifier)
    if parse_identifier(base) is None:
        raise VadError(f"'{model}' is not an audio GGUF the audio runtime can detect speech with.")
    found = resolve(base, variant, hf_token, network = network)
    if found is None and not network:
        raise VadModelNotDownloadedError(f"VAD model '{base}' is not downloaded yet.")
    if found is None:
        raise VadError(f"'{model}' is not an audio GGUF the audio runtime can detect speech with.")
    try:
        require_runnable(found, "vad")
    except AudioCppModelError as exc:
        # A cached row omits files not downloaded yet, so a picked one that is missing can be fetched.
        if not network and variant:
            row = resolve(base, None, hf_token, network = False)
            if row is not None and row.task == "vad" and row.unsupported is None:
                raise VadModelNotDownloadedError(
                    f"VAD model '{base}' ({variant}) is not downloaded yet."
                ) from exc
        raise VadError(str(exc)) from exc
    return found


@contextmanager
def _temp_wav(wav_bytes: bytes) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(prefix = "unsloth-vad-", suffix = ".wav", delete = False) as f:
        f.write(wav_bytes)
        path = Path(f.name)
    try:
        yield path
    finally:
        try:
            path.unlink()
        except OSError:
            pass


def _wav_rate(path: Path) -> int:
    try:
        with wave.open(str(path), "rb") as w:
            return w.getframerate()
    except (wave.Error, OSError):
        return 16000


def segments_from_result(payload: dict, fallback_rate: int) -> dict:
    rate = int(payload.get("sample_rate") or fallback_rate or 16000)
    segments = []
    speech_ms = 0.0
    for raw in payload.get("segments") or []:
        start = int(raw.get("start_sample", 0))
        end = int(raw.get("end_sample", start))
        if end <= start:
            continue
        segments.append(
            {
                "start_s": start / rate,
                "end_s": end / rate,
                "confidence": float(raw.get("confidence", 1.0)),
            }
        )
        speech_ms += (end - start) * 1000.0 / rate
    return {"segments": segments, "speech_ms": round(speech_ms, 1), "sample_rate": rate}


class AudioCppVadSidecar:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._server: Optional[AudioCppServer] = None
        self._model: Optional[AudioCppModel] = None
        self._loading: Optional[str] = None

    @property
    def loaded_model(self) -> Optional[str]:
        # Lock-free, like the STT sidecars: a detect holds the lock for a whole clip.
        model, server = self._model, self._server
        return model.id if model and server is not None and server.process.poll() is None else None

    def is_loading(self) -> bool:
        return self._loading is not None

    def status(self) -> dict:
        return {
            "available": find_audio_cpp_server_binary() is not None,
            "loaded_model": self.loaded_model,
            "loading": self._loading,
            "default_model": DEFAULT_VAD_MODEL,
        }

    def _server_alive(self) -> bool:
        server = self._server
        return server is not None and server.process.poll() is None

    def _release_locked(self) -> bool:
        """Returns whether the server process outlived its stop."""
        server = self._server
        if server is not None:
            try:
                server.stop()
            except Exception:  # noqa: BLE001 - a dying child is already gone
                pass
        self._server = None
        self._model = None
        return server is not None and server.process.poll() is None

    def unload(
        self,
        keep: Optional[Callable[[Optional[str]], bool]] = None,
        strict: bool = False,
    ) -> bool:
        with self._lock:
            # keep() judges the resident under the lock a load takes, so a detector swapped in meanwhile is never stopped.
            if keep is not None and keep(self.loaded_model):
                return False
            had = self._server is not None
            survived = self._release_locked()
        # strict: an audio.cpp update must not replace the tree under a live server.
        if strict and survived:
            raise RuntimeError("the voice speech detector did not stop")
        return had

    def load(self, model: Optional[str]) -> str:
        entry = resolve_vad_model(model, network = False)
        with self._lock:
            resident = self._model
            if (
                resident is not None
                and resident.id == entry.id
                and resident.variant.key == entry.variant.key
                and self._server_alive()
            ):
                return entry.id
            self._loading = entry.id
            try:
                try:
                    path = audio_cpp_files.materialize(entry)
                except FileNotFoundError:
                    raise VadModelNotDownloadedError(
                        f"VAD model '{entry.display_name}' is not downloaded yet."
                    ) from None
                except AudioCppUnavailableError as exc:
                    raise VadUnavailableError(str(exc)) from exc
                self._release_locked()
                try:
                    # A tiny model: on the CPU it never holds GPU memory chat or training needs.
                    server = AudioCppServer.start(entry, path, force_cpu = True)
                except AudioCppUnavailableError as exc:
                    raise VadUnavailableError(str(exc)) from exc
                self._server = server
                self._model = entry
            finally:
                self._loading = None
        return entry.id

    def download(
        self,
        model: Optional[str],
        hf_token: Optional[str] = None,
    ) -> str:
        from core.inference import audio_cpp_backend

        # A private or gated repo needs the caller's token for the lookup too, not only the download.
        entry = resolve_vad_model(model, network = True, hf_token = hf_token)
        audio_cpp_backend.AudioCppBackend._download_missing(entry, hf_token)
        # The cache-only lookup the failed load made is memoized as missing; the retry must see the download.
        from core.inference import audio_cpp_models

        audio_cpp_models.forget(entry.id)
        return entry.id

    def detect(
        self,
        wav_bytes: bytes,
        model: Optional[str] = None,
    ) -> dict:
        if len(wav_bytes) > MAX_CLIP_BYTES:
            raise VadError("Audio clip is too long for a speech check.")
        from core.inference.stt_ggml_sidecar import _pcm_to_wav_bytes
        from core.inference.stt_sidecar import _decode_audio_bounded

        wav_bytes = _pcm_to_wav_bytes(_decode_audio_bounded(wav_bytes))
        # Loaded under the same hold as the run: another model's load cannot swap the server between.
        with self._lock:
            model_id = self.load(model)
            server = self._server
            if server is None or not self._server_alive():
                raise VadUnavailableError("The speech detector is not running.")
            with _temp_wav(wav_bytes) as path:
                body = {"model": server.model_id, "request": {"audio": str(path)}}
                _, data = server.post_json(_RUN_PATH, body, timeout = _DETECT_TIMEOUT_SECONDS)
                payload = json.loads(data.decode("utf-8"))
                result = segments_from_result(payload, _wav_rate(path))
        result["model"] = model_id
        return result


_sidecar: Optional[AudioCppVadSidecar] = None
_sidecar_lock = threading.Lock()


def get_audio_cpp_vad_sidecar() -> AudioCppVadSidecar:
    global _sidecar
    with _sidecar_lock:
        if _sidecar is None:
            _sidecar = AudioCppVadSidecar()
        return _sidecar
