# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from core.inference import audio_cpp_files
from core.inference.audio_cpp_models import (
    AudioCppModel,
    AudioCppModelError,
    forget,
    parse_identifier,
    require_runnable,
    resolve,
    split_variant_ref,
)
from core.inference import audio_cpp_server
from core.inference.audio_cpp_server import (
    AudioCppServer,
    AudioCppUnavailableError,
    find_audio_cpp_server_binary,
)

_RUN_PATH = "/v1/tasks/run"
_RUN_TIMEOUT_SECONDS = 30.0
MAX_CLIP_BYTES = 16 * 1024 * 1024
CLIP_SAMPLE_RATE = 16000
_MAX_THREADS = 4


class ClipError(Exception):
    """Request-shaped failure: the route maps it to 4xx."""


class ClipModelNotDownloadedError(ClipError):
    pass


class ClipUnavailableError(ClipError):
    """The audio runtime cannot run the task here."""


def resolve_hub_model(
    identifier: str,
    task: str,
    purpose: str,
    *,
    network: bool,
    hf_token: Optional[str] = None,
) -> AudioCppModel:
    refusal = f"'{identifier}' is not an audio GGUF the audio runtime can {purpose}."
    base, variant = split_variant_ref(identifier)
    if parse_identifier(base) is None:
        raise ClipError(refusal)
    found = resolve(base, variant, hf_token, network = network)
    if found is None and not network:
        raise ClipModelNotDownloadedError(f"'{base}' is not downloaded yet.")
    if found is None:
        raise ClipError(refusal)
    try:
        require_runnable(found, task)
    except AudioCppModelError as exc:
        # A cached row omits files not downloaded yet, so a picked one that is missing can be fetched.
        if not network and variant:
            row = resolve(base, None, hf_token, network = False)
            if row is not None and row.task == task and row.unsupported is None:
                raise ClipModelNotDownloadedError(
                    f"'{base}' ({variant}) is not downloaded yet."
                ) from exc
        raise ClipError(str(exc)) from exc
    return found


@contextmanager
def _temp_wav(wav_bytes: bytes) -> Iterator[Path]:
    with tempfile.NamedTemporaryFile(prefix = "unsloth-clip-", suffix = ".wav", delete = False) as f:
        f.write(wav_bytes)
        path = Path(f.name)
    try:
        yield path
    finally:
        try:
            path.unlink()
        except OSError:
            pass


class AudioCppClipSidecar:
    label = "audio helper"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._server: Optional[AudioCppServer] = None
        self._model: Optional[AudioCppModel] = None
        self._loading: Optional[str] = None

    def _resolve(
        self,
        model: Optional[str],
        *,
        network: bool,
        hf_token: Optional[str] = None,
    ) -> AudioCppModel:
        raise NotImplementedError

    def _known_cpu_id(self, model: Optional[str]) -> Optional[str]:
        return None

    def _weights_path(self, entry: AudioCppModel):
        return audio_cpp_files.materialize(entry)

    @property
    def loaded_model(self) -> Optional[str]:
        # Lock-free: a clip run holds the lock for the whole clip.
        model, server = self._model, self._server
        return model.id if model and server is not None and server.process.poll() is None else None

    def is_loading(self) -> bool:
        return self._loading is not None

    def state(self) -> dict:
        return {
            "available": find_audio_cpp_server_binary() is not None,
            "loaded_model": self.loaded_model,
            "loading": self._loading,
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
            except Exception:  # noqa: BLE001 - child may already be dead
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
            # keep() runs under the load lock: a model swapped in meanwhile is never stopped.
            if keep is not None and keep(self.loaded_model):
                return False
            had = self._server is not None
            survived = self._release_locked()
        # strict: an audio.cpp update must not replace the tree under a live server.
        if strict and survived:
            raise RuntimeError(f"the voice {self.label} did not stop")
        return had

    def load(
        self,
        model: Optional[str],
        hf_token: Optional[str] = None,
    ) -> str:
        if audio_cpp_server.UPDATE_IN_PROGRESS.is_set():
            # The tree is being replaced; the next check after the update reloads it.
            raise ClipUnavailableError("The audio runtime is being updated. Try again in a moment.")
        known = self._known_cpu_id(model)
        with self._lock:
            if (
                known
                and self._model is not None
                and self._model.id == known
                and self._server_alive()
            ):
                return known
        entry = self._resolve(model, network = False)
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
                    path = self._weights_path(entry)
                except FileNotFoundError:
                    raise ClipModelNotDownloadedError(
                        f"The {self.label} '{entry.display_name}' is not downloaded yet."
                    ) from None
                except AudioCppUnavailableError as exc:
                    raise ClipUnavailableError(str(exc)) from exc
                self._release_locked()
                try:
                    # Tiny models: on the CPU they never hold GPU memory chat or training needs.
                    server = AudioCppServer.start(
                        entry, path, force_cpu = True, max_threads = _MAX_THREADS
                    )
                except AudioCppUnavailableError as exc:
                    raise ClipUnavailableError(str(exc)) from exc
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

        entry = self._resolve(model, network = True, hf_token = hf_token)
        audio_cpp_backend.AudioCppBackend._download_missing(entry, hf_token)
        # Drop the cached miss, or the load right after still sees it.
        forget(entry.id)
        return entry.id

    def run_clip(
        self,
        audio: bytes,
        model: Optional[str] = None,
        *,
        tail_seconds: Optional[float] = None,
    ) -> tuple[str, dict, bytes]:
        if len(audio) > MAX_CLIP_BYTES:
            raise ClipError("Audio clip is too long to check.")
        from core.inference.stt_ggml_sidecar import _pcm_to_wav_bytes
        from core.inference.stt_sidecar import _decode_audio_bounded

        samples = _decode_audio_bounded(audio)
        if tail_seconds:
            samples = samples[-int(tail_seconds * CLIP_SAMPLE_RATE) :]
        wav_bytes = _pcm_to_wav_bytes(samples)
        with self._lock:
            model_id = self.load(model)
            server = self._server
            if server is None or not self._server_alive():
                raise ClipUnavailableError(f"The {self.label} is not running.")
            with _temp_wav(wav_bytes) as path:
                body = {"model": server.model_id, "request": {"audio": str(path)}}
                _, data = server.post_json(_RUN_PATH, body, timeout = _RUN_TIMEOUT_SECONDS)
                payload = json.loads(data.decode("utf-8"))
        return model_id, payload, wav_bytes
