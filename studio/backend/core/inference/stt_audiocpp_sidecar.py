# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""audio.cpp ASR sidecar, whisper.cpp lifecycle: yields to training and pauses during runtime
replacement; 16 kHz mono WAV by path to /v1/audio/transcriptions/details"""

from __future__ import annotations

import functools
import json
import math
import subprocess
import tempfile
import threading
import uuid
import wave
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator, Optional

from core.inference import audio_cpp_files, audio_cpp_server, stt_details
from core.inference.audio_cpp_models import (
    AUDIO_CPP_REPO,
    CPU_ONLY_FAMILIES,
    DEFAULT_AUDIO_CPP_STT_MODEL,
    is_legacy_key,
    legacy_keys,
    RECOMMENDED_STT_MODELS,
    AudioCppModel,
    AudioCppModelError,
    CompanionModel,
    downloaded_models,
    family_from_names,
    forget,
    parse_identifier,
    require_runnable,
    resolve,
    split_variant_ref,
)
from core.inference.audio_errors import sanitize_runtime_detail
from core.inference.audio_cpp_server import (
    AudioCppRequestCancelledError,
    AudioCppRequestError,
    AudioCppServer,
    AudioCppStartCancelledError,
    AudioCppUnavailableError,
    runtime_runs_on_cpu,
)
from core.inference.stt_ggml_sidecar import _pcm_to_wav_bytes
from core.inference.stt_live import LiveTranscript, LiveTranscriptError, family_streams
from core.inference.stt_sidecar import (
    QWEN3_ASR_LANGUAGE_NAMES,
    STT_KEEP_ALIVE_SECONDS,
    SttAudioDecodeError,
    SttLoadCancelledError,
    SttModelBusyError,
    SttModelIdError,
    SttModelNotDownloadedError,
    SttTranscriptionCancelledError,
    SttUnavailableError,
    _capture_stt_hub_cache,
    _claim_stt_repository,
    _decode_audio_bounded,
    _downloaded_file_bytes,
    _HF_COMMIT_SHA,
    _prepare_stt_cache_for_http,
    _remember_completed_download,
    _training_active,
    normalize_whisper_language,
)
from hub.utils.hf_errors import modelscope_missing
from hub.utils.hf_tokens import normalize_token
from loggers import get_logger

logger = get_logger(__name__)

_TRANSCRIBE_TIMEOUT_SECONDS = 600.0
_DETAILS_PATH = "/v1/audio/transcriptions/details"


def _transcribe_timeout(duration: Optional[float]) -> float:
    """600 s, or twice the audio's length for anything past 5 minutes."""
    return max(_TRANSCRIBE_TIMEOUT_SECONDS, 2.0 * (duration or 0))


# Fixed chunking keeps the runtime off its Silero VAD, which Studio does not ship.
QWEN3_ALIGNER = CompanionModel(
    f"{AUDIO_CPP_REPO}/Qwen3-ForcedAligner-0.6B-GGUF",
    "Q8_0",
    "qwen3_asr.forced_aligner_model_path",
)
_ALIGNED_FAMILIES = frozenset({"qwen3_asr"})
# Without preserve_punctuation the runtime rebuilds text from aligned words, losing punctuation.
_TIMESTAMP_OPTIONS = {
    "return_timestamps": "true",
    "audio_chunk_mode": "fixed",
    "qwen3_asr.preserve_punctuation": "true",
}

# MOSS fails outright at max_tokens (default 5120, ~14 min of speech); audio.cpp refuses prompt + max_tokens
# past the 131,072 context (prompt = 12.5 audio tokens/s + a time marker every 5 s).
_MOSS_FAMILY = "moss_transcribe_diarize"
_MOSS_DEFAULT_MAX_TOKENS = 5120
_MOSS_TOKENS_PER_SECOND = 12
_MOSS_CONTEXT_TOKENS = 131_072
_MOSS_PROMPT_TOKENS_PER_SECOND = 13.5
_MOSS_PROMPT_OVERHEAD_TOKENS = 512
_MOSS_SHORT_CLIP_SLACK_TOKENS = 128


def _moss_max_tokens(duration: Optional[float]) -> Optional[int]:
    if not duration or duration <= 0:
        return None
    short = math.ceil(duration * _MOSS_TOKENS_PER_SECOND * 2) + _MOSS_SHORT_CLIP_SLACK_TOKENS
    budget = max(
        min(short, _MOSS_DEFAULT_MAX_TOKENS), math.ceil(duration * _MOSS_TOKENS_PER_SECOND)
    )
    room = (
        _MOSS_CONTEXT_TOKENS
        - math.ceil(duration * _MOSS_PROMPT_TOKENS_PER_SECOND)
        - _MOSS_PROMPT_OVERHEAD_TOKENS
    )
    budget = min(budget, room)
    # None: the runtime default, or no room, where its own "exceeds context" error says why.
    if budget <= 0 or budget == _MOSS_DEFAULT_MAX_TOKENS:
        return None
    return budget


_HIT_TOKEN_CAP = "max_tokens before EOS"


def _looped_short_clip(detail: str, options: dict) -> bool:
    cap = options.get("max_tokens")
    return (
        isinstance(cap, int)
        and cap < _MOSS_DEFAULT_MAX_TOKENS
        and _HIT_TOKEN_CAP in (detail or "")
    )


def _request_options(entry: AudioCppModel, aligned: bool, duration: Optional[float]) -> dict:
    options = dict(_TIMESTAMP_OPTIONS) if aligned else {}
    keys = entry.request_keys
    if entry.family == _MOSS_FAMILY and (keys is None or "max_tokens" in keys):
        max_tokens = _moss_max_tokens(duration)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
    return options


# model_specs/nemotron_asr.json "languages"; the prompt dictionary also keys en/es/fr/pt/no.
_NEMOTRON_ASR_LOCALES = (
    "ar-AR", "bg-BG", "cs-CZ", "da-DK", "de-DE", "el-GR", "en-GB", "en-US", "es-ES", "es-US",
    "et-EE", "fi-FI", "fr-CA", "fr-FR", "he-IL", "hi-IN", "hr-HR", "hu-HU", "it-IT", "ja-JP",
    "ko-KR", "lt-LT", "lv-LV", "mt-MT", "nb-NO", "nl-NL", "nn-NO", "pl-PL", "pt-BR", "pt-PT",
    "ro-RO", "ru-RU", "sk-SK", "sl-SI", "sv-SE", "th-TH", "tr-TR", "uk-UA", "vi-VN", "zh-CN",
)  # fmt: skip


@functools.lru_cache(maxsize = 256)
def _nemotron_language(language: str, code: str) -> Optional[str]:
    """The prompt key Nemotron takes for ``language``; any other string fails the request."""
    tag = language.strip().replace("_", "-").lower()
    primary = tag.split("-", 1)[0]
    for matches in (
        [locale for locale in _NEMOTRON_ASR_LOCALES if locale.lower() == tag],
        [locale for locale in _NEMOTRON_ASR_LOCALES if locale.split("-", 1)[0].lower() == primary],
        [locale for locale in _NEMOTRON_ASR_LOCALES if normalize_whisper_language(locale) == code],
    ):
        if len(matches) == 1:
            return matches[0]
        if matches:
            return code
    return None


def _runtime_language(family: str, language: Optional[str]) -> Optional[str]:
    """``language`` in the form ``family`` reads it, or None to let the model detect it."""
    if family in ("owsm", "owsm_ctc"):
        # OWSM takes ISO 639-3 codes ("<en>" fails) and defaults to English; detect instead.
        return "auto"
    code = normalize_whisper_language(language)
    if not code:
        return None
    if family == "qwen3_asr":
        return QWEN3_ASR_LANGUAGE_NAMES.get(code)
    if family == "nemotron_asr":
        return _nemotron_language(language, code)
    return code


class SttEngineUnavailableError(SttUnavailableError):
    """audiocpp_server is not installed or stopped serving; the audio.cpp dictation engine is off."""


class SttLiveUnsupportedError(ValueError):
    """This model transcribes finished recordings only."""


def _stt_tmp_dir() -> Path:
    """Where the WAVs the server reads by path are written: ``<studio_root>/cache/audiocpp-stt``."""
    from utils.paths.storage_roots import ensure_dir, studio_root, tmp_root
    try:
        return ensure_dir(studio_root() / "cache" / "audiocpp-stt")
    except Exception:  # noqa: BLE001 - an unusable studio root falls back to the temp dir
        directory = tmp_root()
        directory.mkdir(parents = True, exist_ok = True)
        return directory


@contextmanager
def _temp_wav(wav_bytes: bytes) -> Iterator[Path]:
    """``wav_bytes`` in a private file for the server to read, removed however the request ends."""
    handle = tempfile.NamedTemporaryFile(
        dir = _stt_tmp_dir(), prefix = "stt-", suffix = ".wav", delete = False
    )
    path = Path(handle.name)
    try:
        with handle:
            handle.write(wav_bytes)
        yield path
    finally:
        try:
            path.unlink(missing_ok = True)
        except OSError:
            # Windows refuses while the server still holds the file open.
            logger.debug("audio.cpp: could not remove a transcription temp file")


def _wav_rate_and_duration(path: Path) -> tuple[int, Optional[float]]:
    try:
        with wave.open(str(path), "rb") as w:
            rate, frames = w.getframerate(), w.getnframes()
    except (OSError, EOFError, wave.Error) as exc:
        raise SttAudioDecodeError("Could not read the audio.") from exc
    if rate <= 0:
        raise SttAudioDecodeError("Could not read the audio.")
    return rate, (round(frames / rate, 3) if frames else None)


def _notify(on_phase: Optional[Callable[[str], None]], phase: str) -> None:
    if on_phase is None:
        return
    try:
        on_phase(phase)
    except Exception:  # noqa: BLE001 - progress reporting never fails a transcription
        logger.debug("audio.cpp: phase callback failed", exc_info = True)


# Rows the dictation picker recommends, in order; any other audio.cpp ASR GGUF works too.
AUDIO_CPP_STT_MODELS: tuple[str, ...] = RECOMMENDED_STT_MODELS


def resolve_audio_cpp_stt_model(
    model: Optional[str],
    variant: Optional[str] = None,
    *,
    network: bool = False,
    hf_token: Optional[str] = None,
) -> AudioCppModel:
    """Resolves a repo id, umbrella id or legacy key; network=False reads the HF cache so dictation works offline, downloads use the Hub."""
    if model is None or not str(model).strip():
        model = DEFAULT_AUDIO_CPP_STT_MODEL
    base, ref_variant = split_variant_ref(str(model).strip())
    if parse_identifier(base) is None:
        raise SttModelIdError(
            f"STT model '{model}' is not an audio GGUF the audio runtime can transcribe with."
        )
    found = resolve(base, variant or ref_variant, hf_token, network = network)
    if found is None and not network:
        raise SttModelNotDownloadedError(f"STT model '{base}' is not downloaded yet.")
    if found is None:
        raise SttModelIdError(
            f"STT model '{model}' is not an audio GGUF the audio runtime can transcribe with."
        )
    try:
        require_runnable(found, "asr")
    except AudioCppModelError as exc:
        # cached rows omit absent quants, so callers treat a selected missing quant as downloadable.
        if not network and (variant or ref_variant):
            row = resolve(base, None, hf_token, network = False)
            if row is not None and row.task == "asr" and row.unsupported is None:
                raise SttModelNotDownloadedError(
                    f"STT model '{base}' ({variant or ref_variant}) is not downloaded yet."
                ) from exc
        raise SttModelIdError(str(exc)) from exc
    return found


def resolve_audio_cpp_stt_model_id(model: Optional[str]) -> str:
    """keeps legacy keys for Settings comparisons; all other names become row ids."""
    if model is None or not str(model).strip():
        return DEFAULT_AUDIO_CPP_STT_MODEL
    base, variant = split_variant_ref(str(model).strip())
    ref = parse_identifier(base)
    if ref is None:
        raise SttModelIdError(
            f"STT model '{model}' is not an audio GGUF the audio runtime can transcribe with."
        )
    if variant is None and is_legacy_key(base):
        return base
    return ref.id


def _reported_name(requested: Optional[str], entry: AudioCppModel) -> str:
    """How status names a model loaded through ``requested``: its legacy key, else its row id."""
    base, variant = split_variant_ref(str(requested or "").strip())
    return base if variant is None and is_legacy_key(base) else entry.id


def is_model_downloaded(model: Optional[str]) -> bool:
    try:
        return audio_cpp_files.is_downloaded(resolve_audio_cpp_stt_model(model))
    except Exception:  # noqa: BLE001 - a probe never fails its caller
        return False


def downloaded_model_ids() -> list[str]:
    """Row ids of the ASR models with a variant in the HF cache (found by header), plus every legacy
    key whose own folder and variant is downloaded, which Settings and dictation compare against."""
    try:
        ids = list(dict.fromkeys(m.id for m in downloaded_models("asr")))
    except Exception:  # noqa: BLE001 - status never fails on a cache walk
        return []
    for key in legacy_keys():
        if acm_resolve_folder(key) not in {i.lower() for i in ids}:
            continue
        try:
            model = resolve(key, network = False)
        except Exception:  # noqa: BLE001 - one unreadable key never hides the rest
            continue
        if (
            model is not None
            and model.task == "asr"
            and model.unsupported is None
            and audio_cpp_files.is_downloaded(model)
        ):
            ids.append(key)
    return ids


def acm_resolve_folder(key: str) -> str:
    """The lowercased row id a legacy key names."""
    return acm_row_id(key).lower()


def acm_row_id(model: Optional[str]) -> str:
    """The row id any STT name (legacy key, ``id:variant``, folder or repo id) refers to, else ""."""
    base, _variant = split_variant_ref(str(model or "").strip())
    ref = parse_identifier(base)
    return ref.id if ref is not None else ""


# Diagnostics only: with no engine to fall back to, one bad clip must not mark audio.cpp unavailable.
_runtime_inference_failure: Optional[str] = None
_runtime_failure_lock = threading.Lock()


def note_runtime_inference_failure(reason: str) -> None:
    global _runtime_inference_failure
    with _runtime_failure_lock:
        if _runtime_inference_failure is None:
            logger.warning("audio.cpp runtime failed to serve a transcription (%s)", reason)
        _runtime_inference_failure = reason


def clear_runtime_inference_failure() -> None:
    global _runtime_inference_failure
    with _runtime_failure_lock:
        _runtime_inference_failure = None


def runtime_inference_failure() -> Optional[str]:
    with _runtime_failure_lock:
        return _runtime_inference_failure


def is_available() -> bool:
    if not audio_cpp_server.is_available():
        return False
    try:
        import av  # noqa: F401
    except Exception:
        # No PyAV means every transcription fails on decode.
        return False
    return True


def ensure_engine_available() -> str:
    try:
        return audio_cpp_server.ensure_binary()
    except AudioCppUnavailableError as exc:
        raise SttEngineUnavailableError(str(exc)) from exc


class _AudioCppDownloadState:
    """One background download of an audio.cpp ASR model's files."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None
        self._model_id: Optional[str] = None
        self._download_id: Optional[str] = None
        self._completed_download_ids: list[str] = []
        self._error: Optional[str] = None
        self._total_bytes: Optional[int] = None
        self._etag: Optional[str] = None
        self._revision: Optional[str] = None
        self._hub_cache: Optional[Path] = None
        self._repo: Optional[str] = None
        self._filename: Optional[str] = None
        self._cancelled = False

    def status(self) -> dict:
        with self._lock:
            downloading = self._thread is not None and self._thread.is_alive()
            # Callers track the row they picked; a variant pick arrives folded in as ``row:variant``.
            base, variant = split_variant_ref(self._model_id) if self._model_id else (None, None)
            ref = parse_identifier(base)
            row = base
            variant = variant or (ref.variant_hint if ref is not None else None)
            snapshot = {
                "downloading": downloading,
                "model": row if downloading else None,
                "download_id": self._download_id,
                "completed_download_ids": list(self._completed_download_ids),
                "variant": variant if downloading else None,
                "error": self._error,
                "cancelled": self._cancelled,
                "cancelled_model": row if self._cancelled else None,
                "bytes_total": self._total_bytes if downloading else None,
            }
            captured = (
                self._repo,
                self._filename,
                self._etag,
                self._total_bytes,
                self._hub_cache,
                self._revision,
            )
        snapshot["bytes_done"] = self._downloaded_bytes(*captured) if downloading else None
        return snapshot

    def cancel(
        self,
        model_id: Optional[str] = None,
        download_id: Optional[str] = None,
    ) -> bool:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            if self._download_id in self._completed_download_ids:
                return False
            if download_id is not None:
                if self._download_id != download_id:
                    return False
            elif model_id is not None:
                active_base, active_variant = split_variant_ref(self._model_id or "")
                expected_base, expected_variant = split_variant_ref(model_id)
                active_ref = parse_identifier(active_base)
                expected_ref = parse_identifier(expected_base)
                active_row = active_ref.id if active_ref is not None else ""
                expected_row = expected_ref.id if expected_ref is not None else ""
                active_variant = active_variant or (
                    active_ref.variant_hint if active_ref is not None else None
                )
                expected_variant = expected_variant or (
                    expected_ref.variant_hint if expected_ref is not None else None
                )
                if active_row.lower() != expected_row.lower() or (
                    expected_variant is not None and active_variant != expected_variant
                ):
                    return False
            self._cancelled = True
            process = self._process
        if process is not None and process.poll() is None:
            from core.inference.stt_download_worker import terminate_download
            terminate_download(process)
        return True

    @staticmethod
    def _downloaded_bytes(repo, filename, etag, total, hub_cache, revision) -> Optional[int]:
        try:
            if not repo or not filename or not etag or total is None or hub_cache is None:
                return None
            return _downloaded_file_bytes(
                hub_cache = hub_cache,
                repo = repo,
                filename = filename,
                size = total,
                blob_key = etag,
                revision = revision,
            )
        except Exception:
            return None

    def start(
        self,
        model_id: str,
        hf_token: Optional[str] = None,
    ) -> str:
        model_id = str(model_id or DEFAULT_AUDIO_CPP_STT_MODEL).strip()
        resolve_audio_cpp_stt_model_id(model_id)
        hub_cache = _capture_stt_hub_cache()
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                if self._model_id == model_id:
                    if not self._cancelled:
                        return str(self._download_id)
                    raise SttModelIdError(
                        f"'{model_id}' is still cancelling; try again in a moment."
                    )
                raise SttModelIdError(
                    f"Another dictation model ('{self._model_id}') is still downloading; "
                    "wait for it to finish."
                )
            self._model_id = model_id
            self._download_id = uuid.uuid4().hex
            self._error = None
            self._total_bytes = None
            self._etag = None
            self._revision = None
            self._repo = None
            self._filename = None
            self._hub_cache = hub_cache
            self._cancelled = False
            self._process = None
            thread = threading.Thread(
                target = self._run, args = (model_id, hf_token, hub_cache), daemon = True
            )
            self._thread = thread
            thread.start()
            return str(self._download_id)

    def _run(self, model_id: str, hf_token: Optional[str], hub_cache: Path) -> None:
        registry = None
        owner = None
        repo = None
        try:
            model = resolve_audio_cpp_stt_model(model_id, network = True, hf_token = hf_token)
            problem = audio_cpp_server.stale_runtime_download_problem(
                model, None, hub_cache = hub_cache
            )
            if problem:
                raise SttModelIdError(problem)
            repo = model.repo_id
            if not repo:
                raise RuntimeError("a local model file has nothing to download")
            filename = model.gguf_file
            from huggingface_hub import get_hf_file_metadata, hf_hub_url

            try:
                meta = get_hf_file_metadata(
                    hf_hub_url(repo, filename),
                    token = normalize_token(hf_token),
                )
                total_bytes = int(meta.size or 0)
            except (AttributeError, TypeError, ValueError) as exc:
                raise RuntimeError("could not resolve the download metadata") from exc
            revision = meta.commit_hash
            etag = meta.etag
            if not isinstance(revision, str) or not _HF_COMMIT_SHA.fullmatch(revision):
                raise RuntimeError("could not resolve an immutable revision")
            if not isinstance(etag, str) or not etag or total_bytes <= 0:
                raise RuntimeError("could not resolve the file identity")
            with self._lock:
                if self._cancelled:
                    return
            registry, owner = _claim_stt_repository(repo)
            with self._lock:
                if self._cancelled:
                    return
            _prepare_stt_cache_for_http(repo, hub_cache)
            with self._lock:
                self._repo = repo
                self._filename = filename
                self._total_bytes = total_bytes
                self._etag = etag
                self._revision = revision
            from core.inference.stt_download_worker import (
                reap_download,
                spawn_download,
                terminate_download,
            )

            file_args = [arg for path in model.files for arg in ("--filename", path)]
            process = spawn_download(
                ["--repo-id", repo, "--revision", revision, *file_args],
                hf_token = normalize_token(hf_token),
                hub_cache = hub_cache,
            )
            with self._lock:
                if self._cancelled:
                    terminate_download(process)
                self._process = process
            stderr = reap_download(process)
            with self._lock:
                if self._process is process:
                    self._process = None
                cancelled = self._cancelled
            if process.returncode == 0 and not cancelled:
                if audio_cpp_files.cached_files(model, hub_cache = hub_cache) is None:
                    raise RuntimeError("downloaded file is missing from the captured cache")
                from core.inference.audio_cpp_models import forget

                forget(model.id)
                with self._lock:
                    _remember_completed_download(
                        self._completed_download_ids,
                        self._download_id,
                        cancelled = self._cancelled,
                    )
                return
            with self._lock:
                if cancelled or process.returncode < 0:
                    self._cancelled = True
                    return
            detail = (stderr or b"").decode("utf-8", "replace").strip()
            logger.warning("audio.cpp STT download failed for %s: %s", model_id, detail)
            with self._lock:
                self._error = modelscope_missing(detail) or f"Download failed for '{model_id}'."
        except SttModelIdError as exc:
            with self._lock:
                self._error = str(exc)
        except Exception as exc:
            with self._lock:
                if not self._cancelled:
                    logger.warning("audio.cpp STT download failed for %s: %s", model_id, exc)
                    self._error = modelscope_missing(exc) or f"Download failed for '{model_id}'."
        finally:
            if registry is not None and owner is not None and repo is not None:
                registry.release_repository_owner(repo, owner)


_download_state = _AudioCppDownloadState()


def start_model_download(model: Optional[str], hf_token: Optional[str] = None) -> str:
    model = get_audio_cpp_stt_sidecar().keep_loaded_variant(model)
    return _download_state.start(str(model or DEFAULT_AUDIO_CPP_STT_MODEL).strip(), hf_token)


def download_status() -> dict:
    return _download_state.status()


def cancel_model_download(model: Optional[str] = None, download_id: Optional[str] = None) -> bool:
    requested = str(model).strip() if model is not None else None
    return _download_state.cancel(requested, download_id)


def _launches_on_cpu(entry: AudioCppModel, force_cpu: bool) -> bool:
    return force_cpu or _training_active() or entry.family in CPU_ONLY_FAMILIES


def _same_placement(on_cpu: bool, entry: AudioCppModel, force_cpu: bool) -> bool:
    """Whether a server on the CPU (or not) is where a launch now would put ``entry``."""
    wants_cpu = _launches_on_cpu(entry, force_cpu)
    if on_cpu == wants_cpu:
        return True
    # A GPU build with no visible GPU runs on the CPU either way, so training starting or ending moves nothing.
    try:
        return on_cpu and runtime_runs_on_cpu()
    except Exception:  # noqa: BLE001 - an unreadable runtime keeps the old reload
        return False


class AudioCppSttSidecar:
    """Owns one audiocpp_server serving an ASR model and proxies dictation to it."""

    def __init__(self, keep_alive_seconds: float = STT_KEEP_ALIVE_SECONDS) -> None:
        self._lock = threading.RLock()
        self._load_state_lock = threading.Lock()
        self._server: Optional[AudioCppServer] = None
        self._model_id: Optional[str] = None
        self._model: Optional[AudioCppModel] = None
        # Legacy keys are reported back as-is so client string comparisons keep matching.
        self._loaded_as: Optional[str] = None
        self._forced_cpu = False
        # Where the server actually runs: training also puts it on the CPU, without the user asking.
        self._launched_cpu = False
        # Tracked separately: ``model_options`` is not part of AudioCppModel equality.
        self._aligned = False
        self._live = False
        self._live_open = 0
        self._idle_timer: Optional[threading.Timer] = None
        self._idle_generation = 0
        self._keep_alive_seconds = keep_alive_seconds
        self._loading = False
        self._loading_model: Optional[str] = None
        self._load_cancel_event: Optional[threading.Event] = None
        self._load_owner_cancel_event: Optional[threading.Event] = None
        self._starting_process: Optional[subprocess.Popen] = None
        self._update_in_progress = False

    @property
    def loaded_model(self) -> Optional[str]:
        # Lock-free: transcribe() holds _lock for the whole inference, and status polls must not queue behind it.
        if not self._server_alive():
            return None
        return self._loaded_as or self._model_id

    @property
    def loaded_variant(self) -> Optional[str]:
        model = self._model
        return model.variant.key if model is not None and self._server_alive() else None

    @property
    def device(self) -> Optional[str]:
        server = self._server
        return server.backend if server is not None and server.alive() else None

    @property
    def _gpu_disabled(self) -> Optional[bool]:
        """Whether the live server runs on the CPU backend: the fact training admission reads, not the preference."""
        server = self._server
        if server is None or not server.alive():
            return None
        return server.backend == "cpu"

    def keep_loaded_variant(self, model: Optional[str]) -> Optional[str]:
        """A bare row id keeps the variant already loaded for that row, not the row's default."""
        loaded = self._model
        if loaded is None or not self._server_alive() or model is None or not str(model).strip():
            return model
        base, variant = split_variant_ref(str(model).strip())
        if variant is not None:
            return model
        ref = parse_identifier(base)
        # A legacy key or sub-folder id names its own variant (``audiocpp-moonshine-tiny``).
        if ref is None or ref.variant_hint or ref.id.lower() != loaded.id.lower():
            return model
        return loaded.canonical_id

    def is_loading(self) -> bool:
        with self._load_state_lock:
            return self._loading

    @property
    def loading_model(self) -> Optional[str]:
        """The row id a load in flight is reading, so a delete of its repo can wait for it."""
        with self._load_state_lock:
            return self._loading_model if self._loading else None

    @property
    def holds_timestamp_aligner(self) -> bool:
        """Whether the forced aligner is open, or may be opened by a load in flight: neither names it
        as the loaded model, so a folder-scoped delete guard would miss it."""
        if self._aligned and self._server_alive():
            return True
        loading = self.loading_model
        return bool(loading) and family_from_names([loading]) in _ALIGNED_FAMILIES

    @property
    def keep_alive_seconds(self) -> float:
        return self._keep_alive_seconds

    def _server_alive(self) -> bool:
        server = self._server
        return server is not None and server.alive()

    def _cancel_idle_unload_locked(self) -> None:
        self._idle_generation += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_unload_locked()
        if not self._server_alive():
            return
        generation = self._idle_generation
        timer = threading.Timer(self._keep_alive_seconds, self._idle_unload, args = (generation,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _idle_unload(self, generation: int) -> None:
        with self._lock:
            if generation != self._idle_generation:
                return
            if self._live_open:
                self._schedule_idle_unload_locked()
                return
            logger.info("Unloading idle audio.cpp STT model %s", self._model_id)
            self._release_locked()

    def _release_locked(self) -> None:
        self._cancel_idle_unload_locked()
        server = self._server
        self._server = None
        self._model_id = None
        self._model = None
        self._loaded_as = None
        self._forced_cpu = False
        self._launched_cpu = False
        self._aligned = False
        self._live = False
        if server is not None:
            server.stop()

    def _holds_expected_model(self, expected: Optional[str]) -> bool:
        if expected is None:
            return True
        current = self._model_id
        if current is None:
            return False
        try:
            # Legacy keys and folder ids name one model; hub ids match case-insensitively.
            return current.casefold() == acm_row_id(expected).casefold()
        except Exception:  # noqa: BLE001 - an unresolvable name is not this model
            return False

    def unload(
        self,
        wait: bool = True,
        expected_model: Optional[str] = None,
    ) -> None:
        if not self._lock.acquire(blocking = wait):
            return
        try:
            if not self._holds_expected_model(expected_model):
                return
            self._release_locked()
        finally:
            self._lock.release()

    def _raise_if_update_in_progress(self) -> None:
        if self._update_in_progress:
            raise SttEngineUnavailableError(
                "The audio runtime is being updated. Try dictation again shortly."
            )

    @contextmanager
    def update_maintenance(self) -> Iterator[bool]:
        """Block new loads while utils.audio_cpp_update replaces the managed audio.cpp tree."""
        self._update_in_progress = True
        try:
            with self._lock:
                model_was_active = self._server_alive()
                self._release_locked()
                yield model_was_active
        finally:
            self._update_in_progress = False

    def cancel_pending_load(self) -> bool:
        with self._load_state_lock:
            event = self._load_cancel_event
            if not self._loading or event is None:
                return False
            event.set()
            process = self._starting_process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
        return True

    def _cancel_owned_load(self, owner: threading.Event) -> bool:
        with self._load_state_lock:
            event = self._load_cancel_event
            if not self._loading or event is None or self._load_owner_cancel_event is not owner:
                return False
            event.set()
            process = self._starting_process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
        return True

    def wait_for_load_to_settle(self) -> None:
        with self._lock:
            pass

    def _ensure_model_downloaded(self, model: AudioCppModel) -> str:
        try:
            return audio_cpp_files.materialize(model)
        except FileNotFoundError:
            raise SttModelNotDownloadedError(
                f"STT model '{model.display_name}' ({model.variant.key}) is not downloaded yet."
            ) from None
        except AudioCppUnavailableError as exc:
            # A path the runtime cannot open (Windows MAX_PATH) is a runtime limit, not a missing download.
            raise SttEngineUnavailableError(str(exc)) from exc

    def _ensure_aligner_downloaded(
        self,
        entry: AudioCppModel,
        on_phase: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        from core.inference import audio_cpp_backend

        try:
            aligner = audio_cpp_backend._resolve_companion(entry, QWEN3_ALIGNER, network = False)
            if audio_cpp_files.is_downloaded(aligner):
                return
        except RuntimeError:
            pass
        _notify(on_phase, "downloading_aligner")
        try:
            aligner = audio_cpp_backend._resolve_companion(entry, QWEN3_ALIGNER, network = True)
            problem = audio_cpp_server.stale_runtime_download_problem(aligner)
            if problem:
                raise audio_cpp_server.AudioCppRuntimeTooOldError(problem)
            audio_cpp_backend.AudioCppBackend._download_missing(aligner, None, cancel_event)
        except AudioCppRequestCancelledError:
            raise SttTranscriptionCancelledError("Transcription cancelled.") from None
        except Exception as exc:  # noqa: BLE001 - every failure reads the same to the user
            reason = sanitize_runtime_detail(str(exc)) or type(exc).__name__
            logger.warning("audio.cpp: timestamp aligner download failed: %s", reason)
            raise SttModelNotDownloadedError(
                f"Could not download the timestamp aligner ({reason}). "
                "Turn off Timestamps to transcribe without them."
            ) from exc
        forget(QWEN3_ALIGNER.id)

    def _with_aligner(self, entry: AudioCppModel) -> AudioCppModel:
        from core.inference import audio_cpp_backend

        try:
            aligner = audio_cpp_backend._resolve_companion(entry, QWEN3_ALIGNER, network = False)
            aligner_path = audio_cpp_files.materialize(aligner)
        except AudioCppUnavailableError as exc:
            raise SttEngineUnavailableError(str(exc)) from exc
        except (FileNotFoundError, RuntimeError):
            raise SttModelNotDownloadedError(
                "The timestamp aligner is not downloaded. Turn off Timestamps to transcribe "
                "without them."
            ) from None
        options = dict(entry.model_options or {})
        session = dict(options.get("session_options") or {})
        session[QWEN3_ALIGNER.session_option] = aligner_path
        return replace(entry, model_options = {**options, "session_options": session})

    def load(
        self,
        model: Optional[str] = None,
        request_cancel_event: Optional[threading.Event] = None,
        device: Optional[str] = None,
        *,
        timestamps: bool = False,
        on_phase: Optional[Callable[[str], None]] = None,
        live: bool = False,
    ) -> None:
        from core.inference.audio_device import stt_device_forces_cpu

        if request_cancel_event is not None and request_cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        self._raise_if_update_in_progress()
        entry = resolve_audio_cpp_stt_model(self.keep_loaded_variant(model))
        aligned = bool(timestamps) and entry.family in _ALIGNED_FAMILIES
        streaming = bool(live) and not aligned and family_streams(entry.family)
        with self._lock:
            if request_cancel_event is not None and request_cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            self._raise_if_update_in_progress()
            ensure_engine_available()
            force_cpu = (
                self._forced_cpu
                if device is None and self._server_alive()
                else stt_device_forces_cpu(device)
            )
            if (
                self._server_alive()
                and self._model == entry
                and self._forced_cpu == force_cpu
                # A server training moved to the CPU goes back to the GPU once training ends.
                and _same_placement(self._launched_cpu, entry, force_cpu)
                and (self._aligned or not aligned)
                and (self._live or not streaming)
            ):
                self._loaded_as = _reported_name(model, entry)
                self._schedule_idle_unload_locked()
                return
            if self._live_open and self._server_alive():
                # A restart would cut off the open live session.
                raise SttModelBusyError(
                    "Voice mode is transcribing live. Try again once it stops listening."
                )
            model_path = self._ensure_model_downloaded(entry)
            served = entry
            if aligned:
                self._ensure_aligner_downloaded(entry, on_phase, request_cancel_event)
                served = self._with_aligner(entry)
            cancel_event = (
                request_cancel_event if request_cancel_event is not None else threading.Event()
            )
            with self._load_state_lock:
                self._load_cancel_event = cancel_event
                self._load_owner_cancel_event = request_cancel_event
                self._loading = True
                self._loading_model = entry.id
            try:
                if cancel_event.is_set():
                    raise SttLoadCancelledError("Dictation model loading was cancelled.")
                # Decided under the loading flag: training admission reads is_loading() without the lock.
                # During training the model goes to CPU so dictation cannot reclaim VRAM training freed.
                run_on_cpu = _launches_on_cpu(entry, force_cpu)
                self._release_locked()
                _notify(on_phase, "loading")

                def _track(process: subprocess.Popen) -> None:
                    with self._load_state_lock:
                        self._starting_process = process

                try:
                    server = AudioCppServer.start(
                        served,
                        model_path,
                        force_cpu = run_on_cpu,
                        cancel_event = cancel_event,
                        on_process = _track,
                        streaming = streaming,
                    )
                except AudioCppStartCancelledError as exc:
                    raise SttLoadCancelledError(str(exc)) from exc
                except AudioCppUnavailableError as exc:
                    raise SttEngineUnavailableError(str(exc)) from exc
                self._server = server
                self._model_id = entry.id
                self._model = entry
                self._loaded_as = _reported_name(model, entry)
                self._forced_cpu = force_cpu
                self._launched_cpu = server.backend == "cpu"
                self._aligned = aligned
                self._live = streaming
                self._schedule_idle_unload_locked()
            finally:
                with self._load_state_lock:
                    self._loading = False
                    self._loading_model = None
                    self._load_cancel_event = None
                    self._load_owner_cancel_event = None
                    self._starting_process = None

    def transcribe(
        self,
        audio: bytes,
        model: Optional[str] = None,
        language: Optional[str] = None,
        fast: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict:
        del fast  # audio.cpp ASR families decode greedily; there is no beam knob to trade.
        self._raise_if_update_in_progress()
        ensure_engine_available()
        entry = resolve_audio_cpp_stt_model(self.keep_loaded_variant(model))
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        # Fail before decoding so a long clip does not burn CPU only to 409; use the cheap probe first, since materialize prunes the link farm.
        if not audio_cpp_files.is_downloaded(entry):
            self._ensure_model_downloaded(entry)
        decoded_audio = _decode_audio_bounded(audio, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        with _temp_wav(_pcm_to_wav_bytes(decoded_audio)) as path:
            return self.transcribe_path(path, model, language, cancel_event = cancel_event)

    def ensure_aligner(
        self,
        model: Optional[str],
        on_phase: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Runs before the load so a 1.1 GB download holds neither the load lock nor dictation.
        Takes the request's cancel event: this is the call that does the first download."""
        entry = resolve_audio_cpp_stt_model(self.keep_loaded_variant(model))
        if entry.family in _ALIGNED_FAMILIES:
            self._ensure_aligner_downloaded(entry, on_phase, cancel_event)

    def transcribe_path(
        self,
        path: Path,
        model: Optional[str],
        language: Optional[str],
        *,
        timestamps: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_phase: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """Transcribe a server-local 16/24 kHz mono WAV in place."""
        self._raise_if_update_in_progress()
        ensure_engine_available()
        target = self.keep_loaded_variant(model)
        entry = resolve_audio_cpp_stt_model(target)
        lang = normalize_whisper_language(language)
        if not audio_cpp_files.is_downloaded(entry):
            self._ensure_model_downloaded(entry)
        rate, duration = _wav_rate_and_duration(Path(path))
        aligned = bool(timestamps) and entry.family in _ALIGNED_FAMILIES
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        with self._lock:
            try:
                # The caller's own name, so a legacy key stays the name status reports.
                self.load(
                    target,
                    request_cancel_event = cancel_event,
                    timestamps = aligned,
                    on_phase = on_phase,
                )
                _notify(on_phase, "transcribing")
                # A strict spec without a language option (Hviske-v6) has no use for one.
                keys = entry.request_keys
                sent = (
                    _runtime_language(entry.family, language)
                    if keys is None or "language" in keys
                    else None
                )
                payload = self._post_details(
                    path,
                    sent,
                    cancel_event,
                    _request_options(entry, aligned, duration),
                    timeout = _transcribe_timeout(duration),
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise SttTranscriptionCancelledError("Transcription cancelled.")
            except Exception:
                if cancel_event is not None and cancel_event.is_set():
                    raise SttTranscriptionCancelledError("Transcription cancelled.")
                raise
            finally:
                self._schedule_idle_unload_locked()
        details = stt_details.normalize(payload, entry.family, rate)
        detected = details["language"]
        if sent == "auto":
            # OWSM reports what it heard, not the ignored choice; OWSM-CTC only echoes "auto" back.
            detected = None if str(detected or "").lower() == "auto" else detected
        result = {
            "text": details["text"],
            "language": (detected or lang) if sent == "auto" else (lang or detected),
            "duration": duration,
            "model": _reported_name(model, entry),
        }
        for key in ("segments", "words"):
            if details.get(key):
                result[key] = details[key]
        if details.get("speaker_ids"):
            result["speakers"] = list(details["speaker_ids"])
        return result

    def open_live(
        self,
        model: Optional[str],
        sample_rate: int,
        language: Optional[str] = None,
    ) -> LiveTranscript:
        self._raise_if_update_in_progress()
        ensure_engine_available()
        target = self.keep_loaded_variant(model)
        entry = resolve_audio_cpp_stt_model(target)
        if not family_streams(entry.family):
            raise SttLiveUnsupportedError(f"{entry.display_name} does not transcribe live.")
        keys = entry.request_keys
        sent = (
            _runtime_language(entry.family, language)
            if keys is None or "language" in keys
            else None
        )
        with self._lock:
            self.load(target, live = True)
            server = self._server
            if server is None or not self._live:
                raise SttLiveUnsupportedError(f"{entry.display_name} does not transcribe live.")
            try:
                session = LiveTranscript(server.port, server.model_id, sample_rate, sent)
            except LiveTranscriptError as exc:
                raise SttEngineUnavailableError(str(exc)) from exc
            self._live_open += 1
        return session

    def close_live(self, session: LiveTranscript) -> None:
        session.close()
        with self._lock:
            self._live_open = max(0, self._live_open - 1)
            self._schedule_idle_unload_locked()

    def cancel_transcription(self, cancel_event: threading.Event) -> bool:
        already_cancelled = cancel_event.is_set()
        cancel_event.set()
        return self._cancel_owned_load(cancel_event) or not already_cancelled

    def _post_details(
        self,
        path: Path,
        lang: Optional[str],
        cancel_event: Optional[threading.Event],
        options: dict,
        *,
        timeout: float = _TRANSCRIBE_TIMEOUT_SECONDS,
        short_retry: bool = False,
    ) -> dict:
        server = self._server
        if server is None:
            raise SttEngineUnavailableError("The audio runtime is not running.")
        body: dict = {"model": server.model_id, "audio": str(path)}
        if lang:
            body["language"] = lang
        if options:
            body["options"] = dict(options)

        def post(request: dict) -> bytes:
            return server.post_json(
                _DETAILS_PATH,
                request,
                timeout = timeout,
                cancel_event = cancel_event,
            )[1]

        try:
            try:
                data = post(body)
            except AudioCppRequestError as exc:
                if "language" not in body or not 400 <= exc.status < 500:
                    raise
                # A dictation language is a hint: transcribe without it rather than fail.
                logger.info(
                    "audio.cpp: %s rejected language %r (%s); retrying without it",
                    server.model.family,
                    body["language"],
                    exc.detail,
                )
                data = post({k: v for k, v in body.items() if k != "language"})
            payload = json.loads(data.decode("utf-8"))
        except AudioCppRequestCancelledError as exc:
            # The server keeps decoding the abandoned clip and would queue the next request; stop it. The caller holds self._lock.
            self._release_locked()
            raise SttTranscriptionCancelledError("Transcription cancelled.") from exc
        except AudioCppRequestError as exc:
            # The runtime's own words reach the client, so strip paths and credentials first.
            detail = sanitize_runtime_detail(exc.detail) or "The audio runtime refused the request."
            if 400 <= exc.status < 500:
                # The server rejected this clip or option (e.g. an unsupported language), not a broken runtime.
                raise SttAudioDecodeError(detail) from exc
            if _looped_short_clip(exc.detail, options):
                # The short cap may have cut real words; once more at the full budget.
                logger.info(
                    "audio.cpp: %s hit the short-clip cap (%s); retrying",
                    server.model.family,
                    detail,
                )
                retry = {**options, "max_tokens": _MOSS_DEFAULT_MAX_TOKENS}
                return self._post_details(
                    path, lang, cancel_event, retry, timeout = timeout, short_retry = True
                )
            if short_retry and _HIT_TOKEN_CAP in (exc.detail or ""):
                logger.info(
                    "audio.cpp: %s heard no words in a short clip (%s)", server.model.family, detail
                )
                return {"text": ""}
            note_runtime_inference_failure(str(exc))
            raise SttEngineUnavailableError(f"The audio runtime failed: {detail}") from exc
        except (AudioCppUnavailableError, ValueError) as exc:
            if cancel_event is None or not cancel_event.is_set():
                note_runtime_inference_failure(f"{type(exc).__name__}: {exc}")
            raise SttEngineUnavailableError(
                "The audio runtime did not answer the request."
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise SttAudioDecodeError("Could not decode the audio.")
        clear_runtime_inference_failure()
        return payload


_sidecar: Optional[AudioCppSttSidecar] = None


def get_audio_cpp_stt_sidecar() -> AudioCppSttSidecar:
    global _sidecar
    if _sidecar is None:
        _sidecar = AudioCppSttSidecar()
    return _sidecar
