# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import bisect
import functools
import json
import math
import re
import subprocess
import tempfile
import threading
import wave
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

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
    resolve_for_stt,
    split_variant_ref,
)
from core.inference.audio_cpp_failures import failure_of, offload_options
from core.inference.audio_errors import sanitize_runtime_detail
from core.inference.audio_cpp_server import (
    AudioCppRequestCancelledError,
    AudioCppRequestError,
    AudioCppServer,
    AudioCppStartCancelledError,
    AudioCppUnavailableError,
    runs_off_torch_gpu,
    runs_on_picked_card,
    runtime_runs_on_cpu,
)
from core.inference.stt_ggml_sidecar import (
    _pcm_to_wav_bytes,
    _transcribe_timeout,
    _TRANSCRIBE_TIMEOUT_SECONDS,
)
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
    _claim_stt_repository,
    _decode_audio_bounded,
    plain_wav,
    _prepare_stt_cache_for_http,
    _SttDownloadState,
    _training_active,
    normalize_whisper_language,
    sounding_parts,
)
from utils.native_parts import is_installed
from loggers import get_logger

logger = get_logger(__name__)

_DETAILS_PATH = "/v1/audio/transcriptions/details"


# Fixed chunking keeps the runtime off its Silero VAD, which Studio does not ship.
QWEN3_ALIGNER = CompanionModel(
    f"{AUDIO_CPP_REPO}/Qwen3-ForcedAligner-0.6B-GGUF",
    "Q8_0",
    "qwen3_asr.forced_aligner_model_path",
)
_ALIGNED_FAMILIES = frozenset({"qwen3_asr"})
# model_specs/cohere_asr2.json; any other language fails the request.
_COHERE_ASR2_LANGUAGES = frozenset("en fr de es it pt nl pl el ar ja zh vi ko".split())
# Without preserve_punctuation the runtime rebuilds text from aligned words, losing punctuation.
_TIMESTAMP_OPTIONS = {
    "return_timestamps": "true",
    "audio_chunk_mode": "fixed",
    "qwen3_asr.preserve_punctuation": "true",
}

# Elsewhere a prompt replaces the instruction: Nemotron given "Unsloth, GGUF" describes the audio.
PROMPT_HINT_FAMILIES = frozenset({"qwen3_asr", "vibevoice_asr"})

# MOSS fails outright at max_tokens, and audio.cpp refuses prompt + max_tokens past the context.
_MOSS_FAMILY = "moss_transcribe_diarize"
_MOSS_DEFAULT_MAX_TOKENS = 5120
_MOSS_TOKENS_PER_SECOND = 12
_MOSS_CONTEXT_TOKENS = 131_072
_MOSS_PROMPT_TOKENS_PER_SECOND = 13.5
_MOSS_PROMPT_OVERHEAD_TOKENS = 512


_ONE_PASS_MAX_TOKENS = {"ming3_audio": 256, "firered_audio": 300}
_ONE_PASS_TOKENS_PER_SECOND = 8


def _moss_max_tokens(duration: Optional[float]) -> Optional[int]:
    if not duration or duration <= 0:
        return None
    budget = max(_MOSS_DEFAULT_MAX_TOKENS, math.ceil(duration * _MOSS_TOKENS_PER_SECOND))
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


def _request_options(
    entry: AudioCppModel,
    aligned: bool,
    duration: Optional[float],
    extra: Optional[Mapping[str, Any]] = None,
    *,
    timed: bool = False,
) -> dict:
    options = dict(_TIMESTAMP_OPTIONS) if aligned else {}
    if timed:
        options["return_timestamps"] = "true"
    keys = entry.request_keys
    if entry.family == _MOSS_FAMILY and (keys is None or "max_tokens" in keys):
        max_tokens = _moss_max_tokens(duration)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
    if entry.family in _ONE_PASS_MAX_TOKENS and duration:
        budget = math.ceil(duration * _ONE_PASS_TOKENS_PER_SECOND)
        if budget > _ONE_PASS_MAX_TOKENS[entry.family]:
            options["max_tokens"] = budget
    options.update((key, value) for key, value in (extra or {}).items() if value is not None)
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
    """Any language string that is not a Nemotron prompt key fails the request."""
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
    if family == "cohere_asr2" and code not in _COHERE_ASR2_LANGUAGES:
        return None
    return code


# Models like TinyASR cannot detect language and name the codes they accept.
_LANGUAGE_REQUIRED = re.compile(
    r"does not detect the language.*?set language to one of:\s*([^(\n]+)",
    re.IGNORECASE,
)


class SttEngineUnavailableError(SttUnavailableError):
    """audiocpp_server is not installed or stopped serving."""


def _stt_tmp_dir() -> Path:
    from utils.paths.storage_roots import ensure_dir, studio_root, tmp_root
    try:
        return ensure_dir(studio_root() / "cache" / "audiocpp-stt")
    except Exception:  # noqa: BLE001 - an unusable studio root falls back to the temp dir
        directory = tmp_root()
        directory.mkdir(parents = True, exist_ok = True)
        return directory


@contextmanager
def _temp_wav(wav_bytes: bytes) -> Iterator[Path]:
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


def _wav_sounding_parts(path: Path) -> tuple[list[tuple[int, int]], int]:
    with wave.open(str(path), "rb") as w:
        rate, size = w.getframerate(), w.getframerate() // 100 * w.getsampwidth() * w.getnchannels()

        def blocks():
            while second := w.readframes(rate // 100 * 100):
                yield from (second[i : i + size] for i in range(0, len(second), size))

        return sounding_parts(blocks(), rate, w.getnframes()), w.getnframes()


def _without_long_silence(source: Path, parts: list[tuple[int, int]], target: Path) -> None:
    """The parts of a WAV with a second between them, so words of two parts never form one line."""
    with wave.open(str(source), "rb") as w, wave.open(str(target), "wb") as out:
        out.setparams(w.getparams())
        for index, (start, end) in enumerate(parts):
            if index:
                out.writeframesraw(bytes(w.getframerate() * w.getsampwidth() * w.getnchannels()))
            w.setpos(start)
            while start < end:
                count = min(1 << 16, end - start)
                out.writeframesraw(w.readframes(count))
                start += count


def _back_on_the_clock(result: dict, parts: list[tuple[int, int]], rate: int) -> None:
    begin, begins = 0, []
    for start, end in parts:
        begins.append(begin / rate)
        begin += end - start + rate

    def part_of(time: float) -> int:
        return max(0, bisect.bisect_right(begins, time) - 1)

    def moved(time: float, part: int) -> float:
        return time + parts[part][0] / rate - begins[part]

    words, lines = result.get("words"), result.get("segments")
    # Lines made from words are made again: the end of a short last word does not look late.
    regroup = bool(words and lines) and lines == stt_details.group_words(words)
    for key in ("segments", "words", "speaker_turns"):
        for span in result.get(key) or ():
            # Models are a few frames early or late, so half of the added second goes to each side.
            first = part_of(span["start"] + 0.5)
            last = first if key == "words" else max(first, part_of(span["end"] - 0.5))
            regroup |= key == "segments" and last > first
            start = max(moved(span["start"], first), parts[first][0] / rate)
            end, stop = moved(span["end"], last), parts[last][1] / rate
            # Parakeet lets a word last until the next one, here across the silence.
            end = max(start, min(end, stop) if start < stop else end)
            span["start"], span["end"] = round(start, 3), round(end, 3)
    if regroup and words:
        result["segments"] = stt_details.group_words(words)


def _notify(on_phase: Optional[Callable[[str], None]], phase: str) -> None:
    if on_phase is None:
        return
    try:
        on_phase(phase)
    except Exception:  # noqa: BLE001 - progress reporting never fails a transcription
        logger.debug("audio.cpp: phase callback failed", exc_info = True)


AUDIO_CPP_STT_MODELS: tuple[str, ...] = RECOMMENDED_STT_MODELS


def resolve_audio_cpp_stt_model(
    model: Optional[str],
    variant: Optional[str] = None,
    *,
    network: bool = False,
    hf_token: Optional[str] = None,
) -> AudioCppModel:
    """network=False reads the HF cache so dictation works offline."""
    if model is None or not str(model).strip():
        model = DEFAULT_AUDIO_CPP_STT_MODEL
    base, ref_variant = split_variant_ref(str(model).strip())
    if parse_identifier(base) is None:
        raise SttModelIdError(
            f"STT model '{model}' is not an audio GGUF the audio runtime can transcribe with."
        )
    found = resolve_for_stt(base, variant or ref_variant, hf_token, network = network)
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
            row = resolve_for_stt(base, hf_token = hf_token)
            if row is not None and row.transcribes and row.unsupported is None:
                raise SttModelNotDownloadedError(
                    f"STT model '{base}' ({variant or ref_variant}) is not downloaded yet."
                ) from exc
        raise SttModelIdError(str(exc)) from exc
    return replace(found, server_task = found.workflows["transcribe"].server_task)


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
    base, variant = split_variant_ref(str(requested or "").strip())
    return base if variant is None and is_legacy_key(base) else entry.id


def is_model_downloaded(model: Optional[str]) -> bool:
    try:
        return audio_cpp_files.is_downloaded(resolve_audio_cpp_stt_model(model))
    except Exception:  # noqa: BLE001 - a probe never fails its caller
        return False


def downloaded_model_ids() -> list[str]:
    """Includes downloaded legacy keys, which Settings and dictation compare against."""
    try:
        ids = list(dict.fromkeys(m.id for m in downloaded_models("asr")))
    except Exception:  # noqa: BLE001 - status never fails on a cache walk
        return []
    for key in legacy_keys():
        if acm_resolve_folder(key) not in {i.lower() for i in ids}:
            continue
        try:
            model = resolve_for_stt(key)
        except Exception:  # noqa: BLE001 - one unreadable key never hides the rest
            continue
        if (
            model is not None
            and model.transcribes
            and model.unsupported is None
            and audio_cpp_files.is_downloaded(model)
        ):
            ids.append(key)
    return ids


def acm_resolve_folder(key: str) -> str:
    return acm_row_id(key).lower()


def acm_row_id(model: Optional[str]) -> str:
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
    if not is_installed("av"):
        return False
    return True


def ensure_engine_available() -> str:
    try:
        return audio_cpp_server.ensure_binary()
    except AudioCppUnavailableError as exc:
        raise SttEngineUnavailableError(str(exc)) from exc


def _base_and_variant(name: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    if not name:
        return None, None
    base, variant = split_variant_ref(name)
    ref = parse_identifier(base)
    return base, variant or (ref.variant_hint if ref is not None else None)


class _AudioCppDownloadState(_SttDownloadState):
    _label = "audio.cpp STT"

    def status(self) -> dict:
        snapshot = super().status()
        # A variant pick arrives folded in as row:variant, but callers track the row.
        snapshot["model"], snapshot["variant"] = _base_and_variant(snapshot["model"])
        snapshot["cancelled_model"], _variant = _base_and_variant(snapshot["cancelled_model"])
        return snapshot

    def _is_target(self, model_id: str) -> bool:
        if acm_resolve_folder(self._model_id) != acm_resolve_folder(model_id):
            return False
        _base, variant = _base_and_variant(model_id)
        return variant is None or variant == _base_and_variant(self._model_id)[1]

    def start(
        self,
        model_id: str,
        hf_token: Optional[str] = None,
    ) -> str:
        model_id = str(model_id or DEFAULT_AUDIO_CPP_STT_MODEL).strip()
        resolve_audio_cpp_stt_model_id(model_id)
        return self._start(model_id, model_id, hf_token)

    def _run(
        self,
        model_id: str,
        hf_token: Optional[str],
        hub_cache: Optional[Path] = None,
    ) -> None:
        hub_cache = self._cache_root(hub_cache)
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
            revision, files = self._resolve_files(repo, model.files, hf_token)
            with self._reserved(
                repo, hub_cache, _claim_stt_repository, _prepare_stt_cache_for_http
            ):
                self._download_files(repo, revision, files, hf_token, hub_cache)
                if audio_cpp_files.cached_files(model, hub_cache = hub_cache) is None:
                    raise RuntimeError("downloaded file is missing from the captured cache")
                forget(model.id)
                self._mark_completed()
        except Exception as exc:
            self._fail(model_id, exc)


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
    wants_cpu = _launches_on_cpu(entry, force_cpu)
    if on_cpu == wants_cpu:
        return True
    # A GPU build with no visible GPU runs on the CPU either way, so training moves nothing.
    try:
        return on_cpu and runtime_runs_on_cpu()
    except Exception:  # noqa: BLE001 - an unreadable runtime keeps the old reload
        return False


_CPU_RETRY_CODES = frozenset({"out_of_memory", "gpu_unavailable"})


def _with_experts_on_disk(entry: AudioCppModel, served: AudioCppModel) -> Optional[AudioCppModel]:
    if "disk_experts" not in offload_options(entry):
        return None
    options = dict(served.model_options or {})
    # Older runtimes know only the family-prefixed name, not ``moe_disk_experts``.
    session = {
        **dict(options.get("session_options") or {}),
        f"{entry.family}.disk_experts": True,
    }
    return replace(served, model_options = {**options, "session_options": session})


def _start_server(
    entry: AudioCppModel,
    served: AudioCppModel,
    model_path: str,
    force_cpu: bool,
    cancel_event: threading.Event,
    on_process: Callable[[subprocess.Popen], None],
) -> AudioCppServer:
    def start(model: AudioCppModel, cpu: bool) -> AudioCppServer:
        return AudioCppServer.start(
            model, model_path, force_cpu = cpu, cancel_event = cancel_event, on_process = on_process
        )

    try:
        return start(served, force_cpu)
    except AudioCppUnavailableError as exc:
        failure = failure_of(exc)
        if (
            force_cpu
            or cancel_event.is_set()
            or failure is None
            or failure.code not in _CPU_RETRY_CODES
            or failure.extras.get("device") == "cpu"
        ):
            raise
    if failure.code == "out_of_memory" and not _training_active():
        offloaded = _with_experts_on_disk(entry, served)
        if offloaded is not None:
            logger.warning(
                "audio.cpp: %s does not fit on the GPU; reading its experts from disk", entry.id
            )
            try:
                return start(offloaded, False)
            except AudioCppUnavailableError as exc:
                if cancel_event.is_set():
                    raise
                logger.warning("audio.cpp: %s failed with its experts on disk: %s", entry.id, exc)
    logger.warning("audio.cpp: %s could not start on the GPU; retrying on the CPU", entry.id)
    return start(served, True)


class AudioCppSttSidecar:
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
        # A server that fell back to the CPU is kept: retrying the GPU would reload it on every request.
        self._cpu_fallback = False
        self.yielded_gpu = False
        # Tracked separately: ``model_options`` is not part of AudioCppModel equality.
        self._aligned = False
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
        """Training admission reads where the live server actually runs, not the preference."""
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
        """Lets a delete of the model's repo wait for the load in flight."""
        with self._load_state_lock:
            return self._loading_model if self._loading else None

    @property
    def holds_timestamp_aligner(self) -> bool:
        """The loaded model never names the aligner, so a folder-scoped delete guard would miss it."""
        if self._aligned and self._server_alive():
            return True
        loading = self.loading_model
        return bool(loading) and family_from_names([loading]) in _ALIGNED_FAMILIES

    @property
    def keep_alive_seconds(self) -> float:
        return self._keep_alive_seconds

    def set_keep_alive_seconds(self, seconds: float) -> None:
        with self._lock:
            self._keep_alive_seconds = max(0.0, float(seconds))
            self._schedule_idle_unload_locked()

    def _server_alive(self) -> bool:
        server = self._server
        return server is not None and server.alive()

    def _cancel_idle_unload_locked(self) -> None:
        self._idle_generation += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def keep_alive(self) -> bool:
        """Push the idle unload back for a server that is already resident.

        Voice typing heartbeats this while it is enabled so the first press after a
        pause does not pay for a load. A model that has already gone is reported,
        never reloaded: the heartbeat must stay cheap, and the next real press owns
        the load.
        """
        with self._lock:
            if not self._server_alive():
                return False
            self._schedule_idle_unload_locked()
            return True

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_unload_locked()
        if not self._server_alive() or self._keep_alive_seconds <= 0:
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
        self._cpu_fallback = False
        self.yielded_gpu = False
        self._aligned = False
        if server is not None:
            server.stop()

    def _holds_expected_model(self, expected: Optional[str]) -> bool:
        if expected is None:
            return True
        current = self._model_id
        if current is None:
            return False
        try:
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
    ) -> None:
        """A server already holding the aligner keeps it for untimestamped requests (no restart)."""
        from core.inference.audio_device import (
            stt_auto_yields_gpu,
            stt_device_asks_for_gpu,
            stt_device_forces_cpu,
        )

        if request_cancel_event is not None and request_cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        self._raise_if_update_in_progress()
        entry = resolve_audio_cpp_stt_model(self.keep_loaded_variant(model))
        aligned = bool(timestamps) and entry.family in _ALIGNED_FAMILIES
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
                and (self._cpu_fallback or _same_placement(self._launched_cpu, entry, force_cpu))
                and (self._aligned or not aligned)
                and not (self.yielded_gpu and device and stt_device_asks_for_gpu(device))
            ):
                self._loaded_as = _reported_name(model, entry)
                self._schedule_idle_unload_locked()
                return
            model_path = self._ensure_model_downloaded(entry)
            served, weights = entry, [model_path]
            if aligned:
                self._ensure_aligner_downloaded(entry, on_phase, request_cancel_event)
                served = self._with_aligner(entry)
                weights.append(
                    served.model_options["session_options"][QWEN3_ALIGNER.session_option]
                )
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
                # Decide under the loading flag: training admission reads is_loading() without the lock.
                must_use_cpu = _launches_on_cpu(entry, force_cpu) or runtime_runs_on_cpu()
                self._release_locked()
                yields = (
                    not must_use_cpu
                    and not runs_off_torch_gpu()
                    and stt_auto_yields_gpu(device, *weights, on_card = runs_on_picked_card())
                )
                run_on_cpu = must_use_cpu or yields or _training_active()
                _notify(on_phase, "loading")

                def _track(process: subprocess.Popen) -> None:
                    with self._load_state_lock:
                        self._starting_process = process

                try:
                    server = _start_server(
                        entry, served, model_path, run_on_cpu, cancel_event, _track
                    )
                except AudioCppStartCancelledError as exc:
                    raise SttLoadCancelledError(str(exc)) from exc
                except AudioCppUnavailableError as exc:
                    failure = failure_of(exc)
                    raise SttEngineUnavailableError(
                        failure.message if failure is not None else str(exc)
                    ) from exc
                self._server = server
                self._model_id = entry.id
                self._model = entry
                self._loaded_as = _reported_name(model, entry)
                self._forced_cpu = force_cpu
                self._launched_cpu = server.backend == "cpu"
                self._cpu_fallback = self._launched_cpu and (yields or not run_on_cpu)
                self.yielded_gpu = yields
                self._aligned = aligned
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
        *,
        prompt: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
        preloaded: bool = False,
    ) -> dict:
        del fast  # audio.cpp ASR families decode greedily; there is no beam knob to trade.
        self._raise_if_update_in_progress()
        ensure_engine_available()
        entry = resolve_audio_cpp_stt_model(self.keep_loaded_variant(model))
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        # Check before decoding; the cheap probe goes first because materialize prunes the link farm.
        if not audio_cpp_files.is_downloaded(entry):
            self._ensure_model_downloaded(entry)
        decoded_audio = plain_wav(audio) or _decode_audio_bounded(audio, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        with _temp_wav(_pcm_to_wav_bytes(decoded_audio)) as path:
            return self.transcribe_path(
                path,
                model,
                language,
                cancel_event = cancel_event,
                prompt = prompt,
                options = options,
                preloaded = preloaded,
            )

    def ensure_aligner(
        self,
        model: Optional[str],
        on_phase: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Runs before the load so the aligner download holds neither the load lock nor dictation."""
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
        prompt: Optional[str] = None,
        options: Optional[Mapping[str, Any]] = None,
        preloaded: bool = False,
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
        parts, total = _wav_sounding_parts(path)
        if not parts:
            return {
                "text": "",
                "language": lang,
                "duration": duration,
                "model": _reported_name(model, entry),
            }
        if parts != [(0, total)]:
            # MOSS writes until its token limit on silence.
            with _temp_wav(b"") as short:
                _without_long_silence(path, parts, short)
                result = self.transcribe_path(
                    short,
                    model,
                    language,
                    timestamps = timestamps,
                    cancel_event = cancel_event,
                    on_phase = on_phase,
                    prompt = prompt,
                    options = options,
                    preloaded = preloaded,
                )
            _back_on_the_clock(result, parts, rate)
            return {**result, "duration": duration}
        options = dict(options or {})
        if entry.family not in PROMPT_HINT_FAMILIES:
            prompt = None
        # The server reads a prompt from "text"; a strict spec refuses it as an option.
        if "prompt" not in (entry.request_keys or ()):
            prompt = options.pop("prompt", None) or prompt
        aligned = bool(timestamps) and entry.family in _ALIGNED_FAMILIES
        timed = (
            bool(timestamps)
            and not aligned
            and stt_details.timestamp_mode(entry.family) == "on_request"
        )
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        with self._lock:
            try:
                if preloaded:
                    if not self._server_alive() or self._model != entry:
                        raise SttModelBusyError(
                            "The voice model changed. Try this recording again."
                        )
                else:
                    # The caller's own name, so a legacy key stays the name status reports.
                    self.load(
                        target,
                        request_cancel_event = cancel_event,
                        timestamps = aligned,
                        on_phase = on_phase,
                    )
                _notify(on_phase, "transcribing")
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
                    _request_options(entry, aligned, duration, options, timed = timed),
                    text = str(prompt or "").strip(),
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
        details = stt_details.normalize(
            payload, entry.family, rate, requested = stt_details.asks_for_spans(options)
        )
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
        for key in ("segments", "words", "speaker_turns"):
            if details.get(key):
                result[key] = details[key]
        if details.get("speaker_ids"):
            result["speakers"] = list(details["speaker_ids"])
        return result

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
        text: str = "",
        timeout: float = _TRANSCRIBE_TIMEOUT_SECONDS,
    ) -> dict:
        server = self._server
        if server is None:
            raise SttEngineUnavailableError("The audio runtime is not running.")
        body: dict = {"model": server.model_id, "audio": str(path)}
        if lang:
            body["language"] = lang
        if text:
            body["text"] = text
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
                if not 400 <= exc.status < 500:
                    raise
                required = _LANGUAGE_REQUIRED.search(exc.detail or "")
                if required:
                    choices = [c.strip() for c in required.group(1).split(",") if c.strip()]
                    wanted = (lang or "").split("-", 1)[0].lower()
                    pick = next(
                        (c for c in choices if c.lower() == wanted),
                        choices[0] if choices else None,
                    )
                    if pick:
                        logger.info(
                            "audio.cpp: %s requires an explicit language; retrying with %r",
                            server.model.family,
                            pick,
                        )
                        body["language"] = pick
                        data = post(body)
                elif "language" in body:
                    # A dictation language is a hint: transcribe without it rather than fail.
                    logger.info(
                        "audio.cpp: %s rejected language %r (%s); retrying without it",
                        server.model.family,
                        body["language"],
                        exc.detail,
                    )
                    data = post({k: v for k, v in body.items() if k != "language"})
                else:
                    raise
            payload = json.loads(data.decode("utf-8"))
        except AudioCppRequestCancelledError as exc:
            # The server keeps decoding an abandoned clip, so stop it; the caller holds self._lock.
            self._release_locked()
            raise SttTranscriptionCancelledError("Transcription cancelled.") from exc
        except AudioCppRequestError as exc:
            # The runtime's own words reach the client, so strip paths and credentials first.
            detail = sanitize_runtime_detail(exc.detail) or "The audio runtime refused the request."
            if 400 <= exc.status < 500:
                # A 4xx rejects this clip or option; the runtime is not broken.
                raise SttAudioDecodeError(detail) from exc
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
