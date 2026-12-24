# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""mtmd STT sidecar for non-Whisper ASR: one llama-server on an ephemeral 127.0.0.1 port; two GGUFs."""

from __future__ import annotations

import base64
import http.client
import json
import secrets
import socket
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from loggers import get_logger

from utils.process_lifetime import (
    adopt_pid,
    child_popen_kwargs,
    forget_pid,
    is_process_shutting_down,
)

from core.inference.stt_ggml_sidecar import _pcm_to_wav_bytes
from core.inference.stt_sidecar import (
    STT_KEEP_ALIVE_SECONDS,
    SttContextSizeError,
    SttIncompleteTranscriptionError,
    SttLoadCancelledError,
    SttAudioDecodeError,
    SttModelBusyError,
    SttModelIdError,
    SttModelNotDownloadedError,
    SttUnavailableError,
    SttTranscriptionCancelledError,
    _claim_stt_repository,
    _close_connection_on_cancel,
    _decode_audio_bounded,
    _fallback_revisions,
    _HF_COMMIT_SHA,
    _prepare_stt_cache_for_http,
    _read_revision_record,
    _MAX_AUDIO_SECONDS,
    _SttDownloadState,
    _remember_completed_download,
    _stt_quiet_window_end,
    _TARGET_SAMPLE_RATE,
    _training_active,
    _write_revision_record,
    QWEN3_ASR_LANGUAGE_NAMES,
    normalize_whisper_language,
)

logger = get_logger(__name__)

# Bounded so training is not stalled by a long recording.
_ACTIVE_REQUEST_DRAIN_TIMEOUT = 30.0


@dataclass(frozen = True)
class MtmdSttModel:
    repo: str
    model_file: str
    mmproj_file: str
    label: str
    # Qwen3-ASR emits "language English<asr_text>" before the transcript.
    transcript_marker: Optional[str] = None
    # Audio tokens/s, prompt excluded so a cold Auto start never exceeds the counted size.
    audio_tokens_per_second: float = 0.0


# Every entry takes Qwen3-ASR's assistant-prefill language hint; see _post_transcribe before adding another family.
MTMD_STT_MODELS: dict[str, MtmdSttModel] = {
    "qwen3-asr-0.6b": MtmdSttModel(
        repo = "unslothai/Qwen3-ASR-0.6B-GGUF",
        model_file = "Qwen3-ASR-0.6B-Q8_0.gguf",
        mmproj_file = "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        label = "Qwen3-ASR 0.6B",
        transcript_marker = "<asr_text>",
        audio_tokens_per_second = 13.0,
    ),
    "qwen3-asr-1.7b": MtmdSttModel(
        repo = "unslothai/Qwen3-ASR-1.7B-GGUF",
        model_file = "Qwen3-ASR-1.7B-Q8_0.gguf",
        mmproj_file = "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
        label = "Qwen3-ASR 1.7B",
        transcript_marker = "<asr_text>",
        audio_tokens_per_second = 13.0,
    ),
}
# Voxtral Mini answers audio instead of transcribing in chat mode; Parakeet and Nemotron lack llama.cpp text architectures.

_TRANSCRIBE_PROMPT = "Transcribe the audio."
# Generous cap; it only stops a looping model before the request timeout.
_TRANSCRIPT_TOKENS_PER_SECOND = 30
_MIN_TRANSCRIPT_TOKENS = 512
# A whole 30-minute upload cannot go in one request: the server runs a 4096-token context
# (see load()) and Qwen3-ASR spends about 13 tokens on each second of audio, so a single
# request only holds a few minutes. Long audio is cut into these windows instead, and 60s
# keeps the prompt (about 800 tokens) and the output budget (1800) together inside 4096.
_MTMD_WINDOW_SECONDS = 60
# Output allowance is reserved alongside the measured audio/prompt tokens in Auto mode.
_MAX_TRANSCRIPT_TOKENS = 16384
_AUTO_CONTEXT_MIN = 4096
_MAX_CONTEXT_LENGTH = 65536
_CONTEXT_MARGIN = 64
# One answer must not judge a long file that is mostly silence.
_NO_SPEECH_CHECK_SECONDS = 30.0
_NO_SPEECH_CHECK_TOKENS = 4
_NO_SPEECH_ANSWER = "language None"


def _auto_start_size(hint: Optional[int]) -> int:
    if type(hint) is int and _AUTO_CONTEXT_MIN < hint <= _MAX_CONTEXT_LENGTH and hint % 256 == 0:
        return hint
    return _AUTO_CONTEXT_MIN


def _validate_context_length(value: Optional[int]) -> Optional[int]:
    if value is not None and (
        type(value) is not int
        or (value != 0 and not (1024 <= value <= _MAX_CONTEXT_LENGTH and value % 256 == 0))
    ):
        raise SttContextSizeError(
            "Voice context must be Auto (0) or a multiple of 256 from 1024 to 65536 tokens."
        )
    return value


def _auto_context_length(input_tokens: int, output_tokens: int) -> int:
    required = input_tokens + output_tokens + _CONTEXT_MARGIN
    if required > _MAX_CONTEXT_LENGTH:
        raise SttContextSizeError(
            "This recording needs more than the model's 64K context. Split it into shorter recordings."
        )
    return max(_AUTO_CONTEXT_MIN, ((required + 4095) // 4096) * 4096)


def _window_pcm(decoded_audio) -> list:
    """Cut decoded audio into context-sized windows, preferring a nearby pause."""
    window = _MTMD_WINDOW_SECONDS * _TARGET_SAMPLE_RATE
    windows = []
    start = 0
    while start < len(decoded_audio):
        end = min(start + window, len(decoded_audio))
        quiet = _stt_quiet_window_end(decoded_audio, start, window)
        if quiet is not None and quiet > start:
            end = quiet
        windows.append(decoded_audio[start:end])
        start = end
    return windows


def _joined_progress(on_progress, done: list):
    """Report a window's partial text on top of the windows already transcribed."""

    def report(update):
        finished = " ".join(part for part in done if part)
        text = update.get("text") or ""
        on_progress({"text": f"{finished} {text}".strip()})

    return report


def _transcript_token_budget(audio_seconds: Optional[float]) -> int:
    """Output cap for a clip. A fixed one silently truncated long audio."""
    if not audio_seconds or audio_seconds <= 0:
        return _MIN_TRANSCRIPT_TOKENS
    scaled = int(audio_seconds * _TRANSCRIPT_TOKENS_PER_SECOND)
    return max(_MIN_TRANSCRIPT_TOKENS, min(scaled, _MAX_TRANSCRIPT_TOKENS))


def _already_pcm16_wav(audio: bytes) -> Optional[float]:
    """Length in seconds when ``audio`` is already 16 kHz mono 16-bit PCM WAV.

    That is exactly what the recorder encodes, and decoding then re-encoding it
    through PyAV was pure per-dictation overhead. The header is checked strictly,
    so anything unusual still takes the decoder.
    """
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return None
    view = memoryview(audio)
    fmt: Optional[tuple[int, int, int, int]] = None
    data_len: Optional[int] = None
    offset = 12
    while offset + 8 <= len(audio):
        chunk_id = bytes(view[offset : offset + 4])
        chunk_len = int.from_bytes(view[offset + 4 : offset + 8], "little")
        start = offset + 8
        end = start + chunk_len
        if end > len(audio):
            return None
        if chunk_id == b"fmt ":
            if chunk_len < 16:
                return None
            fmt = (
                int.from_bytes(view[start : start + 2], "little"),
                int.from_bytes(view[start + 2 : start + 4], "little"),
                int.from_bytes(view[start + 4 : start + 8], "little"),
                int.from_bytes(view[start + 14 : start + 16], "little"),
            )
        elif chunk_id == b"data":
            data_len = chunk_len
            break
        # Chunks are word aligned.
        offset = end + (chunk_len & 1)
    if fmt != (1, 1, _TARGET_SAMPLE_RATE, 16) or not data_len:
        return None
    seconds = data_len / (2 * _TARGET_SAMPLE_RATE)
    if seconds > _MAX_AUDIO_SECONDS:
        return None
    return seconds


def _cold_start_context(model_id: str, audio_seconds: Optional[float]) -> int:
    """Lower bound of the counted size: a short guess still resizes, never adds a start."""
    audio_tokens = int((audio_seconds or 0) * MTMD_STT_MODELS[model_id].audio_tokens_per_second)
    try:
        return _auto_context_length(audio_tokens, _transcript_token_budget(audio_seconds))
    except SttContextSizeError:
        return _AUTO_CONTEXT_MIN


_SERVER_START_TIMEOUT_SECONDS = 180.0
_TRANSCRIBE_TIMEOUT_SECONDS = 600.0


def resolve_mtmd_model_id(model: Optional[str]) -> str:
    """Validate a curated mtmd model id. Custom repos are not supported here."""
    normalized = (model or "").strip()
    if normalized in MTMD_STT_MODELS:
        return normalized
    raise SttModelIdError(
        f"STT model '{model}' is not a curated llama.cpp dictation model. "
        f"Choose one of: {', '.join(MTMD_STT_MODELS)}."
    )


def is_mtmd_model(model: Optional[str]) -> bool:
    return (model or "").strip() in MTMD_STT_MODELS


def find_llama_server_binary() -> Optional[str]:
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._find_llama_server_binary()


def is_available() -> bool:
    """True when llama-server is installed and audio can be decoded."""
    if find_llama_server_binary() is None:
        return False
    try:
        import av  # noqa: F401
    except Exception:
        # No PyAV means every transcription 501s on decode, so offering a multi-gigabyte download here would be a waste.
        return False
    return True


def _llama_server_child_env(binary: str) -> dict:
    """The chat backend's llama-server environment, for the same binary."""
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._llama_server_env_for_binary(binary)


def ensure_engine_available() -> str:
    binary = find_llama_server_binary()
    if not binary:
        raise SttUnavailableError(
            "llama.cpp is not installed, so these dictation models cannot run. "
            "Run `unsloth studio update` to install it."
        )
    return binary


def _open_server_log(port: int):
    """None on any error: logging must never block a load. Epoch first: the log list presorts by name."""
    try:
        from core.inference.llama_cpp import _swa_cache_path
        from utils.log_retention import prune_log_dir

        log_dir = _swa_cache_path().parent / "logs" / "llama-server"
        log_dir.mkdir(parents = True, exist_ok = True)
        path = log_dir / f"llama-{int(time.time())}-dictation-port-{port}.log"
        # Append: a relaunch in the same second on the same port must not erase a crash log.
        handle = open(path, "a", encoding = "utf-8")
        prune_log_dir(log_dir, "llama-*.log", protect = path)
        logger.info("dictation llama-server stdout/stderr -> %s", path)
        return handle
    except Exception as exc:  # noqa: BLE001 - best effort
        logger.warning("Could not open the dictation llama-server log file: %s", exc)
        return None


def _reap(process: Optional[subprocess.Popen]) -> None:
    """Waits for exit, since terminate alone returns before the child's port and VRAM are actually freed."""
    if process is None:
        return
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout = 10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout = 10)
    except Exception as exc:  # noqa: BLE001 - shutdown must not raise
        logger.warning("Could not reap llama-server (pid %s): %s", process.pid, exc)
    finally:
        # Forget the pid only once dead: a live child must stay in the shutdown sweep record.
        if process.poll() is not None:
            forget_pid(process.pid)
        else:
            logger.warning(
                "llama-server (pid %s) survived the reap; leaving it adopted so a later "
                "sweep can still find it",
                process.pid,
            )


def _cached_file(
    model_id: str,
    filename: str,
    *,
    hub_cache: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Optional[str]:
    from huggingface_hub import hf_hub_download

    from core.inference.stt_sidecar import _active_hf_hub_cache

    root = hub_cache if hub_cache is not None else _active_hf_hub_cache()
    try:
        return hf_hub_download(
            repo_id = MTMD_STT_MODELS[model_id].repo,
            filename = filename,
            revision = revision,
            local_files_only = True,
            cache_dir = str(root),
        )
    except Exception:
        return None


def _cached_model_paths(
    model_id: str,
    *,
    hub_cache: Optional[Path] = None,
    revision: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Both cached files in *hub_cache* (default: the active cache, then search_other_locations), else None."""
    spec = MTMD_STT_MODELS[model_id]
    if hub_cache is None:
        from core.inference.model_cache_search import search_other_locations
        from core.inference.stt_sidecar import _active_hf_hub_cache

        cached = _cached_model_paths(
            model_id, hub_cache = Path(_active_hf_hub_cache()), revision = revision
        )
        if cached is not None:
            return cached
        return search_other_locations(
            lambda listing: _location_candidates(spec, listing, revision),
            lambda candidate: _location_hit(model_id, candidate, revision),
        )
    root = hub_cache

    def cached_at(candidate_revision: str) -> Optional[tuple[str, str]]:
        model = _cached_file(
            model_id,
            spec.model_file,
            hub_cache = root,
            revision = candidate_revision,
        )
        mmproj = _cached_file(
            model_id,
            spec.mmproj_file,
            hub_cache = root,
            revision = candidate_revision,
        )
        if model is None or mmproj is None:
            return None
        return model, mmproj

    # Explicit revisions keep both files on the downloaded commit.
    if revision is not None:
        return cached_at(revision)

    recorded = _read_revision_record(spec.repo)
    if recorded:
        cached = cached_at(recorded)
        if cached is not None:
            return cached

    for candidate in _fallback_revisions(spec.repo, hub_cache = root):
        cached = cached_at(candidate)
        if cached is not None:
            _write_revision_record(spec.repo, candidate)
            return cached
    return None


def _pair_in(directory: Path, spec: MtmdSttModel) -> Optional[tuple[str, str]]:
    model, mmproj = directory / spec.model_file, directory / spec.mmproj_file
    try:
        if model.is_file() and mmproj.is_file():
            return str(model), str(mmproj)
    except OSError:
        pass
    return None


def _location_candidates(
    spec: MtmdSttModel, listing, revision: Optional[str]
) -> list[tuple[str, Path]]:
    """Hub caches of the repo, then dirs holding both files; loose ones skip pinned revisions."""
    found = [("cache", hub_cache) for hub_cache in listing.caches_holding(spec.repo)]
    if revision is None:
        found += [("loose", d) for d in listing.dirs_holding(spec.model_file, spec.mmproj_file)]
    return found


def _location_hit(
    model_id: str, candidate: tuple[str, Path], revision: Optional[str]
) -> Optional[tuple[str, str]]:
    kind, directory = candidate
    if kind == "cache":
        return _cached_model_paths(model_id, hub_cache = directory, revision = revision)
    return _pair_in(directory, MTMD_STT_MODELS[model_id])


# The panel polls every 750ms and each probe stats the snapshot twice, so memoise briefly.
_DOWNLOADED_PROBE_TTL_SECONDS = 2.0
_downloaded_probe_lock = threading.Lock()
# Keyed by (model id, account): a copy in one account's custom folder is not another account's download.
_downloaded_probe: dict[tuple[str, str], tuple[float, bool]] = {}
# Bumped on every invalidation so an in-flight probe cannot overwrite a cleared entry.
_downloaded_probe_generation = 0


def _forget_downloaded_probe(model_id: Optional[str] = None) -> None:
    """Drop memoised answers, for one model (every account) or all of them."""
    global _downloaded_probe_generation
    with _downloaded_probe_lock:
        _downloaded_probe_generation += 1
        if model_id is None:
            _downloaded_probe.clear()
        else:
            for key in [key for key in _downloaded_probe if key[0] == model_id]:
                del _downloaded_probe[key]


def is_model_downloaded(model_id: str) -> bool:
    if model_id not in MTMD_STT_MODELS:
        return False
    from core.inference.model_cache_search import account_scope

    key = (model_id, account_scope())
    with _downloaded_probe_lock:
        cached = _downloaded_probe.get(key)
        if cached is not None and time.monotonic() - cached[0] < _DOWNLOADED_PROBE_TTL_SECONDS:
            return cached[1]
        generation = _downloaded_probe_generation
    downloaded = _cached_model_paths(model_id) is not None
    with _downloaded_probe_lock:
        # Timestamp now, not before the probe: a slow cache would store a near-expired entry.
        if generation == _downloaded_probe_generation:
            _downloaded_probe[key] = (time.monotonic(), downloaded)
    return downloaded


def _hub_entry_missing(exc: BaseException) -> bool:
    """The Hub answered that this file (or revision) does not exist, as opposed to a network, auth or gate error."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"EntryNotFoundError", "RemoteEntryNotFoundError", "RevisionNotFoundError"})


class _MtmdDownloadState(_SttDownloadState):
    """Tracks the two-file download of one mtmd dictation model.

    ``specs`` / ``cached_paths`` / ``resolve`` let another llama.cpp sidecar (the FLUX.3 prompt upsampler) reuse the
    same pinned two-file download; None keeps the dictation catalogue, looked up at call time. A spec with a ``files``
    tuple downloads those files instead of its model and projector (the Images text-to-mask segmenter).
    """

    _needs_size = False

    def __init__(
        self,
        specs: Optional[dict] = None,
        cached_paths = None,
        resolve = None,
        label: str = "mtmd STT",
        describe_error = None,
    ) -> None:
        super().__init__()
        self._specs = specs
        self._cached_paths_fn = cached_paths
        self._resolve_fn = resolve
        self._label = label
        # (model_id, exception) -> a message for the UI, or None for the generic one.
        self._describe_error_fn = describe_error

    def _spec(self, model_id: str):
        return (self._specs if self._specs is not None else MTMD_STT_MODELS)[model_id]

    def _resolve(self, model_id: Optional[str]) -> str:
        return (self._resolve_fn or resolve_mtmd_model_id)(model_id)

    def _describe_error(self, name: str, exc: Exception) -> Optional[str]:
        described = None
        if self._describe_error_fn is not None:
            with suppress(Exception):  # the generic message still reaches the UI
                described = self._describe_error_fn(name, exc)
        return described or super()._describe_error(name, exc)

    def _cached_paths(self, model_id: str, **kwargs):
        return (self._cached_paths_fn or _cached_model_paths)(model_id, **kwargs)

    def start(
        self,
        model_id: str,
        hf_token: Optional[str] = None,
    ) -> str:
        model_id = self._resolve(model_id)
        return self._start(model_id, model_id, hf_token)

    def _run(
        self,
        model_id: str,
        hf_token: Optional[str],
        hub_cache: Optional[Path] = None,
    ) -> None:
        hub_cache = self._cache_root(hub_cache)
        spec = self._spec(model_id)
        try:
            # A spec may pin a commit (the segmenter's variants); none, or a branch such as "main", resolves the newest.
            pinned = getattr(spec, "revision", None)
            if not isinstance(pinned, str) or not _HF_COMMIT_SHA.fullmatch(pinned):
                pinned = None
            filenames = getattr(spec, "files", None) or (spec.model_file, spec.mmproj_file)
            try:
                revision, files = self._resolve_files(spec.repo, filenames, hf_token, pinned)
            except Exception as exc:
                fallback = getattr(spec, "fallback", None)
                if not fallback or not _hub_entry_missing(exc):
                    raise
                # A spec whose file is not published (yet) at its revision downloads its fallback instead:
                # the segmenter's pre-quantized file falls back to the bf16 one.
                logger.info(
                    "%s: %s lacks a file of %s (%s); downloading %s instead",
                    self._label,
                    spec.repo,
                    model_id,
                    exc,
                    fallback,
                )
                with self._lock:
                    if self._cancelled:
                        return
                    self._model_id = fallback
                self._run(fallback, hf_token, hub_cache)
                return
            with self._reserved(
                spec.repo, hub_cache, _claim_stt_repository, _prepare_stt_cache_for_http
            ):
                self._download_files(spec.repo, revision, files, hf_token, hub_cache)
                if self._cached_paths(model_id, hub_cache = hub_cache, revision = revision) is None:
                    raise RuntimeError("downloaded mtmd files are missing from the captured cache")
                _write_revision_record(spec.repo, revision)
                self._mark_completed()
        except Exception as exc:
            self._fail(model_id, exc)
        finally:
            # The memo is stale however this ended; dropping it now lets the next poll settle.
            _forget_downloaded_probe(model_id)


_download_state = _MtmdDownloadState()


def start_model_download(model: Optional[str], hf_token: Optional[str] = None) -> str:
    return _download_state.start(resolve_mtmd_model_id(model), hf_token)


def download_status() -> dict:
    return _download_state.status()


def cancel_model_download(model: Optional[str] = None, download_id: Optional[str] = None) -> bool:
    try:
        model_id = resolve_mtmd_model_id(model) if model is not None else None
    except SttModelIdError:
        return False
    return _download_state.cancel(model_id, download_id)


class MtmdSttSidecar:
    """One llama-server process serving the selected mtmd dictation model."""

    def __init__(self, keep_alive_seconds: float = STT_KEEP_ALIVE_SECONDS) -> None:
        self._lock = threading.RLock()
        # Held across a whole startup; _lock is released while llama-server boots.
        self._start_lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._api_key: Optional[str] = None
        self._model_id: Optional[str] = None
        self._binary_path_revision: Optional[int] = None
        self._loading = False
        # Published as soon as Popen returns so a startup can be preempted before _process is set.
        self._starting_process: Optional[subprocess.Popen] = None
        # Resident server launched with GPU off for training; kept so later dictation is not stuck on CPU.
        self._gpu_disabled = False
        # Apart from _gpu_disabled, so training restarts while the preference survives.
        self._forced_cpu = False
        self._load_cancel_event: Optional[threading.Event] = None
        self._load_owner_cancel_event: Optional[threading.Event] = None
        self._update_in_progress = False
        self._keep_alive_seconds = keep_alive_seconds
        self._idle_timer: Optional[threading.Timer] = None
        self._generation = 0
        # Transcription runs outside _lock; the idle timer stays disarmed while requests are in flight.
        self._active_requests = 0
        self._context_length = 0
        self._context_preference = 0  # 0 is Auto; a positive value is a hard limit.

    @property
    def loaded_model(self) -> Optional[str]:
        # Lock-free: the status route reads this on the event loop while _lock may be held.
        return self._model_id if self._process_alive() else None

    @property
    def device(self) -> Optional[str]:
        # derived, not a second probe: two probes can straddle the publish and report a device with no model
        return "llama.cpp" if self.loaded_model else None

    @property
    def context_length(self) -> Optional[int]:
        return self._context_length if self.loaded_model else None

    @property
    def context_length_preference(self) -> int:
        return self._context_preference

    def is_loading(self) -> bool:
        # Bare bool read, for the same reason as loaded_model.
        return self._loading

    @property
    def keep_alive_seconds(self) -> float:
        return self._keep_alive_seconds

    def _process_alive(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    def _cancel_idle_unload_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def keep_alive(self) -> bool:
        """Push the idle unload back for a server that is already resident.

        Voice typing heartbeats this while it is enabled so the first press after a
        pause does not pay for a load. A model that has already gone is reported,
        never reloaded: the heartbeat must stay cheap enough to run in the
        background, and the next real press owns the load.
        """
        with self._lock:
            if not self._process_alive():
                return False
            self._schedule_idle_unload_locked()
            return True

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_unload_locked()
        if self._keep_alive_seconds <= 0 or self._active_requests:
            return
        generation = self._generation
        timer = threading.Timer(self._keep_alive_seconds, self._idle_unload, args = (generation,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _idle_unload(self, generation: int) -> None:
        with self._lock:
            if generation != self._generation or self._active_requests:
                return
            self._release_locked()

    def _release_locked(self) -> None:
        self._cancel_idle_unload_locked()
        self._generation += 1
        process = self._process
        try:
            # Reap before clearing so lock-free readers see the model until its VRAM is freed.
            _reap(process)
        finally:
            self._process = None
            self._port = None
            self._api_key = None
            self._model_id = None
            self._binary_path_revision = None
            self._context_length = 0
            self._context_preference = 0

    def _drain_active_requests(self, deadline: float) -> None:
        """Must not hold _lock: transcribe claims _active_requests under it, so the wait would block
        itself."""
        while self._active_requests and time.monotonic() < deadline:
            time.sleep(0.1)

    def _holds_expected_model(self, expected: Optional[str]) -> bool:
        """Compared under the lock: another surface can switch the resident model before the release
        arrives."""
        if expected is None:
            return True
        current = self._model_id
        if current is None:
            return False
        if current == expected:
            return True
        try:
            return current == resolve_mtmd_model_id(expected)
        except Exception:  # noqa: BLE001 - an unresolvable name is not this model
            return False

    def unload(
        self,
        wait: bool = True,
        expected_model: Optional[str] = None,
    ) -> None:
        """Busy is judged by _active_requests, since transcribe runs outside _lock; the drain is bounded."""
        if not wait and (self.is_loading() or self._active_requests):
            return
        # Bounded drain: do not kill llama-server under a live transcription, nor wait forever.
        drain_deadline = time.monotonic() + _ACTIVE_REQUEST_DRAIN_TIMEOUT
        if wait:
            self._drain_active_requests(drain_deadline)
        # Cancel first: a startup not yet assigned _process would republish the unloaded model. Outside _lock, since load() takes _start_lock then _lock.
        self.cancel_pending_load()
        self.wait_for_load_to_settle()
        while True:
            if not self._lock.acquire(blocking = wait):
                return
            try:
                # Recheck under the lock: transcribe claims _active_requests while holding it.
                if not self._holds_expected_model(expected_model):
                    return
                busy = bool(self._active_requests)
                if busy and not wait:
                    return
                if not busy or time.monotonic() >= drain_deadline:
                    if busy:
                        logger.warning(
                            "mtmd STT still had %d active request(s) after %.0fs; "
                            "releasing anyway",
                            self._active_requests,
                            _ACTIVE_REQUEST_DRAIN_TIMEOUT,
                        )
                    self._release_locked()
                    return
            finally:
                self._lock.release()
            # Drain outside the lock (draining under it would deadlock the request), then retry.
            self._drain_active_requests(drain_deadline)

    def cancel_pending_load(self) -> bool:
        """Startup runs outside _lock and _process is set only once /health answers, so use an event."""
        if not self._loading:
            return False
        event = self._load_cancel_event
        if event is None:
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
        """Cancel startup only when it belongs to this transcription."""
        with self._lock:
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
        """Taking _start_lock is the wait: load holds it across startup and the cleanup of a
        cancelled one."""
        with self._start_lock:
            pass

    def _raise_if_update_in_progress(self) -> None:
        if self._update_in_progress:
            raise SttUnavailableError(
                "The local transcription runtime is being updated. Try dictation again shortly."
            )

    @contextmanager
    def update_maintenance(self) -> Iterator[bool]:
        """On Windows a live llama-server blocks the swap; the guard is published before waiting on
        the locks."""
        self._update_in_progress = True
        try:
            with self._start_lock, self._lock:
                model_was_active = self._process_alive()
                self._release_locked()
                yield model_was_active
        finally:
            self._update_in_progress = False

    @staticmethod
    def _reserve_free_port() -> tuple[socket.socket, int]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        return sock, sock.getsockname()[1]

    def _ensure_model_downloaded(self, model_id: str) -> tuple[str, str]:
        paths = _cached_model_paths(model_id)
        if paths is None:
            raise SttModelNotDownloadedError(f"STT model '{model_id}' is not downloaded yet.")
        return paths

    def load(
        self,
        model: Optional[str] = None,
        request_cancel_event: Optional[threading.Event] = None,
        device: Optional[str] = None,
        *,
        context_length: Optional[int] = None,
        auto_start_context: Optional[int] = None,
    ) -> None:
        """``device`` is the user's audio device preference; ``cpu`` starts
        llama-server at ``-ngl 0``, the same offload training already forces."""
        _validate_context_length(context_length)
        if request_cancel_event is not None and request_cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        self._raise_if_update_in_progress()
        model_id = resolve_mtmd_model_id(model)
        from utils.llama_cpp_path_settings import custom_llama_cpp_path_revision

        path_revision = custom_llama_cpp_path_revision()
        binary = ensure_engine_available()
        # startup happens outside _lock, so this keeps two callers from each spawning a server and orphaning the first
        with self._start_lock:
            if request_cancel_event is not None and request_cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            self._raise_if_update_in_progress()
            self._load_locked(
                model_id,
                binary,
                request_cancel_event,
                path_revision = path_revision,
                device = device,
                context_length = context_length,
                auto_start_context = auto_start_context,
            )

    def _load_locked(
        self,
        model_id: str,
        binary: str,
        request_cancel_event: Optional[threading.Event] = None,
        *,
        path_revision: Optional[int] = None,
        device: Optional[str] = None,
        context_length: Optional[int] = None,
        auto_start_context: Optional[int] = None,
        _context_size: Optional[int] = None,
        _active_request: bool = False,
    ) -> None:
        from core.inference.audio_device import stt_device_forces_cpu

        if path_revision is None:
            from utils.llama_cpp_path_settings import custom_llama_cpp_path_revision
            path_revision = custom_llama_cpp_path_revision()
        with self._lock:
            preference = (
                self._context_preference
                if context_length is None and self._process_alive()
                else (context_length or 0)
            )
            # A preload in Auto keeps the warm window. The actual recording sizes it after counting.
            context_size = (
                _context_size
                or preference
                or (
                    self._context_length
                    if self._process_alive()
                    and self._model_id == model_id
                    and self._context_preference == 0
                    else _auto_start_size(auto_start_context)
                )
            )
            other_requests = self._active_requests - int(_active_request)
            # None is no opinion: a caller sending none cannot move the server.
            if device is None:
                forced_cpu = (
                    self._forced_cpu if self._process_alive() else stt_device_forces_cpu(None)
                )
            else:
                forced_cpu = stt_device_forces_cpu(device)
            # Both mean "no offload", which _gpu_disabled already tracks.
            training = _training_active() or forced_cpu
            if (
                self._process_alive()
                and self._model_id == model_id
                and self._binary_path_revision == path_revision
            ):
                if other_requests > 0 and preference != self._context_preference:
                    raise SttModelBusyError(
                        "A transcription is using the current voice context. "
                        "Retry after it finishes to change the context setting."
                    )
                # Never restart a busy server just to move it back to the GPU; the next idle load does it.
                if self._context_length == context_size and (
                    self._gpu_disabled == training or other_requests > 0
                ):
                    self._context_preference = preference
                    # Recorded though nothing restarts: dropping it sends the next device-less load to the GPU.
                    self._forced_cpu = forced_cpu
                    self._schedule_idle_unload_locked()
                    return
            # Announce before the slow probe: is_loading() is read lock-free by training admission.
            cancel_event = (
                request_cancel_event if request_cancel_event is not None else threading.Event()
            )
            self._load_cancel_event = cancel_event
            self._load_owner_cancel_event = request_cancel_event
            self._loading = True
            released = False
            try:
                if cancel_event.is_set():
                    raise SttLoadCancelledError("Dictation model loading was cancelled.")
                # Before the release: a 409 for an undownloaded model must not cost the current server.
                model_path, mmproj_path = self._ensure_model_downloaded(model_id)
                # Only guard a live server: a request against one that already died must not block recovery.
                if other_requests > 0 and self._process_alive():
                    raise SttModelBusyError(
                        "A transcription is still running on the current dictation model. "
                        "Try again in a moment."
                    )
                self._release_locked()
                released = True
            finally:
                # Nothing started, so take the announcement back; past here the startup owns it.
                if not released:
                    self._loading = False
                    self._load_cancel_event = None
                    self._load_owner_cancel_event = None
            # Re-read last: training may have started while the old server was reaped.
            training = _training_active() or forced_cpu
        try:
            sock, port = self._reserve_free_port()
            cmd = [
                binary,
                "-m",
                model_path,
                "--mmproj",
                mmproj_path,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                # one short request at a time, so one slot keeps the footprint down next to a loaded chat model
                "--parallel",
                "1",
                # Explicit so the voice model cannot inherit a chat-sized cache.
                "--ctx-size",
                str(context_size),
                # Keeps the KV cache and the attention buffers small enough that the weights fit, which is what lets
                # llama.cpp's auto-fit choose a layer count instead of a hybrid that thrashes.
                "-fa",
                "on",
            ]
            if training:
                # -ngl 0 covers the main model only. clip.cpp offloads the projector on its own flag, which is what the
                # chat backend's _cmd_has_gpu_companion() treats as a GPU companion whatever --gpu-layers says.
                cmd.extend(["-ngl", "0", "--no-mmproj-offload"])
            sock.close()
            # Refuse to spawn once shutdown has begun; no shutdown step stops this sidecar.
            if is_process_shutting_down():
                raise SttLoadCancelledError(
                    "Unsloth is shutting down; not starting the MTMD server."
                )
            from core.inference.llama_cpp import (
                LlamaCppBackend,
                _llama_server_api_key_enabled,
                _llama_server_key_launch,
            )

            api_key = key_file = None
            key_env: dict = {}
            # A custom build without --api-key-file would exit on the flag; it runs keyless as before.
            if _llama_server_api_key_enabled() and LlamaCppBackend.probe_server_capabilities(
                binary
            ).get("supports_api_key_file", True):
                # Per-launch key against permissive CORS; read once at startup, so deleted once ready.
                api_key = secrets.token_urlsafe(32)
                key_argv, key_env, key_file = _llama_server_key_launch(api_key)
                # Right after the binary: --no-mmproj-offload has to stay last.
                cmd[1:1] = key_argv
            # A file, never a pipe: an undrained pipe blocks llama-server once its output fills the buffer.
            log_handle = _open_server_log(port)
            try:
                process = subprocess.Popen(
                    cmd,
                    stdout = log_handle if log_handle is not None else subprocess.DEVNULL,
                    stderr = subprocess.STDOUT if log_handle is not None else subprocess.DEVNULL,
                    stdin = subprocess.DEVNULL,
                    # Like chat: bundled and pip CUDA libs on the loader path; secrets scrubbed.
                    env = {**_llama_server_child_env(binary), **key_env},
                    # Die with Unsloth, so a crash never orphans a server on the GPU.
                    **child_popen_kwargs(),
                )
            finally:
                if log_handle is not None:
                    log_handle.close()
            # Published before the wait so training can preempt a startup that is already allocating.
            with self._lock:
                self._starting_process = process
            adopt_pid(process.pid)  # terminate_all backstop for graceful exits
            # Recheck once the pid is recorded (closes gate-to-record gap); _reap leaves nothing half-tracked.
            if is_process_shutting_down():
                _reap(process)
                raise SttLoadCancelledError(
                    "Unsloth is shutting down; not starting the MTMD server."
                )
            try:
                ready = self._wait_for_server(process, port, cancel_event)
            finally:
                if key_file is not None:
                    with suppress(OSError):
                        key_file.unlink()
            if not ready:
                # Reap here: _process is unset, so unload() misses a child ignoring SIGTERM.
                _reap(process)
                if cancel_event.is_set():
                    # 409 via the route, like other sidecars: expected preemption, not a broken or missing runtime (501).
                    raise SttLoadCancelledError(
                        "Dictation model loading was cancelled so training could start."
                    )
                raise SttUnavailableError(f"llama-server did not become ready for '{model_id}'.")
            try:
                actual_context = self._read_server_context(port, api_key, cancel_event = cancel_event)
                if actual_context != context_size:
                    raise SttContextSizeError(
                        f"The voice runtime loaded {actual_context} context tokens instead of "
                        f"{context_size}. Choose a supported context size or update the runtime."
                    )
                if cancel_event.is_set():
                    raise SttLoadCancelledError("Dictation model loading was cancelled.")
            except Exception as exc:
                _reap(process)
                if cancel_event.is_set():
                    raise SttLoadCancelledError("Dictation model loading was cancelled.") from exc
                raise
            with self._lock:
                self._process = process
                self._port = port
                self._api_key = api_key
                self._model_id = model_id
                self._context_length = actual_context
                self._context_preference = preference
                self._binary_path_revision = path_revision
                self._gpu_disabled = training
                self._forced_cpu = forced_cpu
                self._generation += 1
                self._schedule_idle_unload_locked()
        finally:
            with self._lock:
                self._loading = False
                self._load_cancel_event = None
                self._load_owner_cancel_event = None
                self._starting_process = None

    @staticmethod
    def _wait_for_server(
        process: subprocess.Popen,
        port: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        from core.inference.llama_cpp import LlamaCppBackend

        deadline = time.monotonic() + _SERVER_START_TIMEOUT_SECONDS
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                return False
            if process.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout = 2) as response:
                    if response.status == 200:
                        return LlamaCppBackend._health_listener_is_ours(process, port)
            except Exception:
                pass
            # Outside the except: a non-200 2xx would otherwise spin this loop with no delay.
            time.sleep(0.25)
        return False

    def transcribe(
        self,
        audio: bytes,
        model: Optional[str] = None,
        language: Optional[str] = None,
        fast: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_progress = None,
        *,
        context_length: Optional[int] = None,
        prompt: Optional[str] = None,
        decoded_audio = None,
    ) -> dict:
        """Transcribe encoded audio bytes, as the other sidecars do.

        ``fast`` has no effect: decoding is greedy. A supported ``language``
        prefills the assistant turn; otherwise the model auto-detects it.
        """
        ensure_engine_available()
        model_id = resolve_mtmd_model_id(model)
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        # No training guard: load() already pins the server to CPU while training runs.
        self._ensure_model_downloaded(model_id)
        wav_seconds = _already_pcm16_wav(audio) if decoded_audio is None else None
        if wav_seconds is not None and wav_seconds <= _MTMD_WINDOW_SECONDS:
            windows = [(audio, wav_seconds)]
            total_audio_seconds: Optional[float] = wav_seconds
        else:
            if decoded_audio is None:
                decoded_audio = _decode_audio_bounded(audio, cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            # llama-server aborts (mtmd GGML_ASSERT) on a one-sample clip.
            if len(decoded_audio) < _TARGET_SAMPLE_RATE // 1000:
                raise SttAudioDecodeError("Audio is too short (min 1 ms).")
            total_audio_seconds = (
                (len(decoded_audio) / _TARGET_SAMPLE_RATE) if len(decoded_audio) else None
            )
            if len(decoded_audio) > _MTMD_WINDOW_SECONDS * _TARGET_SAMPLE_RATE:
                windows = [
                    (_pcm_to_wav_bytes(window), len(window) / _TARGET_SAMPLE_RATE)
                    for window in _window_pcm(decoded_audio)
                ]
            else:
                windows = [
                    (
                        _pcm_to_wav_bytes(decoded_audio),
                        len(decoded_audio) / _TARGET_SAMPLE_RATE,
                    )
                ]
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        first_window_seconds = windows[0][1] if windows else total_audio_seconds
        start_context = 0 if context_length else _cold_start_context(model_id, first_window_seconds)
        self.load(
            model_id,
            request_cancel_event = cancel_event,
            **({"context_length": context_length} if context_length is not None else {}),
            **({"auto_start_context": start_context} if start_context > _AUTO_CONTEXT_MIN else {}),
        )
        parts: list[str] = []
        for wav_bytes, audio_seconds in windows:
            # A single request reports its own text; a window reports on top of the
            # windows already transcribed.
            progress = on_progress
            if on_progress is not None and len(windows) > 1:
                progress = _joined_progress(on_progress, parts)
            parts.append(
                self._transcribe_window(
                    model_id,
                    wav_bytes,
                    audio_seconds,
                    language,
                    cancel_event,
                    progress,
                    context_length,
                    prompt,
                )
            )
        return {
            "text": " ".join(part for part in parts if part),
            "language": normalize_whisper_language(language),
            "duration": sum(seconds for _, seconds in windows),
            "model": model_id,
        }

    def _transcribe_window(
        self,
        model_id: str,
        wav_bytes: bytes,
        audio_seconds: Optional[float],
        language: Optional[str],
        cancel_event: Optional[threading.Event],
        on_progress,
        context_length: Optional[int],
        prompt: Optional[str],
    ) -> str:
        """Transcribe one window of WAV bytes on the loaded server."""
        with self._lock:
            port = self._port
            api_key = self._api_key
            if port is None or not self._process_alive():
                raise SttUnavailableError("The dictation server is not running.")
            # Another client may have switched models since load returned; refuse rather than use it.
            if self._model_id != model_id:
                raise SttModelBusyError(
                    "The dictation model changed while this recording was being "
                    "prepared. Try again."
                )
            if context_length is not None and self._context_preference != context_length:
                raise SttModelBusyError(
                    "The voice context changed while this recording was being prepared. Try again."
                )
            preference = self._context_preference if context_length is None else context_length
            generation = self._generation
            # Counting is part of the request: it must also keep the process resident.
            self._active_requests += 1
            self._cancel_idle_unload_locked()
        try:
            payload, assistant_prefix = _transcription_payload(
                wav_bytes, audio_seconds, language, prompt
            )
            input_tokens = self._count_prompt_tokens(
                port, payload, cancel_event = cancel_event, api_key = api_key
            )
            with self._lock:
                self._check_request_server(model_id, generation)
            if preference == 0:
                # Older supported runtimes cannot measure audio tokens. Preserve their full
                # context rather than guess a smaller window or break default API requests.
                required_context = (
                    _MAX_CONTEXT_LENGTH
                    if input_tokens is None
                    else _auto_context_length(input_tokens, payload["max_tokens"])
                )
                if input_tokens is None and self.context_length != required_context:
                    logger.info(
                        "Voice runtime has no audio token counter; Auto uses the full 64K context. "
                        "Choose a fixed voice context to reduce memory, or update llama.cpp."
                    )
                self._resize_for_request(model_id, generation, required_context, cancel_event)
            with self._lock:
                # A resize changes both the port and its per-launch key.
                if self._model_id != model_id or not self._process_alive():
                    raise SttModelBusyError("The voice model changed. Try this recording again.")
                port, api_key = self._port, self._api_key
                capacity = self._context_length
                if preference and capacity != preference:
                    raise SttModelBusyError("The voice context changed. Try this recording again.")
            available = capacity - (input_tokens or 0) - _CONTEXT_MARGIN
            if available <= 0:
                raise SttContextSizeError(
                    f"This recording does not fit the selected {capacity}-token voice context. "
                    "Choose Auto or a larger context, or use a shorter recording."
                )
            payload["max_tokens"] = min(payload["max_tokens"], available)
            if assistant_prefix and audio_seconds and audio_seconds <= _NO_SPEECH_CHECK_SECONDS:
                if not self._hears_speech(port, payload, cancel_event, api_key):
                    return self._transcription("", language, audio_seconds, model_id)
            # Outside the lock so unload (including training's) remains bounded.
            text = self._post_transcribe(
                port,
                model_id,
                wav_bytes,
                audio_seconds,
                language = language,
                cancel_event = cancel_event,
                payload = payload,
                **({"api_key": api_key} if api_key else {}),
                **({"on_progress": on_progress} if on_progress is not None else {}),
            )
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            raise
        finally:
            with self._lock:
                self._active_requests -= 1
                self._schedule_idle_unload_locked()
        return self._transcription(text, language, audio_seconds, model_id)

    @staticmethod
    def _transcription(
        text: str, language: Optional[str], audio_seconds: Optional[float], model_id: str
    ) -> dict:
        return {
            "text": text,
            "language": normalize_whisper_language(language),
            "duration": audio_seconds,
            "model": model_id,
        }

    def _hears_speech(
        self,
        port: int,
        payload: dict,
        cancel_event: Optional[threading.Event],
        api_key: Optional[str],
    ) -> bool:
        """Given a language, Qwen3-ASR invents words for silence; left open it says "language None"."""
        probe = {
            key: value
            for key, value in payload.items()
            if key not in ("continue_final_message", "add_generation_prompt")
        }
        probe["messages"] = [m for m in payload["messages"] if m["role"] != "assistant"]
        probe["max_tokens"] = _NO_SPEECH_CHECK_TOKENS
        try:
            status, body = self._server_json(
                port,
                "/v1/chat/completions",
                probe,
                api_key = api_key,
                cancel_event = cancel_event,
            )
            answer = body["choices"][0]["message"]["content"] if status == 200 else ""
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                raise
            return True
        return not str(answer or "").startswith(_NO_SPEECH_ANSWER)

    def prepare_cold_start(
        self,
        audio: bytes,
        model: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[tuple[Optional[int], object]]:
        """None (old path, same errors in the same order) for a warm Auto server, undownloaded model or bad clip."""
        try:
            model_id = resolve_mtmd_model_id(model)
            keeps_window = (
                self._process_alive()
                and self._model_id == model_id
                and self._context_preference == 0
            )
            if keeps_window or not is_model_downloaded(model_id):
                return None
            decoded = _decode_audio_bounded(audio, cancel_event)
        except Exception:  # noqa: BLE001 - transcribe re-raises it after the load
            return None
        if len(decoded) < _TARGET_SAMPLE_RATE // 1000:
            return None
        start_context = _cold_start_context(model_id, len(decoded) / _TARGET_SAMPLE_RATE)
        return (start_context if start_context > _AUTO_CONTEXT_MIN else None), decoded

    def _check_request_server(self, model_id: str, generation: int) -> None:
        if (
            not self._process_alive()
            or self._model_id != model_id
            or self._generation != generation
        ):
            raise SttModelBusyError(
                "The voice model changed while preparing this recording. Try again."
            )

    def _resize_for_request(
        self,
        model_id: str,
        generation: int,
        context_size: int,
        cancel_event: Optional[threading.Event],
    ) -> None:
        # Only the preparing request may replace its own server. Other transcriptions
        # can keep using a large enough window, but must never be killed by a resize.
        while not self._start_lock.acquire(timeout = 0.05):
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            self._raise_if_update_in_progress()
            with self._lock:
                self._check_request_server(model_id, generation)
                if self._context_length == context_size:
                    return
                if self._active_requests > 1:
                    if self._context_length >= context_size:
                        return
                    raise SttModelBusyError(
                        "Another transcription is using the voice model. Retry when it finishes "
                        "so this recording can load a larger context."
                    )
            self._load_locked(
                model_id,
                ensure_engine_available(),
                cancel_event,
                context_length = 0,
                _context_size = context_size,
                _active_request = True,
            )
        finally:
            self._start_lock.release()

    @staticmethod
    def _server_json(
        port: int,
        path: str,
        payload: Optional[dict] = None,
        *,
        api_key: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[int, dict]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout = 60)
        done = threading.Event()
        if cancel_event is not None:
            threading.Thread(
                target = _close_connection_on_cancel,
                args = (connection, cancel_event, done),
                daemon = True,
            ).start()
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            connection.request(
                "GET" if payload is None else "POST",
                path,
                body = None if payload is None else json.dumps(payload).encode("utf-8"),
                headers = {
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                },
            )
            with connection.getresponse() as response:
                raw = response.read()
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeError):
                    body = {}
                return response.status, body if isinstance(body, dict) else {}
        finally:
            done.set()
            connection.close()

    @classmethod
    def _read_server_context(
        cls,
        port: int,
        api_key: Optional[str] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> int:
        status, body = cls._server_json(port, "/props", api_key = api_key, cancel_event = cancel_event)
        settings = body.get("default_generation_settings") or {}
        value = settings.get("n_ctx") if isinstance(settings, dict) else None
        if status != 200 or type(value) is not int or value <= 0:
            raise SttUnavailableError("Could not verify the voice runtime's context size.")
        return value

    @classmethod
    def _count_prompt_tokens(
        cls,
        port: int,
        payload: dict,
        *,
        cancel_event: Optional[threading.Event] = None,
        api_key: Optional[str] = None,
    ) -> Optional[int]:
        status, body = cls._server_json(
            port,
            "/v1/chat/completions/input_tokens",
            payload,
            api_key = api_key,
            cancel_event = cancel_event,
        )
        if status in (404, 405, 501):
            return None
        count = body.get("input_tokens")
        if status != 200 or type(count) is not int or count <= 0:
            raise SttUnavailableError("The voice runtime could not count this recording's tokens.")
        return count

    def cancel_transcription(self, cancel_event: threading.Event) -> bool:
        already_cancelled = cancel_event.is_set()
        cancel_event.set()
        return self._cancel_owned_load(cancel_event) or not already_cancelled

    def _post_transcribe(
        self,
        port: int,
        model_id: str,
        wav_bytes: bytes,
        audio_seconds: Optional[float] = None,
        *,
        language: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        on_progress = None,
        api_key: Optional[str] = None,
        payload: Optional[dict] = None,
    ) -> str:
        spec = MTMD_STT_MODELS[model_id]
        if payload is None:
            payload, assistant_prefix = _transcription_payload(wav_bytes, audio_seconds, language)
        else:
            payload = dict(payload)
            last = payload["messages"][-1]
            assistant_prefix = last["content"] if last["role"] == "assistant" else ""
        if on_progress is not None:
            payload["stream"] = True
        connection = http.client.HTTPConnection(
            "127.0.0.1", port, timeout = _TRANSCRIBE_TIMEOUT_SECONDS
        )
        cancel_done = threading.Event()
        if cancel_event is not None:
            threading.Thread(
                target = _close_connection_on_cancel,
                args = (connection, cancel_event, cancel_done),
                daemon = True,
            ).start()
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            connection.request(
                "POST",
                "/v1/chat/completions",
                body = json.dumps(payload).encode("utf-8"),
                headers = {
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
                },
            )
            with connection.getresponse() as response:
                if on_progress is not None and 200 <= response.status < 300:
                    # llama-server does not echo the prefill, so seed it to publish progress from the first token.
                    text = assistant_prefix
                    finished = False
                    for line in response:
                        if cancel_event is not None and cancel_event.is_set():
                            raise SttTranscriptionCancelledError("Transcription cancelled.")
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            finished = True
                            break
                        event = json.loads(data)
                        if event.get("error"):
                            raise RuntimeError(
                                "The transcription server could not complete this recording."
                            )
                        choices = event.get("choices") or []
                        if choices:
                            _check_transcription_finish(choices[0].get("finish_reason"))
                            finished = finished or choices[0].get("finish_reason") is not None
                            text += choices[0].get("delta", {}).get("content") or ""
                            if not spec.transcript_marker or spec.transcript_marker in text:
                                on_progress(
                                    {"text": _clean_transcript(text, spec.transcript_marker)}
                                )
                    if not finished:
                        raise RuntimeError(
                            "The transcription server disconnected before finishing."
                        )
                    return _clean_transcript(text, spec.transcript_marker)
                response_body = response.read()
                if not 200 <= response.status < 300:
                    try:
                        error = json.loads(response_body).get("error", {})
                    except (ValueError, AttributeError):
                        error = {}
                    if isinstance(error, dict) and error.get("type") == "exceed_context_size_error":
                        raise SttContextSizeError(
                            "This recording exceeds the selected voice context. "
                            "Choose Auto or a larger context, or use a shorter recording."
                        )
                    raise RuntimeError(
                        f"MTMD transcription server returned HTTP {response.status}."
                    )
                body = json.loads(response_body.decode("utf-8"))
        finally:
            cancel_done.set()
            connection.close()
        choices = body.get("choices") or []
        if choices:
            _check_transcription_finish(choices[0].get("finish_reason"))
        text = (choices[0].get("message", {}).get("content") or "") if choices else ""
        return _clean_transcript(text, spec.transcript_marker)


def _transcription_payload(
    wav_bytes: bytes,
    audio_seconds: Optional[float],
    language: Optional[str],
    context: Optional[str] = None,
) -> tuple[dict, str]:
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": base64.b64encode(wav_bytes).decode("ascii"),
                            "format": "wav",
                        },
                    },
                    {"type": "text", "text": _TRANSCRIBE_PROMPT},
                ],
            }
        ],
        # Greedy: a transcript, not a sampled paraphrase.
        "temperature": 0,
        "max_tokens": _transcript_token_budget(audio_seconds),
    }
    context = (context or "").strip()
    if context:
        # Qwen3-ASR reads its context (background text that biases recognition) from the system turn.
        payload["messages"].insert(0, {"role": "system", "content": context})
    forced_language = QWEN3_ASR_LANGUAGE_NAMES.get(normalize_whisper_language(language) or "")
    assistant_prefix = ""
    if forced_language:
        assistant_prefix = f"language {forced_language}<asr_text>"
        payload["messages"].append({"role": "assistant", "content": assistant_prefix})
        # Explicit, so a server-wide --no-prefill-assistant cannot close the prefix as a finished turn.
        payload.update({"continue_final_message": True, "add_generation_prompt": False})
    return payload, assistant_prefix


def _check_transcription_finish(reason: Optional[str]) -> None:
    if reason == "length":
        raise SttIncompleteTranscriptionError(
            "Transcription stopped at a token limit and is incomplete. "
            "Try a shorter recording, or Auto/a larger voice context if you selected a fixed size."
        )


def _clean_transcript(text: str, marker: Optional[str]) -> str:
    """Drop the model's leading metadata, keeping only the transcript."""
    if marker and marker in text:
        text = text.rsplit(marker, 1)[1]
    return text.strip()


_sidecar: Optional[MtmdSttSidecar] = None
_sidecar_lock = threading.Lock()


def get_mtmd_stt_sidecar() -> MtmdSttSidecar:
    global _sidecar
    with _sidecar_lock:
        if _sidecar is None:
            _sidecar = MtmdSttSidecar()
        return _sidecar
