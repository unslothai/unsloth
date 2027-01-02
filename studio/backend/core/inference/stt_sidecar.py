# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from hub.utils.hf_errors import modelscope_missing
from hub.utils.hf_tokens import normalize_token

import contextlib
import gc
import hashlib
import io
import json
import os
import re
import socket
import subprocess
import threading
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

from loggers import get_logger
from utils.audio_resampler import AudioResampler
from core.inference.torch_free import torch_absent, torch_required_for
from utils.code_integrity import refused_library_message
from utils.media_tracks import PictureClock, UnreadableTrack

logger = get_logger(__name__)

STT_MODELS: dict[str, str] = {
    "tiny": "unsloth/whisper-tiny",
    "base": "unsloth/whisper-base",
    "small": "unsloth/whisper-small",
    "large-v3-turbo": "unsloth/whisper-large-v3-turbo",
    "large-v3": "unsloth/whisper-large-v3",
}
DEFAULT_STT_MODEL = "small"
STT_KEEP_ALIVE_SECONDS = 5 * 60
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_HF_COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")

# Bounds decoded PCM length against crafted uploads exhausting memory.
_MAX_AUDIO_SECONDS = 30 * 60
_TARGET_SAMPLE_RATE = 16000
_LONG_SILENCE_SECONDS = 10
_STT_WINDOW_SECONDS = 30
_STT_WINDOW_SILENCE_LOOKBACK_SECONDS = 3
_STT_ENERGY_FRAME_SECONDS = 0.02
_STT_MIN_SILENCE_SECONDS = 0.1
_STT_SILENCE_ENERGY_RATIO = 0.01

# Safetensors only: .bin weights are pickles, and this path skips the loader's malware gate.
_STT_SNAPSHOT_SUPPORT_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "normalizer.json",
    "special_tokens_map.json",
    "added_tokens.json",
)
_STT_SAFETENSORS_INDEX = "model.safetensors.index.json"
_STT_SAFETENSORS_WEIGHTS = "model.safetensors"
_STT_REVISION_RECORD_VERSION = 1


@dataclass(frozen = True)
class _SelectedHubFile:
    path: str
    size: int
    blob_key: Optional[str]


@dataclass(frozen = True)
class _CachedSttSnapshot:
    path: Optional[Path]
    is_multilingual: Optional[bool]
    is_mlx: bool = False


class SttDownloadCacheError(RuntimeError):
    """The shared Hub cache cannot safely admit an STT HTTP writer."""


def _capture_stt_hub_cache() -> Path:
    from utils.hf_cache_settings import get_hf_cache_paths
    return Path(get_hf_cache_paths().hub_cache).expanduser()


def _claim_stt_repository(repo: str) -> tuple[object, object]:
    from hub.utils.download_registry import get_models_registry

    registry = get_models_registry()
    owner = object()
    claimed, state = registry.claim_repository_owner(repo, owner)
    if not claimed:
        raise SttDownloadCacheError(
            f"'{repo}' is already active in the Model Hub ({state}); wait for it to finish."
        )
    return registry, owner


def _prepare_stt_cache_for_http(repo: str, hub_cache: Path) -> None:
    from hub.utils.download_registry import TRANSPORT_HTTP, prepare_cache_for_transport
    from hub.utils.hf_cache_state import (
        TRANSPORT_MARKER_NAME,
        iter_active_repo_cache_dirs,
        repo_cache_dir_name,
    )

    canonical = hub_cache / repo_cache_dir_name("model", repo)
    try:
        canonical.mkdir(parents = True, exist_ok = True)
    except OSError as exc:
        raise SttDownloadCacheError(
            f"Could not make the Hugging Face cache safe for '{repo}'. "
            "Close other programs using that cache and try again."
        ) from exc
    prepare_cache_for_transport("model", repo, TRANSPORT_HTTP, root = hub_cache)
    entries = list(iter_active_repo_cache_dirs("model", repo, root = hub_cache))
    try:
        all_marked_http = bool(entries) and all(
            (entry / TRANSPORT_MARKER_NAME).read_text(encoding = "utf-8").strip() == TRANSPORT_HTTP
            for entry in (*entries, canonical)
        )
    except (OSError, UnicodeDecodeError):
        all_marked_http = False
    if not all_marked_http:
        raise SttDownloadCacheError(
            f"Could not make the Hugging Face cache safe for '{repo}'. "
            "Close other programs using that cache and try again."
        )


def _downloaded_file_bytes(
    *,
    hub_cache: Path,
    repo: str,
    filename: str,
    size: int,
    blob_key: Optional[str],
    revision: Optional[str],
) -> int:
    repo_cache = _repo_cache_dir(repo, hub_cache = hub_cache)
    candidates: list[Path] = []
    if blob_key:
        blobs = repo_cache / "blobs"
        candidates.extend((blobs / f"{blob_key}.incomplete", blobs / blob_key))
        # huggingface_hub >= 1.18 writes a process-unique `<etag>.<8 hex>.incomplete` partial.
        from hub.utils.hf_cache_state import incomplete_blob_hash

        try:
            candidates.extend(
                partial
                for partial in blobs.glob(f"{blob_key}.*.incomplete")
                if incomplete_blob_hash(partial.name) == blob_key
            )
        except OSError:
            pass
    if revision:
        candidates.append(repo_cache / "snapshots" / revision / filename)
    sizes: list[int] = []
    for candidate in candidates:
        try:
            if candidate.is_file():
                sizes.append(max(0, int(candidate.stat().st_size)))
        except OSError:
            continue
    done = max(sizes, default = 0)
    return min(done, max(0, int(size)))


class SttUnavailableError(RuntimeError):
    """The STT backend (PyTorch/Transformers or PyAV) is not installed."""

    http_status = 501


class SttTorchRequiredError(SttUnavailableError):
    http_status = 400

    def __init__(self) -> None:
        super().__init__(torch_required_for("Speech-to-text with Transformers"))


class SttLoadCancelledError(RuntimeError):
    """An in-flight STT model load was cancelled for training."""


class SttTranscriptionCancelledError(RuntimeError):
    """An in-flight transcription was cancelled by its client."""


class SttModelNotDownloadedError(RuntimeError):
    """The selected model is not complete in the shared Hub cache."""


class SttModelBusyError(RuntimeError):
    """The current model cannot make way yet, so the switch has to be retried."""


class SttModelIdError(ValueError):
    """The requested custom model is not a valid Hugging Face repository id."""


class SttModelCompatibilityError(ValueError):
    """The requested repository is not a Transformers Whisper checkpoint."""


class SttAudioDecodeError(ValueError):
    """The uploaded bytes could not be decoded as audio."""


class SttAudioTooLongError(ValueError):
    """The decoded audio exceeds the bounded transcription duration."""


class SttContextSizeError(ValueError):
    """A recording cannot fit the selected context, or Auto cannot size it reliably."""


class SttIncompleteTranscriptionError(ValueError):
    """The server stopped at a limit instead of completing the transcription."""


class SttLanguageError(ValueError):
    """The requested language is not supported by the selected STT model."""


def _close_connection_on_cancel(connection, cancel_event, done_event) -> None:
    """Shuts the socket rather than the process, so a cancelled dictation keeps its server resident."""
    while not done_event.is_set():
        if not cancel_event.wait(0.05):
            continue
        while not done_event.is_set():
            sock = connection.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                connection.close()
                return
            time.sleep(0.01)
        return


_WHISPER_LANGUAGE_ALIASES = {
    # Legacy/browser BCP-47 primaries whose Whisper code differs.
    "cmn": "zh",
    "fil": "tl",
    "in": "id",
    "iw": "he",
    "ji": "yi",
    "nb": "no",
    "nn": "no",
}


# transformers' Whisper LANGUAGES codes, so a known language needs no transformers import.
WHISPER_LANGUAGE_CODES = frozenset(
    """
    af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha
    haw he hi hr ht hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr
    ms mt my ne nl nn no oc pa pl ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg
    th tk tl tr tt uk ur uz vi yi yo yue zh
    """.split()
)


def normalize_whisper_language(language: Optional[str]) -> Optional[str]:
    if not language:
        return None
    normalized = language.strip().replace("_", "-").lower()
    if not normalized or normalized == "auto":
        return None
    primary = normalized.split("-", 1)[0]
    return _WHISPER_LANGUAGE_ALIASES.get(primary) or _LANGUAGE_CODES_BY_NAME.get(primary, primary)


# Whisper code -> Qwen3-ASR prompt name (config.support_languages; audio.cpp qwen3_asr/assets.cpp).
QWEN3_ASR_LANGUAGE_NAMES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tl": "Filipino",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}

_LANGUAGE_CODES_BY_NAME = {
    name: code
    for code, name in (
        entry.split(maxsplit = 1)
        for entry in """
        af afrikaans, am amharic, as assamese, az azerbaijani, ba bashkir, be belarusian, bg bulgarian,
        bn bengali, bo tibetan, br breton, bs bosnian, ca catalan, cy welsh, et estonian, eu basque,
        fo faroese, gl galician, gu gujarati, ha hausa, haw hawaiian, he hebrew, hr croatian,
        ht haitian creole, hy armenian, is icelandic, jw javanese, ka georgian, kk kazakh, km khmer,
        kn kannada, la latin, lb luxembourgish, ln lingala, lo lao, lt lithuanian, lv latvian,
        mg malagasy, mi maori, ml malayalam, mn mongolian, mr marathi, mt maltese, my myanmar,
        ne nepali, nn nynorsk, no norwegian, oc occitan, pa punjabi, ps pashto, sa sanskrit, sd sindhi,
        si sinhala, sk slovak, sl slovenian, sn shona, so somali, sq albanian, sr serbian, su sundanese,
        sw swahili, ta tamil, te telugu, tg tajik, tk turkmen, tl tagalog, tt tatar, uk ukrainian,
        ur urdu, uz uzbek, yi yiddish, yo yoruba""".split(",")
    )
} | {name.lower(): code for code, name in QWEN3_ASR_LANGUAGE_NAMES.items()}


def _stt_quiet_window_end(decoded_audio, start: int, window: int) -> Optional[int]:
    import numpy as np

    hard_end = min(start + window, len(decoded_audio))
    if hard_end == len(decoded_audio):
        return None

    lookback = _STT_WINDOW_SILENCE_LOOKBACK_SECONDS * _TARGET_SAMPLE_RATE
    search_start = hard_end - lookback
    candidate = decoded_audio[search_start:hard_end]
    frame = round(_STT_ENERGY_FRAME_SECONDS * _TARGET_SAMPLE_RATE)
    frame_count = len(candidate) // frame
    framed = candidate[: frame_count * frame].reshape(frame_count, frame).astype(np.float64)
    framed -= np.mean(framed, axis = 1, keepdims = True)
    energy = np.mean(np.square(np.diff(framed, axis = 1)), axis = 1)
    silence_frames = round(_STT_MIN_SILENCE_SECONDS / _STT_ENERGY_FRAME_SECONDS)
    smoothed = np.convolve(
        energy, np.ones(silence_frames, dtype = np.float64) / silence_frames, mode = "valid"
    )
    quietest = int(np.argmin(smoothed))
    active_reference = float(np.mean(np.partition(energy, -silence_frames)[-silence_frames:]))
    if active_reference <= 0 or smoothed[quietest] > active_reference * _STT_SILENCE_ENERGY_RATIO:
        return None
    silence_midpoint = round(_STT_MIN_SILENCE_SECONDS * _TARGET_SAMPLE_RATE / 2)
    return search_start + quietest * frame + silence_midpoint


def _known_whisper_languages() -> Optional[frozenset[str]]:
    try:
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
    except Exception:
        return None
    return frozenset(LANGUAGES)


def refuse_download_without_torch(model: Optional[str]) -> None:
    """Only where the checkpoint could never run: on a Mac a custom id may be MLX, which needs no PyTorch."""
    from core.inference.stt_mlx import mlx_stt_available
    if torch_absent() and (resolve_model_id(model) in STT_MODELS or not mlx_stt_available()):
        raise SttTorchRequiredError()


def ensure_stt_available(*, mlx: bool = False) -> None:
    if not mlx and torch_absent():
        raise SttTorchRequiredError()
    try:
        import av  # noqa: F401
        if mlx:
            from core.inference.stt_mlx import mlx_stt_available
            if not mlx_stt_available():
                raise ImportError("mlx-audio is unavailable")
        else:
            import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception as exc:
        packages = "MLX Audio, Transformers, and PyAV" if mlx else "PyTorch, Transformers, and PyAV"
        raise SttUnavailableError(
            refused_library_message(exc, "Speech-to-text")
            or f"Speech-to-text needs {packages}. Run `unsloth studio update` to install them."
        ) from exc


def is_available(model: Optional[str] = None) -> bool:
    snapshot = None
    if model and model not in STT_MODELS:
        try:
            snapshot = _find_complete_cached_snapshot(model)
        except (SttModelIdError, OSError):
            pass
    try:
        if snapshot is not None and not _is_whisper_config(
            _read_json_object(snapshot / "config.json")
        ):
            from core.inference.stt_mlx import ships_custom_code
            if ships_custom_code(snapshot):
                return False
            ensure_stt_available(mlx = True)
        else:
            ensure_stt_available()
    except SttUnavailableError:
        return False
    return True


def resolve_model_id(model: Optional[str]) -> str:
    if not model:
        return DEFAULT_STT_MODEL
    normalized = model.strip()
    if normalized in STT_MODELS:
        return normalized
    if _HF_REPO_ID.fullmatch(normalized):
        return normalized
    raise SttModelIdError(
        "STT model must be one of Unsloth's defaults or a Hugging Face "
        "repository in 'owner/model' form."
    )


def resolve_model_repo(model_id: str) -> str:
    resolved = resolve_model_id(model_id)
    return STT_MODELS.get(resolved, resolved)


def can_translate(model: Optional[str]) -> bool:
    """Turbo and mlx-audio checkpoints answer in the source language when asked to translate."""
    if "turbo" in (model or DEFAULT_STT_MODEL).lower():
        return False
    from core.inference.stt_mlx import mlx_stt_available

    if not model or model in STT_MODELS or not mlx_stt_available():
        return True
    try:
        snapshot = _find_complete_cached_snapshot(model)
    except Exception:  # noqa: BLE001 - an unreadable id is refused later, by the load
        return True
    return snapshot is None or _is_whisper_config(_read_json_object(snapshot / "config.json"))


def _is_whisper_config(config: object) -> bool:
    if not isinstance(config, dict):
        return False
    model_type = config.get("model_type")
    if isinstance(model_type, str) and model_type.strip().lower() == "whisper":
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        isinstance(name, str) and name == "WhisperForConditionalGeneration"
        for name in architectures
    )


def _read_json_object(path: Path) -> dict:
    try:
        with open(path, "r", encoding = "utf-8") as file:
            value = json.load(file)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _active_hf_hub_cache() -> Path:
    try:
        from utils.hf_cache_settings import get_hf_cache_paths

        paths = get_hf_cache_paths()
        if paths.source == "studio":
            return Path(paths.hub_cache)
        explicit = (os.environ.get("HF_HUB_CACHE") or "").strip()
        if explicit:
            return Path(explicit).expanduser()
        hf_home = (os.environ.get("HF_HOME") or "").strip()
        if hf_home:
            return Path(hf_home).expanduser() / "hub"
        return Path(paths.hub_cache)
    except Exception:
        explicit = (os.environ.get("HF_HUB_CACHE") or "").strip()
        if explicit:
            return Path(explicit).expanduser()
        hf_home = (os.environ.get("HF_HOME") or "").strip()
        if hf_home:
            return Path(hf_home).expanduser() / "hub"
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE)


def _repo_cache_dir(repo: str, *, hub_cache: Optional[Path] = None) -> Path:
    root = hub_cache if hub_cache is not None else _active_hf_hub_cache()
    return root / f"models--{repo.replace('/', '--')}"


def _revision_record_path(repo: str) -> Path:
    from utils.paths.storage_roots import cache_root
    digest = hashlib.sha256(repo.encode("utf-8")).hexdigest()
    return cache_root() / "stt-revisions" / f"{digest}.json"


def _write_revision_record(repo: str, revision: str) -> None:
    """Persist immutable identity only, never an HF-cache absolute path."""
    if not _HF_COMMIT_SHA.fullmatch(revision):
        return
    path = _revision_record_path(repo)
    tmp = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        path.parent.mkdir(parents = True, exist_ok = True)
        with tmp.open("w", encoding = "utf-8") as handle:
            json.dump(
                {
                    "version": _STT_REVISION_RECORD_VERSION,
                    "repo": repo,
                    "revision": revision,
                },
                handle,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        logger.debug("Could not persist STT revision for %s: %s", repo, exc)
        try:
            tmp.unlink(missing_ok = True)
        except OSError:
            pass


def _read_revision_record(repo: str) -> Optional[str]:
    payload = _read_json_object(_revision_record_path(repo))
    if payload.get("version") != _STT_REVISION_RECORD_VERSION or payload.get("repo") != repo:
        return None
    revision = payload.get("revision")
    return revision if isinstance(revision, str) and _HF_COMMIT_SHA.fullmatch(revision) else None


def _fallback_revisions(repo: str, *, hub_cache: Optional[Path] = None) -> list[str]:
    """Pinned downloads never write refs/main, so a lost revision record would hide a downloaded model."""
    repo_cache = _repo_cache_dir(repo, hub_cache = hub_cache)
    candidates: list[str] = []
    try:
        main_revision = (repo_cache / "refs" / "main").read_text(encoding = "utf-8").strip()
        if _HF_COMMIT_SHA.fullmatch(main_revision):
            candidates.append(main_revision)
    except (OSError, UnicodeDecodeError):
        pass
    try:
        snapshots = sorted(
            (p for p in (repo_cache / "snapshots").iterdir() if _HF_COMMIT_SHA.fullmatch(p.name)),
            key = lambda p: p.stat().st_mtime,
            reverse = True,
        )
    except OSError:
        snapshots = []
    candidates.extend(p.name for p in snapshots if p.name not in candidates)
    return candidates


def _safe_snapshot_for_revision(
    repo: str,
    revision: str,
    *,
    hub_cache: Optional[Path] = None,
) -> Optional[Path]:
    if not _HF_COMMIT_SHA.fullmatch(revision):
        return None
    snapshots = _repo_cache_dir(repo, hub_cache = hub_cache) / "snapshots"
    candidate = snapshots / revision
    try:
        snapshots_resolved = snapshots.resolve()
        candidate_resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    if snapshots_resolved not in candidate_resolved.parents or not candidate_resolved.is_dir():
        return None
    return candidate_resolved


def _is_servable_config(config: object) -> bool:
    from core.inference.stt_mlx import is_mlx_stt_config
    return _is_whisper_config(config) or is_mlx_stt_config(config)


def _snapshot_usable(model_id: str, snapshot: Path) -> bool:
    if not _snapshot_is_complete(snapshot):
        return False
    if model_id not in STT_MODELS:
        return _is_servable_config(_read_json_object(snapshot / "config.json"))
    return True


def _find_complete_cached_snapshot(model: Optional[str]) -> Optional[Path]:
    model_id = resolve_model_id(model)
    repo = resolve_model_repo(model_id)
    from core.inference.model_cache_search import find_in_hub_caches

    recorded = _read_revision_record(repo)
    return find_in_hub_caches(
        repo, lambda hub_cache: _complete_snapshot_in(model_id, repo, recorded, hub_cache)
    )


def _complete_snapshot_in(
    model_id: str, repo: str, recorded: Optional[str], hub_cache: Path
) -> Optional[Path]:
    if recorded:
        snapshot = _safe_snapshot_for_revision(repo, recorded, hub_cache = hub_cache)
        if snapshot is not None and _snapshot_usable(model_id, snapshot):
            return snapshot

    ref = _repo_cache_dir(repo, hub_cache = hub_cache) / "refs" / "main"
    try:
        revision = ref.read_text(encoding = "utf-8").strip()
    except (OSError, UnicodeDecodeError):
        revision = ""
    snapshot = _safe_snapshot_for_revision(repo, revision, hub_cache = hub_cache)
    if snapshot is not None and _snapshot_usable(model_id, snapshot):
        _write_revision_record(repo, revision)
        return snapshot

    snapshots = _repo_cache_dir(repo, hub_cache = hub_cache) / "snapshots"
    try:
        revisions = sorted(
            (
                (path.stat().st_mtime_ns, path.name)
                for path in snapshots.iterdir()
                if path.is_dir() and _HF_COMMIT_SHA.fullmatch(path.name)
            ),
            reverse = True,
        )
    except OSError:
        return None
    for _mtime, revision in revisions:
        snapshot = _safe_snapshot_for_revision(repo, revision, hub_cache = hub_cache)
        if snapshot is not None and _snapshot_usable(model_id, snapshot):
            _write_revision_record(repo, revision)
            return snapshot
    return None


def _selected_file_from_sibling(sibling) -> _SelectedHubFile:
    lfs = getattr(sibling, "lfs", None)
    blob_key = getattr(lfs, "sha256", None) or getattr(sibling, "blob_id", None)
    return _SelectedHubFile(
        path = sibling.rfilename,
        size = max(0, int(getattr(sibling, "size", 0) or 0)),
        blob_key = blob_key if isinstance(blob_key, str) and blob_key else None,
    )


def _select_snapshot_files(info, load_index) -> tuple[_SelectedHubFile, ...]:
    """Never selects pickle (pytorch_model.bin) weights: they are an RCE sink on a custom repo id."""
    siblings = {
        sibling.rfilename: sibling
        for sibling in (getattr(info, "siblings", None) or [])
        if isinstance(getattr(sibling, "rfilename", None), str)
    }
    selected = {name for name in _STT_SNAPSHOT_SUPPORT_FILES if name in siblings}

    index_name: Optional[str] = None
    if _STT_SAFETENSORS_INDEX in siblings:
        index_name = _STT_SAFETENSORS_INDEX
    elif _STT_SAFETENSORS_WEIGHTS in siblings:
        selected.add(_STT_SAFETENSORS_WEIGHTS)
    else:
        raise SttModelCompatibilityError(
            "The STT repository has no safetensors model weights. Only safetensors "
            "checkpoints are supported; convert the model with save_pretrained(safe_serialization=True)."
        )

    if index_name is not None:
        weight_map = load_index(index_name).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise SttModelCompatibilityError(f"Invalid checkpoint index '{index_name}'.")
        shards = set(weight_map.values())
        if not all(isinstance(shard, str) and shard in siblings for shard in shards):
            raise SttModelCompatibilityError(f"Checkpoint index '{index_name}' has missing shards.")
        # An index can name .bin shards that Transformers still pickle-loads; require safetensors.
        if not all(shard.endswith(".safetensors") for shard in shards):
            raise SttModelCompatibilityError(
                f"Checkpoint index '{index_name}' references non-safetensors shards."
            )
        selected.add(index_name)
        selected.update(shards)

    return tuple(_selected_file_from_sibling(siblings[name]) for name in sorted(selected))


def validate_remote_model(model: Optional[str], hf_token: Optional[str] = None) -> dict:
    model_id = resolve_model_id(model)
    repo = resolve_model_repo(model_id)
    if model_id in STT_MODELS:
        return {"model": model_id, "repo": repo}

    try:
        from huggingface_hub import HfApi
        info = HfApi(token = hf_token or False).model_info(
            repo,
            expand = ["config", "sha"],
            timeout = 10,
        )
    except Exception as exc:
        raise SttModelCompatibilityError(
            f"Could not verify STT model '{model_id}'. "
            "Check that the repository exists and your Hugging Face token can access it."
        ) from exc

    if not _is_whisper_config(getattr(info, "config", None)):
        raise SttModelCompatibilityError(
            f"STT model '{model_id}' is not a compatible Transformers Whisper model."
        )
    revision = getattr(info, "sha", None)
    if not isinstance(revision, str) or not _HF_COMMIT_SHA.fullmatch(revision):
        raise SttModelCompatibilityError(
            f"Could not resolve an immutable revision for STT model '{model_id}'."
        )
    # Download pins to the validated commit (TOCTOU).
    return {"model": model_id, "repo": repo, "revision": revision}


def _is_missing_local_model_error(exc: BaseException) -> bool:
    """Matches by name or message because huggingface_hub and Transformers may move the exception."""
    current: Optional[BaseException] = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in ("LocalEntryNotFoundError", "EntryNotFoundError"):
            return True
        message = str(current).lower()
        if "local_files_only" in message or "does not appear to have a file" in message:
            return True
        current = current.__cause__ or current.__context__
    return False


def _snapshot_is_complete(snapshot: Path) -> bool:
    """An aborted download leaves metadata only; a cached pytorch_model.bin never counts as usable."""
    from utils.paths.path_utils import is_network_or_device_path

    index = snapshot / _STT_SAFETENSORS_INDEX
    if index.is_file():
        weight_map = _read_json_object(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        shards = set(weight_map.values())
        if not all(isinstance(shard, str) and shard.endswith(".safetensors") for shard in shards):
            return False
        if any(is_network_or_device_path(shard) for shard in shards):
            return False
        has_weights = all((snapshot / shard).is_file() for shard in shards)
    else:
        has_weights = (snapshot / _STT_SAFETENSORS_WEIGHTS).is_file()
    # WhisperProcessor needs tokenizer.json or the vocab.json + merges.txt pair.
    has_tokenizer = (snapshot / "tokenizer.json").is_file() or (
        (snapshot / "vocab.json").is_file() and (snapshot / "merges.txt").is_file()
    )
    return (
        has_weights
        and has_tokenizer
        and (snapshot / "config.json").is_file()
        and (snapshot / "preprocessor_config.json").is_file()
    )


def is_model_downloaded(model: Optional[str]) -> bool:
    try:
        return _find_complete_cached_snapshot(model) is not None
    except Exception:
        return False


def _remember_completed_download(
    completed_download_ids: list[str], download_id: Optional[str], *, cancelled: bool
) -> bool:
    """Keep enough successful attempt ids for delayed UI pollers to settle."""
    if cancelled or download_id is None:
        return False
    completed_download_ids.append(download_id)
    del completed_download_ids[:-8]
    return True


class _SttDownloadCancelled(Exception):
    """Unwinds a run whose attempt is already marked cancelled."""


class _SttDownloadState:
    _label = "STT"
    _progress_after_completion = False
    # Refuse a file of unknown size; an engine that accepts one reports no total.
    _needs_size = True

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None
        self._model_id: Optional[str] = None
        self._download_id: Optional[str] = None
        self._completed_download_ids: list[str] = []
        self._repo: Optional[str] = None
        self._revision: Optional[str] = None
        self._hub_cache: Optional[Path] = None
        self._error: Optional[str] = None
        self._total_bytes: Optional[int] = None
        self._selected_files: tuple[_SelectedHubFile, ...] = ()
        self._complete = False
        self._cancelled = False

    def status(self) -> dict:
        with self._lock:
            downloading = self._thread is not None and self._thread.is_alive()
            show_progress = downloading or (self._complete and self._progress_after_completion)
            snapshot = {
                "downloading": downloading,
                "model": self._model_id if downloading else None,
                "download_id": self._download_id,
                "completed_download_ids": list(self._completed_download_ids),
                "error": self._error,
                "cancelled": self._cancelled,
                # "model" goes None once the worker stops, so record which model a cancel applied to.
                "cancelled_model": self._model_id if self._cancelled else None,
                "bytes_total": self._total_bytes if show_progress else None,
            }
            captured = (
                self._repo,
                self._revision,
                self._hub_cache,
                self._selected_files,
                self._total_bytes,
            )
        # Outside the lock: _downloaded_bytes() stats the cache, and a cancel must not queue.
        snapshot["bytes_done"] = self._downloaded_bytes(*captured) if show_progress else None
        return snapshot

    def _is_target(self, model_id: str) -> bool:
        return self._model_id == model_id

    def cancel(
        self,
        model_id: Optional[str] = None,
        download_id: Optional[str] = None,
    ) -> bool:
        """Partial blobs stay cached, so a restarted download resumes from them."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            if self._download_id in self._completed_download_ids:
                return False
            if download_id is not None:
                if self._download_id != download_id:
                    return False
            elif model_id is not None and not self._is_target(model_id):
                return False
            self._cancelled = True
            process = self._process
        if process is not None and process.poll() is None:
            from core.inference.stt_download_worker import terminate_download
            terminate_download(process)
        return True

    @staticmethod
    def _downloaded_bytes(
        repo: Optional[str],
        revision: Optional[str],
        hub_cache: Optional[Path],
        selected_files: tuple[_SelectedHubFile, ...],
        total: Optional[int],
    ) -> Optional[int]:
        """Values come from status() under the lock, so a run starting mid-probe cannot mix totals."""
        try:
            if not repo or not selected_files:
                return None
            hub_cache = hub_cache or _active_hf_hub_cache()
            done = sum(
                _downloaded_file_bytes(
                    hub_cache = hub_cache,
                    repo = repo,
                    filename = selected.path,
                    size = selected.size,
                    blob_key = selected.blob_key,
                    revision = revision,
                )
                for selected in selected_files
            )
            return min(done, total) if total is not None else done
        except Exception:
            return None

    def _start(self, model_id: str, *run_args) -> str:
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
                    f"Another dictation model ('{self._model_id}') is still "
                    "downloading; wait for it to finish."
                )
            self._model_id = model_id
            self._download_id = uuid.uuid4().hex
            self._repo = None
            self._revision = None
            self._hub_cache = hub_cache
            self._error = None
            self._total_bytes = None
            self._selected_files = ()
            self._complete = False
            self._cancelled = False
            self._process = None
            thread = threading.Thread(target = self._run, args = run_args, daemon = True)
            self._thread = thread
            thread.start()
            return str(self._download_id)

    def _run(self, *args) -> None:
        raise NotImplementedError

    def _cache_root(self, hub_cache: Optional[Path]) -> Path:
        return hub_cache or self._hub_cache or _active_hf_hub_cache()

    def _raise_if_cancelled(self) -> None:
        with self._lock:
            if self._cancelled:
                raise _SttDownloadCancelled

    def _resolve_files(
        self,
        repo: str,
        filenames: Iterable[str],
        hf_token: Optional[str],
        revision: Optional[str] = None,
    ) -> tuple[str, tuple[_SelectedHubFile, ...]]:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        selected: list[_SelectedHubFile] = []
        for filename in filenames:
            # Each lookup can block for its whole timeout, so a cancel must not start another.
            self._raise_if_cancelled()
            meta = get_hf_file_metadata(
                hf_hub_url(repo, filename, revision = revision), token = normalize_token(hf_token)
            )
            if revision is None:
                revision = meta.commit_hash
                if not isinstance(revision, str) or not _HF_COMMIT_SHA.fullmatch(revision):
                    raise RuntimeError(f"could not resolve an immutable revision of {repo}")
            if meta.commit_hash != revision:
                raise RuntimeError(f"could not pin the files of {repo} to one revision")
            if not isinstance(meta.etag, str) or not meta.etag:
                raise RuntimeError(f"could not resolve the blob identity of {filename}")
            size = max(0, int(meta.size or 0))
            if self._needs_size and not size:
                raise RuntimeError(f"could not resolve the size of {filename}")
            selected.append(_SelectedHubFile(filename, size, meta.etag))
        return revision, tuple(selected)

    @contextlib.contextmanager
    def _reserved(self, repo: str, hub_cache: Path, claim, prepare):
        registry = owner = None
        try:
            # A cancel during metadata has no child to stop; mark it so the run does not rewrite the cache.
            self._raise_if_cancelled()
            registry, owner = claim(repo)
            self._raise_if_cancelled()
            prepare(repo, hub_cache)
            yield
        finally:
            if registry is not None and owner is not None:
                registry.release_repository_owner(repo, owner)

    def _download_files(
        self,
        repo: str,
        revision: str,
        selected_files: tuple[_SelectedHubFile, ...],
        hf_token: Optional[str],
        hub_cache: Path,
    ) -> None:
        with self._lock:
            self._repo = repo
            self._revision = revision
            self._selected_files = selected_files
            sizes = [selected.size for selected in selected_files]
            self._total_bytes = sum(sizes) if all(sizes) else None
        self._run_worker(
            repo, revision, [selected.path for selected in selected_files], hf_token, hub_cache
        )

    def _run_worker(
        self,
        repo: str,
        revision: str,
        filenames: Iterable[str],
        hf_token: Optional[str],
        hub_cache: Path,
    ) -> None:
        # Out of process so cancel() can terminate it; a thread in hf_hub_download cannot be interrupted.
        from core.inference.stt_download_worker import (
            reap_download,
            spawn_download,
            terminate_download,
        )

        args = ["--repo-id", repo, "--revision", revision]
        for filename in filenames:
            args += ["--filename", filename]
        process = spawn_download(args, hf_token = normalize_token(hf_token), hub_cache = hub_cache)
        with self._lock:
            if self._cancelled:
                terminate_download(process)
            self._process = process
        # Not communicate(): only reap_download() drops the adopted PID, so terminate_all cannot signal a reused PID.
        stderr = reap_download(process)
        with self._lock:
            if self._process is process:
                self._process = None
            if self._cancelled or process.returncode < 0:
                self._cancelled = True
                raise _SttDownloadCancelled
        if process.returncode != 0:
            detail = (stderr or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(f"download worker failed: {detail}")

    def _mark_completed(self) -> None:
        with self._lock:
            self._complete = _remember_completed_download(
                self._completed_download_ids,
                self._download_id,
                cancelled = self._cancelled,
            )

    def _describe_error(self, name: str, exc: Exception) -> Optional[str]:
        """Only messages written for the UI; any other exception may carry internals."""
        if isinstance(exc, (SttDownloadCacheError, SttModelIdError, SttModelCompatibilityError)):
            return str(exc)
        return modelscope_missing(exc)

    def _fail(self, name: str, exc: Exception) -> None:
        with self._lock:
            if not self._cancelled:
                logger.warning("%s download failed for %s: %s", self._label, name, exc)
                self._error = self._describe_error(name, exc) or f"Download failed for '{name}'."


class _SnapshotDownloadState(_SttDownloadState):
    _label = "STT snapshot"
    _progress_after_completion = True

    def start(
        self,
        model_id: str,
        hf_token: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> str:
        model_id = resolve_model_id(model_id)
        return self._start(model_id, resolve_model_repo(model_id), hf_token, revision)

    def _run(
        self,
        repo: str,
        hf_token: Optional[str],
        revision: Optional[str] = None,
        hub_cache: Optional[Path] = None,
    ) -> None:
        hub_cache = self._cache_root(hub_cache)
        try:
            from huggingface_hub import HfApi, hf_hub_download

            info = HfApi(token = normalize_token(hf_token)).model_info(
                repo,
                revision = revision,
                files_metadata = True,
                timeout = 30,
            )
            if not revision:
                revision = getattr(info, "sha", None)
            if not isinstance(revision, str) or not _HF_COMMIT_SHA.fullmatch(revision):
                raise SttModelCompatibilityError(
                    f"Could not resolve an immutable revision for STT model '{repo}'."
                )

            def load_index(filename: str) -> dict:
                self._run_worker(repo, revision, [filename], hf_token, hub_cache)
                path = hf_hub_download(
                    repo_id = repo,
                    filename = filename,
                    revision = revision,
                    local_files_only = True,
                    cache_dir = str(hub_cache),
                )
                return _read_json_object(Path(path))

            with self._reserved(
                repo, hub_cache, _claim_stt_repository, _prepare_stt_cache_for_http
            ):
                selected_files = _select_snapshot_files(info, load_index)
                self._download_files(repo, revision, selected_files, hf_token, hub_cache)
                snapshot = _repo_cache_dir(repo, hub_cache = hub_cache) / "snapshots" / revision
                if not _snapshot_is_complete(snapshot):
                    raise SttModelCompatibilityError(
                        f"Downloaded STT snapshot for '{repo}' is incomplete."
                    )
                _write_revision_record(repo, revision)
                self._mark_completed()
        except Exception as exc:
            self._fail(repo, exc)


_download_state = _SnapshotDownloadState()


def start_model_download(
    model: Optional[str],
    hf_token: Optional[str] = None,
    revision: Optional[str] = None,
) -> str:
    return _download_state.start(resolve_model_id(model), hf_token, revision = revision)


def download_status() -> dict:
    return _download_state.status()


def cancel_model_download(model: Optional[str] = None, download_id: Optional[str] = None) -> bool:
    try:
        model_id = resolve_model_id(model) if model is not None else None
    except SttModelIdError:
        return False
    return _download_state.cancel(model_id, download_id)


def _training_active() -> bool:
    try:
        from core.training import get_training_backend
        return bool(get_training_backend().is_training_active())
    except Exception:
        return False


def _lend_diffusion_training_vram(device: Optional[str], reason: str):
    """While diffusion training runs, the trainer first lends its nf4 dequant cache memory to a CUDA load."""
    if device != "cuda":
        return contextlib.nullcontext()
    try:
        from core.training.diffusion_training_service import get_diffusion_training_service

        service = get_diffusion_training_service()
        if not service.is_active():
            return contextlib.nullcontext()
        return service.lend_vram(reason)
    except Exception:  # noqa: BLE001 -- coordination is best-effort; the load behaves as before
        return contextlib.nullcontext()


_WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
# The dictation worker's CUDA context and first activations, on top of its weights.
_DICTATION_OVERHEAD_MIB = 512


def _dictation_need_mib(snapshot_path: Optional[str]) -> Optional[int]:
    """File sizes are an upper bound when stored wider than fp16; None when no weight files are readable."""
    if not snapshot_path:
        return None
    try:
        total = sum(
            entry.stat().st_size
            for entry in Path(snapshot_path).rglob("*")
            if entry.name.endswith(_WEIGHT_SUFFIXES) and entry.is_file()
        )
    except Exception:  # noqa: BLE001
        return None
    return (total >> 20) + _DICTATION_OVERHEAD_MIB if total > 0 else None


def _lend_image_text_encoder_vram(
    device: Optional[str],
    reason: str,
    snapshot_path: Optional[str] = None,
) -> int:
    """On CUDA, an idle image model's text encoders stream from the host if the dictation model would not fit."""
    if device != "cuda":
        return 0
    try:
        from core.inference.diffusion_te_residency import lend_from_loaded_engine
        return lend_from_loaded_engine(reason, need_mib = _dictation_need_mib(snapshot_path))
    except Exception:  # noqa: BLE001 -- coordination is best-effort; the load behaves as before
        return 0


def _clear_device_cache(device: Optional[str], collect: bool = True) -> None:
    """Pass collect=False only right after a collect with nothing dropped since; a full gc pass is slow."""
    if collect:
        gc.collect()
    try:
        import torch
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()
    except Exception:
        pass


def _reported_device(device: Optional[str]) -> Optional[str]:
    """Torch calls the HIP device "cuda"; status shows "rocm" for it."""
    if device != "cuda":
        return device
    try:
        import torch
        if getattr(torch.version, "hip", None):
            return "rocm"
    except Exception:  # noqa: BLE001 - a label must never fail a status call
        pass
    return device


def _pick_device(preference: Optional[str] = None):
    """MPS uses fp32 because the Whisper fp16 decoder degenerates there."""
    from core.inference.audio_device import audio_device_forces_cpu
    try:
        import torch

        if audio_device_forces_cpu(preference):
            return "cpu", torch.float32
        # New loads use CPU during training; a resident GPU model may stay if admission confirms headroom.
        training_active = _training_active()
        if not training_active and torch.cuda.is_available():
            return "cuda", torch.float16
        if (
            not training_active
            and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ):
            return "mps", torch.float32
        return "cpu", torch.float32
    except Exception as exc:
        logger.debug("STT device detection failed, using CPU: %s", exc)
        import torch
        return "cpu", torch.float32


def _dtype_name(dtype) -> str:
    """A plain string, so no torch object crosses the process boundary."""
    return str(dtype).rsplit(".", 1)[-1]


def _engine_is_alive(engine) -> bool:
    """Only a confirmed-dead worker reads as not alive; a probe that cannot answer counts as alive."""
    is_alive = getattr(engine, "is_alive", None)
    if is_alive is None:
        return True
    try:
        return bool(is_alive())
    except Exception as exc:  # noqa: BLE001 - an unanswerable probe must not fail a status read
        logger.warning("Could not check whether the STT worker is alive: %s", exc)
        return True


def _engine_survived_kill(engine) -> bool:
    """A cancelled command raises over close()'s answer, so the handle's own flag is the only record."""
    return bool(getattr(engine, "survived_kill", False))


def _close_engine(engine) -> bool:
    """False while the child may still be alive, so its memory is not advertised as free."""
    close = getattr(engine, "close", None)
    if close is None:
        return True
    try:
        return close() is not False
    except Exception as exc:  # noqa: BLE001 - a stuck worker must not block the unload
        logger.warning("Could not stop the STT worker: %s", exc)
        return not _engine_is_alive(engine)


# Before PyAV 15 FFmpeg's DASH reader ignores protocol_whitelist, so refuse_playlist must run first.
NO_PROTOCOLS = {"protocol_whitelist": "none"}


def _av_open(av, source, **extra):
    """PyAV 19 removed metadata_errors from av.open and raises TypeError, so retry without it."""
    try:
        return av.open(source, mode = "r", metadata_errors = "ignore", **extra)
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        # format = None is PyAV's default; spelling it out keeps the text-encoding lint from flagging Path.open.
        return av.open(source, mode = "r", format = None, **extra)


def plain_wav(audio: bytes) -> Optional[memoryview]:
    try:
        with wave.open(io.BytesIO(audio)) as clip:
            layout = (clip.getnchannels(), clip.getsampwidth(), clip.getframerate())
            if (
                layout != (1, 2, _TARGET_SAMPLE_RATE)
                or not 0 < clip.getnframes() <= _MAX_AUDIO_SECONDS * _TARGET_SAMPLE_RATE
            ):
                return None
            pcm = clip.readframes(clip.getnframes())
    except (EOFError, RuntimeError, ValueError, wave.Error):
        return None
    return memoryview(pcm).cast("h") if pcm and len(pcm) % 2 == 0 else None


def _decode_audio_bounded(
    audio: bytes,
    cancel_event = None,
    keep_clock: bool = True,
):
    """Caps samples frame by frame, since a small compressed upload can expand far past the cap."""
    try:
        import av
        import numpy as np
        from av.error import FFmpegError, InvalidDataError
    except ImportError as exc:
        raise SttUnavailableError(
            refused_library_message(exc, "Speech-to-text")
            or "Speech-to-text needs the PyAV package to decode audio. "
            "Run `unsloth studio update` to install it."
        ) from exc
    from core.inference.audio_inputs import default_audio_stream
    from utils.media_playlist import refuse_playlist

    max_samples = _MAX_AUDIO_SECONDS * _TARGET_SAMPLE_RATE
    sample_count = silence = 0
    raw_buffer = io.BytesIO()
    resampler = fifo = source = None

    def add(count: int, pcm = None) -> None:
        nonlocal sample_count
        sample_count += count
        if sample_count > max_samples:
            max_minutes = _MAX_AUDIO_SECONDS // 60
            unit = "minute" if max_minutes == 1 else "minutes"
            raise SttAudioTooLongError(f"Audio must be {max_minutes} {unit} or shorter.")
        raw_buffer.write(bytes(count * 2) if pcm is None else pcm)

    def write_frame(frame) -> None:
        array = frame.to_ndarray()
        add(array.size, array)

    def drain() -> None:
        if fifo.samples > 0:
            for resampled in resampler.resample(fifo.read()):
                write_frame(resampled)
        for resampled in resampler.resample(None):
            write_frame(resampled)

    try:
        refuse_playlist(audio)
        with _av_open(av, io.BytesIO(audio), container_options = NO_PROTOCOLS) as container:
            if not container.streams.audio:
                raise SttAudioDecodeError("Could not decode the audio.")
            try:
                video = keep_clock and getattr(container.streams, "video", ())
                clock = PictureClock(container) if video else None
                for packet in container.demux(default_audio_stream(container)):
                    if cancel_event is not None and cancel_event.is_set():
                        raise SttTranscriptionCancelledError("Transcription cancelled.")
                    try:
                        frames = packet.decode()
                    except InvalidDataError:
                        continue
                    for frame in frames:
                        due = 0
                        if clock is not None:
                            written = sample_count / _TARGET_SAMPLE_RATE
                            if fifo is not None:
                                written += fifo.samples / source[2]
                            if missing := clock.missing(frame, written):
                                due = round((written + missing) * _TARGET_SAMPLE_RATE)
                        frame.pts = None
                        if (
                            due
                            or (frame.format.name, frame.layout.name, frame.sample_rate) != source
                        ):
                            if fifo is not None:
                                drain()
                            if due > sample_count:
                                silence += due - sample_count
                                add(due - sample_count)
                            source = (frame.format.name, frame.layout.name, frame.sample_rate)
                            resampler = AudioResampler(
                                av,
                                format = "s16",
                                layout = "mono",
                                rate = _TARGET_SAMPLE_RATE,
                            )
                            fifo = av.audio.fifo.AudioFifo()
                        fifo.write(frame)
                        if fifo.samples >= 500000:
                            for resampled in resampler.resample(fifo.read()):
                                write_frame(resampled)
            except (SttAudioTooLongError, SttTranscriptionCancelledError):
                raise
            except (FFmpegError, ValueError, RuntimeError) as exc:
                if not (sample_count or (fifo is not None and fifo.samples)):
                    raise
                logger.info("STT decode stopped early: %s", exc)
            if fifo is not None:
                drain()
    except SttAudioTooLongError:
        if not silence:
            raise
        # The pauses of a video must not refuse sound that fits without them.
        return _decode_audio_bounded(audio, cancel_event, keep_clock = False)
    except (SttAudioDecodeError, SttTranscriptionCancelledError):
        raise
    except UnreadableTrack as exc:
        raise SttAudioDecodeError(str(exc)) from exc
    except (FFmpegError, ValueError, RuntimeError) as exc:
        raise SttAudioDecodeError("Could not decode the audio.") from exc
    finally:
        del fifo, resampler

    if sample_count == 0:
        raise SttAudioDecodeError("Could not decode the audio.")
    decoded = np.frombuffer(raw_buffer.getbuffer(), dtype = np.int16).astype(np.float32)
    decoded /= 32768.0
    return decoded


def pcm_blocks(samples) -> Iterator[bytes]:
    """Without NumPy: dictation of a WAV starts without it."""
    data = memoryview(samples)
    size = _TARGET_SAMPLE_RATE // 100 * data.itemsize
    data = data.cast("B")
    for start in range(0, len(data), size):
        yield bytes(data[start : start + size])


def is_silent(samples) -> bool:
    """Digital silence only: speech models write words for it, but the quietest recording is not zero."""
    return not any(block.strip(b"\0") for block in pcm_blocks(samples))


def sounding_parts(blocks: Iterable[bytes], rate: int, total: int) -> list[tuple[int, int]]:
    step, long = rate // 100, _LONG_SILENCE_SECONDS * 100
    parts = []
    first = last = None
    for index, block in enumerate(blocks):
        if not block.strip(b"\0"):
            continue
        if last is None:
            first = 0 if index < long else index
        elif index - last > long:
            parts.append((first * step, (last + 1) * step))
            first = index
        last = index
    if last is not None:
        end = (last + 1) * step
        parts.append((first * step, end if total - end >= long * step else total))
    return parts


def without_long_silence(samples):
    parts = sounding_parts(pcm_blocks(samples), _TARGET_SAMPLE_RATE, len(samples))
    if parts == [(0, len(samples))]:
        return samples
    if isinstance(samples, memoryview):
        return memoryview(b"".join(samples[a:b] for a, b in parts)).cast(samples.format)
    import numpy as np

    return np.concatenate([samples[a:b] for a, b in parts] or [samples[:0]])


class WhisperSttSidecar:
    def __init__(self, keep_alive_seconds: float = STT_KEEP_ALIVE_SECONDS) -> None:
        self._engine = None
        self._model_id: Optional[str] = None
        self._device: Optional[str] = None
        self._device_preference: Optional[str] = None
        self.yielded_gpu = False
        self._lock = threading.RLock()
        self._load_state_lock = threading.Lock()
        self._loading = False
        self._load_cancel_event: Optional[threading.Event] = None
        self._load_owner_cancel_event: Optional[threading.Event] = None
        self._keep_alive_seconds = max(0.0, keep_alive_seconds)
        self._idle_timer: Optional[threading.Timer] = None
        self._idle_generation = 0
        # Kept only for memory accounting; a worker that outlived its kill is never reused.
        self._survivor = False
        self._start_survivor = None

    @property
    def loaded_model(self) -> Optional[str]:
        # A dead worker holds nothing; reporting its model would make training reserve memory.
        engine = self._engine
        if engine is not None and not _engine_is_alive(engine):
            return None
        return self._model_id

    @property
    def device(self) -> Optional[str]:
        return _reported_device(self._device)

    def is_loading(self) -> bool:
        with self._load_state_lock:
            return self._loading

    def cancel_pending_load(self) -> bool:
        with self._load_state_lock:
            event = self._load_cancel_event
            if not self._loading or event is None:
                return False
            event.set()
            return True

    def _cancel_owned_load(self, owner: threading.Event) -> bool:
        with self._load_state_lock:
            event = self._load_cancel_event
            if not self._loading or event is None or self._load_owner_cancel_event is not owner:
                return False
            event.set()
            return True

    def wait_for_load_to_settle(self) -> None:
        """Taking _lock waits out load(), which holds it through allocation and cancel cleanup."""
        with self._lock:
            pass

    def _begin_load(self, owner: Optional[threading.Event] = None) -> threading.Event:
        event = owner if owner is not None else threading.Event()
        with self._load_state_lock:
            self._load_cancel_event = event
            self._load_owner_cancel_event = owner
            self._loading = True
        return event

    def _end_load(self, event: threading.Event) -> None:
        with self._load_state_lock:
            if self._load_cancel_event is event:
                self._load_cancel_event = None
                self._load_owner_cancel_event = None
                self._loading = False

    @staticmethod
    def _raise_if_load_cancelled(event: threading.Event) -> None:
        if event.is_set():
            raise SttLoadCancelledError("STT model loading was cancelled so training could start.")

    @property
    def keep_alive_seconds(self) -> float:
        return self._keep_alive_seconds

    def set_keep_alive_seconds(self, seconds: float) -> None:
        with self._lock:
            self._keep_alive_seconds = max(0.0, float(seconds))
            self._schedule_idle_unload_locked()

    def _cancel_idle_unload_locked(self) -> None:
        self._idle_generation += 1
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            timer.cancel()

    def keep_alive(self) -> bool:
        """Push the idle unload back for a model that is already loaded.

        Voice typing heartbeats this while it is enabled so the first press after a
        pause does not pay for a load. A model that has already gone is reported,
        never reloaded: the heartbeat must stay cheap, and the next real press owns
        the load.
        """
        with self._lock:
            if self._engine is None:
                return False
            self._schedule_idle_unload_locked()
            return True

    def _schedule_idle_unload_locked(self) -> None:
        self._cancel_idle_unload_locked()
        if self._engine is None or self._keep_alive_seconds <= 0:
            return
        generation = self._idle_generation
        timer = threading.Timer(
            self._keep_alive_seconds,
            self._idle_unload,
            args = (generation,),
        )
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _idle_unload(self, generation: int) -> None:
        with self._lock:
            if generation != self._idle_generation or self._engine is None:
                return
            logger.info("Unloading idle STT model %s", self._model_id)
            self._release_engine_locked()

    def _release_engine_locked(self) -> bool:
        """Clears the fields only once the worker is confirmed dead; a survivor stays resident and is retried."""
        self._cancel_idle_unload_locked()
        engine = self._engine
        device = self._device
        released = _close_engine(engine)
        if released:
            self._engine = None
            self._model_id = None
            self._device = None
            self._device_preference = None
            self.yielded_gpu = False
            self._survivor = False
        else:
            self._survivor = True
        del engine
        _clear_device_cache(device)
        if not released:
            self._schedule_idle_unload_locked()
        return released

    def _keep_survivor_locked(
        self,
        engine,
        model_id: str,
        device: Optional[str] = None,
    ) -> None:
        """Held for its memory only: the next dictation must load a fresh worker."""
        self._engine = engine
        self._model_id = model_id
        self._survivor = True
        self._device = getattr(engine, "device", None) or device
        logger.error(
            "The dictation worker for %s outlived the kill and still holds its memory; "
            "keeping it resident so it is not reported unloaded",
            model_id,
        )
        self._schedule_idle_unload_locked()

    def _is_survivor_locked(self) -> bool:
        """Also reads the handle's own flag, since a cancelled command's close() result never reaches this."""
        if self._survivor:
            return True
        if self._engine is not None and _engine_survived_kill(self._engine):
            self._survivor = True
            return True
        return False

    def _release_dead_engine_locked(self) -> None:
        if self._engine is not None and not _engine_is_alive(self._engine):
            logger.warning("STT worker for %s exited; it will be reloaded", self._model_id)
            self._release_engine_locked()

    def _build_model(self, snapshot_path: str, device: str, dtype, cancel_event: threading.Event):
        """Out of process, as accelerator contexts last until exit; CPU in-process if no spawn; may set _start_survivor."""
        from core.inference.stt_mlx import is_mlx_stt_config
        from core.inference.stt_transformers_worker import (
            InProcessWhisperEngine,
            SttWorkerSpawnError,
            WhisperWorker,
        )

        mlx = is_mlx_stt_config(_read_json_object(Path(snapshot_path) / "config.json"))
        worker = WhisperWorker()
        try:
            # start() kills its own child on any failure, including cancellation.
            if mlx:
                worker.start(
                    str(snapshot_path), device, _dtype_name(dtype), cancel_event, runtime = "mlx"
                )
            else:
                worker.start(str(snapshot_path), device, _dtype_name(dtype), cancel_event)
        except SttWorkerSpawnError as exc:
            if device != "cpu" or mlx:
                raise
            logger.warning(
                "No dictation worker process could be started (%s); "
                "loading the model in the backend on the CPU instead",
                exc,
            )
            engine = InProcessWhisperEngine()
            engine.start(str(snapshot_path), "cpu", _dtype_name(dtype), cancel_event)
            return engine
        except BaseException:
            if _engine_is_alive(worker):
                self._start_survivor = worker
            raise
        return worker

    def _ensure_model_downloaded(
        self,
        model_id: str,
        use_resident: bool = True,
    ) -> _CachedSttSnapshot:
        model_id = resolve_model_id(model_id)
        with self._lock:
            reusable = use_resident and self._engine is not None and self._model_id == model_id
            if reusable and not self._is_survivor_locked():
                resident_model = (
                    self._engine[0] if isinstance(self._engine, (tuple, list)) else self._engine
                )
                generation_config = getattr(resident_model, "generation_config", None)
                is_multilingual = getattr(generation_config, "is_multilingual", None)
                return _CachedSttSnapshot(
                    path = None,
                    is_multilingual = is_multilingual if isinstance(is_multilingual, bool) else None,
                    is_mlx = getattr(generation_config, "is_mlx", False) is True,
                )
        snapshot_path = _find_complete_cached_snapshot(model_id)
        if snapshot_path is None:
            raise SttModelNotDownloadedError(f"STT model '{model_id}' is not downloaded yet.")

        if model_id in STT_MODELS:
            return _CachedSttSnapshot(path = snapshot_path, is_multilingual = True)

        config = _read_json_object(snapshot_path / "config.json")
        if not _is_servable_config(config):
            raise SttModelCompatibilityError(
                f"STT model '{model_id}' is not a compatible Transformers Whisper model."
            )
        if not _is_whisper_config(config):
            from core.inference.stt_mlx import ships_custom_code
            if ships_custom_code(snapshot_path):
                raise SttModelCompatibilityError(
                    f"STT model '{model_id}' ships its own code, which dictation does not run."
                )
            return _CachedSttSnapshot(path = snapshot_path, is_multilingual = None, is_mlx = True)
        generation_config = _read_json_object(snapshot_path / "generation_config.json")
        is_multilingual = generation_config.get("is_multilingual")
        if isinstance(is_multilingual, bool):
            return _CachedSttSnapshot(path = snapshot_path, is_multilingual = is_multilingual)
        if resolve_model_repo(model_id).lower().endswith(".en"):
            return _CachedSttSnapshot(path = snapshot_path, is_multilingual = False)
        return _CachedSttSnapshot(path = snapshot_path, is_multilingual = None)

    def load(
        self,
        model: Optional[str] = None,
        request_cancel_event: Optional[threading.Event] = None,
        device: Optional[str] = None,
    ):
        """An explicit device differing from the resident one reloads the model; None keeps what is resident."""
        from core.inference.audio_device import (
            audio_device_forces_cpu,
            normalize_audio_device,
            stt_auto_yields_gpu,
            stt_device_default,
        )

        if request_cancel_event is not None and request_cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        model_id = resolve_model_id(model)
        # None means no opinion, not auto: do not move a model another surface placed.
        requested = None if device is None else normalize_audio_device(device)
        preference = stt_device_default() if requested is None else requested
        with self._lock:
            if request_cancel_event is not None and request_cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            if model_id in STT_MODELS:
                ensure_stt_available()
            self._release_dead_engine_locked()
            placement_matches = (
                requested is None
                or self._device_preference is None
                or self._device_preference == requested
            )
            reusable = self._engine is not None and self._model_id == model_id and placement_matches
            if reusable and not self._is_survivor_locked():
                self._schedule_idle_unload_locked()
                return self._engine
            cancel_event = self._begin_load(request_cancel_event)
            candidate = None
            device: Optional[str] = None
            yields = False
            resident_released = False
            self._start_survivor = None
            try:
                self._raise_if_load_cancelled(cancel_event)
                # The resident shortcut returns no path, and this load replaces it.
                try:
                    cached = self._ensure_model_downloaded(model_id, use_resident = placement_matches)
                except SttModelNotDownloadedError:
                    if model_id not in STT_MODELS:
                        ensure_stt_available()
                    raise
                snapshot_path = cached.path
                if snapshot_path is None:
                    raise SttModelNotDownloadedError(
                        f"STT model '{model_id}' is not downloaded yet."
                    )
                self._raise_if_load_cancelled(cancel_event)
                if cached.is_mlx:
                    ensure_stt_available(mlx = True)
                    device = (
                        "cpu"
                        if audio_device_forces_cpu(preference) or _training_active()
                        else "mps"
                    )
                    dtype = "float32"
                else:
                    if model_id not in STT_MODELS:
                        ensure_stt_available()
                    device, dtype = _pick_device(preference)
                if not self._release_engine_locked():
                    # Never start a second child beside one that did not exit: both would hold memory.
                    raise SttModelBusyError(
                        "The previous dictation worker did not exit and still holds its "
                        "memory. Try again shortly."
                    )
                resident_released = True
                if device != "cpu" and not cached.is_mlx:
                    yields = stt_auto_yields_gpu(preference, snapshot_path)
                    if yields:
                        device, dtype = _pick_device("cpu")
                logger.info("Loading STT model %s (%s) on %s", model_id, snapshot_path, device)

                def not_downloaded(cause: BaseException) -> SttModelNotDownloadedError:
                    return SttModelNotDownloadedError(
                        f"STT model '{model_id}' is not downloaded yet."
                    )

                retry_on_cpu = False
                try:
                    _lend_image_text_encoder_vram(
                        device, "dictation model load", str(snapshot_path)
                    )
                    with _lend_diffusion_training_vram(device, "dictation model load"):
                        candidate = self._build_model(
                            str(snapshot_path), device, dtype, cancel_event
                        )
                    self._raise_if_load_cancelled(cancel_event)
                except SttLoadCancelledError:
                    raise
                except Exception as exc:
                    # The worker classifies a cache miss; the exception cannot cross processes.
                    if isinstance(exc, SttModelNotDownloadedError) or _is_missing_local_model_error(
                        exc
                    ):
                        raise not_downloaded(exc) from exc
                    if device == "cpu":
                        raise
                    if self._start_survivor is not None:
                        raise SttModelBusyError(
                            "The previous dictation worker did not exit and still holds its "
                            "memory. Try again shortly."
                        ) from exc
                    logger.warning("STT load on %s failed (%s); retrying on CPU", device, exc)
                    retry_on_cpu = True
                if retry_on_cpu:
                    # Outside the handler: live exception frames pin the partly loaded model.
                    _clear_device_cache(device)
                    try:
                        candidate = self._build_model(
                            str(snapshot_path),
                            "cpu",
                            "float32",
                            cancel_event,
                        )
                        self._raise_if_load_cancelled(cancel_event)
                    except SttLoadCancelledError:
                        raise
                    except Exception as cpu_exc:
                        if isinstance(
                            cpu_exc, SttModelNotDownloadedError
                        ) or _is_missing_local_model_error(cpu_exc):
                            raise not_downloaded(cpu_exc) from cpu_exc
                        raise
                    device = "cpu"
                with self._load_state_lock:
                    self._raise_if_load_cancelled(cancel_event)
                    self._engine = candidate
                    self._model_id = model_id
                    self._device = device
                    self._device_preference = preference
                    self.yielded_gpu = yields
                    self._survivor = False
                    self._load_cancel_event = None
                    self._load_owner_cancel_event = None
                    self._loading = False
                self._schedule_idle_unload_locked()
                logger.info("STT model %s ready on %s", model_id, device)
                return self._engine
            except SttLoadCancelledError:
                # The cancel can land after start() returned a live child, so that child must be closed here.
                if self._start_survivor is not None:
                    self._keep_survivor_locked(self._start_survivor, model_id, device)
                    _clear_device_cache(device)
                    raise
                if not _close_engine(candidate):
                    # It survived terminate and kill; keep it so training is not admitted against its memory.
                    self._keep_survivor_locked(candidate, model_id)
                    candidate = None
                    _clear_device_cache(device)
                    raise
                candidate = None
                if resident_released:
                    self._release_engine_locked()
                    _clear_device_cache(device, collect = False)
                else:
                    _clear_device_cache(device)
                raise
            except BaseException:
                # Keep the survivor on any failed load: it is the only handle on a child still holding memory.
                if self._start_survivor is not None and self._engine is None:
                    self._keep_survivor_locked(self._start_survivor, model_id, device)
                    _clear_device_cache(device)
                raise
            finally:
                self._start_survivor = None
                self._end_load(cancel_event)

    def _transcribe_decoded(
        self,
        model_id: str,
        decoded_audio,
        generate_kwargs: dict,
        cancel_event: Optional[threading.Event] = None,
        on_progress = None,
    ) -> str:
        """Windowing stays in the parent, so a cancel stops between windows even while the worker is busy."""
        import numpy as np

        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        if cancel_event is None:
            engine = self.load(model_id)
        else:
            engine = self.load(model_id, request_cancel_event = cancel_event)
        effective_generate_kwargs = dict(generate_kwargs)
        generation_config = getattr(engine, "generation_config", None)
        if getattr(generation_config, "is_multilingual", None) is False:
            # English-only checkpoints fix language/task in generation config; Transformers rejects them.
            effective_generate_kwargs.pop("task", None)
            effective_generate_kwargs.pop("language", None)
        window = _STT_WINDOW_SECONDS * _TARGET_SAMPLE_RATE
        parts: list[str] = []
        supports_timestamps = getattr(generation_config, "supports_timestamps", True) is not False
        start = 0
        while start < len(decoded_audio):
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
            end = min(start + window, len(decoded_audio))
            window_generate_kwargs = dict(effective_generate_kwargs)
            if end < len(decoded_audio):
                quiet_end = _stt_quiet_window_end(decoded_audio, start, window)
                if quiet_end is not None:
                    end = quiet_end
                elif supports_timestamps:
                    # Whisper's long-form seek: keep only finished segments and resume where the last one ended.
                    window_generate_kwargs["return_timestamps"] = True
            segment = decoded_audio[start:end]
            if is_silent(segment):
                text, consumed = "", len(segment)
            else:
                pcm = np.ascontiguousarray(segment, dtype = np.float32).tobytes()
                text, consumed = engine.transcribe_window(pcm, window_generate_kwargs, cancel_event)
            parts.append(text)
            start += consumed
            if on_progress is not None:
                on_progress(
                    {
                        "text": " ".join(part.strip() for part in parts if part.strip()),
                        "processed_seconds": min(start, len(decoded_audio)) / _TARGET_SAMPLE_RATE,
                        "duration": len(decoded_audio) / _TARGET_SAMPLE_RATE,
                    }
                )
            if cancel_event is not None and cancel_event.is_set():
                raise SttTranscriptionCancelledError("Transcription cancelled.")
        return " ".join(part.strip() for part in parts if part.strip()).strip()

    def transcribe(
        self,
        audio: bytes,
        model: Optional[str] = None,
        language: Optional[str] = None,
        fast: bool = False,
        cancel_event: Optional[threading.Event] = None,
        on_progress = None,
        task: str = "transcribe",
        *,
        preloaded: bool = False,
    ) -> dict:
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        lang = normalize_whisper_language(language)
        # Pin the id: another request may switch the resident model mid-transcription.
        model_id = resolve_model_id(model)
        if model_id in STT_MODELS:
            ensure_stt_available()
        if lang is not None and lang not in WHISPER_LANGUAGE_CODES:
            # The import waits until here: it takes seconds, and only a code it may refuse needs it.
            known_languages = _known_whisper_languages()
            if known_languages is not None and lang not in known_languages:
                raise SttLanguageError(
                    f"Language '{language}' is not supported by STT model '{model_id}'."
                )
        try:
            cached = self._ensure_model_downloaded(model_id)
        except SttModelNotDownloadedError:
            if model_id not in STT_MODELS:
                ensure_stt_available()
            raise
        if cached.is_mlx:
            ensure_stt_available(mlx = True)
        elif model_id not in STT_MODELS:
            ensure_stt_available()
        if cached.is_multilingual is False and lang not in (None, "en"):
            raise SttLanguageError(
                f"Language '{language}' is not supported by English-only STT model '{model_id}'."
            )
        if cached.is_multilingual is False and task == "translate":
            raise SttLanguageError(f"English-only STT model '{model_id}' cannot translate.")
        decoded_audio = _decode_audio_bounded(audio, cancel_event)
        if cancel_event is not None and cancel_event.is_set():
            raise SttTranscriptionCancelledError("Transcription cancelled.")
        # condition_on_prev_tokens=False stops prior context from causing runaway repeats.
        generate_kwargs = {
            "task": task,
            "condition_on_prev_tokens": False,
            "num_beams": 5,
        }
        if lang is not None:
            generate_kwargs["language"] = lang
        if fast:
            generate_kwargs["num_beams"] = 1
        with self._lock:
            if preloaded and self.loaded_model != model_id:
                raise SttModelBusyError("The voice model changed. Try this recording again.")
            try:
                if on_progress is not None:
                    text = self._transcribe_decoded(
                        model_id, decoded_audio, generate_kwargs, cancel_event, on_progress
                    )
                elif cancel_event is None:
                    text = self._transcribe_decoded(model_id, decoded_audio, generate_kwargs)
                else:
                    text = self._transcribe_decoded(
                        model_id,
                        decoded_audio,
                        generate_kwargs,
                        cancel_event,
                    )
            finally:
                self._schedule_idle_unload_locked()
        duration = (len(decoded_audio) / _TARGET_SAMPLE_RATE) if len(decoded_audio) else None
        return {
            "text": text,
            "language": lang,
            "duration": duration,
            "model": model_id,
        }

    def cancel_transcription(self, cancel_event: threading.Event) -> bool:
        """Only this request's event is set, so a cancel never reaches another request's window."""
        already_cancelled = cancel_event.is_set()
        cancel_event.set()
        return self._cancel_owned_load(cancel_event) or not already_cancelled

    def _holds_expected_model(self, expected: Optional[str]) -> bool:
        """Call under the lock: another surface can switch the resident model before the release arrives."""
        if expected is None:
            return True
        current = self._model_id
        if current is None:
            return False
        if current.casefold() == expected.casefold():
            return True
        try:
            return current.casefold() == resolve_model_id(expected).casefold()
        except Exception:  # noqa: BLE001 - an unresolvable name is not this model
            return False

    def unload(
        self,
        wait: bool = True,
        expected_model: Optional[str] = None,
    ) -> None:
        """Transcription holds the lock throughout, so wait=False leaves a busy sidecar alone."""
        if not self._lock.acquire(blocking = wait):
            return
        try:
            if self._model_id is None or not self._holds_expected_model(expected_model):
                return
            self._release_engine_locked()
        finally:
            self._lock.release()


_sidecar: Optional[WhisperSttSidecar] = None


def get_stt_sidecar() -> WhisperSttSidecar:
    global _sidecar
    if _sidecar is None:
        _sidecar = WhisperSttSidecar()
    return _sidecar
