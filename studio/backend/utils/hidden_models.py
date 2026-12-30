# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from utils.scan_listing import (
    folder_entries,
    is_unlisted,
    scan_exists,
    scan_is_dir,
    scan_is_file,
    scan_text,
)
from utils.scan_memo import memoized

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")

_PROBE_REPO_ID = "ggml-org/models"
# Keeps ".gguf" so unrelated finetune repos named stories260K are not hidden.
_PROBE_FILENAME = "stories260k.gguf"
_DEFAULT_EMBEDDING_REPO_IDS = {
    "unsloth/bge-small-en-v1.5",
    "unsloth/bge-small-en-v1.5-GGUF",
}
_DEFAULT_EMBEDDING_PATH_BASENAMES = {"bge-small-en-v1.5"}
# STT repos never chat; GGUFs need ids since they have no config.json to detect.
_HIDDEN_STT_REPO_IDS = frozenset(
    {
        "unsloth/whisper-tiny",
        "unsloth/whisper-base",
        "unsloth/whisper-small",
        "unsloth/whisper-large-v3-turbo",
        "unsloth/whisper-large-v3",
        "unslothai/whisper-tiny-GGUF",
        "unslothai/whisper-base-GGUF",
        "unslothai/whisper-small-GGUF",
        "unslothai/whisper-large-v3-turbo-GGUF",
        "unslothai/whisper-large-v3-GGUF",
        "unslothai/Qwen3-ASR-0.6B-GGUF",
        "unslothai/Qwen3-ASR-1.7B-GGUF",
    }
)
_HIDDEN_STT_REPO_IDS_LOWER = frozenset(repo_id.lower() for repo_id in _HIDDEN_STT_REPO_IDS)
# MTMD_STT_MODELS file names in stt_mtmd_sidecar; a custom folder has no repo id.
_HIDDEN_STT_FILENAMES_LOWER = frozenset(
    {
        "qwen3-asr-0.6b-q8_0.gguf",
        "mmproj-qwen3-asr-0.6b-q8_0.gguf",
        "qwen3-asr-1.7b-q8_0.gguf",
        "mmproj-qwen3-asr-1.7b-q8_0.gguf",
    }
)

# audio.cpp GGUFs would show as chat models; the Audio catalog reaches them.
_HIDDEN_AUDIO_CPP_REPO_IDS_LOWER = frozenset({"audio-cpp/audio.cpp-gguf"})

# TTS stays visible but must not be chat-loadable; config sniffing cannot detect them.
_CURATED_TTS_REPO_IDS = frozenset(
    {
        "unsloth/orpheus-3b-0.1-ft",
        "unsloth/orpheus-3b-0.1-ft-bnb-4bit",
        "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit",
        "unsloth/orpheus-3b-0.1-ft-GGUF",
        "canopylabs/orpheus-3b-0.1-ft",
        "unsloth/csm-1b",
        "sesame/csm-1b",
        "unsloth/Spark-TTS-0.5B",
        "unsloth/Llama-OuteTTS-1.0-1B",
    }
)
_CURATED_TTS_REPO_IDS_LOWER = frozenset(repo_id.lower() for repo_id in _CURATED_TTS_REPO_IDS)


def is_curated_tts_repo_id(value: str | None) -> bool:
    return bool(value and value.strip().lower() in _CURATED_TTS_REPO_IDS_LOWER)


def is_audio_cpp_repo_id(value: str | None) -> bool:
    return bool(value and value.strip().lower() in _HIDDEN_AUDIO_CPP_REPO_IDS_LOWER)


def decision_api_repo_ids() -> set[str]:
    """MLX adapter bases (Qwen3.5) are ordinary chat models and stay visible."""
    from core.systemone.catalog import CHECKPOINTS, GGUF_COMPANIONS, MLX_COMPANIONS
    return (
        {c.source.lower() for c in CHECKPOINTS.values()}
        | {c.repo.lower() for c in GGUF_COMPANIONS.values()}
        | {c.repo.lower() for c in MLX_COMPANIONS.values()}
    )


def is_decision_api_model(*values: str | None) -> bool:
    repo_ids = decision_api_repo_ids()
    for value in values:
        if not value:
            continue
        if _HF_REPO_ID_RE.match(value):
            if value.lower() in repo_ids:
                return True
        elif _path_contains_repo_id(value, repo_ids):
            return True
    return False


def is_curated_stt_repo_id(value: str | None) -> bool:
    """Curated STT repos are hidden from chat, but task-scoped inventory still needs their cache rows."""
    return bool(value and value.strip().lower() in _HIDDEN_STT_REPO_IDS_LOWER)


def _config_is_whisper(path: Path) -> bool:
    try:
        config = json.loads(scan_text(path))
    except Exception:
        return False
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


def _path_is_whisper_model(value: str) -> bool:
    if _HF_REPO_ID_RE.fullmatch(value.strip()):
        return False
    path = Path(value).expanduser()
    try:
        if scan_is_file(path):
            path = path.parent
        candidates = [path / "config.json"]
        snapshots = path / "snapshots"
        if scan_is_dir(snapshots):
            candidates.extend(child.path / "config.json" for child in folder_entries(snapshots))
    except OSError:
        return False
    return any(
        not is_unlisted(candidate) and _config_is_whisper(candidate) for candidate in candidates
    )


# Mirrors local_inventory._PAYLOAD_SUFFIXES, plus configs that alone make a model.
_MODEL_PAYLOAD_SUFFIXES = (
    ".safetensors",
    ".gguf",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
    ".msgpack",
    ".npz",
)
_MODEL_CONFIG_NAMES = frozenset({"config.json", "adapter_config.json", "model_index.json"})


def _path_is_curated_stt_gguf_dir(value: str) -> bool:
    path = Path(value).expanduser()
    # Absolute only: a bare id must not be listed against the working directory.
    if not path.is_absolute():
        return False
    found = False
    try:
        for entry in folder_entries(path):
            name = entry.name.lower()
            if name in _HIDDEN_STT_FILENAMES_LOWER:
                found = True
            elif name in _MODEL_CONFIG_NAMES or name.endswith(_MODEL_PAYLOAD_SUFFIXES):
                return False
    except OSError:
        return False
    return found


def _safe_resolve(path: Path) -> Optional[str]:
    try:
        return str(path.resolve())
    except OSError:
        return None


def _existing_resolved_path(value: str) -> Optional[str]:
    path = Path(value).expanduser()
    try:
        if not scan_exists(path):
            return None
    except OSError:
        return None
    return _safe_resolve(path)


def _path_contains_repo_id(value: str, repo_ids: set[str]) -> bool:
    parts = [part for part in value.lower().replace("\\", "/").split("/") if part]
    if any(f"{owner}/{name}" in repo_ids for owner, name in zip(parts, parts[1:])):
        return True
    for part in parts:
        if not part.startswith("models--"):
            continue
        folder = part[len("models--") :]
        cut = folder.find("--")
        while cut >= 0:
            if f"{folder[:cut]}/{folder[cut + 2 :]}" in repo_ids:
                return True
            cut = folder.find("--", cut + 1)
    return False


def _path_basename_is_default_embedder(value: str) -> bool:
    normalized = value.lower().replace("\\", "/").rstrip("/")
    basename = normalized.rsplit("/", 1)[-1]
    return any(
        basename == needle
        or any(basename.startswith(f"{needle}{separator}") for separator in ("-", "_", "."))
        for needle in _DEFAULT_EMBEDDING_PATH_BASENAMES
    )


def is_selected_embedder(repo_id: str | None) -> bool:
    """Settings-picked embedder or the reranker; the Hub keeps it as a deletable non-chat row."""
    if not repo_id or not _HF_REPO_ID_RE.match(repo_id):
        return False
    from core.rag import config as rag_config

    if repo_id.lower() == rag_config.RERANK_REPO.lower():
        return True

    defaults = {
        rag_config.EMBEDDING_MODEL.lower(),
        rag_config.default_gguf_repo().lower(),
        *(repo.lower() for repo in _DEFAULT_EMBEDDING_REPO_IDS),
    }
    wanted = repo_id.lower()
    return wanted not in defaults and any(
        model and model.lower() == wanted and not _existing_resolved_path(model)
        for model in (rag_config.effective_embedding_model(), rag_config.effective_gguf_repo())
    )


def _hidden_repo_ids_and_paths() -> tuple[set[str], list[str]]:
    from core.rag import config as rag_config

    hidden_repo_ids = {
        _PROBE_REPO_ID.lower(),
        *(repo_id.lower() for repo_id in _DEFAULT_EMBEDDING_REPO_IDS),
        *_HIDDEN_STT_REPO_IDS_LOWER,
        *_HIDDEN_AUDIO_CPP_REPO_IDS_LOWER,
        *decision_api_repo_ids(),
        rag_config.RERANK_REPO.lower(),
    }
    exact_paths: list[str] = []
    for model in {
        rag_config.EMBEDDING_MODEL,
        rag_config.default_gguf_repo(),
        rag_config.effective_embedding_model(),
        rag_config.effective_gguf_repo(),
    }:
        existing_path = _existing_resolved_path(model)
        if existing_path:
            exact_paths.append(existing_path.lower())
        elif _HF_REPO_ID_RE.match(model):
            hidden_repo_ids.add(model.lower())
        else:
            resolved = _safe_resolve(Path(model).expanduser())
            if resolved:
                exact_paths.append(resolved.lower())
    return hidden_repo_ids, exact_paths


def is_hidden_model(*values: str | None) -> bool:
    """Hub repo ids match exactly, so a generic basename cannot hide unrelated repos."""
    hidden_repo_ids, exact_paths = memoized(("hidden_models",), _hidden_repo_ids_and_paths)
    for v in values:
        if not v:
            continue
        low = v.lower()
        if _HF_REPO_ID_RE.match(v):
            if low in hidden_repo_ids:
                return True
            continue
        basename = low.replace("\\", "/").rsplit("/", 1)[-1]
        if basename == _PROBE_FILENAME or basename in _HIDDEN_STT_FILENAMES_LOWER:
            return True
        if _path_basename_is_default_embedder(v):
            return True
        if _path_contains_repo_id(v, hidden_repo_ids):
            return True
        if _path_is_whisper_model(v):
            return True
        if _path_is_curated_stt_gguf_dir(v):
            return True
        if exact_paths:
            resolved = _safe_resolve(Path(v).expanduser())
            if resolved and resolved.lower() in exact_paths:
                return True
    return False
