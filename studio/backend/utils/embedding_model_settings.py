# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
from typing import Any, Optional

from utils.account_context import current_account_id

EMBEDDING_MODEL_SETTING_KEY = "rag_embedding_model"
EMBEDDING_GGUF_SETTING_KEY = "rag_embedding_gguf_repo"
EMBEDDING_BACKEND_SETTING_KEY = "rag_embedding_backend"
# Ties a model to its validated repo/backend; it may name the env default.
EMBEDDING_RESOLUTION_SETTING_KEY = "rag_embedding_resolution"
MAX_EMBEDDING_MODEL_LENGTH = 512

_CACHE_TTL_S = 2.0
# Not `|`: Python 3.9 evaluates this alias at import.
_StoredState = tuple[
    Optional[str], Optional[str], Optional[str], Optional[str], bool, Optional[dict]
]
_cached: dict[tuple[str, str], tuple[float, _StoredState]] = {}
_CACHE_MAX = 256
# Bumped per write so an overlapping read cannot cache the pre-save value.
_generation: dict[tuple[str, str], int] = {}
_lock = threading.Lock()
_resolved_gguf_memo: dict[
    tuple[str, str], tuple[Optional[str], Optional[str], bool, Optional[list]]
] = {}


def _store_cached(key: tuple[str, str], value: _StoredState) -> None:
    now = time.monotonic()
    if key not in _cached and len(_cached) >= _CACHE_MAX:
        for stale in [k for k, (at, _v) in _cached.items() if now - at >= _CACHE_TTL_S]:
            del _cached[stale]
        while len(_cached) >= _CACHE_MAX:
            _cached.pop(next(iter(_cached)))
    _cached[key] = (now, value)


def _invalidate_cache() -> None:
    key = (current_account_id(), EMBEDDING_RESOLUTION_SETTING_KEY)
    with _lock:
        _cached.pop(key, None)
        _generation[key] = _generation.get(key, 0) + 1


def default_embedding_model() -> str:
    from core.rag import config
    return config.EMBEDDING_MODEL


def _coerce_embedding_model(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > MAX_EMBEDDING_MODEL_LENGTH:
        return None
    if any(ord(ch) < 32 for ch in cleaned):
        return None
    return cleaned


def validate_embedding_model(value: Any) -> str:
    cleaned = _coerce_embedding_model(value)
    if cleaned is None:
        raise ValueError(
            "Embedding model must be a Hugging Face repo id (e.g. "
            "'unsloth/bge-small-en-v1.5') or a local model path, up to "
            f"{MAX_EMBEDDING_MODEL_LENGTH} characters."
        )
    return cleaned


def _coerce_gguf_files(value: Any) -> Optional[list]:
    if not isinstance(value, (list, tuple)):
        return None
    named = [f for f in (_coerce_embedding_model(v) for v in value) if f]
    return named or None


def get_stored_gguf_repo(model: str) -> str | None:
    """None if stored for another model: a stale pair would load the wrong weights."""
    stored = _get_stored_state()
    if stored[1] != model:
        return None
    _remember_resolution(model, stored)
    return stored[2]


def _remember_resolution(model: str, stored: _StoredState) -> None:
    with _lock:
        _resolved_gguf_memo[(current_account_id(), model)] = (
            stored[2],
            stored[3],
            stored[4],
            _files_of(stored[5]),
        )


def _remembered(model: str) -> tuple[str | None, str | None, bool, list | None] | None:
    with _lock:
        return _resolved_gguf_memo.get((current_account_id(), model))


def _files_of(resolution: Optional[dict]) -> Optional[list]:
    if not isinstance(resolution, dict):
        return None
    files = resolution.get("gguf_files")
    if not isinstance(files, list):
        return None
    named = [f for f in files if isinstance(f, str) and f.strip()]
    return named or None


def remembered_gguf_repo(model: str) -> str | None:
    """The process-local memo keeps a running job's repo after another model is saved."""
    remembered = _remembered(model)
    return remembered[0] if remembered else None


def get_stored_backend(model: str) -> str | None:
    stored = _get_stored_state()
    if stored[1] == model:
        _remember_resolution(model, stored)
        return stored[3]
    remembered = _remembered(model)
    return remembered[1] if remembered else None


def get_stored_gguf_files(model: str) -> list | None:
    stored = _get_stored_state()
    if stored[1] == model:
        _remember_resolution(model, stored)
        return _files_of(stored[5])
    remembered = _remembered(model)
    return remembered[3] if remembered else None


def get_stored_download_pending(model: str) -> bool:
    stored = _get_stored_state()
    if stored[1] == model:
        _remember_resolution(model, stored)
        return stored[4]
    remembered = _remembered(model)
    return remembered[2] if remembered else False


def clear_stored_download_pending(model: str) -> bool:
    """Loaders call this once the cache is proven complete; nothing else clears the marker."""
    stored = _get_stored_state()
    if stored[1] != model or not stored[4]:
        return False
    expected = stored[5]
    if not isinstance(expected, dict):
        return False
    from storage.studio_db import compare_and_set_app_setting

    # Compare-and-set, so a concurrent save for another model is not reverted.
    if not compare_and_set_app_setting(
        EMBEDDING_RESOLUTION_SETTING_KEY, expected, {**expected, "download_pending": False}
    ):
        return False
    # Update the memo too, or a pinned job stays cache-only.
    _remember_resolution(model, (stored[0], stored[1], stored[2], stored[3], False, stored[5]))
    _invalidate_cache()
    return True


def get_stored_embedding_model() -> str | None:
    return _get_stored_state()[0]


def _get_stored_state(fresh: bool = False) -> _StoredState:
    """One JSON value, so model/repo/backend cannot tear."""
    key = (current_account_id(), EMBEDDING_RESOLUTION_SETTING_KEY)
    now = time.monotonic()
    with _lock:
        cached = _cached.get(key)
        if cached is not None and now - cached[0] < _CACHE_TTL_S and not fresh:
            return cached[1]
        gen = _generation.get(key, 0)
    try:
        from storage.studio_db import get_app_settings
        settings = get_app_settings(
            [
                EMBEDDING_MODEL_SETTING_KEY,
                EMBEDDING_RESOLUTION_SETTING_KEY,
                EMBEDDING_GGUF_SETTING_KEY,
                EMBEDDING_BACKEND_SETTING_KEY,
            ]
        )
    except Exception:
        if fresh:
            raise
        # Reverting to the default could mix vector spaces mid-ingestion.
        with _lock:
            cached = _cached.get(key)
            if cached is not None:
                _cached[key] = (time.monotonic(), cached[1])
                return cached[1]
        return (None, None, None, None, False, None)
    override = _coerce_embedding_model(settings.get(EMBEDDING_MODEL_SETTING_KEY))
    resolution = settings.get(EMBEDDING_RESOLUTION_SETTING_KEY)
    resolved_model = repo = backend = None
    download_pending = False
    if isinstance(resolution, dict):
        resolved_model = _coerce_embedding_model(resolution.get("model"))
        repo = _coerce_embedding_model(resolution.get("gguf_repo"))
        backend = _coerce_embedding_model(resolution.get("backend"))
        download_pending = resolution.get("download_pending") is True
    elif override:
        resolved_model = override
        repo = _coerce_embedding_model(settings.get(EMBEDDING_GGUF_SETTING_KEY))
        backend = _coerce_embedding_model(settings.get(EMBEDDING_BACKEND_SETTING_KEY))
    raw = resolution if isinstance(resolution, dict) else None
    value: _StoredState = (override, resolved_model, repo, backend, download_pending, raw)
    with _lock:
        if _generation.get(key, 0) == gen:
            _store_cached(key, value)
    return value


def get_rag_embedding_model(fresh: bool = False) -> str:
    """fresh skips the cache to see cross-process saves, and raises if unreadable."""
    stored = _get_stored_state(fresh)
    model = stored[0] or default_embedding_model()
    # A job pins its model here, so memoize before another save replaces the record.
    if stored[1] == model:
        _remember_resolution(model, stored)
    return model


def set_rag_embedding_model(
    value: Any,
    gguf_repo: Any = None,
    backend: Any = None,
    download_pending: bool = False,
    gguf_files: Any = None,
) -> str:
    parsed = validate_embedding_model(value)
    from storage.studio_db import upsert_app_settings

    stored = parsed if parsed != default_embedding_model() else None
    repo = _coerce_embedding_model(gguf_repo)
    chosen = _coerce_embedding_model(backend)
    files = _coerce_gguf_files(gguf_files)
    resolution = (
        {
            "model": parsed,
            "gguf_repo": repo,
            "backend": chosen,
            "download_pending": download_pending is True,
            "gguf_files": files,
        }
        if repo or chosen or download_pending
        else None
    )
    upsert_app_settings(
        {
            EMBEDDING_MODEL_SETTING_KEY: stored,
            EMBEDDING_RESOLUTION_SETTING_KEY: resolution,
            EMBEDDING_GGUF_SETTING_KEY: None,
            EMBEDDING_BACKEND_SETTING_KEY: None,
        }
    )
    _invalidate_cache()
    return parsed


def reset_rag_embedding_model() -> str:
    from storage.studio_db import upsert_app_settings

    restored = default_embedding_model()
    # Persist the remembered resolution, or the answer would change on restart.
    remembered = _remembered(restored)
    resolution = None
    if remembered and (remembered[0] or remembered[1] or remembered[2]):
        resolution = {
            "model": restored,
            "gguf_repo": remembered[0],
            "backend": remembered[1],
            "download_pending": remembered[2],
            "gguf_files": remembered[3],
        }
    upsert_app_settings(
        {
            EMBEDDING_MODEL_SETTING_KEY: None,
            EMBEDDING_RESOLUTION_SETTING_KEY: resolution,
            EMBEDDING_GGUF_SETTING_KEY: None,
            EMBEDDING_BACKEND_SETTING_KEY: None,
        }
    )
    _invalidate_cache()
    return restored


EMBEDDING_DEVICE_SETTING_KEY = "rag_embedding_device"
EMBEDDING_DEVICE_CHOICES = ("auto", "cpu", "gpu")
# Installation-wide (one embedder per process), so read from the owner's store.
_device_cached: list = []
_device_generation = 0


def get_stored_embedding_device() -> str:
    now = time.monotonic()
    with _lock:
        if _device_cached and now - _device_cached[0][0] < _CACHE_TTL_S:
            return _device_cached[0][1]
        gen = _device_generation
    from utils.account_context import OWNER, bind_account, reset_account

    token = bind_account(OWNER)
    try:
        from storage.studio_db import get_app_setting
        value = get_app_setting(EMBEDDING_DEVICE_SETTING_KEY, None)
    except Exception:  # noqa: BLE001 - store unavailable: the hardware default
        value = None
    finally:
        reset_account(token)
    device = value if value in EMBEDDING_DEVICE_CHOICES else "auto"
    with _lock:
        if _device_generation == gen:
            _device_cached[:] = [(now, device)]
    return device


def forget_cached_embedding_device() -> None:
    global _device_generation
    with _lock:
        _device_cached.clear()
        _device_generation += 1


def set_embedding_device(device: str) -> bool:
    """Returns whether it changed, so an unchanged save keeps the embedder resident."""
    if device not in EMBEDDING_DEVICE_CHOICES:
        raise ValueError("Device must be auto, cpu or gpu.")
    forget_cached_embedding_device()
    if get_stored_embedding_device() == device:
        return False
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, bind_account, reset_account

    token = bind_account(OWNER)
    try:
        upsert_app_settings({EMBEDDING_DEVICE_SETTING_KEY: device}, read_back = False)
    finally:
        reset_account(token)
        forget_cached_embedding_device()
    return True
