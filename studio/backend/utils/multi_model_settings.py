# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Off/fit/always multi-model mode in owner's DB; legacy keep_multiple_models_loaded can force off.

Never set: "fit" on a host with more than one dedicated GPU, else "off". Image and video loads read
a never-set mode as "off" on every host (mode_for_media)."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from utils.account_context import OWNER, run_as

MULTI_MODEL_SETTING_KEY = "keep_multiple_models_loaded"
MULTI_MODEL_MODE_SETTING_KEY = "multi_model_mode"
MULTI_MODEL_MODE_CHOICES = ("off", "fit", "always")
_VALID_MODES = frozenset(MULTI_MODEL_MODE_CHOICES)
DEFAULT_MULTI_MODEL_MODE = "off"
DEFAULT_MULTI_MODEL_ENABLED = False

# Read on every load, including media loads, so memo briefly to spare SQLite.
_CACHE_TTL_S = 2.0
_cache_lock = threading.Lock()
_cache: tuple[float, str] | None = None
# Bumped on every write, so a read that began before a write never caches the old value.
_generation = 0
_MAX_REREADS = 3
# Dedicated inference GPUs, registered by main.py from the /api/system inventory. provider(False) never probes:
# None until something else has.
_gpu_count_provider: Optional[Callable[[bool], Optional[int]]] = None


class _DefaultFit(str):
    """ "fit" picked from the hardware, not by the user."""


def set_gpu_count_provider(provider: Optional[Callable[[bool], Optional[int]]]) -> None:
    global _gpu_count_provider
    _gpu_count_provider = provider
    invalidate_multi_model_cache()


def default_multi_model_mode() -> str:
    """ "fit" with more than one dedicated GPU, so models on different cards stop unloading each other."""
    provider = _gpu_count_provider
    if provider is None:
        return DEFAULT_MULTI_MODEL_MODE
    try:
        count = int(provider(True))
    except Exception:
        return DEFAULT_MULTI_MODEL_MODE
    return _DefaultFit("fit") if count > 1 else DEFAULT_MULTI_MODEL_MODE


def mode_for_media(mode: str) -> str:
    """``mode`` as an image or video load uses it. "fit" holds such a load to one GPU, so only a user's own choice applies."""
    return "off" if isinstance(mode, _DefaultFit) else mode


def _mode_from_stored(stored: dict[str, Any]) -> str:
    if MULTI_MODEL_SETTING_KEY not in stored and MULTI_MODEL_MODE_SETTING_KEY not in stored:
        return default_multi_model_mode()
    if stored.get(MULTI_MODEL_SETTING_KEY) is not True:
        return "off"
    return "always" if stored.get(MULTI_MODEL_MODE_SETTING_KEY) == "always" else "fit"


def _read_stored() -> dict[str, Any]:
    from storage.studio_db import get_app_settings
    return run_as(
        OWNER,
        get_app_settings,
        [MULTI_MODEL_SETTING_KEY, MULTI_MODEL_MODE_SETTING_KEY],
    )


def _read_mode() -> str:
    return _mode_from_stored(_read_stored())


def get_multi_model_mode() -> str:
    """``"off"``, ``"fit"`` or ``"always"``, read as the owner."""
    global _cache
    mode = DEFAULT_MULTI_MODEL_MODE
    for _attempt in range(_MAX_REREADS):
        with _cache_lock:
            if _cache is not None and time.monotonic() - _cache[0] < _CACHE_TTL_S:
                return _cache[1]
            generation = _generation
        try:
            mode = _read_mode()
        except Exception:
            # An unreadable DB must not fail a load: keep the last mode read, else the default.
            with _cache_lock:
                return _cache[1] if _cache is not None else DEFAULT_MULTI_MODEL_MODE
        with _cache_lock:
            if _generation == generation:
                _cache = (time.monotonic(), mode)
                return mode
    return mode


def peek_multi_model_mode() -> str:
    """get_multi_model_mode() for idle status reads. Counting GPUs imports torch, so a never-set mode reads as Off
    until a load, /api/system or the settings page has counted them."""
    return get_multi_model_mode() if _gpus_counted() or _is_saved() else DEFAULT_MULTI_MODEL_MODE


def peek_default_multi_model_mode() -> str:
    return default_multi_model_mode() if _gpus_counted() else DEFAULT_MULTI_MODEL_MODE


def _gpus_counted() -> bool:
    provider = _gpu_count_provider
    try:
        return provider is None or provider(False) is not None
    except Exception:
        return False


def _is_saved() -> bool:
    try:
        return bool(_read_stored())
    except Exception:
        return False


def get_multi_model_enabled() -> bool:
    return get_multi_model_mode() != "off"


def invalidate_multi_model_cache() -> None:
    global _cache, _generation
    with _cache_lock:
        _cache = None
        _generation += 1


def set_multi_model_mode(value: Any) -> bool:
    if not isinstance(value, str) or value not in _VALID_MODES:
        raise ValueError("Keep multiple models loaded must be off, fit or always.")

    from storage.studio_db import upsert_app_settings

    previous = _read_mode()
    run_as(
        OWNER,
        upsert_app_settings,
        {MULTI_MODEL_MODE_SETTING_KEY: value, MULTI_MODEL_SETTING_KEY: value != "off"},
    )
    invalidate_multi_model_cache()
    return previous != value


def set_multi_model_enabled(value: Any) -> bool:
    """Legacy bool write: True keeps an existing When they fit or Always, False turns it off."""
    if not isinstance(value, bool):
        raise ValueError("Keep multiple models loaded must be true or false.")
    if not value:
        set_multi_model_mode("off")
    elif _read_mode() == "off":
        set_multi_model_mode("fit")
    return value
