# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A present env var wins over the saved MXC switch."""

from __future__ import annotations

from contextlib import closing
import json
import os
import sys
import threading
import time
from typing import Any

from utils.bool_settings import coerce_bool as _coerce_bool

DACL_SETTING_KEY = "mxc_allow_dacl_fallback"
GRANTS_SETTING_KEY = "mxc_persistent_read_grants"
DEFAULT_DACL_FALLBACK = False
DEFAULT_PERSISTENT_GRANTS = True

# The TTL only bounds staleness from another process's writes.
_CACHE_TTL_SECONDS = 1.0
_cache_lock = threading.Lock()
_cached: tuple[float, dict[str, Any]] | None = None
# A read started before a write must not publish what it saw.
_generation = 0


def forget_cached_setting() -> None:
    global _cached, _generation
    with _cache_lock:
        _cached = None
        _generation += 1


def _read_only(keys: list[str]) -> dict[str, Any]:
    """Never creates or migrates studio.db."""
    from storage import sqlite_gate
    from utils.account_context import OWNER, run_as
    from utils.paths.storage_roots import studio_db_path

    path = run_as(OWNER, studio_db_path)
    if not path.exists():
        return {}
    with closing(sqlite_gate.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)) as conn:
        rows = conn.execute(
            "SELECT key, value_json FROM app_settings WHERE key IN (?, ?)", keys
        ).fetchall()
    return {key: json.loads(value) for key, value in rows}


def _stored() -> dict[str, Any] | None:
    global _cached
    with _cache_lock:
        if _cached is not None and _cached[0] > time.monotonic():
            return _cached[1]
        generation = _generation
    keys = [DACL_SETTING_KEY, GRANTS_SETTING_KEY]
    try:
        if "storage.studio_db" not in sys.modules:
            stored = _read_only(keys)
        else:
            from storage.studio_db import get_app_settings
            from utils.account_context import OWNER, run_as

            # The owner's store, not the caller's.
            stored = run_as(OWNER, get_app_settings, keys)
    except Exception:  # noqa: BLE001 - an unreadable store falls back to the shipped defaults
        return None
    with _cache_lock:
        if generation == _generation:
            _cached = (time.monotonic() + _CACHE_TTL_SECONDS, stored)
    return stored


def _setting(key: str, default: bool) -> bool:
    stored = _stored()
    parsed = _coerce_bool(stored.get(key)) if stored is not None else None
    return default if parsed is None else parsed


def dacl_fallback_setting() -> bool:
    return _setting(DACL_SETTING_KEY, DEFAULT_DACL_FALLBACK)


def persistent_grants_setting() -> bool:
    return _setting(GRANTS_SETTING_KEY, DEFAULT_PERSISTENT_GRANTS)


def _write(key: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError("MXC isolation settings must be true or false.")
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    run_as(OWNER, upsert_app_settings, {key: value})
    forget_cached_setting()


def set_dacl_fallback_setting(value: bool) -> None:
    _write(DACL_SETTING_KEY, value)


def set_persistent_grants_setting(value: bool) -> None:
    _write(GRANTS_SETTING_KEY, value)


def locked_by_environment(name: str) -> bool:
    return name in os.environ
