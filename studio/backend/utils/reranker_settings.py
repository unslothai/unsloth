# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Persisted opt-in for reranking document search results (Settings > Documents & RAG)."""

from __future__ import annotations

import threading
import time

RERANKER_SETTING_KEY = "rag_reranker_enabled"

_CACHE_TTL_S = 2.0
# One reranker per process, so the switch is installation-wide: read from the owner's store whoever is asking.
_cached: list = []  # [(monotonic time, value)]
# A read that overlapped a write must not cache the pre-write value.
_generation = 0
_lock = threading.Lock()


def get_reranker_enabled() -> bool:
    """Whether the owner turned reranking on; off when unset or unreadable."""
    now = time.monotonic()
    with _lock:
        if _cached and now - _cached[0][0] < _CACHE_TTL_S:
            return _cached[0][1]
        gen = _generation
    from utils.account_context import OWNER, bind_account, reset_account

    token = bind_account(OWNER)
    try:
        from storage.studio_db import get_app_setting
        value = get_app_setting(RERANKER_SETTING_KEY, None)
    except Exception:  # noqa: BLE001 - store unavailable: search keeps its own order
        value = None
    finally:
        reset_account(token)
    enabled = value is True
    with _lock:
        if _generation == gen:
            _cached[:] = [(now, enabled)]
    return enabled


def forget_cached_reranker_enabled() -> None:
    global _generation
    with _lock:
        _cached.clear()
        _generation += 1


def set_reranker_enabled(enabled: bool) -> None:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, bind_account, reset_account

    token = bind_account(OWNER)
    try:
        upsert_app_settings({RERANKER_SETTING_KEY: bool(enabled)}, read_back = False)
    finally:
        reset_account(token)
        forget_cached_reranker_enabled()
