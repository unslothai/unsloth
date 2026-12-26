# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import time
from typing import Any

from utils.bool_settings import coerce_bool as _coerce_bool

MANAGED_PRIVATE_PROVIDER_URLS_SETTING_KEY = "managed_private_provider_urls_allowed"
DEFAULT_MANAGED_PRIVATE_PROVIDER_URLS_ALLOWED = False

# Blocks private addresses even for the owner; outranks the stored preference.
BLOCK_PRIVATE_ENV = "UNSLOTH_STUDIO_BLOCK_PRIVATE_PROVIDER_URLS"

_CACHE_TTL_SECONDS = 1.0
_cache_lock = threading.Lock()
_cached: tuple[float, bool] | None = None
# Bumped by writes so an older read cannot keep private egress allowed.
_generation = 0


def _remembered() -> bool | None:
    with _cache_lock:
        if _cached is not None and _cached[0] > time.monotonic():
            return _cached[1]
    return None


def _remember(value: bool, generation: int) -> None:
    global _cached
    with _cache_lock:
        if generation != _generation:
            return
        _cached = (time.monotonic() + _CACHE_TTL_SECONDS, value)


def forget_cached_setting() -> None:
    global _cached, _generation
    with _cache_lock:
        _cached = None
        _generation += 1


def private_urls_locked_by_environment() -> bool:
    return os.environ.get(BLOCK_PRIVATE_ENV) == "1"


# An unreadable setting fails closed, so managed accounts cannot widen their reach.
def get_managed_private_provider_urls_allowed() -> bool:
    if private_urls_locked_by_environment():
        return False
    held = _remembered()
    if held is not None:
        return held
    with _cache_lock:
        generation = _generation
    try:
        from storage.studio_db import get_app_setting
        from utils.account_context import OWNER, run_as
        stored = run_as(OWNER, get_app_setting, MANAGED_PRIVATE_PROVIDER_URLS_SETTING_KEY, None)
    except Exception:  # noqa: BLE001 - an unreadable settings DB keeps the stricter answer
        return False
    parsed = _coerce_bool(stored)
    allowed = parsed if parsed is not None else DEFAULT_MANAGED_PRIVATE_PROVIDER_URLS_ALLOWED
    _remember(allowed, generation)
    return allowed


def set_managed_private_provider_urls_allowed(value: Any) -> bool:
    parsed = _coerce_bool(value)
    if parsed is None:
        raise ValueError("The managed-account private provider URL setting must be true or false.")

    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    run_as(OWNER, upsert_app_settings, {MANAGED_PRIVATE_PROVIDER_URLS_SETTING_KEY: parsed})
    # The write may not have landed.
    forget_cached_setting()
    return parsed
