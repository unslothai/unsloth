# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-GPU fraction a load may claim; stored beats environment beats default."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Optional

from utils.account_context import OWNER, run_as

VRAM_BUDGET_SETTING_KEY = "vram_budget_fraction"

VRAM_FRACTION_ENV_VAR = "UNSLOTH_VRAM_FRACTION"

# Mirrored as percent in per-model-config.ts (pinned in vram-budget.test.ts); at 0, GGUF loads run on CPU.
VRAM_FRACTION_MIN = 0.10
VRAM_FRACTION_MAX = 1.00
VRAM_FRACTION_DEFAULT = 0.97

# The slider steps in tenths of a percent, so 0.975 is legal.
VRAM_FRACTION_DECIMALS = 3

_CACHE_TTL_S = 2.0
_cache_lock = threading.Lock()
_cache: dict[tuple[str, str], tuple[float, Any]] = {}
# Bumped on write so an earlier read does not cache a stale value.
_generation: dict[tuple[str, str], int] = {}

_MAX_REREADS = 3


def _cached_setting(key: str) -> Any:
    cache_key = (OWNER.account_id, key)
    for _attempt in range(_MAX_REREADS):
        with _cache_lock:
            hit = _cache.get(cache_key)
            if hit is not None and time.monotonic() - hit[0] < _CACHE_TTL_S:
                return hit[1]
            generation = _generation.get(cache_key, 0)
        try:
            from storage.studio_db import get_app_setting
            stored = run_as(OWNER, get_app_setting, key, None)
        except Exception:
            return None
        with _cache_lock:
            if _generation.get(cache_key, 0) == generation:
                _cache[cache_key] = (time.monotonic(), stored)
                return stored
    return stored


def _invalidate(key: str) -> None:
    cache_key = (OWNER.account_id, key)
    with _cache_lock:
        _cache.pop(cache_key, None)
        _generation[cache_key] = _generation.get(cache_key, 0) + 1


def coerce_fraction(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        return None
    # The two-sided comparison also rejects NaN.
    if not VRAM_FRACTION_MIN <= fraction <= VRAM_FRACTION_MAX:
        return None
    return round(fraction, VRAM_FRACTION_DECIMALS)


def _env_fraction() -> Optional[float]:
    return coerce_fraction(os.environ.get(VRAM_FRACTION_ENV_VAR))


def get_vram_budget_fraction() -> float:
    stored = coerce_fraction(_cached_setting(VRAM_BUDGET_SETTING_KEY))
    if stored is not None:
        return stored
    from_env = _env_fraction()
    if from_env is not None:
        return from_env
    return VRAM_FRACTION_DEFAULT


def get_vram_budget_state() -> tuple[float, bool]:
    stored = coerce_fraction(_cached_setting(VRAM_BUDGET_SETTING_KEY))
    if stored is not None:
        return stored, True
    return get_vram_budget_fraction(), False


def set_vram_budget_fraction(fraction: Any = None) -> float:
    if fraction is None:
        from storage.studio_db import upsert_app_settings

        upsert_app_settings({VRAM_BUDGET_SETTING_KEY: None})
        _invalidate(VRAM_BUDGET_SETTING_KEY)
        return get_vram_budget_fraction()

    parsed = coerce_fraction(fraction)
    if parsed is None:
        raise ValueError(
            f"VRAM budget must be a number between {VRAM_FRACTION_MIN} and {VRAM_FRACTION_MAX}."
        )

    from storage.studio_db import upsert_app_settings

    upsert_app_settings({VRAM_BUDGET_SETTING_KEY: parsed})
    _invalidate(VRAM_BUDGET_SETTING_KEY)
    return get_vram_budget_fraction()
