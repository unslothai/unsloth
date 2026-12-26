# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any


def coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off", ""}:
            return False
    return None


def read_bool_setting(key: str, default: bool) -> bool:
    try:
        from storage.studio_db import get_app_setting
        parsed = coerce_bool(get_app_setting(key, None))
    except Exception:
        return default
    return default if parsed is None else parsed


def save_bool_setting(key: str, value: Any, error: str) -> bool:
    parsed = coerce_bool(value)
    if parsed is None:
        raise ValueError(error)

    from storage.studio_db import upsert_app_settings

    upsert_app_settings({key: parsed})
    return parsed
