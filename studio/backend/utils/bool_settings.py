# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read and save the on / off rows of ``app_settings``."""

from __future__ import annotations

from typing import Any


def coerce_bool(value: Any) -> bool | None:
    """The switch a stored or sent value means, or None when it is not one."""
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
    """The current account's saved switch; ``default`` when it is missing, damaged or unreadable."""
    try:
        from storage.studio_db import get_app_setting
        parsed = coerce_bool(get_app_setting(key, None))
    except Exception:
        return default
    return default if parsed is None else parsed


def save_bool_setting(key: str, value: Any, error: str) -> bool:
    """Save a switch for the current account; ``error`` is the ValueError text for anything else."""
    parsed = coerce_bool(value)
    if parsed is None:
        raise ValueError(error)

    from storage.studio_db import upsert_app_settings

    upsert_app_settings({key: parsed})
    return parsed
