# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Persisted opt-in controls for Helper LLM startup pre-cache."""

from __future__ import annotations

import os
from typing import Any

from utils.bool_settings import read_bool_setting, save_bool_setting

HELPER_PRECACHE_SETTING_KEY = "helper_model_preload_on_startup"
DEFAULT_HELPER_PRECACHE_ENABLED = False


def helper_model_disabled_by_env() -> bool:
    return os.environ.get("UNSLOTH_HELPER_MODEL_DISABLE", "").strip() in {"1", "true"}


def get_helper_precache_enabled() -> bool:
    """Missing or unreadable settings default to False, so startup makes no optional network calls."""
    return read_bool_setting(HELPER_PRECACHE_SETTING_KEY, DEFAULT_HELPER_PRECACHE_ENABLED)


def set_helper_precache_enabled(value: Any) -> bool:
    return save_bool_setting(
        HELPER_PRECACHE_SETTING_KEY, value, "Helper LLM startup pre-cache must be true or false."
    )


def should_preload_helper_on_startup() -> bool:
    """Needs the opt-in setting and no env disable; explicit AI Assist calls bypass this gate."""
    return get_helper_precache_enabled() and not helper_model_disabled_by_env()
