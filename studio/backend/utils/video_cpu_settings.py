# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU video applies only when no_accelerator is the sole blocker."""

from __future__ import annotations

import os
from typing import Any, Optional

from utils.account_context import OWNER, run_as
from utils.bool_settings import coerce_bool, read_bool_setting, save_bool_setting

VIDEO_CPU_SETTING_KEY = "developer_mode_video_cpu"
VIDEO_CPU_ENV = "UNSLOTH_VIDEO_ALLOW_CPU"
DEFAULT_VIDEO_CPU_ENABLED = False

# The Settings dialog warns below this host RAM.
VIDEO_CPU_MIN_RAM_GB = 32


def video_cpu_env_override() -> Optional[bool]:
    raw = os.environ.get(VIDEO_CPU_ENV, "")
    return coerce_bool(raw) if raw.strip() else None


def get_video_cpu_setting() -> bool:
    return run_as(OWNER, read_bool_setting, VIDEO_CPU_SETTING_KEY, DEFAULT_VIDEO_CPU_ENABLED)


def set_video_cpu_setting(value: Any) -> bool:
    """Only the owner-only settings route may call this."""
    return save_bool_setting(
        VIDEO_CPU_SETTING_KEY, value, "Developer mode CPU video must be true or false."
    )


def video_cpu_enabled() -> bool:
    forced = video_cpu_env_override()
    if forced is not None:
        return forced
    return get_video_cpu_setting()


def host_ram_bytes() -> Optional[int]:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001 -- fall back to sysconf
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:  # noqa: BLE001
        return None
