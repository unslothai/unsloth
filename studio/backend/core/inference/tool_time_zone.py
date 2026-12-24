# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The time zone Python and Terminal run in: the browser's or the scheduled task's, else the server's TZ."""

from __future__ import annotations

import functools
import os
import sys
import zoneinfo
from contextvars import ContextVar
from typing import Any

from utils.current_date_prompt_settings import CURRENT_DATE_TIMEZONE_HEADER

_REQUESTED: ContextVar = ContextVar("unsloth_tool_time_zone", default = None)

# In a request's scope: the zone was chosen, as a scheduled task's is, so UTC means UTC.
CHOSEN_ZONE_SCOPE_KEY = "unsloth_chosen_time_zone"

# Firefox hides the user's zone behind these: never better than the server's own.
_HIDDEN = frozenset({"UTC", "GMT", "Etc/UTC", "Etc/GMT", "Atlantic/Reykjavik"})
_SYSTEM_ZONES = "/usr/share/zoneinfo"


def set_requested_zone(request: Any) -> None:
    headers = getattr(request, "headers", None)
    zone = headers.get(CURRENT_DATE_TIMEZONE_HEADER) if headers is not None else None
    chosen = (getattr(request, "scope", None) or {}).get(CHOSEN_ZONE_SCOPE_KEY)
    _REQUESTED.set(None if zone in _HIDDEN and not chosen else zone)


@functools.lru_cache(maxsize = 1)
def _iana_zones() -> frozenset[str]:
    return frozenset(zoneinfo.available_timezones())


def _packaged_zones() -> str | None:
    try:
        import tzdata
    except ImportError:
        return None
    return os.path.join(os.path.dirname(tzdata.__file__), "zoneinfo")


def time_zone_env() -> dict[str, str]:
    # The Windows C runtime reads "America/Los_Angeles" as UTC.
    if sys.platform == "win32":
        return {}
    zone = _REQUESTED.get()
    if zone not in _iana_zones():
        zone = os.environ.get("TZ")
    if not zone:
        return {}
    if zone not in _iana_zones():
        return {"TZ": zone}
    # libc reads a name it has no data for as UTC, and an inherited TZDIR may lack this one.
    known = os.path.isfile(os.path.join(_SYSTEM_ZONES, zone))
    data = _SYSTEM_ZONES if known else _packaged_zones()
    return {"TZ": zone, "TZDIR": data} if data else {}
