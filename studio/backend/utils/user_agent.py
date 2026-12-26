# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

from typing import NamedTuple, Optional

# Order matters: Chromium browsers also say Chrome and Safari, and iPhones also say Mac OS X.
_BROWSERS = (
    ("Edg", "Edge"),
    ("OPR/", "Opera"),
    ("SamsungBrowser/", "Samsung Internet"),
    ("Firefox/", "Firefox"),
    ("FxiOS/", "Firefox"),
    ("CriOS/", "Chrome"),
    ("Chrome/", "Chrome"),
    ("Safari/", "Safari"),
)
_SYSTEMS = (
    ("iPhone", "iPhone"),
    ("iPad", "iPad"),
    ("Android", "Android"),
    ("CrOS", "ChromeOS"),
    ("Windows", "Windows"),
    ("Mac OS X", "macOS"),
    ("Linux", "Linux"),
)


class Device(NamedTuple):
    browser: Optional[str]
    system: Optional[str]


def describe_user_agent(user_agent: Optional[str]) -> Device:
    text = user_agent or ""
    return Device(
        next((name for mark, name in _BROWSERS if mark in text), None),
        next((name for mark, name in _SYSTEMS if mark in text), None),
    )
