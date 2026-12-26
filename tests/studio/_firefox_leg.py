# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Firefox leg sees costs the Chromium and WebKit legs miss."""

from __future__ import annotations

import os

import _area_matrix as am
import _webkit_leg as wk

SURFACES = [
    "settings",
    "composer_menu",
    "tools_menu",
    "chat_options",
    "command_palette",
    "search_chats",
    "browser_pane",
    "type",
]

KNOWN_DEFAULT: dict = {}

FIREFOX = wk.Leg(
    name = "Firefox",
    browser = "firefox",
    env = "LONG_THREAD_FIREFOX",
    engines = {"firefox": {}},
    surfaces = SURFACES,
    known = wk.leg_known("LONG_THREAD_FIREFOX", KNOWN_DEFAULT),
    who = "Firefox",
    modes = ("default", am.GLASS),
    short = int(os.environ.get("LONG_THREAD_FIREFOX_SHORT", "1")),
    long = int(os.environ.get("LONG_THREAD_FIREFOX_LONG", "150")),
    reps = int(os.environ.get("LONG_THREAD_FIREFOX_REPS", "3")),
    ratio = float(os.environ.get("LONG_THREAD_FIREFOX_RATIO", "2.5")),
    floor_ms = float(os.environ.get("LONG_THREAD_FIREFOX_FLOOR_MS", "200")),
    frame_ms = float(os.environ.get("LONG_THREAD_FIREFOX_FRAME_MS", "250")),
    frame_growth = float(os.environ.get("LONG_THREAD_FIREFOX_FRAME_GROWTH", "2.5")),
)


def judge(result: dict, known: dict | None = None) -> list[dict]:
    return wk.judge(result, known = known, leg = FIREFOX)


def measure(dist, **kwargs) -> dict:
    return wk.measure(dist, leg = FIREFOX, **kwargs)


def run(dist, log = print):
    return wk.run(dist, log = log, leg = FIREFOX)


def main() -> int:
    return wk.main(FIREFOX)


if __name__ == "__main__":
    raise SystemExit(main())
