# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# Created undecorated, not set_decorations(false) later: tao forces Wayland CSD only at creation (KWin keeps
# its frame otherwise), and on Windows a frame change after the saved size is restored grows it per launch (#24247).

import json
from pathlib import Path


TAURI = Path(__file__).resolve().parents[2] / "studio/src-tauri"


def _config(name: str) -> dict:
    return json.loads((TAURI / name).read_text(encoding = "utf-8"))


def _base_main_window() -> dict:
    windows = _config("tauri.conf.json")["app"]["windows"]
    return next(window for window in windows if window["label"] == "main")


def test_shared_main_window_stays_decorated_for_macos() -> None:
    assert _base_main_window()["decorations"] is True


def test_macos_does_not_override_the_window_list() -> None:
    assert "windows" not in _config("tauri.macos.conf.json").get("app", {})


def test_linux_and_windows_main_window_match_shared_one_except_decorations() -> None:
    # RFC 7396 merge replaces arrays wholesale, so Linux and Windows restate the whole entry.
    expected = [{**_base_main_window(), "decorations": False}]
    for platform in ("linux", "windows"):
        assert _config(f"tauri.{platform}.conf.json")["app"]["windows"] == expected, platform
