# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from core.external_import import title_from


def test_title_from_matches_the_frontend_fallback_title():
    assert title_from("first\nsecond", "Claude session") == "first"
    assert title_from("\n\nHello from line 2", "Claude session") == "Claude session"
    assert title_from("hello   world", "Claude session") == "hello world"
    assert title_from("  spaced   out  ", "Claude session") == "spaced out"
    assert title_from("   ", "Claude session") == "Claude session"


def test_title_from_caps_utf16_units_without_splitting_an_emoji():
    emoji_title = title_from("😀" * 61, "Claude session")
    assert emoji_title == "😀" * 59 + "…"
    assert len(emoji_title.encode("utf-16-le")) // 2 == 119

    cut = title_from("x" * 119 + "😀", "Claude session")
    assert cut == "x" * 119 + "…"
    assert "\ud83d" not in cut
