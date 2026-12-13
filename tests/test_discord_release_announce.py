# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Discord release embed keeps the intro and Highlights and stays inside Discord's limits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "discord_release_announce.py"
_spec = importlib.util.spec_from_file_location("discord_release_announce", SCRIPT)
announce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(announce)

NOTES = """Intro line with a [link](https://example.com).

![banner](https://example.com/b.png)
<!-- hidden -->

## Highlights

- **Fast** thing
- **New** thing

## Details

- Not shown
"""


def _release(**overrides):
    release = {
        "tag_name": "v0.1.931-beta",
        "name": "Qwen4 MTP Update",
        "body": NOTES,
        "html_url": "https://github.com/unslothai/unsloth/releases/tag/v0.1.931-beta",
        "prerelease": False,
        "published_at": "2026-12-08T13:39:45Z",
        "author": {
            "login": "danielhanchen",
            "html_url": "https://github.com/danielhanchen",
            "avatar_url": "a",
        },
    }
    release.update(overrides)
    return release


def test_embed_has_title_intro_highlights_and_link():
    payload = announce.build_payload(_release(), "unslothai/unsloth")
    assert payload["username"] == "GitHub"
    assert payload["allowed_mentions"] == {"parse": []}
    embed = payload["embeds"][0]
    assert embed["title"] == "v0.1.931-beta: Qwen4 MTP Update"
    desc = embed["description"]
    assert desc.startswith("Intro line with a [link](https://example.com).")
    assert "**Highlights**\n- **Fast** thing\n- **New** thing" in desc
    assert "Not shown" not in desc
    assert "banner" not in desc and "hidden" not in desc
    assert desc.endswith(
        "[Read the full release notes](https://github.com/unslothai/unsloth/releases/tag/v0.1.931-beta)"
    )
    assert embed["footer"]["text"] == "unslothai/unsloth | Release"


def test_prerelease_and_missing_name():
    embed = announce.build_payload(_release(name = "", prerelease = True), "o/r")["embeds"][0]
    assert embed["title"] == "v0.1.931-beta"
    assert embed["footer"]["text"] == "o/r | Pre-release"


def test_notes_without_intro_or_highlights_use_first_section():
    desc = announce.build_description(_release(body = "## What's new\n\n- one\n\n## Other\n\n- two"))
    assert desc.startswith("- one") and "two" not in desc


def test_empty_notes_still_link():
    assert announce.build_description(_release(body = None)).startswith(
        "[Read the full release notes]"
    )


def test_long_notes_stay_under_discord_limit():
    body = "Intro\n\n## Highlights\n\n" + "\n".join(f"- item {i} " + "x" * 80 for i in range(200))
    desc = announce.build_description(_release(body = body))
    assert len(desc) <= 4096
    assert "\n...\n\n[Read the full release notes]" in desc


def test_missing_webhook_fails(tmp_path, monkeypatch, capsys):
    path = tmp_path / "release.json"
    path.write_text(json.dumps(_release()))
    monkeypatch.delenv("DISCORD_RELEASES_WEBHOOK", raising = False)
    assert announce.main([str(path)]) == 1
    assert "DISCORD_RELEASES_WEBHOOK" in capsys.readouterr().err
