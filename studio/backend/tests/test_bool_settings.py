# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The settings that are one switch read the same words, keep their own default, and refuse the rest."""

from __future__ import annotations

import pytest

import storage.studio_db as db
from utils import (
    claude_agent_settings,
    current_date_prompt_settings,
    helper_precache_settings,
    preview_sharing_settings,
    video_cpu_settings,
)
from utils.account_context import OWNER, AccountContext, current_account, run_as

_SWITCHES = [
    (
        current_date_prompt_settings.CURRENT_DATE_PROMPT_SETTING_KEY,
        current_date_prompt_settings.get_current_date_prompt_enabled,
        current_date_prompt_settings.set_current_date_prompt_enabled,
        "Include current date in prompt must be true or false.",
        (True, True),
        False,
    ),
    (
        helper_precache_settings.HELPER_PRECACHE_SETTING_KEY,
        helper_precache_settings.get_helper_precache_enabled,
        helper_precache_settings.set_helper_precache_enabled,
        "Helper LLM startup pre-cache must be true or false.",
        (False, False),
        False,
    ),
    (
        preview_sharing_settings.PREVIEW_SHARING_SETTING_KEY,
        preview_sharing_settings.get_preview_sharing_enabled,
        preview_sharing_settings.set_preview_sharing_enabled,
        "Public preview sharing must be true or false.",
        (True, False),
        True,
    ),
    (
        claude_agent_settings.CLAUDE_AGENT_SETTING_KEY,
        claude_agent_settings.get_claude_agent_setting,
        claude_agent_settings.set_claude_agent_setting,
        "Developer mode Claude Agent must be true or false.",
        (False, False),
        True,
    ),
    (
        video_cpu_settings.VIDEO_CPU_SETTING_KEY,
        video_cpu_settings.get_video_cpu_setting,
        video_cpu_settings.set_video_cpu_setting,
        "Developer mode CPU video must be true or false.",
        (False, False),
        True,
    ),
]
_WORDS = [(True, True), (False, False)]
_WORDS += [(word, True) for word in ("1", "true", "yes", "on", " ON ", "True")]
_WORDS += [(word, False) for word in ("0", "false", "no", "off", "", "  ", "Off")]
_NOT_A_SWITCH = [None, 1, 0, 1.0, "enabled", "2", [], {}]


@pytest.mark.parametrize(
    "key, read, save, error, defaults, owner_store", _SWITCHES, ids = [row[0] for row in _SWITCHES]
)
def test_one_switch(monkeypatch, key, read, save, error, defaults, owner_store):
    missing, unreadable = defaults
    stored, readers = {}, set()

    def get_app_setting(name, default = None):
        readers.add(current_account().account_id)
        return stored.get(name, default)

    monkeypatch.setattr(db, "get_app_setting", get_app_setting)
    monkeypatch.setattr(db, "upsert_app_settings", stored.update)

    assert read() is missing
    for word, meaning in _WORDS:
        assert save(word) is meaning
        assert stored == {key: meaning}
        stored[key] = word
        assert read() is meaning
    for word in _NOT_A_SWITCH:
        with pytest.raises(ValueError) as refused:
            save(word)
        assert str(refused.value) == error
        stored[key] = word
        assert read() is missing

    readers.clear()
    run_as(AccountContext("someone", "someone"), read)
    assert readers == {OWNER.account_id if owner_store else "someone"}

    def broken(*_args):
        raise OSError("unreadable")

    monkeypatch.setattr(db, "get_app_setting", broken)
    assert read() is unreadable


@pytest.mark.parametrize(
    "variable, override",
    [
        (claude_agent_settings.CLAUDE_AGENT_ENV, claude_agent_settings.claude_agent_env_override),
        (video_cpu_settings.VIDEO_CPU_ENV, video_cpu_settings.video_cpu_env_override),
    ],
)
def test_the_environment_overrides_only_with_a_real_answer(monkeypatch, variable, override):
    monkeypatch.delenv(variable, raising = False)
    assert override() is None
    for raw, answer in [
        ("1", True),
        (" Yes ", True),
        ("off", False),
        ("0", False),
        ("", None),
        ("  ", None),
        ("maybe", None),
    ]:
        monkeypatch.setenv(variable, raw)
        assert override() is answer
