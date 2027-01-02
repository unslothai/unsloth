# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

import routes.settings as settings_route
import storage.studio_db as db
from core.inference import llama_keepwarm as kw
from utils import openai_auto_switch_settings as settings


@pytest.fixture
def store(monkeypatch):
    stored = {settings.OPENAI_AUTO_SWITCH_SETTING_KEY: True}
    writes: list[dict] = []

    def _upsert(updates):
        writes.append(dict(updates))
        stored.update(updates)

    monkeypatch.setattr(db, "upsert_app_settings", _upsert)
    monkeypatch.setattr(settings, "_cached_setting", lambda k, d = None, *a: stored.get(k, d))
    monkeypatch.setattr(kw, "_kv_resume", None)
    return stored, writes


def test_a_save_without_enabled_keeps_the_stored_switch(store):
    stored, writes = store
    payload = settings_route.OpenAIAutoSwitchPayload(media_auto_unload_idle_seconds = 300)
    assert payload.enabled is None
    resp = settings_route.update_openai_auto_switch(payload, "tester")
    assert resp.enabled is True
    assert resp.media_auto_unload_idle_seconds == 300
    assert stored[settings.OPENAI_AUTO_SWITCH_SETTING_KEY] is True
    assert writes == [{settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY: 300}]


def test_the_setter_treats_a_missing_enabled_as_untouched(store):
    stored, writes = store
    assert settings.set_openai_auto_switch(None, None)[0] is True
    assert writes == [{}]  # upsert_app_settings({}) is a no-op on the real store
    assert settings.set_openai_auto_switch(False, None)[0] is False
    assert writes[-1] == {settings.OPENAI_AUTO_SWITCH_SETTING_KEY: False}
    with pytest.raises(ValueError) as exc:
        settings.set_openai_auto_switch("garbage", None)
    assert str(exc.value).startswith("OpenAI auto-switch must be")


@pytest.mark.parametrize(
    "origin, keep_kv, configured, kept",
    [
        ("swap", True, False, True),
        ("swap", False, False, False),
        ("idle", True, False, False),
        (None, True, False, False),  # an untagged (older) stash counts as idle
        ("idle", True, True, True),
    ],
)
def test_the_purge_rule_follows_the_stash_origin(
    store, monkeypatch, tmp_path, origin, keep_kv, configured, kept
):
    saved = tmp_path / "resume-x-slot0.bin"
    saved.write_bytes(b"kv")
    stash = {
        "identity": ("m", None, "m"),
        "dir": str(tmp_path),
        "slots": [{"filename": saved.name}],
    }
    if origin:
        stash["origin"] = origin
    kw._kv_resume = stash
    monkeypatch.setattr(
        settings_route,
        "set_openai_auto_switch",
        lambda *a: (True, 0, keep_kv, False, False, 300, False),
    )
    monkeypatch.setattr(settings_route, "idle_unload_is_configured", lambda: configured)
    payload = settings_route.OpenAIAutoSwitchPayload(media_auto_unload_idle_seconds = 300)
    settings_route.update_openai_auto_switch(payload, "tester")
    assert (kw._kv_resume is stash) is kept
    assert saved.exists() is kept


def test_purge_with_an_origin_leaves_another_origin_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(kw, "_kv_resume", {"origin": "swap", "dir": str(tmp_path), "slots": []})
    monkeypatch.setattr(kw, "_unload_kv", [{"origin": "idle"}, {"kept": None}])
    kw.purge_kv_resume(origin = "idle")
    assert kw._unload_kv == [{"kept": None}]
    assert kw._kv_resume is not None
    kw.purge_kv_resume(origin = "swap")
    assert kw._kv_resume is None


_KEYS_AS_RETURNED = [
    ("enabled", settings.OPENAI_AUTO_SWITCH_SETTING_KEY, "on", True),
    ("idle_seconds", settings.AUTO_UNLOAD_IDLE_SETTING_KEY, "90", 90),
    ("keep_kv", settings.AUTO_UNLOAD_KEEP_KV_SETTING_KEY, "no", False),
    ("auto_download", settings.OPENAI_AUTO_DOWNLOAD_SETTING_KEY, True, True),
    ("api_only", settings.AUTO_UNLOAD_API_ONLY_SETTING_KEY, "yes", True),
    ("media_idle_seconds", settings.MEDIA_AUTO_UNLOAD_IDLE_SETTING_KEY, 60, 60),
    ("media_auto_switch", settings.MEDIA_AUTO_SWITCH_SETTING_KEY, "1", True),
]


def test_every_setting_saves_under_its_key_in_one_write(store, monkeypatch):
    stored, writes = store
    dropped = []
    monkeypatch.setattr(settings, "_invalidate", dropped.append)
    sent = {name: value for name, _key, value, _saved in _KEYS_AS_RETURNED}
    saved = {key: value for _name, key, _value, value in _KEYS_AS_RETURNED}
    assert settings.set_openai_auto_switch(**sent) == tuple(saved.values())
    written = {**saved, settings.AUTO_UNLOAD_STANDALONE_SETTING_KEY: True}
    assert writes == [written]
    assert sorted(dropped) == sorted(written)


@pytest.mark.parametrize("position", range(len(_KEYS_AS_RETURNED)))
def test_one_setting_alone_leaves_the_others(store, monkeypatch, position):
    stored, writes = store
    dropped = []
    monkeypatch.setattr(settings, "_invalidate", dropped.append)
    before = settings.set_openai_auto_switch(None, None)
    assert writes == [{}] and dropped == []
    name, key, value, saved = _KEYS_AS_RETURNED[position]
    after = settings.set_openai_auto_switch(**{"enabled": None, "idle_seconds": None, name: value})
    assert after == before[:position] + (saved,) + before[position + 1 :]
    written = {key: saved}
    if name == "idle_seconds":
        written[settings.AUTO_UNLOAD_STANDALONE_SETTING_KEY] = True
    assert writes == [{}, written] and dropped == list(written)


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("enabled", "x", "OpenAI auto-switch must be true or false."),
        ("idle_seconds", "x", "Auto-unload idle seconds must be a non-negative integer."),
        ("idle_seconds", 59, "Auto-unload idle seconds must be 0 (off) or at least 60."),
        (
            "media_idle_seconds",
            "x",
            "Media auto-unload idle seconds must be a non-negative integer.",
        ),
        (
            "media_idle_seconds",
            1,
            "Media auto-unload idle seconds must be 0 (off) or at least 60.",
        ),
        ("keep_kv", "x", "Keep KV on idle unload must be true or false."),
        ("auto_download", "x", "Auto-download missing models must be true or false."),
        ("api_only", "x", "Auto-unload API-loaded only must be true or false."),
        ("media_auto_switch", "x", "Media auto-switch must be true or false."),
    ],
)
def test_one_refused_value_saves_nothing(store, name, value, message):
    _stored, writes = store
    sent = {"enabled": True, "idle_seconds": 90, "keep_kv": True, name: value}
    with pytest.raises(ValueError) as refused:
        settings.set_openai_auto_switch(**sent)
    assert str(refused.value) == message
    assert writes == []
