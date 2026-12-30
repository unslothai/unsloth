# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An idle server imports the image libraries only on an install that loads images or video."""

from __future__ import annotations

import os
import sys
import threading
import time
import types

import pytest

from core.inference import diffusion_gc_settle, page_read_ahead
from storage import studio_db
from utils import host_memory, ml_warmup_settings, torch_warmup

DAY = 86400


@pytest.fixture
def idle(monkeypatch, tmp_path):
    for name in (
        torch_warmup.IDLE_MEDIA_WARM_ENV_VAR,
        torch_warmup.DISABLE_ENV_VAR,
        torch_warmup.DIFFUSERS_PREWARM_DISABLE_ENV_VAR,
        torch_warmup.MEDIA_PAGE_WARM_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising = False)
    for name, value in (
        ("_diffusers_prewarmed", False),
        ("_media_import_claimed", False),
        ("_media_page_warm_thread", None),
        ("_media_load_started", False),
        ("_media_page_opened", False),
        ("_media_idle_warmed", False),
        ("_media_idle_thread", None),
        ("_IDLE_MEDIA_QUIET_S", 0.3),
        ("_media_stack_installed", lambda: True),
        ("_a_local_model_would_load_through_diffusers", lambda: True),
        ("join_background_warm", lambda timeout = None: True),
    ):
        monkeypatch.setattr(torch_warmup, name, value)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    monkeypatch.setattr(page_read_ahead, "enabled", lambda: True)
    monkeypatch.setattr(page_read_ahead, "low_priority_until_needed", lambda: lambda: None)
    monkeypatch.setattr(page_read_ahead, "_busy", lambda: "")
    monkeypatch.setattr(
        page_read_ahead, "_record_path", lambda kind, account: tmp_path / f"{kind}-{account}.json"
    )
    settings: dict = {}
    monkeypatch.setattr(
        studio_db, "get_app_setting", lambda key, default = None: settings.get(key, default)
    )
    calls: list = []

    def gate(reason, log = None):
        calls.append("dynamo")
        return True

    def prewarm(*, warm_quantization = True, load_waits = False):
        calls.append(("diffusers", warm_quantization))
        torch_warmup._diffusers_prewarmed = True
        return True

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", gate)
    monkeypatch.setattr(torch_warmup, "prewarm_diffusers_if_image_models_exist", prewarm)

    def loaded(days_ago, name = "images-a.json"):
        record = tmp_path / name
        record.write_text("{}")
        os.utime(record, (time.time() - days_ago * DAY,) * 2)

    return types.SimpleNamespace(calls = calls, settings = settings, loaded = loaded)


def _run(stop = lambda: False):
    return torch_warmup.warm_media_imports_while_idle(stop)


@pytest.mark.parametrize("name", ["images-a.json", "video-b.json"])
def test_a_recent_load_of_any_account_imports_without_touching_the_card(idle, name):
    idle.loaded(13, name)
    assert _run() is True
    assert idle.calls == ["dynamo", ("diffusers", False)]


@pytest.mark.parametrize("days_ago", [None, 15])
def test_people_who_only_chat_pay_nothing(idle, days_ago):
    if days_ago is not None:
        idle.loaded(days_ago)
    began = time.monotonic()
    assert _run() is False
    assert idle.calls == [] and torch_warmup._media_page_warm_thread is None
    assert time.monotonic() - began < 0.25  # not even the wait


@pytest.mark.parametrize("chosen", [[], ["hardware"], ["media"]])
def test_a_saved_setting_wins(idle, chosen):
    idle.loaded(0)
    idle.settings[ml_warmup_settings.ML_WARMUP_FEATURES_SETTING_KEY] = chosen
    assert _run() is False and idle.calls == []


def test_only_its_own_switch_stops_it(idle, monkeypatch):
    idle.loaded(0)
    monkeypatch.setattr(studio_db, "upsert_app_settings", idle.settings.update)
    ml_warmup_settings.set_ml_warmup_features(["datasets"], keep_media_automatic = True)
    assert _run() is True
    torch_warmup._diffusers_prewarmed = torch_warmup._media_idle_warmed = False
    idle.calls.clear()
    ml_warmup_settings.set_ml_warmup_features(["datasets"])
    assert _run() is False and idle.calls == []


@pytest.mark.parametrize("env", ["IDLE_MEDIA_WARM_ENV_VAR", "DISABLE_ENV_VAR"])
def test_the_switches_turn_it_off(idle, monkeypatch, env):
    idle.loaded(0)
    monkeypatch.setenv(getattr(torch_warmup, env), "0" if env.startswith("IDLE") else "1")
    assert _run() is False and idle.calls == []


def test_without_pytorch_or_with_little_ram_nothing_happens(idle, monkeypatch):
    idle.loaded(0)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 4000)
    monkeypatch.setattr(torch_warmup, "_IDLE_MEDIA_TRIES", 1)
    assert _run() is False and idle.calls == []
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32768)
    monkeypatch.setattr(torch_warmup, "_media_stack_installed", lambda: False)
    assert _run() is False and idle.calls == []


def test_it_waits_until_the_requests_are_done(idle, monkeypatch):
    idle.loaded(0)
    until = time.monotonic() + 0.8
    monkeypatch.setattr(
        diffusion_gc_settle, "work_in_flight", lambda: int(time.monotonic() < until)
    )
    assert _run() is True
    assert time.monotonic() >= until + 0.25


def test_a_request_between_two_imports_goes_first(idle, monkeypatch):
    idle.loaded(0)
    busy = [0]
    monkeypatch.setattr(diffusion_gc_settle, "work_in_flight", lambda: busy[0])
    gate = torch_warmup.gate_torch_stack_import

    def a_chat_message_comes(reason, log = None):
        if not idle.calls:
            busy[0] = 1
            threading.Timer(
                0.6, lambda: (idle.calls.append("answered"), busy.__setitem__(0, 0))
            ).start()
        return gate(reason, log)

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", a_chat_message_comes)
    assert _run() is True
    assert idle.calls == ["dynamo", "answered", "dynamo", ("diffusers", False)]


@pytest.mark.parametrize("who", ["a request", "a load", "the page", "nobody"])
def test_a_request_that_waits_for_the_import_gives_it_its_priority_back(idle, monkeypatch, who):
    idle.loaded(0)
    monkeypatch.setattr(
        diffusion_gc_settle, "work_in_flight", lambda: int(who == "a request" and began[0])
    )
    began = [False]
    seen = {}
    monkeypatch.setattr(
        page_read_ahead,
        "low_priority_until_needed",
        lambda: lambda: seen.setdefault("during the import", "ended" not in seen),
    )

    def import_that_a_load_waits_for(reason, log = None):
        began[0] = True
        if who == "a load":
            torch_warmup._media_load_started = True
        if who == "the page":
            torch_warmup._media_page_opened = True
        time.sleep(0.4)
        seen["ended"] = True
        return False

    monkeypatch.setattr(torch_warmup, "_IDLE_MEDIA_TRIES", 1)
    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", import_that_a_load_waits_for)
    _run()
    assert seen == (
        {"ended": True} if who == "nobody" else {"during the import": True, "ended": True}
    )


@pytest.mark.parametrize("what", ["_media_load_started", "_media_page_opened"])
def test_a_load_or_an_opened_page_takes_over(idle, monkeypatch, what):
    idle.loaded(0)
    monkeypatch.setattr(torch_warmup, what, True)
    assert _run() is False and idle.calls == []


def test_the_end_of_the_server_ends_the_wait(idle):
    idle.loaded(0)
    assert _run(lambda: True) is False and idle.calls == []


def test_an_opened_page_still_does_its_card_checks_after_an_idle_import(idle, monkeypatch):
    from core.inference import page_checks_ahead

    idle.loaded(0)
    assert _run() is True
    monkeypatch.setattr(
        page_checks_ahead, "start_checks", lambda *_a: idle.calls.append("card checks")
    )
    assert torch_warmup.warm_media_imports_on_page_open() is True
    torch_warmup._media_page_warm_thread.join(30)
    assert "card checks" in idle.calls


def test_a_page_opened_during_an_idle_import_still_does_its_card_checks_once(idle, monkeypatch):
    from core.inference import diffusion_rocm_miopen_db, page_checks_ahead

    idle.loaded(0)
    importing, go_on = threading.Event(), threading.Event()
    gate = torch_warmup.gate_torch_stack_import

    def slow_import(reason, log = None):
        if reason == "idle media":
            importing.set()
            assert go_on.wait(30)
        return gate(reason, log)

    monkeypatch.setattr(torch_warmup, "gate_torch_stack_import", slow_import)
    monkeypatch.setattr(
        page_checks_ahead, "start_checks", lambda *_a: idle.calls.append("card checks")
    )
    monkeypatch.setattr(diffusion_rocm_miopen_db, "warm_ahead", lambda **_k: None)
    monkeypatch.setattr(page_read_ahead, "last_speed_off", lambda: False)
    worker = threading.Thread(target = _run)
    worker.start()
    assert importing.wait(30)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    page = torch_warmup._media_page_warm_thread
    assert torch_warmup.warm_media_imports_on_page_open() is False
    assert "card checks" not in idle.calls  # never two importers
    go_on.set()
    worker.join(30)
    page.join(30)
    assert idle.calls == ["dynamo", "dynamo", "card checks", ("diffusers", False)]
    assert torch_warmup.warm_media_imports_on_page_open() is False


def test_the_page_does_its_card_checks_once_after_an_idle_import(idle, monkeypatch):
    from core.inference import page_checks_ahead

    idle.loaded(0)
    assert _run() is True
    monkeypatch.setattr(page_checks_ahead, "start_checks", lambda *_a: None)
    assert torch_warmup.warm_media_imports_on_page_open() is True
    torch_warmup._media_page_warm_thread.join(30)
    assert torch_warmup.warm_media_imports_on_page_open() is False


def test_the_priority_of_a_finished_import_is_not_touched(idle, monkeypatch):
    idle.loaded(0)
    undone = []
    monkeypatch.setattr(
        page_read_ahead, "low_priority_until_needed", lambda: lambda: undone.append(1)
    )
    assert _run() is True
    torch_warmup._raise_idle_warm_priority()
    assert undone == []


def test_switched_off_during_the_wait_nothing_is_imported(idle, monkeypatch):
    idle.loaded(0)
    monkeypatch.setattr(studio_db, "upsert_app_settings", idle.settings.update)
    done = []

    def stop():
        if not done:
            done.append(ml_warmup_settings.set_ml_warmup_features([]))
        return False

    assert _run(stop) is False and idle.calls == []
