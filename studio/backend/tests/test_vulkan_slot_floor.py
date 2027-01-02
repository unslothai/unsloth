# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A short all-GPU fit must compete with a complete launch, not an estimate."""

import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import _launch_plan_harness as H
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core.inference.llama_cpp as lc  # noqa: E402


SWITCH = "UNSLOTH_VULKAN_SLOT_FLOOR"
AUTO = lc.GgufLoadIntent(
    model_identifier = "Inkling-2-Mini",
    n_ctx = 0,
    n_parallel = 4,
    n_parallel_from_default = True,
)


def _own(ctx = 14848, slots = 4):
    argv = f"-c {ctx} --parallel {slots} -ctk q8_0 -ctv q8_0 --spec-type ngram-mod"
    return lc._LaunchFacts.read(argv.split(), {}, True)


@pytest.fixture(autouse = True)
def _switch(monkeypatch):
    for name in [SWITCH, *filter(lc._plans_a_launch, os.environ)]:
        monkeypatch.delenv(name, raising = False)
    lc._vulkan_slot_floor_enabled.cache_clear()
    yield
    lc._vulkan_slot_floor_enabled.cache_clear()


def test_switch_once(monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert not lc._vulkan_slot_floor_enabled()
    monkeypatch.setenv(SWITCH, "1")
    assert not lc._vulkan_slot_floor_enabled()


def test_resident_only():
    own = _own()
    for same in (
        own._replace(ctx = 32768),
        own._replace(ctx = 0),
        own._replace(resident = False),
        own._replace(kv_types = ("f16", "f16")),
    ):
        assert not lc._vulkan_slot_tries(same, 4)
    assert [t.keep_slots for t in lc._vulkan_slot_tries(_own(slots = 2), 4)] == [1]
    assert [t.keep_slots for t in lc._vulkan_slot_tries(_own(12800, 1), 4)] == [2, 1]


def test_launch_rechecked():
    own = _own(32512)
    plan = lc._AsAutoPlan(own, lc._vulkan_slot_tries(own, 4)[1:])
    yes = own._replace(ctx = 48768, resident = False, slots = 1)
    assert plan.starts(yes, 0, None)
    for change in (
        dict(ctx = 48767),
        dict(slots = 2),
        dict(batch = own.batch * 2),
        dict(ubatch = own.ubatch * 2),
        dict(kv_types = ("q4_0", "q4_0")),
        dict(draft_kind = ""),
        dict(draft_depth = 3),
        dict(prompt_cache_mib = 0),
        dict(fit_target_mib = 255),
        dict(load_mode = "mmap"),
        dict(argv = (*yes.argv, "--mmproj", "other.gguf")),
    ):
        assert not plan.starts(yes._replace(**change), 0, None)


@pytest.mark.parametrize(
    "two, one, vk, manual, want, probes",
    [
        (65536, 98304, True, False, 2, [2]),
        (65280, 32768, True, False, 1, [2, 1]),
        (65280, 32512, True, False, 4, [2, 1]),
        (65536, 98304, False, False, 4, []),
        (65536, 98304, True, True, 4, []),
    ],
)
def test_try_before_launch(two, one, vk, manual, want, probes, monkeypatch):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(lc, "_own_values_as_auto", lambda intent: False)
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )
    calls = []
    own = _own()

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            if state.compare:
                plan = state.compare(lc._AsAutoPlan(own, ()), vulkan = vk)
                if plan is not None:
                    raise plan
            return 4
        n = state.plan.now.keep_slots
        now = own._replace(ctx = two if n == 2 else one, slots = n, resident = False)
        if state.silent:
            calls.append(n)
            raise lc._AsAutoFacts(now)
        assert state.plan.starts(now, 0, None)
        return n

    assert load(backend, replace(AUTO, n_parallel_from_default = not manual)) == want
    assert calls == probes
    assert lc._AS_AUTO_PLAN.plan is None


@pytest.mark.parametrize(
    "plain, one, want, probes",
    [
        (47104, 142592, ("ngram", 4), ["off", "ngram"]),  # long enough without fewer chats
        (24576, 49152, ("", 1), ["off", 2, 1]),
        (24576, 24576, ("ngram", 4), ["off", 2, 1, "ngram"]),
        (12800, 49152, ("", 1), ["off", 2, 1]),  # dropping the drafter gains too little
        (12800, 24576, "keep", ["off", 2, 1]),
    ],
)
def test_the_drafter_goes_before_the_chats(plain, one, want, probes, monkeypatch):
    monkeypatch.setattr(lc, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(lc, "_own_values_as_auto", lambda intent: False)
    lc._draft_ctx_floor_enabled.cache_clear()
    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )
    argv = "-c 12288 --parallel 4 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp"
    own = lc._LaunchFacts.read(argv.split(), {}, True)
    off = lc._LaunchFacts.read(
        f"-c {plain} --parallel 4 -ctk q8_0 -ctv q8_0 --spec-type ngram-mod".split(), {}, True
    )
    calls = []

    @lc._plan_again_as_auto
    def load(self, intent, load_cancel_event):
        state = lc._AS_AUTO_PLAN
        if state.plan is None:
            plan = state.compare and state.compare(lc._AsAutoPlan(own, ()), vulkan = True)
            if plan:
                raise plan
            return "keep"
        now = state.plan.now
        if now.slot_goal:
            facts = own._replace(
                ctx = one if now.keep_slots == 1 else 24576, slots = now.keep_slots, resident = False
            )
        else:
            facts = off
        if state.silent:
            calls.append(now.keep_slots if now.slot_goal else now.floor_spec)
            raise lc._AsAutoFacts(facts)
        assert state.plan.starts(facts, 0, None)
        return now.floor_spec, facts.slots

    assert load(backend, AUTO) == want
    assert calls == probes


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_only_the_timed_inkling_file(tmp_path):
    card = {"free_mib": 15872, "total_mib": 16368}
    arms = {
        "slotq3": card,
        "slotq3text": {**card, "disable_vision": True},
        "slotq4": {"free_mib": 20480, "total_mib": 24560},
        # Any part of the launch set by hand keeps the launch of before.
        "slotq3dio": {**card, "load_mode": "dio"},
        "slotq3ram": {**card, "cache_ram": 2048},
        "slotq3ramvar": {**card, "env": {"LLAMA_ARG_CACHE_RAM": "2048"}},
        "slotq3batch": {**card, "n_batch": 1024},
    }
    ids = [f"vulkan-linux|inkling2_mini_{arm[4:6]}kxl|v24|g4|r64|{arm}" for arm in arms]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    got = [[H.flag(plans[k][0]["argv"], f) for f in ("-c", "--parallel")] for k in ids]
    assert got[:3] == [["32768", "1"], ["32768", "1"], ["20224", "4"]]
    assert {slots for _, slots in got[3:]} == {"4"}
