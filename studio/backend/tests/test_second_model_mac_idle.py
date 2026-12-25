# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""macOS stops counting a model that was idle for 3 minutes, so a further model has to count it itself.
The readings are those of an M5 Max with 128 GB (Gemma 4 26B UD-Q4_K_XL, 32K context)."""

from __future__ import annotations

import subprocess
import types

import psutil
import pytest

import utils.hardware as hw
from core.inference import llama_cpp as lc
from utils.hardware import hardware

MIB = 1024 * 1024
CAP = 110100
START, LOADED, IDLE = (124418, 554), (104083, 18018), (119487, 554)
READ_BUDGET = lc.LlamaCppBackend.__dict__["_apple_metal_memory_budget_bytes"].__func__


class _Server:
    def __init__(self, running = True):
        self._process = types.SimpleNamespace(poll = lambda: None if running else 0)
        self._apple_load_reading = (START[1] * MIB, (LOADED[1] - START[1]) * MIB)


@pytest.fixture
def mac(monkeypatch):
    state = types.SimpleNamespace(ram = START[0], in_use = START[1], servers = [])
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda: CAP * MIB)
    monkeypatch.setattr(
        hardware, "_read_apple_gpu_stats", lambda: {"vram_used_bytes": state.in_use * MIB}
    )
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(available = state.ram * MIB, total = 131072 * MIB),
    )
    monkeypatch.setattr(lc, "_serving_backends_snapshot", lambda: state.servers)
    real_run = subprocess.run

    def run(cmd, *a, **k):
        if list(cmd)[:1] == ["sysctl"]:
            return types.SimpleNamespace(stdout = "0", returncode = 0)
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(lc.subprocess, "run", run)
    monkeypatch.delenv(lc._METAL_COUNTS_IDLE_ENV, raising = False)

    def read(moment, *servers):
        (state.ram, state.in_use), state.servers = moment, list(servers)
        return READ_BUDGET() // MIB, lc._apple_wired_headroom_bytes() // MIB

    return read


def test_an_idle_model_counts_as_much_as_a_busy_one(mac):
    budget, wired = mac(LOADED, _Server())
    idle_budget, idle_wired = mac(IDLE, _Server())
    assert abs(idle_wired - wired) <= 1
    # macOS already had 4.8 GB of the idle model out of the available RAM, so this is a little lower.
    assert 0.97 * budget < idle_budget <= budget


def test_a_model_alone_and_a_busy_one_keep_the_plain_reading(mac, monkeypatch):
    now = [mac(START), mac(LOADED, _Server()), mac(IDLE, _Server(running = False))]
    monkeypatch.setenv(lc._METAL_COUNTS_IDLE_ENV, "0")
    assert now == [mac(START), mac(LOADED, _Server()), mac(IDLE, _Server(running = False))]


def test_the_switch_restores_the_plain_reading(mac, monkeypatch):
    monkeypatch.setenv(lc._METAL_COUNTS_IDLE_ENV, "0")
    assert mac(IDLE, _Server())[1] == mac(START)[1]


def test_two_models_of_which_one_is_idle(mac):
    second = _Server()
    second._apple_load_reading = (START[1] * MIB, 20000 * MIB)
    _budget, wired = mac((100000, START[1] + 20000), _Server(), second)
    assert wired == int(
        (CAP - START[1] - 20000 - (LOADED[1] - START[1])) * lc._APPLE_WIRED_CEILING_FRACTION
    )


def test_the_budget_never_reads_as_not_apple(mac):
    assert mac((3000, 554), _Server())[0] > 0


@pytest.mark.parametrize("after, reading", [(LOADED[1], True), (START[1], False)])
def test_a_load_records_what_it_took(mac, monkeypatch, after, reading):
    mac(START)
    backend = lc.LlamaCppBackend()
    backend._apple_in_use_before = START[1] * MIB
    mac((LOADED[0], after))
    monkeypatch.setattr(backend, "_spawn_is_stale", lambda: False)
    assert backend._publish_healthy()
    took = (START[1] * MIB, (LOADED[1] - START[1]) * MIB)
    assert backend._apple_load_reading == (took if reading else None)
