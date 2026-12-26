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


def _server(
    running = True,
    model = 16178.52,
    healthy = True,
):
    server = object.__new__(lc.LlamaCppBackend)
    server._process = types.SimpleNamespace(poll = lambda: None if running else 0)
    server._healthy = healthy
    server._stdout_lines = [
        "0.01.010.958 I load_tensors:   CPU_Mapped model buffer size =   577.50 MiB",
        f"0.01.010.958 I load_tensors:  MTL0_Mapped model buffer size = {model:.2f} MiB",
        "0.02.000.000 I llama_kv_cache:       MTL0 KV buffer size =   760.00 MiB",
        "0.02.000.000 I sched_reserve:       MTL0 compute buffer size =   525.48 MiB",
    ]
    return server


@pytest.fixture
def mac(monkeypatch):
    state = types.SimpleNamespace(ram = START[0], in_use = START[1], alloc = None, servers = [])
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda: CAP * MIB)

    def stats():
        out = {"vram_used_bytes": state.in_use * MIB}
        return out if state.alloc is None else dict(out, vram_alloc_bytes = state.alloc * MIB)

    monkeypatch.setattr(hardware, "_read_apple_gpu_stats", stats)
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

    def read(
        moment,
        *servers,
        alloc = None,
    ):
        (state.ram, state.in_use), state.servers, state.alloc = moment, list(servers), alloc
        return READ_BUDGET() // MIB, lc._apple_wired_headroom_bytes() // MIB

    return read


def test_an_idle_model_counts_almost_as_much_as_a_busy_one(mac):
    budget, wired = mac(LOADED, _server())
    idle_budget, idle_wired = mac(IDLE, _server())
    # Short by at most what other programs use.
    assert 0 <= idle_wired - wired <= START[1]
    assert 0.97 * budget < idle_budget <= budget


def test_nothing_idle_keeps_the_plain_reading(mac, monkeypatch):
    def readings():
        return [
            mac(START),
            mac(LOADED, _server()),
            mac(IDLE, _server(running = False)),
            mac(IDLE, _server(healthy = False)),
            # Loaded beside a model that has been unloaded since.
            mac((100000, START[1] + 21000), _server(model = 19000)),
            mac((64000, START[1] + 38000), _server(), _server(model = 19000)),
        ]

    now = readings()
    monkeypatch.setenv(lc._METAL_COUNTS_IDLE_ENV, "0")
    assert now == readings()


def test_the_switch_restores_the_plain_reading(mac, monkeypatch):
    monkeypatch.setenv(lc._METAL_COUNTS_IDLE_ENV, "0")
    assert mac(IDLE, _server())[1] == mac(START)[1]


def test_two_models_of_which_one_is_idle(mac):
    _budget, wired = mac((100000, START[1] + 17464), _server(), _server())
    assert wired == int((CAP - 2 * 17464) * lc._APPLE_WIRED_CEILING_FRACTION)


def test_the_budget_never_reads_as_not_apple(mac):
    assert mac((3000, 554), _server())[0] > 0


def test_the_footprint_is_read_again_for_a_new_server():
    server = _server()
    assert server.metal_footprint_bytes() // MIB == 17464
    server._process = types.SimpleNamespace(poll = lambda: None)
    server._stdout_lines = ["load_tensors: MTL0_Private model buffer size = 100.00 MiB"]
    assert server.metal_footprint_bytes() // MIB == 100


def test_a_compute_buffer_logged_twice_counts_once():
    server = _server()
    server._stdout_lines += [
        "0.01.402.377 I llama_kv_cache:       MTL0 KV buffer size =   165.00 MiB",
        "0.01.407.462 I sched_reserve:       MTL0 compute buffer size =    58.82 MiB",
        "0.01.531.303 I sched_reserve:       MTL0 compute buffer size =   515.03 MiB",
    ]
    assert server.metal_footprint_bytes() // MIB == 17464 + 165


def test_a_log_that_names_the_weights_twice_adds_nothing_to_a_busy_model(mac):
    server = _server()
    server._stdout_lines *= 2
    assert mac(LOADED, server, alloc = LOADED[1] + 500) == mac(LOADED)
    # Idle, it counts at most what macOS still has allocated.
    assert mac(IDLE, server, alloc = 19027)[1] == int(
        (CAP - 19027) * lc._APPLE_WIRED_CEILING_FRACTION
    )


def test_ioreg_reports_what_is_allocated(monkeypatch):
    block = b'"PerformanceStatistics" = {"Alloc system memory"=19027,"In use system memory"=554}'
    monkeypatch.setattr(
        hardware.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout = block)
    )
    stats = hardware._read_apple_gpu_stats_uncached()
    assert (stats["vram_used_bytes"], stats["vram_alloc_bytes"]) == (554, 19027)
