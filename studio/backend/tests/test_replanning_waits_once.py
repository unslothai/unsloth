# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load that plans again waits once for the last server's memory; every pass still reads the cards."""

from __future__ import annotations

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402
from utils import gpu_memory_events  # noqa: E402

pytestmark = pytest.mark.xdist_group("replanning_waits_once")

TWO = H.PROFILES["rtx4090+rtx3090"]
SPILL = H.PROFILES["rtx4070tis+rtx3060"]
FIRST = "NVIDIA GeForce RTX 4090|24564|%d|8.9|595.99|13.2|4|16|16"
SECOND = "NVIDIA GeForce RTX 3090|24576|%d|8.6"
FREE_MIB = (22000, 20000, 14000)
PROFILES = {
    "switch": {**TWO, "last_stop_s": 2},
    "spill": {**SPILL, "last_stop_s": 2},
    "spill_cold": SPILL,
}
for _free in FREE_MIB:
    _cards = {"FAKE_GPU": FIRST % _free, "FAKE_GPU2": SECOND % _free}
    PROFILES[f"small_{_free}"] = {**TWO, "free_mib": _free, "second_gpu": SECOND % _free}
    PROFILES[f"shrinks_{_free}"] = {**PROFILES["switch"], "second_pass_env": _cards}

CELL = "cuda-linux|%s|v%d|g4|r64|%s"
DENSE, MOE = "qwen38_27b_q4kxl", "gemma4_26b_a4b_q4kxl"
IQ3 = "qwen4_35b_a3b_iq3xxs"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = [CELL % (m, 24, p) for m in (DENSE, MOE) for p in ("rtx4090+rtx3090", *PROFILES)]
    cells = [c for c in cells if "spill" not in c]
    cells += [CELL % (IQ3, 16, p) for p in ("spill", "spill_cold")]
    (got,) = H.plan_variants(
        tmp_path_factory.mktemp("replanning"), [(cells, {})], profiles = PROFILES
    )
    return {tuple(cid.split("|")[i] for i in (1, -1)): row for cid, row in got.items()}


def _launch(row):
    env = {k: v for k, v in row[0]["env_added"].items() if not k.startswith("FAKE_")}
    return row[2], env


@pytest.mark.parametrize(
    "key, cold",
    [
        ((DENSE, "switch"), "rtx4090+rtx3090"),
        ((MOE, "switch"), "rtx4090+rtx3090"),
        ((IQ3, "spill"), "spill_cold"),
    ],
)
def test_only_the_first_pass_waits_and_the_launch_is_the_same(plans, key, cold):
    assert plans[key][0]["vram_waits"] == [1]
    assert _launch(plans[key]) == _launch(plans[key[0], cold])


@pytest.mark.parametrize("free", FREE_MIB)
def test_memory_that_shrinks_between_two_passes_is_planned_for(plans, free):
    """Another program takes memory behind the first pass: the launch is the one for what is left."""
    ample, shrunk, small = (plans[DENSE, p] for p in ("switch", f"shrinks_{free}", f"small_{free}"))
    assert shrunk[0]["vram_waits"] == [1]
    assert _launch(shrunk) == _launch(small) != _launch(ample)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(L.time, "monotonic", lambda: now[0])
    return now


def test_the_wait_holds_for_the_same_load_and_program_for_three_seconds(clock):
    with L._load_probe_memo_scope():
        assert L._vram_settled_at("server") is None
        L._note_vram_settled("server", clock[0])
        clock[0] += 2.9
        assert L._vram_settled_at("server") == 100.0
        assert L._vram_settled_at("another") is None
        clock[0] += 0.2
        assert L._vram_settled_at("server") is None
        L._note_vram_settled("server", clock[0])
    assert L._vram_settled_at("server") is None
    with L._load_probe_memo_scope():
        assert L._vram_settled_at("server") is None


def test_a_server_of_ours_that_starts_or_ends_is_waited_for(clock):
    with L._load_probe_memo_scope():
        L._note_vram_settled("server", clock[0])
        gpu_memory_events.invalidate_gpu_memory("llama-server spawned")
        assert L._vram_settled_at("server") is None
        L._note_vram_settled("server", clock[0])
        L.LlamaCppBackend(manages_processes = False)._kill_process()
        assert L._vram_settled_at("server") is None


@pytest.mark.parametrize(
    "readings, settled",
    [
        ([[(0, 9000)], [(0, 9010)]], True),
        ([[(0, 9000)], [(0, 4000)]], False),
        ([[(0, 9000)], []], False),
        ([[]], False),
    ],
)
def test_only_two_readings_that_agree_count_as_settled(monkeypatch, readings, settled):
    left = list(readings)
    monkeypatch.setattr(
        L.LlamaCppBackend,
        "_get_gpu_free_memory",
        staticmethod(lambda *_a, **_k: left.pop(0) if len(left) > 1 else left[0]),
    )
    wait = L.LlamaCppBackend._wait_for_vram_settle
    # max_wait ends behind the second reading.
    got = wait(max_wait = 0.25, interval = 0.15, since_kill = time.monotonic())
    assert got is settled
    assert wait(since_kill = 0.0) is False
