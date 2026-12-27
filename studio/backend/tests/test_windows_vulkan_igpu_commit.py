# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan iGPU, Windows: a launch stays within what Windows can commit."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402

pytestmark = pytest.mark.xdist_group("windows_vulkan_igpu_commit")

SWITCH = L._WINDOWS_VULKAN_IGPU_COMMIT_ENV
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
MIB = 1024 * 1024
AMD, INTEL = "AMD Radeon(TM) 780M Graphics", "Intel(R) Arc(TM) 140V GPU"
STRIX = "AMD Radeon(TM) 8060S Graphics"


def _pc(gb, own, used, card, growth, **extra):
    """gb of memory, own MiB of it set aside for the GPU, a 2 GB page file that can grow by growth MiB."""
    ram = gb * 1024 - own
    shared = ram // 2
    pc = dict(
        igpu = True,
        card = card,
        total_mib = own + shared,
        free_mib = int((own + shared) * 0.94),
        ram_mib = ram,
        avail_mib = ram - used,
        commit_mib = (ram + 2048 - used - 1000, ram + 2048),
        cpus = 16,
        phys = 8,
        pagefile_growth = growth,
        **extra,
    )
    if card != INTEL:
        pc["wddm"] = {
            "own": own,
            "shared_total": shared,
            "Dedicated Usage": min(own, 1000),
            "Shared Usage": 600,
            "modified": 200,
        }
    return pc


GROWS = 60000
PROFILES = {
    "half": _pc(32, 16 * 1024, 5000, AMD, 0),
    "half_grows": _pc(32, 16 * 1024, 5000, AMD, GROWS),
    "half_typed": _pc(32, 16 * 1024, 5000, AMD, 0, ctx = 65536),
    "amd16": _pc(16, 512, 5000, AMD, 0),
    "amd16_grows": _pc(16, 512, 5000, AMD, GROWS),
    "laptop32": _pc(32, 512, 14600, AMD, GROWS),
    "mini64": _pc(64, 16 * 1024, 24600, AMD, GROWS),
    "strix128": _pc(128, 96 * 1024, 12600, STRIX, 90000),
    "intel16": _pc(16, 128, 5000, INTEL, 0),
    "intel16_grows": _pc(16, 128, 5000, INTEL, GROWS),
}
SMALL, GEMMA, INKLING = "qwen35_9b_q4kxl", "gemma4_26b_a4b_q4kxl", "inkling2_mini_q4kxl_dspark"
CELLS = [
    f"vulkan-win|{model}|v16|g4|r16|{profile}"
    for profile in PROFILES
    for model in (SMALL, GEMMA, INKLING)
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    return H.plan_variants(
        tmp_path_factory.mktemp("vk_igpu_commit"),
        [(CELLS, {}, RELEASE), (CELLS, {SWITCH: "0"}, RELEASE)],
        PROFILES,
    )


def _of(rows, profile, model):
    return rows[f"vulkan-win|{model}|v16|g4|r16|{profile}"]


def _same(on, off):
    return (
        L._argv_without_run_values(on[0]["argv"], ())[1:]
        == (L._argv_without_run_values(off[0]["argv"], ())[1:])
    )


@pytest.mark.parametrize("model", (SMALL, GEMMA))
@pytest.mark.parametrize(
    "profile", ("half_grows", "amd16_grows", "intel16_grows", "laptop32", "mini64", "strix128")
)
def test_a_page_file_that_grows_changes_nothing(plans, profile, model):
    on, off = (_of(rows, profile, model) for rows in plans)
    assert _same(on, off)


def test_memory_set_aside_for_the_gpu_is_not_promised_twice(plans):
    on, off = (_of(rows, "half", SMALL)[2] for rows in plans)
    assert int(H.flag(off, "-c")) == 262144 and H.flag(off, "--cache-ram") is None
    assert 32768 < int(H.flag(on, "-c")) < 262144
    assert H.flag(on, "--parallel") == H.flag(off, "--parallel")
    assert H.flag(on, "--cache-ram") == "0"
    # 17 GB of weights are more than this PC can promise: a part stays mapped from the file.
    on, off = (_of(rows, "half", GEMMA)[2] for rows in plans)
    assert H.flag(off, "--fit") == "off" and H.flag(on, "--fit") == "on"
    commit = PROFILES["half"]["commit_mib"][0]
    room = PROFILES["half"]["free_mib"] - int(float(H.flag(on, "--fit-target")))
    assert commit * 0.6 < room < commit


def test_a_typed_context_stays(plans):
    on = _of(plans[0], "half_typed", SMALL)[2]
    assert H.flag(on, "-c") == "65536"


@pytest.mark.parametrize("model", (SMALL, GEMMA))
@pytest.mark.parametrize("profile", ("amd16", "intel16"))
def test_only_saved_chats_pay_on_a_usual_pc(plans, profile, model):
    on, off = (_of(rows, profile, model) for rows in plans)
    assert H.flag(off[2], "--cache-ram") is None
    assert L._CACHE_RAM_MIN_USEFUL_MIB <= int(H.flag(on[2], "--cache-ram")) < 4096
    assert (
        L._argv_without_run_values(on[0]["argv"], ("--cache-ram",))[1:]
        == (L._argv_without_run_values(off[0]["argv"], ("--cache-ram",))[1:])
    )


@pytest.fixture
def backend(monkeypatch):
    backend = L.LlamaCppBackend()
    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_windows_host_commit_headroom_mib", lambda: 20000)
    monkeypatch.setattr(L, "_windows_pagefile_state", lambda: L._WindowsPagefile("none", 0))
    monkeypatch.setattr(backend, "_unified_host_available_mib", lambda: 90000.0)
    monkeypatch.delenv(SWITCH, raising = False)
    return backend


def test_room_and_its_limits(backend, monkeypatch):
    rows = [(0, 30000, 0)]
    left = 20000 - 2000 - L._IGPU_HOST_RESERVE_MIB
    assert backend._net_of_windows_commit(rows, True) == ([(0, left, 0)], 30000 - left)
    assert backend._net_of_windows_commit([(0, left, 0)], True) == ([(0, left, 0)], 0)
    # A card with its own memory, two GPUs and other backends keep their reading.
    for other, vulkan in (([(0, 30000, 32000)], True), (rows * 2, True), (rows, False)):
        assert backend._net_of_windows_commit(other, vulkan) == (other, 0)
    for state in (None, L._WindowsPagefile("system", 40000)):
        monkeypatch.setattr(L, "_windows_pagefile_state", lambda: state)
        assert backend._net_of_windows_commit(rows, True) == (rows, 0)
    monkeypatch.setattr(L, "_windows_pagefile_state", lambda: L._WindowsPagefile("none", 0))
    monkeypatch.setenv(SWITCH, "0")
    assert backend._net_of_windows_commit(rows, True) == (rows, 0)


def test_saved_chats_take_what_the_load_leaves(backend):
    load = dict(model_size = 6000 * MIB, kv_cache_bytes = 2000 * MIB, host_only_bytes = 500 * MIB)
    size = lambda room, planned = None, fit = False, **more: backend._saved_chats_in_commit_mib(
        {**load, **more}, room, planned, fit
    )
    assert size(8500 + 8192) is None
    assert size(8500 + 3000) == 3000
    assert size(8500 + 3000, 1000) == 1000
    assert size(8500 + 100) == size(1000) == 0
    # The fitter leaves the rest of the weights in the file.
    assert size(8500, fit = True, gpus = [(0, 5000)]) == 3000


@pytest.mark.parametrize("growth, advised", ((0, False), (40000, True)))
def test_no_advice_that_windows_could_not_keep(backend, monkeypatch, growth, advised):
    monkeypatch.setattr(L, "_windows_pagefile_state", lambda: L._WindowsPagefile("system", growth))
    monkeypatch.setattr(backend, "_offload_target_shares_system_memory", lambda **k: True)
    monkeypatch.setattr(backend, "_igpu_dedicated_memory_bytes", lambda *a, **k: 4 * 1024 * MIB)
    monkeypatch.setattr(backend, "_total_system_memory_mib", lambda: 28 * 1024)
    backend._record_carveout_advice([0], 12 * 1024 * MIB, is_vulkan_backend = True)
    assert (backend.last_carveout_advice is not None) is advised
