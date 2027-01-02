# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("pinned_moe_prompt_cache_ram")

SWITCH = "UNSLOTH_MOE_PINNED_CACHE_RAM"
GEMMA = "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail26"
SMALLER = [GEMMA, "cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail26"]
SAME = [
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|avail18",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|auto",
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|named26",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|avail26",
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    cells = [*SMALLER, *SAME]
    profiles = {f"avail{gb}": {"avail_mib": gb * 1024} for gb in (18, 26)}
    profiles["named26"] = {"avail_mib": 26 * 1024, "extra_args": ["--cache-ram", "5000"]}
    return H.plan_variants(
        tmp_path_factory.mktemp("ram"), [(cells, {SWITCH: "0"}), (cells, {})], profiles
    )


def _without_cache_ram(argv):
    at = argv.index("--cache-ram")
    return [*argv[:at], *argv[at + 2 :]]


@pytest.mark.parametrize("cell", SMALLER)
def test_only_the_prompt_cache_shrinks(plans, cell):
    old, new = (p[cell][2] for p in plans)
    assert H.flag(new, "--load-mode") == "none" and H.flag(new, "--moe-cache-mib") == "auto"
    before, after = (int(H.flag(argv, "--cache-ram")) for argv in (old, new))
    assert (
        1024 <= after <= before - (lc._MOE_PINNED_SERVER_MIB["gemma4"] - lc._LLAMA_SERVER_HOST_MIB)
    )
    assert _without_cache_ram(new) == _without_cache_ram(old)


@pytest.mark.parametrize("cell", SAME)
def test_other_launches_keep_their_prompt_cache(plans, cell):
    old, new = (p[cell][2] for p in plans)
    assert new == old


def _backend(
    avail_mib,
    arch = "gemma4",
    other_mib = 0,
):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    backend._architecture = arch
    backend._available_system_memory_mib = lambda: avail_mib
    backend._other_sized_cache_mib = lambda: other_mib

    def fit(*, model_size, host_only_bytes, avail_mib, announce):
        need = model_size + host_only_bytes
        return backend._FIT_LOAD_MODE if need <= avail_mib * 1024**2 else None

    backend._fit_derived_load_mode = fit
    return backend


@pytest.mark.parametrize(
    "avail, planned, want",
    [
        (20000, None, None),
        (12304, None, 4000),
        (12304, 3000, 3000),
        (8000, None, 1024),
        (8000, 700, 700),
        (8000, 0, 0),
    ],
)
def test_the_cap(avail, planned, want):
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    assert _backend(avail)._pinned_moe_cache_ram_mib(kwargs, planned, 2000 * 1024**2) == want


def test_a_model_without_a_measurement_counts_the_servers_1_gb():
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    capped = _backend(12304, "qwen4exp")._pinned_moe_cache_ram_mib(kwargs, None, 2000 * 1024**2)
    assert capped == 12304 - 6000 - lc._LLAMA_SERVER_HOST_MIB


def test_ram_promised_to_another_loaded_model_is_not_used():
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    capped = _backend(12304, other_mib = 1500)._pinned_moe_cache_ram_mib(kwargs, None, 2000 * 1024**2)
    assert capped == 4000 - 1500


MAPPED = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|"
PLAIN = "vulkan-linux|qwen4_35b_a3b_q4kxl|v12|g4|r32|"


def test_a_second_model_leaves_the_first_one_its_prompt_cache(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    ram = {"avail_mib": 27000}
    profiles = {
        "alone": ram,
        "some": {**ram, "other_cache_mib": 4096},
        "held": {**ram, "other_cache_mib": 8192},
        "named": {**ram, "other_cache_mib": 8192, "extra_args": ["--cache-ram", "2048"]},
        "short": {"avail_mib": 12000},
    }
    cells = [prefix + key for prefix in (MAPPED, PLAIN) for key in profiles]
    plans = H.plan_variants(tmp_path, [(cells, {})], profiles)[0]
    for prefix in (MAPPED, PLAIN):
        argv = {key: plans[prefix + key][2] for key in profiles}
        # Nothing is left for the second model; it used to get up to llama.cpp's 8 GB default here.
        assert int(H.flag(argv["alone"], "--cache-ram")) > 0
        assert H.flag(argv["held"], "--cache-ram") == "0"
        assert H.flag(argv["named"], "--cache-ram") == "2048"
        assert _without_cache_ram(argv["held"]) == _without_cache_ram(argv["alone"])
        assert int(H.flag(argv["some"], "--cache-ram")) < 8192
    # A model that does not fit even without another one pages anyway and keeps the default.
    assert H.flag(plans[PLAIN + "short"][2], "--cache-ram") is None


FREE_RAM = "UNSLOTH_SAVED_CHATS_FREE_RAM"
CHATS = [
    "rocm-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|free28",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r32|free28",
]
CHATS_SAME = [
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|free28",
    "cuda-linux|inkling2_mini_q4kxl|v08|g4|r32|free28",
    "rocm-win|gemma4_26b_a4b_q4kxl|v12|g4|r32|free28",
    "rocm-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r32|free28",
    "cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r32|free28",
    "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|free28",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|free22",
    "rocm-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|named28",
    "vulkan-linux|gemma4_26b_a4b_q4kxl|v12|g4|r32|free28",
]


@pytest.fixture(scope = "module")
def chat_plans(tmp_path_factory):
    if sys.platform != "linux":
        pytest.skip("Linux launch harness")
    ram = {"ram_mib": 32268, "rocm_answered": True}
    profiles = {f"free{gb}": {**ram, "avail_mib": gb * 1024} for gb in (22, 28)}
    profiles["named28"] = {**profiles["free28"], "extra_args": ["--cache-ram", "700"]}
    cells = [*CHATS, *CHATS_SAME]
    # Saved states for edits take their RAM from this prompt cache, see test_saved_states_in_shared_memory.py.
    keep_states = {"UNSLOTH_STATES_FOR_EDITS": "0"}
    return H.plan_variants(
        tmp_path_factory.mktemp("chats"),
        [
            (cells, {FREE_RAM: "0", **keep_states}, {"LAUNCH_PLAN_RELEASE": "1"}),
            (cells, keep_states, {"LAUNCH_PLAN_RELEASE": "1"}),
        ],
        profiles,
    )


@pytest.mark.parametrize("cell", CHATS)
def test_saved_chats_take_free_ram_beside_pinned_experts(chat_plans, cell):
    old, new = (p[cell][2] for p in chat_plans)
    assert H.flag(new, "--load-mode") == "none"
    before, after = (int(H.flag(argv, "--cache-ram")) for argv in (old, new))
    assert before < 1700 <= after <= lc._LLAMA_CACHE_RAM_DEFAULT_MIB
    assert _without_cache_ram(new) == _without_cache_ram(old)


@pytest.mark.parametrize("cell", CHATS_SAME)
def test_other_launches_keep_their_room_for_saved_chats(chat_plans, cell):
    old, new = (p[cell][2] for p in chat_plans)
    assert new == old


@pytest.mark.parametrize(
    "avail, planned, want",
    [
        (30000, 500, 8192),
        (18000, 500, 18000 - 6144 - 6000 - 2304 + lc._HOST_RAM_HEADROOM_MIB),
        (18000, 6000, 6000),
        (12000, 500, 500),
        (None, 500, 500),
    ],
)
def test_saved_chats_leave_the_free_ram_floor(avail, planned, want):
    kwargs = {"model_size": 5000 * 1024**2, "host_only_bytes": 1000 * 1024**2}
    backend = _backend(avail)
    backend._host_memory_capacity_mib = lambda: 32768
    assert backend._saved_chats_beside_pins_mib(kwargs, planned, 2000 * 1024**2) == want
