# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A plan with fewer chats fits into the free RAM."""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

pytestmark = pytest.mark.xdist_group("shared_ram_slots")

AMD, INTEL = "AMD Radeon(TM) 780M Graphics", "Intel(R) Arc(TM) 140V GPU"
DECK = "AMD Custom GPU 0405 (RADV VANGOGH)"


def _pc(card, ram, pool, avail, **extra):
    """The driver ignores other programs."""
    return dict(
        igpu = True,
        card = card,
        total_mib = pool,
        free_mib = int(pool * 0.94),
        ram_mib = ram,
        avail_mib = avail,
        cpus = 8,
        phys = 4,
        **extra,
    )


def _windows(avail, commit_free):
    return _pc(
        AMD,
        31656,
        16340,
        avail,
        commit_mib = (commit_free, 33704),
        pagefile_growth = 60000,
        wddm = {
            "own": 512,
            "shared_total": 15828,
            "Dedicated Usage": 500,
            "Shared Usage": 600,
            "modified": 200,
        },
    )


PROFILES = {
    "idle32": _pc(AMD, 31656, 16340, 26000),
    "browser32": _pc(AMD, 31656, 16340, 17000),
    "full32": _pc(AMD, 31656, 16340, 9656),
    "full32_typed": _pc(AMD, 31656, 16340, 9656, ctx = 32768),
    "intel_full32": _pc(INTEL, 31656, 23742, 9656),
    "intel_idle32": _pc(INTEL, 31656, 23742, 26000),
    "intel_browser32": _pc(INTEL, 31656, 23742, 20000),
    "deck_busy": _pc(DECK, 14800, 8424, 6000),
    "win_idle32": _windows(26000, 28000),
    "win_browser32": _windows(17000, 18000),
    "win_full32": _windows(9656, 10700),
}
SMALL, GEMMA12, GEMMA26 = "qwen35_9b_q4kxl", "gemma4_12b_q4kxl", "gemma4_26b_a4b_q4kxl"
MODELS = (SMALL, GEMMA12, GEMMA26)


def _id(profile, model):
    group = "vulkan-win" if profile.startswith("win") else "vulkan-linux"
    return f"{group}|{model}|v16|g4|r32|{profile}"


CELLS = [_id(profile, model) for profile in PROFILES for model in MODELS]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    return H.plan_variants(
        tmp_path_factory.mktemp("shared_ram_slots"),
        [(CELLS, {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        PROFILES,
    )[0]


def _gpu_mib(profile, argv):
    return PROFILES[profile]["free_mib"] - float(H.flag(argv, "--fit-target") or 1024)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("profile", ("full32", "intel_full32", "deck_busy", "win_full32"))
def test_fewer_chats_do_not_get_ram_that_is_not_there(plans, profile, model):
    argv = plans[_id(profile, model)][2]
    assert H.flag(argv, "--fit") == "on"
    # llama-server takes 1.0 to 1.6 GB more.
    gpu = _gpu_mib(profile, argv)
    assert PROFILES[profile]["avail_mib"] - gpu >= 3072
    share = gpu / PROFILES[profile]["avail_mib"]
    assert 0.35 < share <= (0.7 if profile.startswith("win") else 0.85)
    # Unmapped, the weights that the GPU does not hold would fill the same RAM.
    assert H.flag(argv, "--load-mode") == "mmap"


@pytest.mark.parametrize("system", ("", "win_"))
def test_enough_ram_keeps_the_context(plans, system):
    for model in (SMALL, GEMMA12):
        idle, browser = (plans[_id(f"{system}{p}32", model)][2] for p in ("idle", "browser"))
        assert H.flag(browser, "--fit") == "off"
        assert int(H.flag(browser, "-c")) == int(H.flag(idle, "-c")) > 150000
        assert H.flag(browser, "--parallel") == H.flag(idle, "--parallel")


def test_less_ram_gives_no_more_context_or_chats(plans):
    # 17 GB of weights: on the GPU with 26 GB of RAM free, partly in the file with 20 GB.
    idle, browser = (plans[_id(f"intel_{p}32", GEMMA26)][2] for p in ("idle", "browser"))
    assert [H.flag(a, "--fit") for a in (idle, browser)] == ["off", "on"]
    assert H.flag(browser, "--load-mode") == "mmap"
    for flag in ("-c", "--parallel"):
        assert 0 < int(H.flag(browser, flag)) <= int(H.flag(idle, flag))
    assert PROFILES["intel_browser32"]["avail_mib"] - _gpu_mib("intel_browser32", browser) >= 3072


def test_a_typed_context_stays(plans):
    for model in MODELS:
        assert H.flag(plans[_id("full32_typed", model)][2], "-c") == "32768"


def test_a_model_larger_than_the_free_ram_says_what_it_needs(plans):
    for profile, need, free in (("full32", 16, 7), ("win_full32", 16, 7), ("browser32", 16, 14)):
        warning = plans[_id(profile, GEMMA26)][0]["warning"] or ""
        assert f"needs about {need} GB of memory, but only about {free} GB is free" in warning
        assert "from disk" in warning and "slow generation" in warning
    for profile, model in (("full32", SMALL), ("full32", GEMMA12), ("intel_browser32", GEMMA26)):
        assert not plans[_id(profile, model)][0]["warning"]
