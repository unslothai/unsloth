# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto keeps 65,536 tokens with a few experts in RAM rather than the whole model on the card with less."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.auto_one_card import Plan  # noqa: E402

pytestmark = pytest.mark.xdist_group("moe_least_context")

CELL = "cuda-linux|qwen36_35b_a3b_q4kxl|v24|g4|r32|"
RADEON = CELL.replace("cuda", "rocm")
OFF = {"UNSLOTH_MOE_LEAST_CONTEXT": "0"}


def _card(free, **more):
    return {"total_mib": 24564, "free_mib": free, "ram_mib": 31868, "avail_mib": 28672, **more}


def _shape(row):
    argv = row[2]
    return int(H.flag(argv, "-c")), int(H.flag(argv, "--parallel")), H.flag(argv, "--fit")


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    frees = range(22600, 23700, 100)
    profiles = {f"f{f}": _card(f) for f in frees}
    profiles["typed"] = _card(22900, ctx = 35328)
    profiles["mapped"] = _card(22900, load_mode = "mmap")
    profiles["kv_in_ram"] = _card(22500, extra_args = ["--no-kv-offload"])
    cells = [CELL + p for p in profiles] + [RADEON + f"f{f}" for f in frees]
    new, old = H.plan_variants(
        tmp_path_factory.mktemp("least"), [(cells, {}), (cells, OFF)], profiles = profiles
    )
    return {c: (_shape(old[c]), _shape(new[c])) for c in cells}


def test_a_short_context_becomes_65536_tokens(plans):
    changed = {c: v for c, v in plans.items() if v[0] != v[1]}
    assert changed
    for cell, (old, new) in changed.items():
        assert cell.startswith(CELL + "f"), cell
        assert old[0] * 1.5 <= 65536 == new[0] and old[2] == "off" and new[2] == "on", (
            cell,
            old,
            new,
        )
        assert new[1] >= old[1], (cell, old, new)


def test_a_typed_context_stays(plans):
    old, new = plans[CELL + "typed"]
    assert old == new and new[0] == 35328


@pytest.mark.parametrize("name", ["mapped", "kv_in_ram"])
def test_a_load_mode_or_kv_in_ram_set_by_hand_keeps_its_launch(plans, name):
    old, new = plans[CELL + name]
    assert old == new


def test_what_the_second_plan_must_keep():
    today = Plan(35328, 4, False, False, False)
    again = lc._LeastCtxPlan(today, 65536)
    again.settle(Plan(65536, 4, False, False, False), 0.95)
    for plan, experts in (
        (Plan(65536, 2, False, False, False), 0.95),
        (Plan(60000, 4, False, False, False), 0.95),
        (Plan(65536, 4, False, False, False), None),
        (Plan(65536, 4, False, False, False), lc._LEAST_CTX_EXPERTS[False] - 0.01),
    ):
        with pytest.raises(lc._LeastCtxPlan) as back:
            again.settle(plan, experts)
        assert not back.value.on and back.value.today == today
    again.settle(Plan(65536, 4, False, False, False), 0.75, cached = True)
    with pytest.raises(lc._LeastCtxPlan) as back:
        again.settle(Plan(65536, 4, False, False, False), 0.95, cards = 2)
    assert not back.value.on


def test_a_second_plan_that_cannot_start_gives_todays_launch():
    today, seen = Plan(35328, 4, False, False, False), []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = lc._LEAST_CTX_PLAN.plan
        seen.append(plan and plan.on)
        if plan is None:
            raise lc._LeastCtxPlan(today, 65536)
        if plan.on:
            raise ValueError("too little RAM")
        return plan.today

    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    assert lc._plan_again_with_least_ctx(load)(backend, None) == today
    assert seen == [None, True, False]


def test_gpt_oss_needs_the_expert_cache():
    today = Plan(17408, 2, False, False, False)
    again = lc._LeastCtxPlan(today, lc._LEAST_CTX_GOAL["gpt-oss"])
    longer = Plan(131072, 2, False, False, False)
    again.settle(longer, 0.73, cached = True)
    for experts, cached in ((0.73, False), (0.83, False), (0.6, True)):
        with pytest.raises(lc._LeastCtxPlan) as back:
            again.settle(longer, experts, cached = cached)
        assert not back.value.on


def test_the_second_plan_keeps_autos_kv_type_and_shows_no_warning(tmp_path):
    cell = CELL + "warned"
    run = H.plan_variants(tmp_path, [([cell], {})], profiles = {"warned": _card(22900)})[0]
    argv = run[cell][2]
    assert (H.flag(argv, "-c"), H.flag(argv, "--cache-type-k")) == ("65536", "q8_0")
    assert not run[cell][0].get("warning")


@pytest.mark.parametrize(
    "arch, layers, goal",
    [
        ("gpt-oss", 24, 131072),
        ("gpt-oss", 36, 0),
        ("qwen35moe", 40, 65536),
        ("qwen35moe", 41, 65536),
        ("qwen35moe", 48, 0),
        ("qwen35moe", None, 0),
        ("qwen4exp", 40, 0),
        (None, 24, 0),
    ],
)
def test_only_the_timed_sizes_get_the_longer_context(arch, layers, goal):
    assert lc._least_ctx_goal_of(arch, layers) == goal


def test_a_second_plan_whose_server_dies_gives_todays_launch(tmp_path):
    cell = CELL + "died"
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, died = H.plan_variants(
        tmp_path,
        [([cell], OFF, release), ([cell], {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"})],
        profiles = {"died": _card(22900)},
    )
    row = died[cell][0]
    assert H.flag(row["argv"], "-c") == "65536"
    assert H.normalize(row["retry_argv"], str(tmp_path / "models")) == off[cell][2]
