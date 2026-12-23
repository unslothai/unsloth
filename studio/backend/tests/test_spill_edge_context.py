# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where a MoE's weights just fit the card but no useful context does, its experts spill. #25213 counted them as
spilled before the context walk, which cost context there (Qwen4-35B-A3B UD-IQ2_M on 16 GB: 198,400 to 97,280
tokens). That plan stays only where it keeps the context of the plan that asks whether the weights fit."""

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
from core.inference import auto_one_card, llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_spill_edge_context")

_IQ3 = "qwen4_35b_a3b_iq3xxs"
_Q4 = "qwen4_35b_a3b_q4kxl"
# (group, model, free MiB): the context and drafter of v0.1.940, before #25213.
_BEFORE = {
    ("cuda-linux", _IQ3, 17200): (131072, True),
    ("cuda-linux", _IQ3, 17360): (186368, False),
    ("cuda-linux", _IQ3, 17500): (193536, False),
    ("cuda-linux", _IQ3, 17600): (141824, False),
    ("cuda-linux", _IQ3, 17760): (65536, False),
    ("cuda-linux", _IQ3, 17900): (65536, False),
    ("cuda-win", _IQ3, 17500): (131072, True),
    ("cuda-win", _IQ3, 17700): (189184, False),
    ("cuda-win", _IQ3, 17800): (194304, False),
    ("cuda-win", _IQ3, 18000): (65536, False),
    ("cuda-win", _IQ3, 18100): (65536, False),
    ("cuda-linux", _Q4, 24160): (139008, True),
    ("cuda-linux", _Q4, 24500): (178432, False),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if not hasattr(os, "fork"):
        pytest.skip("the launch-plan harness forks")
    ids = {k: f"{k[0]}|{k[1]}|v24|g4|r64|free_{k[2]}" for k in _BEFORE}
    (got,) = H.plan_variants(
        tmp_path_factory.mktemp("spill_edge"),
        [(list(ids.values()), {})],
        profiles = {f"free_{k[2]}": {"free_mib": k[2], "total_mib": 24564} for k in _BEFORE},
    )
    out = {}
    for key, cid in ids.items():
        argv = got[cid][2]
        out[key] = SimpleNamespace(
            ctx = int(H.flag(argv, "-c", "--ctx-size")),
            slots = int(H.flag(argv, "--parallel", "-np")),
            drafter = str(H.flag(argv, "--spec-type") or "").startswith("draft-"),
        )
    return out


def test_no_plan_at_the_edge_loses_context(plans):
    lost = {}
    for key, (ctx, drafter) in _BEFORE.items():
        plan = plans[key]
        # A drafter the plan did not have may take a tenth of the context, the trim Auto allows elsewhere.
        share = 1 - lc._MTP_SLOT_CTX_TRIM if plan.drafter and not drafter else 1
        if plan.ctx < ctx * share:
            lost[key] = (ctx, plan)
    assert not lost


def test_the_plans_25213_was_made_for_stay(plans):
    plan = plans["cuda-linux", _Q4, 24160]
    assert (plan.slots, plan.drafter) == (2, True) and plan.ctx > 139008
    plan = plans["cuda-linux", _Q4, 24500]
    assert (plan.slots, plan.drafter) == (2, True)


@pytest.mark.parametrize(
    "early, plan, keeps",
    [
        ((150000, True), (131072, True), True),
        ((131071, True), (131072, True), False),
        ((89088, True), (131072, True), False),
        ((90000, True), (100000, False), True),
        ((89000, True), (100000, False), False),
        ((90000, False), (100000, False), False),
        ((90000, True), (100000, True), False),
    ],
)
def test_only_a_new_drafter_may_take_context(early, plan, keeps):
    early, plan = (
        auto_one_card.Plan(ctx, 2, drafter, True, False) for ctx, drafter in (early, plan)
    )
    assert lc._spill_edge_keeps_context(early, plan) is keeps


def _backend():
    return SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())


@pytest.mark.parametrize("second_ctx, passes", [(100000, 3), (200000, 2)])
def test_the_early_plan_is_planned_again_only_when_it_keeps_the_context(second_ctx, passes):
    seen = []

    @lc._plan_again_at_spill_edge
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        edge = getattr(lc._SPILL_EDGE_PLAN, "plan", None)
        weights_only = edge is not None and not edge.use_early
        seen.append(weights_only)
        plan = auto_one_card.Plan(second_ctx if weights_only else 150000, 2, True, True, False)
        if edge is None:
            raise lc._SpillEdgePlan(plan)
        edge.settle(plan)
        return True

    assert load(_backend(), None) is True
    assert seen == [False, True, False][:passes]
    assert lc._SPILL_EDGE_PLAN.plan is None


def test_a_cancel_between_the_plans_stops_the_load():
    backend, calls = _backend(), []

    @lc._plan_again_at_spill_edge
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        calls.append(1)
        self._cancel_event.set()
        raise lc._SpillEdgePlan(auto_one_card.Plan(1, 1, False, True, False))

    assert load(backend, None) is False and calls == [1]
    assert lc._SPILL_EDGE_PLAN.plan is None
