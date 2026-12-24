# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

pytestmark = pytest.mark.xdist_group("test_moe_edge_context")

_IQ3, _Q36 = "qwen4_35b_a3b_iq3xxs", "qwen36_35b_a3b_q4kxl"
_GEMMA, _INK = "gemma4_26b_a4b_q4kxl", "inkling2_mini_q4kxl"
_SWEEP = {
    _IQ3: (17500, 17600, 17700, 17760, 17900, 18000, 18200, 18600),
    _Q36: (22276, 22300, 22400, 22600, 22800, 23200, 23900),
    _GEMMA: (18600, 18800, 19000, 19600),
    _INK: (18200, 18600, 18800, 19200),
}
_CELLS = [
    (g, m, f)
    for g in ("cuda-linux", "cuda-win", "rocm-linux")
    for m, x in _SWEEP.items()
    for f in x
]
_LOW_RAM = [
    ("cuda-linux", _Q36, 22400, 16),
    ("cuda-linux", _INK, 18800, 16),
    ("cuda-win", _Q36, 22600, 16),
]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    if not hasattr(os, "fork"):
        pytest.skip(reason = "the launch-plan harness needs os.fork, which Windows does not have")
    ids = {
        k: f"{k[0]}|{k[1]}|v24|g4|r{k[3] if len(k) > 3 else 64}|free_{k[2]}"
        for k in _CELLS + _LOW_RAM
    }
    got = H.plan_variants(
        tmp_path_factory.mktemp("moe_edge"),
        [(list(ids.values()), {"UNSLOTH_MOE_EDGE_CTX": level}) for level in ("0", "")],
        profiles = {
            f"free_{f}": {"free_mib": f, "total_mib": 24564} for x in _SWEEP.values() for f in x
        },
    )

    def plan(argv):
        return SimpleNamespace(
            ctx = int(H.flag(argv, "-c", "--ctx-size")),
            slots = int(H.flag(argv, "--parallel", "-np")),
            drafter = str(H.flag(argv, "--spec-type") or "").startswith("draft-"),
            cache = H.flag(argv, "--moe-cache-mib"),
            argv = argv,
        )

    return [{k: plan(run[cid][2]) for k, cid in ids.items()} for run in got]


def test_no_plan_loses_context_slots_or_a_drafter(plans):
    off, one = plans
    for key, was in off.items():
        now = one[key]
        assert now.ctx >= was.ctx and now.slots >= was.slots and now.drafter >= was.drafter, key


def test_only_short_plans_on_the_card_change(plans):
    off, one = plans
    changed = {k for k in off if off[k].argv != one[k].argv}
    assert changed
    for key in changed:
        was, now = off[key], one[key]
        assert now.cache == "auto", key
        if key[1] != _IQ3:
            assert was.cache is None, key
            assert was.ctx <= lc._QWEN4_SPILL_CTX_CAP / lc._QWEN4_SPILL_CTX_GAIN, key
        assert now.ctx >= was.ctx * 2, key


def test_qwen36_with_a_desktop_on_the_card_keeps_its_context(plans):
    off, one = plans
    key = ("cuda-linux", _Q36, 22400)
    assert off[key].ctx < 20000 and one[key].ctx > 200000


def test_cutting_a_slot_does_not_undo_a_cached_spill(plans):
    off, one = plans
    key = ("cuda-linux", _Q36, 22276)
    assert (off[key].ctx < 16384, off[key].slots, off[key].cache) == (True, 1, None)
    assert (one[key].ctx > 200000, one[key].slots, one[key].cache) == (True, 2, "auto")


def test_too_little_ram_to_pin_the_experts_keeps_the_card(plans):
    off, one = plans
    for key in _LOW_RAM:
        assert off[key].cache is None and one[key].argv == off[key].argv, key
        assert one[key[:3]].cache == "auto", key


def test_only_the_timed_models_change(plans):
    off, one = plans
    changed = {(k[0].split("-")[0], k[1]) for k in off if off[k].argv != one[k].argv}
    assert changed == {(g, m) for g in ("cuda", "rocm") for m in (_Q36, _INK)} | {("rocm", _IQ3)}


@pytest.mark.parametrize(
    "today, with_its_slots, starts",
    [
        (
            (33024, 2, False),
            (125696, 2, False),
            (33024, 2, False),
        ),
        ((12800, 3, False), (115712, 3, False), (115712, 3, False)),
        ((9472, 1, True), (172288, 2, True), (172288, 2, True)),
        ((12800, 3, False), (8192, 3, False), (12800, 3, False)),
        ((12800, 3, True), (115712, 3, False), (12800, 3, True)),
    ],
)
def test_the_edge_rule_never_costs_slots_context_or_a_drafter(today, with_its_slots, starts):
    plan = lambda p: auto_one_card.Plan(*p, False, False)
    passes = []

    @lc._plan_again_for_moe_edge
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        edge = getattr(lc._MOE_EDGE_PLAN, "plan", None)
        passes.append(edge)
        if edge is None:
            raise lc._MoeEdgePlan()
        now = plan(today if edge.off else with_its_slots)
        assert edge.off or edge.slots == today[1]
        edge.settle(now)
        return now

    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    assert load(backend, None) == plan(starts)
    assert len(passes) == (3 if starts == with_its_slots or today[0] > 32768 else 4)
    assert lc._MOE_EDGE_PLAN.plan is None
    backend._cancel_event.set()
    assert load(backend, None) is False


def test_a_spill_without_the_pinned_cache_starts_todays_plan():
    today, spilled = (auto_one_card.Plan(c, 2, False, True, False) for c in (12800, 115712))
    lc._MoeEdgePlan(today, off = False).settle(spilled)
    with pytest.raises(lc._MoeEdgePlan) as again:
        lc._MoeEdgePlan(today, off = False).settle(spilled, uncached_spill = True)
    assert again.value.off and again.value.today == today
    again.value.settle(today)


def test_gemma_leaves_the_card_only_from_a_very_short_plan():
    # UD-Q3_K_XL on 16 GB: 8,192 to 15,104 tokens in one slot between two plans of 171,776 and 122,368 in two.
    assert "gemma4" in lc._MOE_EDGE_ARCHS
    for ctx, slots, stays in (
        (8192, 1, False),
        (15104, 1, False),
        (32768, 4, True),
        (54272, 2, True),
    ):
        today = auto_one_card.Plan(ctx, slots, slots == 1, False, False)
        with pytest.raises(lc._MoeEdgePlan) as again:
            lc._MoeEdgePlan().settle(today, max_ctx = lc._MOE_EDGE_GEMMA_MAX_CTX)
        assert again.value.off is stays and again.value.today == today


def test_a_plan_above_32k_stays_on_the_card(plans):
    off, one = plans
    kept = [k for k in off if k[1] == _Q36 and off[k].cache is None and off[k].ctx > 32768]
    assert kept and all(one[k].argv == off[k].argv for k in kept)


def test_radeon_cards_keep_the_long_context_too(plans):
    # Qwen3.6-35B-A3B on a RX 7900 XTX: 8,448 tokens with 22,276 MiB free, 248,832 with 22,200.
    off, one = plans
    key = ("rocm-linux", _Q36, 22276)
    assert (off[key].ctx < 16384, off[key].slots) == (True, 1)
    assert (one[key].ctx > 200000, one[key].slots, one[key].cache) == (True, 2, "auto")


def test_qwen4_on_a_radeon_is_not_capped_at_64k(plans):
    off, one = plans
    for free in (18000, 18200):
        was, now = (p["rocm-linux", _IQ3, free] for p in plans)
        assert (was.ctx, was.slots, was.cache) == (65536, 2, "auto")
        assert now.ctx > 130000 and (now.slots, now.cache, now.drafter) == (2, "auto", True)
    # With everything on the card nothing changes.
    key = ("rocm-linux", _IQ3, 18600)
    assert off[key].cache is None and one[key].argv == off[key].argv
