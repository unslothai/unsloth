# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""With several slots, waiting chats are parked in RAM. Where the usual share of RAM just misses a full context for each,
parking takes a little more instead of being switched off."""

import sys

from core.inference import llama_server_preempt as preempt
import _launch_plan_harness as H
import pytest

linux = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
_SWITCH = "UNSLOTH_PARK_WIDER_SHARE"


def _facts(plan):
    return tuple(int(H.flag(plan[2], flag) or 0) for flag in ("-c", "--preempt-ram"))


def check(tmp_path, cases, switch, **profile):
    """cases: (model, card, PC, slots, MiB of RAM available) -> (context, --preempt-ram) with the switch off and on."""
    profiles = {
        f"park{i}": {"n_parallel": slots, "avail_mib": ram, **profile}
        for i, (_, _, _, slots, ram) in enumerate(cases)
    }
    ids = [
        f"cuda-linux|{model}|v{card}|g4|r{pc}|park{i}"
        for i, (model, card, pc, _, _) in enumerate(cases)
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path / "plans", [(ids, {switch: "0"}, release), (ids, {}, release)], profiles
    )
    got = {case: (_facts(off[i]), _facts(on[i])) for case, i in zip(cases, ids)}
    assert got == cases


@linux
def test_auto_keeps_its_context_and_the_parked_chats(tmp_path):
    cases = {
        ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 25600): ((154624, 0), (154624, 3734)),
        ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 43008): ((208384, 0), (208384, 8352)),
        # Far too little RAM, and RAM for all: nothing changes.
        ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 12288): ((154624, 0), (154624, 0)),
        ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 60416): ((208384, 12056), (208384, 12056)),
    }
    check(tmp_path, cases, _SWITCH)


@linux
def test_a_little_more_free_vram_no_longer_ends_parking(tmp_path):
    # With a little less free memory the context is shorter and the chats were parked already.
    cases = [
        ("gemma4_12b_q4kxl", 16, 64, 30720, 14784, {"n_parallel": 2, "total_mib": 16384}),
        ("gemma4_26b_a4b_q4kxl", 24, 32, 28160, 19232, {"total_mib": 20480}),
    ]
    profiles = {
        f"park{i}": {**H.PROFILES["auto"], "avail_mib": ram, "free_mib": free, **own}
        for i, (_, card, _, ram, free, own) in enumerate(cases)
    }
    ids = [f"cuda-linux|{m}|v{card}|g4|r{pc}|park{i}" for i, (m, card, pc, *_) in enumerate(cases)]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path / "plans", [(ids, {_SWITCH: "0"}, release), (ids, {}, release)], profiles
    )
    for i in ids:
        before, after = off[i][2], on[i][2]
        assert "--preempt-ram" not in before
        at = after.index("--preempt-ram")
        assert after[:at] + after[at + 2 :] == before, "only parking comes back"


def test_the_wider_share_only_fills_the_gap_and_leaves_the_reserve():
    def mib(
        pool,
        available,
        total = 65536,
        wide = True,
    ):
        return preempt.preempt_ram_mib(
            target_pool_bytes = pool << 20,
            draft_pool_bytes = 0,
            slots = 3,
            available_mib = available,
            total_mib = total,
            every_slot = True,
            wide = wide,
        )

    # Two parked chats need 2 x (4,000 + 64) = 8,128 MiB.
    assert mib(4000, 40000) == mib(4000, 40000, wide = False) == 10000
    assert mib(4000, 32000, wide = False) == 0
    assert mib(4000, 32000) == 8128
    assert mib(4000, 29000) == 0, "more than the wider share"
    # 15% of the PC's RAM stays free first.
    assert mib(4000, 32000, total = 32000 * 5) == 0
