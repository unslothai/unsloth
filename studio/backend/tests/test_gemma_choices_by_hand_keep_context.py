# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Gemma 4 keeps its longer context where MTP, a draft length or a micro-batch is chosen by hand. A longer chat needs more
RAM to be parked: chats that are parked today stay parked."""

import sys

import _launch_plan_harness as H
import pytest

linux = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
_SWITCH = "UNSLOTH_GEMMA_CHOSEN_MTP_CTX"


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
def test_mtp_chosen_by_hand_keeps_the_context_and_the_parked_chats(tmp_path):
    cases = {
        ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 25600): ((142592, 3696), (154624, 3734)),
        ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 43008): ((186880, 7704), (208384, 8352)),
    }
    check(tmp_path, cases, _SWITCH, spec = "mtp")


@linux
def test_a_micro_batch_chosen_by_hand_grows_as_far_as_the_chats_can_be_parked(tmp_path):
    cases = {
        ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 19456): ((145664, 2188), (182528, 2383)),
        ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 37888): ((135168, 6424), (159232, 7062)),
        ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 49152): ((135168, 9240), (169984, 9240)),
    }
    check(tmp_path, cases, _SWITCH, n_ubatch = 2048)


@linux
@pytest.mark.parametrize(
    "chosen, cases",
    [
        (
            {"spec": "mtp"},
            {
                ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 23552): ((142592, 3499), (142592, 3499)),
                ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 41984): ((186880, 7683), (203264, 8193)),
            },
        ),
        (
            {"n_ubatch": 2048},
            {
                ("gemma4_26b_a4b_q4kxl", 24, 32, 2, 18432): ((145664, 2001), (157440, 2123)),
                ("gemma4_26b_a4b_q4kxl", 24, 64, 4, 36864): ((135168, 6312), (150272, 6783)),
            },
        ),
    ],
    ids = ["mtp", "micro_batch"],
)
def test_chats_parked_only_by_the_wider_share_stay_parked(tmp_path, chosen, cases):
    check(tmp_path, cases, _SWITCH, **chosen)


@linux
def test_a_draft_length_set_by_hand_keeps_the_context(tmp_path):
    profiles = {
        f"d{depth}s{slots}": {"n_parallel": slots, "spec": "mtp", "depth": depth}
        for depth in (1, 3, 4)
        for slots in (2, 4)
    }
    ids = [f"rocm-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|{p}" for p in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path / "plans", [(ids, {_SWITCH: "0"}, release), (ids, {}, release)], profiles
    )
    for i in ids:
        before, after = off[i][2], on[i][2]
        at = before.index("-c") + 1
        assert int(after[at]) > int(before[at]) * 1.08
        assert before[:at] + before[at + 1 :] == after[:at] + after[at + 1 :]


@linux
def test_the_12b_model_on_a_12_gb_card_keeps_its_parked_chats_too(tmp_path):
    cases = {
        ("gemma4_12b_q4kxl", 12, 32, 2, 18432): ((155648, 1964), (179712, 2109)),
        ("gemma4_12b_q4kxl", 12, 64, 4, 38912): ((146944, 6702), (169472, 7092)),
        ("gemma4_12b_q4kxl", 12, 32, 2, 17408): ((155648, 0), (179712, 0)),
        ("gemma4_12b_q4kxl", 12, 64, 4, 58368): ((146944, 11566), (169472, 11324)),
    }
    check(tmp_path, cases, "UNSLOTH_GEMMA12_SHARED_MTP_CTX")
