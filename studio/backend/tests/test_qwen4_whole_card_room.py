# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import _launch_plan_harness as H
import pytest

SWITCH = "UNSLOTH_QWEN4_WHOLE_ROOM"
RTX_5090 = {"cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"), "total_mib": 32607}
RTX_4090 = {"cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "total_mib": 24564}
RTX_6000 = {"cuda_card": ("NVIDIA RTX 6000 Ada Generation", "8.9"), "total_mib": 49140}
CARDS = {
    "5090": {**RTX_5090, "free_mib": 32000},
    "5090edge": {**RTX_5090, "free_mib": 29850},  # Windows: 134,400 tokens, stops at 131,072
    "5090pad": {**RTX_5090, "free_mib": 27400},  # 303,360 tokens: stays above 300,000, same kernels
    "4090": {**RTX_4090, "free_mib": 24000},
    "5090desk": {**RTX_5090, "free_mib": 28700},  # q8_0 there, 575 MiB stay free
    "6000": {**RTX_6000, "free_mib": 48500},  # 3% of 48 GB is more than the room
}
CELL = "{}|qwen4_35b_a3b_{}|{}|g4|r64|{}".format
# group, file, card -> 256-token steps that Auto gives up
CASES = {
    ("cuda-linux", "q4kxl", "v32", "5090"): 0,  # the picture encoder waits in RAM
    ("cuda-win", "q4kxl", "v32", "5090"): 22,
    ("cuda-linux", "q4kxl", "v32", "5090edge"): 0,
    ("cuda-win", "q4kxl", "v32", "5090edge"): 6,
    ("cuda-linux", "iq3xxs", "v32", "5090"): 28,
    ("cuda-linux", "iq3xxs", "v32", "5090pad"): 0,
    ("cuda-linux", "iq3xxs", "v24", "4090"): 28,
    ("cuda-win", "iq3xxs", "v24", "4090"): 22,
    ("cuda-linux", "q4kxl", "v32", "5090desk"): 0,
    ("cuda-linux", "q4kxl", "v24", "4090"): 0,  # experts in RAM
    ("cuda-linux", "q4kxl", "v48", "6000"): 0,
}

# Without pictures only 24 GB on Linux had less than 256 MiB left.
NO_PICTURES = {
    ("cuda-linux", "q4kxl", "v32", "5090"): 0,
    ("cuda-win", "q4kxl", "v32", "5090"): 0,
    ("cuda-linux", "iq3xxs", "v24", "4090"): 10,
    ("cuda-win", "iq3xxs", "v24", "4090"): 0,
}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_qwen4_whole_on_the_card_leaves_room_for_other_programs(tmp_path):
    arms = {}
    for name, card in CARDS.items():
        arms[name] = card
        arms[name + "_off"] = {**card, "env": {SWITCH: "0"}}
        arms[name + "_text"] = {**card, "disable_vision": True}
        arms[name + "_text_off"] = {**arms[name + "_text"], "env": {SWITCH: "0"}}
        arms[name + "_typed"] = {**card, "extra_args": ("-c", "200000")}
        arms[name + "_typed_off"] = {**arms[name + "_typed"], "env": {SWITCH: "0"}}
    ids = [
        CELL(g, m, v, c + tail)
        for g, m, v, c in CASES
        for tail in ("", "_off", "_typed", "_typed_off")
    ]
    ids += [
        CELL(g, m, v, c + tail) for g, m, v, c in NO_PICTURES for tail in ("_text", "_text_off")
    ]
    plans = H.plan_variants(
        tmp_path, [(ids, {}, {"LAUNCH_PLAN_RELEASE": "1"})], {**H.PROFILES, **arms}
    )[0]
    argv = {i: plans[i][0]["argv"] for i in ids}
    env = {i: {**plans[i][0]["env_added"], SWITCH: ""} for i in ids}
    cases = [(*k, "", steps) for k, steps in CASES.items()]
    cases += [(*k, "_text", steps) for k, steps in NO_PICTURES.items()]
    for g, m, v, c, kind, steps in cases:
        new, off = (argv[CELL(g, m, v, c + kind + tail)] for tail in ("", "_off"))
        ctx = int(H.flag(off, "-c")) - steps * 256
        assert int(H.flag(new, "-c")) == ctx, (g, m, c, H.flag(off, "-c"))
        assert env[CELL(g, m, v, c + kind)] == env[CELL(g, m, v, c + kind + "_off")], (g, m, c)
        # Nothing else of the launch moves; the room for saved chats follows the context.
        moves = ("-c", "--cache-ram")
        new, off = (
            [a for a, before in zip(x, ["", *x]) if a not in moves and before not in moves]
            for x in (new, off)
        )
        assert H.normalize(new, None) == H.normalize(off, None), (g, m, c)
    for g, m, v, c in CASES:
        typed, before = (argv[CELL(g, m, v, c + tail)] for tail in ("_typed", "_typed_off"))
        assert H.normalize(typed, None) == H.normalize(before, None), (g, m, c)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_second_card_does_not_cost_the_launch_of_the_best_one(tmp_path):
    """Studio plans for both cards and for the best one, which the room makes shorter."""
    pairs = ("rtx4090+gtx1660", "rtx4090+rtx3090")
    profiles = dict(H.PROFILES)
    profiles.update((p + "_text", {**H.PROFILES[p], "disable_vision": True}) for p in pairs)
    ids = [CELL("cuda-linux", "iq3xxs", "v24", p + kind) for p in pairs for kind in ("", "_text")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(ids, {SWITCH: value}, release) for value in ("1", "0")]
    on, off = H.plan_variants(tmp_path, runs, profiles)
    for i in ids:
        new, old = on[i][0], off[i][0]
        assert int(H.flag(new["argv"], "-c")) < int(H.flag(old["argv"], "-c")), i
        for flag in ("--ubatch-size", "--cache-type-k", "--spec-draft-n-max", "--fit"):
            assert H.flag(new["argv"], flag) == H.flag(old["argv"], flag), (i, flag)
        assert {**new["env_added"], SWITCH: ""} == {**old["env_added"], SWITCH: ""}, i


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_projector_in_ram_keeps_less_room_but_not_none(tmp_path):
    cell = CELL("cuda-linux", "iq3xxs", "v24", "ram")
    laptop = {"cuda_card": ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0"), "total_mib": 24463}
    profiles = {**H.PROFILES, "ram": {**laptop, "free_mib": 22500}}
    plan = H.plan_variants(tmp_path, [([cell], {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)[0]
    argv = plan[cell][0]["argv"]
    assert "--no-mmproj-offload" in argv
    # 180,480 with the usual 3% of the card free, 737 MiB.
    assert int(H.flag(argv, "-c")) == 177920
