# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import _launch_plan_harness as H
import pytest

SWITCH = "UNSLOTH_GEMMA26_VK_ROOM"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_gemma4_26b_on_a_24_gb_vulkan_card_keeps_32_mib_more(tmp_path):
    arms = {
        "vkroom": {},
        "vkroomoff": {"env": {SWITCH: "0"}},
        "vkroomuser": {"extra_args": ("-c", "151296")},
        # A desktop on the card: the K/V is q8_0 then and enough memory stays free.
        "vkroomdesk": {"free_mib": 22900, "total_mib": 24560},
        # Just above 131,072 tokens: the same 32 MiB.
        "vkroomedge": {"free_mib": 23390},
        "vkroomedgeoff": {"free_mib": 23390, "env": {SWITCH: "0"}},
    }
    cell = "{}|gemma4_26b_a4b_q4kxl|{}|g4|r{}|{}".format
    groups = ("vulkan-linux", "vulkan-win")
    here = [(g, "v24", r) for g in groups for r in (32, 64)]
    other = [("vulkan-linux", v, 32) for v in ("v16", "v32")] + [("cuda-linux", "v24", 32)]
    ids = [cell(*k, a) for k in here for a in arms]
    ids += [cell(*k, a) for k in other for a in ("vkroom", "vkroomoff")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    plans = H.plan_variants(tmp_path, [(ids, {}, release)], {**H.PROFILES, **arms})[0]
    argv = {i: plans[i][0]["argv"] for i in ids}
    for k in here:
        new, off = argv[cell(*k, "vkroom")], argv[cell(*k, "vkroomoff")]
        assert (H.flag(new, "-c"), H.flag(off, "-c")) == ("150016", "151296"), k
        same = ["150016" if a == "-c" else b for a, b in zip(["", *off], off)]
        assert H.normalize(new, None) == H.normalize(same, None), k
        assert H.flag(argv[cell(*k, "vkroomuser")], "-c") == "151296", k
        desk = argv[cell(*k, "vkroomdesk")]
        assert (H.flag(desk, "-c"), H.flag(desk, "--cache-type-k")) == ("154368", "q8_0"), k
        edge, off = (int(H.flag(argv[cell(*k, a)], "-c")) for a in ("vkroomedge", "vkroomedgeoff"))
        assert (off - edge, edge < 131072 < off) == (1280, True), (k, edge, off)
    for k in other:
        new, off = argv[cell(*k, "vkroom")], argv[cell(*k, "vkroomoff")]
        assert H.normalize(new, None) == H.normalize(off, None), k
