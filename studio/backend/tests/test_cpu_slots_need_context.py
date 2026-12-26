# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""On a PC without a graphics card a little more free RAM must not replace two long chats with four short ones."""

import sys

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")

_GEMMA = "cpu-linux|gemma4_12b_q4kxl|v00|g0|r16|"
_QWEN = "cpu-linux|qwen38_27b_q4kxl|v00|g0|r32|"
# (cell, available MiB) -> (context, slots) without and with the rule
_WANT = {
    (_GEMMA, 13677): ((65536, 2), (65536, 2)),
    (_GEMMA, 13678): ((16384, 4), (65536, 2)),
    (_GEMMA, 13926): ((31232, 4), (65536, 2)),
    # From 32K on, four slots stay.
    (_GEMMA, 14000): ((35584, 4), (35584, 4)),
    # Two slots would not double the context here.
    (_QWEN, 22500): ((28160, 4), (28160, 4)),
}


def test_four_slots_need_a_useful_context(tmp_path):
    profiles, cells = {}, {}
    for (prefix, mib), _ in _WANT.items():
        name = f"cpu_avail{mib}"
        profiles[name] = {"avail_mib": mib, "disable_vision": True}
        cells[prefix, mib] = prefix + name
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    ids = list(cells.values())
    off, on = H.plan_variants(
        tmp_path,
        [(ids, {"UNSLOTH_CPU_MANY_SLOTS_NEED_CTX": "0"}, release), (ids, {}, release)],
        profiles,
    )

    def facts(plan):
        return int(H.flag(plan[2], "-c")), int(H.flag(plan[2], "--parallel"))

    assert {k: (facts(off[c]), facts(on[c])) for k, c in cells.items()} == _WANT
