# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""The expert cache a little below the usual share."""

import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
    pytest.mark.xdist_group("test_moe_cache_from_less"),
]

_SWITCH = "UNSLOTH_MOE_CACHE_FROM_LESS"
_GEMMA = "cuda-linux|gemma4_26b_a4b_q4kxl|v10|g4|r64|"
_QWEN = "cuda-linux|qwen36_35b_a3b_q4kxl|v10|g4|r64|"
_GAIN = [(_GEMMA, 9050), (_GEMMA, 9300), (_QWEN, 7650), (_QWEN, 8100)]
_SMALLER_BATCH = [(_GEMMA, 9050), (_GEMMA, 9300)]
_SAME = [
    (_GEMMA, 9000),
    (_QWEN, 7500),
    (_GEMMA, 9400),
    (_QWEN, 8400),
    ("cuda-linux|gemma4_26b_a4b_q4kxl|v10|g3|r32|", 9300),
    ("cuda-linux|qwen36_35b_a3b_q4kxl|v08|g3|r32|", 7680),
    # Slower with the cache, or not measured.
    ("cuda-win|inkling2_mini_q4kxl|v16|g4|r64|", 9050),
    ("cuda-win|qwen36_35b_a3b_q4kxl|v10|g4|r64|", 8100),
    ("rocm-linux|qwen36_35b_a3b_q4kxl|v12|g4|r64|", 8100),
]
_SHORT_RAM = (_GEMMA, 9300, 15360)


def _shape(argv):
    keep = ("-c", "--parallel", "--ubatch-size", "--cache-type-k", "--spec-type")
    return tuple(H.flag(argv, flag) for flag in keep)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles, cells = {}, {}
    for point in [*_GAIN, *_SAME, _SHORT_RAM]:
        name = "less%d_%d" % (len(profiles), point[1])
        profiles[name] = {"free_mib": point[1]}
        if len(point) > 2:
            profiles[name]["avail_mib"] = point[2]
        cells[point] = point[0] + name
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    off, on = H.plan_variants(
        tmp_path_factory.mktemp("plans"),
        [(list(cells.values()), {_SWITCH: "0"}, release), (list(cells.values()), {}, release)],
        profiles,
    )
    return {point: (off[cell][2], on[cell][2]) for point, cell in cells.items()}


def test_the_cache_comes_a_little_earlier_and_nothing_else_changes(plans):
    for point in _GAIN:
        off, on = plans[point]
        assert H.flag(on, "--moe-cache-mib") == "auto", point
        if point in _SMALLER_BATCH:
            # Without the rule the cache is kept with a smaller micro-batch.
            assert H.flag(off, "--moe-cache-mib") == "auto", point
            assert int(H.flag(off, "--ubatch-size")) < int(H.flag(on, "--ubatch-size")), point
            continue
        assert H.flag(off, "--moe-cache-mib") is None, point
        assert _shape(on) == _shape(off), point


def test_other_launches_stay_the_same(plans):
    for point in [*_SAME, _SHORT_RAM]:
        off, on = plans[point]
        assert on == off, point
    assert H.flag(plans[_SHORT_RAM][1], "--moe-cache-mib") is None
