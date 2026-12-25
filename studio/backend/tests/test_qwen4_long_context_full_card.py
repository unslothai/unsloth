# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where Qwen4 just does not fit one NVIDIA card with its context, Auto stopped at 65,536 tokens, although a card with a little
less free memory got more than twice as much. It now takes the longer context, but never for a smaller micro-batch."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

pytestmark = [
    pytest.mark.xdist_group("qwen4_long_context_full_card"),
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness"),
]


def _card(free):
    return {
        "total_mib": 20475,
        "free_mib": free,
        "ram_mib": 64793,
        "avail_mib": 62120,
        "cpus": 12,
        "phys": 6,
        "cuda_card": ("NVIDIA RTX 4000 Ada Generation", "8.9"),
    }


PROFILES = {"less": _card(17425), "edge": _card(17725)}
CELL = "cuda-linux|qwen4_35b_a3b_iq3xxs|v20|g4|r64|"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = [CELL + name for name in PROFILES]
    new, old = H.plan_variants(
        tmp_path_factory.mktemp("long_context"),
        [(cells, {}), (cells, {"UNSLOTH_MOE_EDGE_CTX": "0"})],
        PROFILES,
    )

    def shape(name, today = False):
        argv = (old if today else new)[CELL + name][2]
        return (
            int(H.flag(argv, "-c")),
            int(H.flag(argv, "--parallel")),
            H.flag(argv, "--ubatch-size"),
            H.flag(argv, "--spec-type"),
        )

    return shape


def test_a_little_more_free_memory_keeps_the_long_context(plans):
    ctx, slots, ubatch, drafter = plans("edge", True)
    assert (ctx, slots, drafter) == (65536, 2, "draft-dflash")
    got = plans("edge")
    assert got[0] > 130000 and got[1] >= slots and got[2:] == (ubatch, drafter)
    assert plans("less")[0] > 130000


def test_a_longer_context_never_costs_the_micro_batch():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _MoeEdgePlan

    today, longer = Plan(65536, 2, True, True, True), Plan(151552, 4, True, True, True)
    again = _MoeEdgePlan(today, off = False, ubatch = 2048)
    again.settle(longer, ubatch = 2048)
    with pytest.raises(_MoeEdgePlan) as back:
        again.settle(longer, ubatch = 1024)
    assert back.value.off and back.value.today == today
