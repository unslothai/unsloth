# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto takes the longer context, but never for a smaller micro-batch."""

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


def _card(
    free,
    card = ("NVIDIA RTX 4000 Ada Generation", "8.9"),
    total = 20475,
):
    return {
        "total_mib": total,
        "free_mib": free,
        "ram_mib": 64793,
        "avail_mib": 62120,
        "cpus": 12,
        "phys": 6,
        "cuda_card": card,
    }


RTX_4090 = (("NVIDIA GeForce RTX 4090", "8.9"), 24564)
RTX_5090 = (("NVIDIA GeForce RTX 5090", "12.0"), 32607)
PROFILES = {
    "less": _card(17425),
    "edge": _card(17725),
    "4090_edge": _card(17900, *RTX_4090),
    "5090_less": _card(24900, *RTX_5090),
    "5090_slots": _card(25100, *RTX_5090),
    "5090_edge": _card(25250, *RTX_5090),
    "4090_two_typed": {**_card(17800, *RTX_4090), "n_parallel": 2},
    "4090_mapped": {**_card(17800, *RTX_4090), "load_mode": "mmap"},
    "4090_kv_in_ram": {**_card(17900, *RTX_4090), "extra_args": ["--no-kv-offload"]},
}


def _cell(name):
    if name.startswith("4090"):
        return f"cuda-linux|qwen4_35b_a3b_iq3xxs_v35|v24|g4|r64|{name}"
    if name.startswith("5090"):
        return f"cuda-linux|qwen4_35b_a3b_q4kxl_v35|v32|g4|r64|{name}"
    return f"cuda-linux|qwen4_35b_a3b_iq3xxs|v20|g4|r64|{name}"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = [_cell(name) for name in PROFILES]
    new, old = H.plan_variants(
        tmp_path_factory.mktemp("long_context"),
        [(cells, {}), (cells, {"UNSLOTH_MOE_EDGE_CTX": "0"})],
        PROFILES,
    )

    def shape(name, today = False):
        argv = (old if today else new)[_cell(name)][2]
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


@pytest.mark.parametrize("name", ["4090_edge", "5090_edge"])
def test_24_and_32_gb_cards_keep_the_long_context_too(plans, name):
    assert plans(name, True) == (65536, 2, "2048", "draft-dflash")
    ctx, *rest = plans(name)
    assert 100000 < ctx < 170000 and rest == [2, "2048", "draft-dflash"]


def test_a_little_more_free_memory_costs_at_most_a_quarter_of_the_context(plans):
    assert plans("5090_slots")[0] >= 0.75 * plans("5090_less")[0]


def test_two_typed_chats_lose_no_context_where_auto_starts_four(plans):
    ctx, slots, ubatch, drafter = plans("4090_two_typed")
    assert ctx > 100000 and (slots, ubatch, drafter) == (2, "2048", "draft-dflash")


def test_a_load_mode_set_by_hand_keeps_its_launch(plans):
    assert plans("4090_mapped")[:3] == plans("4090_mapped", True)[:3] == (65536, 2, "2048")


def test_kv_in_ram_set_by_hand_keeps_its_launch(plans):
    assert plans("4090_kv_in_ram") == plans("4090_kv_in_ram", True)


def test_only_a_whole_model_on_the_card_stands_over_the_limit():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _MoeEdgePlan

    today = Plan(173824, 2, True, True, False)
    for spilled in (True, False):
        with pytest.raises(_MoeEdgePlan) as again:
            _MoeEdgePlan().settle(today, max_ctx = 65536, spilled = spilled)
        assert again.value.off is not spilled


def test_a_longer_context_never_costs_the_micro_batch():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _MoeEdgePlan

    today, longer = Plan(65536, 2, True, True, True), Plan(151552, 4, True, True, True)
    again = _MoeEdgePlan(today, off = False, ubatch = 2048)
    again.settle(longer, ubatch = 2048)
    # A part of the longer context is tried with 2048 next, but not after 1024.
    for ubatch, length in ((1536, 151552), (1024, 0)):
        with pytest.raises(_MoeEdgePlan) as back:
            again.settle(longer, ubatch = ubatch)
        assert back.value.off and back.value.today == today and back.value.longer == length


def test_the_part_of_the_longer_context_keeps_what_todays_launch_has():
    from core.inference.auto_one_card import Plan
    from core.inference.llama_cpp import _LeastCtxPlan

    today, plan = Plan(65536, 2, True, True, False), Plan(107264, 2, True, True, False)
    again = _LeastCtxPlan(today, 107264, ubatch = 2048, spilled = True)
    again.settle(plan, 0.4, cached = True, ubatch = 2048)
    for worse, cached, ubatch in (
        (plan, False, 2048),
        (plan, True, 1536),
        (plan._replace(slots = 1), True, 2048),
        (plan._replace(drafter = False), True, 2048),
    ):
        with pytest.raises(_LeastCtxPlan) as back:
            again.settle(worse, 0.4, cached = cached, ubatch = ubatch)
        assert not back.value.on and back.value.today == today
