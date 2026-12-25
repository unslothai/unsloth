# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.auto_one_card import Plan  # noqa: E402

pytestmark = [
    pytest.mark.xdist_group("shared_ram_lookup_table"),
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness"),
]

PC = {
    "card": "AMD Radeon(TM) 8060S Graphics",
    "total_mib": 31906,
    "free_mib": 31438,
    "ram_mib": 63812,
    "avail_mib": 61412,
}
ROCM = {**PC, "rocm_torch": "gfx1151", "apu_pool_mib": (31438, 31906)}
CELLS = {
    "small": "rocm-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_rocm",
    "slots": "vulkan-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_vulkan",
    "large": "rocm-linux|qwen4_35b_a3b_q4kxl|v31|g5|r64|strix_rocm",
    "little_ram": "rocm-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_little_ram",
    "cache_12gb": "rocm-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_cache_12gb",
    "cache_20gb": "rocm-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_cache_20gb",
    "cache_no_limit": "rocm-linux|qwen4_35b_a3b_iq3xxs|v31|g5|r64|strix_cache_no_limit",
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    profiles = {
        "strix_rocm": ROCM,
        "strix_vulkan": {**PC, "igpu": True},
        "strix_little_ram": {**ROCM, "avail_mib": 34000},
        "strix_cache_12gb": {**ROCM, "extra_args": ["--cache-ram", "12288"]},
        "strix_cache_20gb": {**ROCM, "extra_args": ["--cache-ram", "20480"]},
        "strix_cache_no_limit": {**ROCM, "extra_args": ["--cache-ram", "-1"]},
    }
    root = tmp_path_factory.mktemp("shared_table")
    (new,) = H.plan_variants(root, [(list(CELLS.values()), {})], profiles)

    def plan(name):
        argv = new[CELLS[name]][2]
        num = lambda flag: int(H.flag(argv, flag) or 1)
        return num("-c"), num("--parallel"), "draft-" in str(H.flag(argv, "--spec-type"))

    return plan


def test_a_model_that_fits_beside_its_table_gets_the_pool(plans):
    ctx, slots, drafter = plans("small")
    assert ctx > 300000 and slots == 1 and drafter


def test_the_chat_slots_stay(plans):
    ctx, slots, drafter = plans("slots")
    assert ctx > 201216 and slots == 4 and drafter


def test_a_plan_that_would_lose_something_stays(plans):
    assert plans("large") == (208384, 4, True)


def test_ram_that_cannot_hold_both_charges_the_table(plans):
    assert plans("little_ram")[0] < 100000


def test_a_typed_prompt_cache_keeps_its_ram(plans):
    assert plans("cache_12gb")[0] > 300000
    assert plans("cache_20gb")[0] < 250000  # room for a part of the table
    assert plans("cache_no_limit")[0] < 100000


def test_only_the_table_in_plain_ram_counts():
    table, words = "per_layer_token_embd.weight", {"token_embd.weight": 286 << 20}
    small = {table: 11520258048}
    assert lc._plain_ram_tables(("qwen4exp", {**small, **words}, 0)) == ("qwen4exp", small, 0)
    assert lc._plain_ram_tables(("qwen4exp", {table: 21760487424, **words}, 0))[1] == {}
    assert lc._plain_ram_tables(("inkling2", words, 0)) is None


@pytest.mark.parametrize(
    "plan, spilled, cache, stays",
    [
        (Plan(200000, 4, True, True, True), False, 8192, False),
        (Plan(200000, 1, True, True, True), False, 8192, True),
        (Plan(100000, 4, True, True, True), False, 8192, True),
        (Plan(200000, 4, False, True, True), False, 8192, True),
        (Plan(200000, 4, True, True, True), True, 8192, True),
        (Plan(200000, 4, True, True, True), False, 3838, True),
    ],
)
def test_the_older_plan_starts_unless_the_new_one_keeps_all_of_it(plan, spilled, cache, stays):
    today = Plan(150000, 4, True, True, False)
    again = lc._SharedTablePlan(today, 8192)
    if not stays:
        assert again.settle(plan, spilled, cache) is None
        return
    with pytest.raises(lc._SharedTablePlan) as found:
        again.settle(plan, spilled, cache)
    assert found.value.today == today and not found.value.on
    assert found.value.settle(plan, spilled, cache) is None
