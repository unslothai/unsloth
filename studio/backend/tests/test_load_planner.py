# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from core.inference import load_planner as lp  # noqa: E402
from core.inference.load_planner import CacheHost, DrafterFit  # noqa: E402

GIB = 1024**3


@pytest.mark.parametrize("module", ["load_planner", "load_tuning"])
def test_the_planner_cannot_reach_the_host(module):
    tree = ast.parse((BACKEND / "core" / "inference" / f"{module}.py").read_text(encoding = "utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported <= {"__future__", "dataclasses", "enum", "re", "typing"}


def _subset(
    usable,
    *,
    fixed_mib = 1000,
    ctx_mib = lambda c: c / 64,
    card_mib = lambda c: c / 128,
):
    return lp.SubsetFacts(
        usable_mib = tuple(usable),
        fixed_bytes = fixed_mib * lp.MIB,
        ctx_bytes = lambda c: int(ctx_mib(c) * lp.MIB),
        device_reserve_bytes = lambda c: int(card_mib(c) * lp.MIB),
    )


def test_a_context_that_fits_is_kept():
    assert lp.fit_subset(_subset([4000, 4000]), 65536) == 65536


def test_memory_for_more_chats_widens_the_pool_but_not_a_card():
    facts = _subset([2000], ctx_mib = lambda _c: 1100)
    assert not facts.fits_pool(8192)
    facts = dataclasses.replace(facts, extra_mib = 100.0)
    assert facts.fits_pool(8192) and facts.holds(8192)
    assert not dataclasses.replace(facts, device_reserve_bytes = lambda _c: 2050 * lp.MIB).holds(8192)


def test_a_small_card_shortens_the_context_the_pool_would_allow():
    facts = _subset([8000, 256])
    assert facts.fits_pool(65536)
    assert lp.fit_subset(facts, 65536) == 32768


def test_a_fixed_context_is_refused_rather_than_shortened():
    facts = _subset([8000, 256])
    assert lp.fit_subset(facts, 65536, fixed_ctx = True) is None
    assert lp.fit_subset(facts, 32768, fixed_ctx = True) == 32768


def test_no_fit_on_a_full_pool_or_below_the_smallest_context():
    assert lp.fit_subset(_subset([1500]), 65536) is None
    assert lp.fit_subset(_subset([8000, 10]), 65536) is None


def test_a_context_of_zero_is_no_fit_when_a_card_misses_its_reserve():
    facts = _subset([8000, 10], card_mib = lambda _c: 100)
    assert lp.fit_subset(facts, 0) is None


def test_a_card_over_its_budget_does_not_reduce_the_pool():
    assert _subset([4000, -500]).budget_mib == 4000


def test_a_context_past_a_price_drop_is_found():
    # The price falls at 40,000, so a plain bisection from the middle would stop below it.
    cost = lambda c: 100 if 40_000 <= c <= 50_000 else c / 100  # noqa: E731
    fits = lambda c: cost(c) <= 100  # noqa: E731
    assert lp.largest_fitting_ctx(8192, 65536, fits, (40_000,)) == 50_000
    assert lp.largest_fitting_ctx(8192, 65536, lambda _c: False) is None


RANKED = [(0, 9000), (1, 8000), (2, 7000)]


def test_subsets_grow_from_the_floor():
    assert lp.tiered_subsets(RANKED, 2, None) == [(2, RANKED[:2]), (3, RANKED)]


def test_discrete_cards_go_first_only_if_they_give_up_nothing():
    tier = [(1, 8000), (2, 7000)]
    scores = {(0,): 100, (1,): 40, (1, 2): 100}
    score = lambda _n, sub: (scores.get(tuple(i for i, _f in sub), 0),)  # noqa: E731
    order = [[i for i, _f in sub] for _n, sub in lp.tiered_subsets(RANKED, 1, tier, score)]
    assert order == [[1, 2], [0], [0, 1], [0, 1, 2]]


def test_the_first_subset_that_keeps_every_weight_wins():
    fits = {1: None, 2: 40_000, 3: 90_000}
    plan = lp.plan_resident(
        lp.tiered_subsets(RANKED, 1, None), lambda n, _s: fits[n], lambda _ctx: 0
    )
    assert plan == lp.ResidentPlan(RANKED[:2], 40_000)


def test_a_subset_is_given_up_for_the_longer_context_of_a_spill():
    subsets = lp.tiered_subsets(RANKED, 1, None)
    plan = lp.plan_resident(subsets, lambda n, _s: 20_000 * n, lambda c: 65536 * (c < 30_000))
    assert (plan.subset, plan.ctx) == (RANKED[:2], 40_000)
    assert plan.spilled_for_ctx == ((20_000, 65536),)
    none = lp.plan_resident(subsets, lambda n, _s: 20_000 * n, lambda _c: 0, min_ctx = 70_000)
    assert none == lp.ResidentPlan(None, 0)


def _slots(ctx_at, **kw):
    """``ctx_at``: slots -> context beside the drafter, for a model that reaches 100,000 alone."""
    facts = dict(
        placements = [(1, 100_000, 8000.0, 0)],
        slots = 4,
        min_slots = 1,
        fixed_ctx = False,
        ctx_with_drafter = lambda _n, _ctx, _budget, slots, _ckpts: ctx_at.get(slots, 0),
        reach = lambda _n, _budget, slots, _ckpts: ctx_at.get(slots, 0),
        one_slot_trim = 0.1,
        goal_ctx = 131072,
    )
    return lp.plan_drafter_slots(lp.DrafterSlotFacts(**{**facts, **kw}))


def test_the_most_slots_that_keep_the_context_win():
    plan = _slots({3: 90_000, 2: 100_000, 1: 100_000})
    assert (plan.choice.slots, plan.choice.ctx, plan.choice.target_ctx) == (2, 100_000, 100_000)


def test_only_one_slot_may_trim_the_context():
    assert _slots({2: 95_000, 1: 95_000}).choice.slots == 1
    assert _slots({1: 89_000}).choice is None
    assert _slots({1: 95_000}, fixed_ctx = True).choice is None


def test_more_slots_win_within_the_near_share():
    plan = _slots({2: 97_000, 1: 100_000}, near_share = 0.05)
    assert (plan.choice.slots, plan.strict_slots) == (2, 1)
    assert _slots({2: 94_000, 1: 100_000}, near_share = 0.05).choice.slots == 1


def test_a_near_share_of_zero_keeps_more_slots_at_an_equal_trimmed_context():
    plan = _slots({2: 95_000, 1: 95_000}, near_share = 0.0)
    assert (plan.choice.slots, plan.strict_slots) == (2, 1)
    assert _slots({2: 94_999, 1: 95_000}, near_share = 0.0).choice.slots == 1


def test_each_slot_count_is_priced_at_its_own_budget():
    fits = {
        "ctx_with_drafter": lambda _n, ctx, budget, slots, _c: ctx if budget >= 4000 * slots else 0,
        "reach": lambda _n, budget, _s, _c: int(budget),
    }
    assert _slots({}, **fits).choice.slots == 2
    wider = _slots({}, **fits, budget_at = lambda place, slots: place[2] + 4000 * (slots == 3))
    assert (wider.choice.slots, wider.choice.reach) == (3, 12_000)


def test_a_rounded_one_slot_fit_is_a_close_call():
    plan = _slots({1: 95_000}, one_slot_keeps = lambda *_a: False)
    assert plan.close_call and plan.choice is None


def test_fewer_slots_must_beat_the_shortened_context():
    assert _slots({3: 60_000, 2: 70_000}, shrunk_ctx = 65_000).choice.slots == 2
    assert _slots({3: 60_000, 2: 70_000}, shrunk_ctx = 70_000).choice is None


def test_context_past_the_launch_limit_does_not_cost_slots():
    ctx = {3: 100_000, 1: 100_000}
    reach = lambda _n, _b, slots, _c: {3: 110_000, 1: 200_000}[slots]  # noqa: E731
    assert _slots(ctx, reach = reach).choice.slots == 1
    assert _slots(ctx, reach = reach, max_ctx = 100_000).choice.slots == 3


@pytest.mark.parametrize(
    "model_fits, both_fit, may_shrink, fit",
    [
        (True, True, True, DrafterFit.KEEP),
        (False, False, True, DrafterFit.KEEP),
        (True, False, True, DrafterFit.SHRINK_CTX),
        (True, False, False, DrafterFit.DROP),
    ],
)
def test_the_drafter_is_dropped_only_when_it_costs_a_resident_model(
    model_fits, both_fit, may_shrink, fit
):
    got = lp.plan_drafter(model_fits = model_fits, both_fit = both_fit, may_shrink_ctx = may_shrink)
    assert got is fit


def _never(*_a):
    raise AssertionError("this price is not needed")


# A pinned load that fits; every price that would run a host fit fails the test.
PINNED = lp.CacheHostFacts(
    pinned_fits = True,
    lazy_table = True,
    stays_mapped = False,
    pin_refused = False,
    may_size_prompt_cache = False,
    may_pin = _never,
    pin_with_cache_fits = _never,
    has_table = True,
    lent = False,
    maps_experts = True,
    has_experts = True,
    prompt_cache_priced = True,
    prompt_cache_named = False,
    mapped_cache_allowed = True,
    lowram_cache_allowed = True,
    keeps_rocm_pin = False,
    mapped_fits = _never,
    pageable_ok = _never,
    mapped_short_fits = _never,
    uncopied_fits = _never,
)
MAPPED = dataclasses.replace(
    PINNED,
    stays_mapped = True,
    pin_refused = True,
    may_pin = lambda: False,
    mapped_fits = lambda: None,
    pageable_ok = lambda: True,
    mapped_short_fits = lambda: False,
    uncopied_fits = lambda: False,
)


@pytest.mark.parametrize(
    "base, change, host",
    [
        (PINNED, {}, CacheHost.PINNED),
        (PINNED, dict(pinned_fits = False), CacheHost.NO_RAM),
        (
            MAPPED,
            dict(may_pin = lambda: True, pin_with_cache_fits = lambda: True),
            CacheHost.PINNED_FOR_CACHE,
        ),
        (MAPPED, dict(lent = True, mapped_fits = _never), CacheHost.NO_LENT_UPLOADS),
        (MAPPED, dict(mapped_fits = lambda: False), CacheHost.MAPPED),
        (
            MAPPED,
            dict(mapped_fits = lambda: False, pageable_ok = lambda: False),
            CacheHost.NO_PAGEABLE,
        ),
        (MAPPED, dict(mapped_short_fits = lambda: True), CacheHost.MAPPED_SHORT),
        (
            MAPPED,
            dict(pinned_fits = False, uncopied_fits = lambda: True),
            CacheHost.MAPPED_UNCOPIED,
        ),
        (
            MAPPED,
            dict(pinned_fits = False, uncopied_fits = _never, prompt_cache_named = True),
            CacheHost.NO_RAM,
        ),
        (
            MAPPED,
            dict(keeps_rocm_pin = True, mapped_short_fits = _never, uncopied_fits = _never),
            CacheHost.NO_PIN,
        ),
        (MAPPED, dict(mapped_cache_allowed = False, mapped_fits = _never), CacheHost.NO_PIN),
        (MAPPED, dict(pin_refused = False, mapped_fits = _never), CacheHost.NO_PIN),
    ],
)
def test_where_the_cached_experts_live(base, change, host):
    assert lp.plan_cache_host(dataclasses.replace(base, **change)).host is host


def test_the_lookup_table_is_lazy_only_where_the_plan_needs_it():
    plan = lambda base, **kw: lp.plan_cache_host(dataclasses.replace(base, **kw)).lazy_table  # noqa: E731
    assert plan(PINNED) and not plan(PINNED, lazy_table = False)
    assert not plan(PINNED, pinned_fits = False)
    assert plan(MAPPED, mapped_fits = lambda: True) and not plan(MAPPED, mapped_fits = lambda: False)


def test_every_outcome_says_whether_the_cache_is_used():
    assert {h for h in CacheHost if h.cached} == {
        CacheHost.PINNED,
        CacheHost.PINNED_FOR_CACHE,
        CacheHost.MAPPED,
        CacheHost.MAPPED_SHORT,
        CacheHost.MAPPED_UNCOPIED,
    }
    assert all(h.cached for h in CacheHost if h.mapped)


def _lowram(
    ram_gib,
    *,
    rocm = False,
    holds = lambda _bytes: False,
):
    return lp.plan_lowram_cache(
        lp.LowRamCacheLimits(
            floor_mib = 2048, step_mib = 256, headroom_mib = 1024, auto_short_share = 0.10
        ),
        expert_bytes = 20 * GIB,
        card_short_bytes = 8 * GIB,
        host_only_bytes = 2 * GIB,
        ram_mib = None if ram_gib is None else ram_gib * 1024,
        holds = holds,
        rocm = rocm,
    )


def test_a_small_ram_shortfall_keeps_the_automatic_cache_on_cuda():
    assert _lowram(20) == lp.LowRamCachePlan(None, 0, 0.1)
    assert _lowram(20, rocm = True).fixed_mib == 2048


def test_a_large_ram_shortfall_gets_the_cache_ram_can_back():
    # 16 GiB less 2 GiB of host data, 1 GiB free and the 8 GiB already spilled.
    plan = _lowram(16)
    assert (plan.fixed_mib, plan.extra_host_bytes) == (5 * 1024, 3 * GIB)
    assert plan.ram_short_share == pytest.approx(0.3)


def test_unreadable_ram_falls_back_to_the_load_price():
    assert _lowram(None) == lp.LowRamCachePlan(2048, 0, None)
    assert _lowram(None, holds = lambda b: b <= 11 * GIB).fixed_mib == 3 * 1024
