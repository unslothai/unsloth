# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402
from core.inference.llama_server_args import (  # noqa: E402
    args_are_server_defaults,
    args_beside_auto,
    args_beside_autos_memory,
    args_repeat,
    args_set_by_hand,
    args_that_plan,
    last_arguments,
)

pytestmark = pytest.mark.xdist_group("own_values_as_auto")

SWITCH = "UNSLOTH_OWN_VALUES_AS_AUTO"
QWEN38 = "cuda-linux|qwen38_27b_q4kxl|v16|g4|r64|"
QWEN38_AMD = "rocm-win|qwen38_27b_q4kxl|v16|g4|r64|"
QWEN38_24 = "cuda-linux|qwen38_27b_q4kxl|v24|g4|r64|"
QWEN38_6 = "cuda-linux|qwen38_27b_q4kxl|v06|g4|r32|"
GEMMA_24 = "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|"
QWEN4_WIN = "cuda-win|qwen4_35b_a3b_q4kxl|v10|g4|r32|"
IQ3_24 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v24|g3|r32|"
IQ3_12 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r64|"
IQ3_12_R32 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r32|"
R9700 = "rocm-linux|qwen4_35b_a3b_iq3xxs|v32|g4|r32|"
IQ3 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g3|r32|"
QWEN4_12 = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|"
MUSE = "cuda-linux|muse_glimmer_q4kxl|v16|g4|r64|"
QWEN4_16 = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|"
GEMMA_AMD = "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
AUTO = H.PROFILES["auto"]
GEMMA = H.PROFILES["hip_auto_lib"]
PROFILES = {
    "ctx": {"ctx": 32768},
    "kv": {"kv": "q8_0"},
    "both": {"ctx": 32768, "kv": "q8_0"},
    "f16": {"ctx": 32768, "kv": "f16"},
    "half": {"ctx": 16384},
    "half_f16": {"ctx": 16384, "kv": "f16"},
    "half_kv": {"ctx": 16384, "kv": "q8_0"},
    "half_long": {"ctx": 65536},
    "double": {"ctx": 65536},
    "ctx64": {"ctx": 65536},
    "kv_4slots": {"kv": "q8_0", "n_parallel": 4},
    "ctx_4slots": {"ctx": 32768, "n_parallel": 4},
    "one_slot": {"n_parallel": 1},
    "two_slots": {"n_parallel": 2},
    "kv_f16": {"kv": "f16"},
    "ub": {"n_ubatch": 2048},
    "ub_1024": {"n_ubatch": 1024},
    "ub_1536": {"n_ubatch": 1536},
    "b_3072": {"n_batch": 3072},
    "drafter": {"spec": "mtp"},
    "drafter_4slots": {"spec": "mtp", "n_parallel": 4},
    "drafter_server8": {"spec": "mtp", "server_slots": 8},
    "dflash": {"spec": "dflash"},
    "drafter_ctx": {"spec": "mtp", "depth": 2, "ctx": 32768},
    "gemma": GEMMA,
    "runs_auto": {"server_runs": 1},
    "runs_both": {"server_runs": 1, "ctx": 32768, "kv": "q8_0"},
    "runs_drafter": {"server_runs": 1, "spec": "mtp", "depth": 2, "ctx": 32768},
    "runs_half": {"server_runs": 1, "ctx": 16384},
}
SAME = (
    (QWEN38, "kv"),
    (IQ3, "ctx"),
    (IQ3_12, "kv_f16"),
    (GEMMA_24, "one_slot"),
    (R9700, "ub"),
    (QWEN38_6, "drafter"),
    (IQ3, "drafter_ctx"),
    (QWEN4_12, "b_3072"),
    (IQ3_12, "ub_1536"),
    (IQ3_12_R32, "b_3072"),
    # Without the repair both start a larger micro-batch with fewer switches.
    (IQ3_12_R32, "ctx"),
    (QWEN4_WIN, "ctx"),
)
WANT = {
    # Auto pays for its drafter with three slots there: today's launch stays.
    QWEN38 + "ctx": (0, 32768, 4, "f16"),
    QWEN38 + "kv": (1, 32768, 1, "q8_0"),
    QWEN38 + "both": (0, 32768, 4, "q8_0"),
    # Auto's drafter needs an 8 bit K/V cache there: F16 set by hand stays, without a drafter.
    QWEN38 + "f16": (0, 32768, 4, "f16"),
    QWEN38 + "half": (0, 16384, 4, "f16"),
    QWEN38 + "half_f16": (0, 16384, 4, "f16"),
    QWEN38_AMD + "ctx": (0, 32768, 4, "f16"),
    IQ3 + "ctx": (2, 32768, 1, "q8_0"),
    IQ3 + "f16": (2, 32768, 1, "f16"),
    IQ3 + "half_kv": (2, 16384, 1, "q8_0"),
    QWEN4_12 + "half_long": (1, 65536, 1, "q8_0"),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    auto = [
        p + "auto"
        for p in (
            QWEN38,
            QWEN38_AMD,
            IQ3,
            QWEN4_12,
            MUSE,
            QWEN4_16,
            IQ3_24,
            QWEN4_24,
            *{c for c, _ in SAME[2:]},
        )
    ] + [GEMMA_AMD + "gemma"]
    own = [
        *dict.fromkeys([*WANT, *(c + o for c, o in SAME)]),
        *(
            p
            for p in (
                QWEN38 + "double",
                QWEN38 + "ctx_4slots",
                R9700 + "ub_1024",
                QWEN38_24 + "two_slots",
                QWEN4_16 + "ctx64",
            )
        ),
        MUSE + "kv",
        MUSE + "kv_4slots",
        IQ3_24 + "drafter",
        IQ3_24 + "drafter_4slots",
        IQ3_24 + "drafter_server8",
        QWEN4_24 + "dflash",
    ]
    runs = [IQ3 + f"runs_{k}" for k in ("auto", "both", "half", "drafter")]
    work = tmp_path_factory.mktemp("own_values")
    profiles = {k: {**AUTO, **v} for k, v in PROFILES.items()}
    first = H.plan_variants(work, [(auto, {}, RELEASE)], profiles)[0]
    ctx = int(H.flag(first[GEMMA_AMD + "gemma"][2], "-c"))
    profiles["gemma_ctx"] = {**profiles["gemma"], "ctx": ctx}
    own.append(GEMMA_AMD + "gemma_ctx")
    on, off = H.plan_variants(
        work, [([*own, *runs], {}, RELEASE), (own, {SWITCH: "0"}, RELEASE)], profiles
    )
    return {**first, **on}, {**first, **off}


def _facts(row):
    argv = row[2]
    depth = (
        H.flag(argv, "--spec-draft-n-max") if "draft-" in str(H.flag(argv, "--spec-type")) else 0
    )
    return (
        int(depth or 0),
        int(H.flag(argv, "-c")),
        int(H.flag(argv, "--parallel")),
        H.flag(argv, "--cache-type-k") or "f16",
    )


@pytest.mark.parametrize("cell", WANT)
def test_the_drafter_stays_and_the_values_are_kept(plans, cell):
    on, off = plans
    assert _facts(on[cell]) == WANT[cell]
    assert _facts(off[cell])[0] == 0, "without the repair the drafter is lost here"


def test_a_kv_type_set_by_hand_never_changes(plans):
    on, off = plans
    checked = 0
    for cell in off:
        kv = PROFILES.get(cell.rsplit("|", 1)[1], {}).get("kv")
        if kv is None:
            continue
        for row in (on[cell], off[cell]):
            assert L._effective_main_cache_types(row[2], {}) == (kv, kv), cell
        checked += 1
    assert checked >= 8


@pytest.mark.parametrize("cell, own", SAME)
def test_autos_values_by_hand_give_autos_command(plans, cell, own):
    on, off = plans
    auto, hand = on[cell + "auto"], on[cell + own]
    named = [a for a in hand[2] if a not in ("--cache-type-k", "--cache-type-v", "f16")]
    assert named == [a for a in auto[2] if a not in ("--cache-type-k", "--cache-type-v", "f16")]
    assert (auto[0]["env_added"], _facts(auto)) == (hand[0]["env_added"], _facts(hand))
    assert off[cell + own][1] != auto[1], "without the repair the launch differs here"


def test_a_batch_by_hand_gets_autos_prompt_cache(plans):
    on, off = plans
    auto, hand, before = (
        int(H.flag(row[2], "--cache-ram"))
        for row in (on[IQ3_12_R32 + "auto"], on[IQ3_12_R32 + "b_3072"], off[IQ3_12_R32 + "b_3072"])
    )
    assert hand == auto < before


def test_autos_drafter_by_hand_gets_autos_slots(plans):
    on, off = plans
    for cell, name in ((IQ3_24, "drafter"), (QWEN4_24, "dflash")):
        auto, hand, before = on[cell + "auto"], on[cell + name], off[cell + name]
        assert (hand[2], hand[0]["env_added"]) == (auto[2], auto[0]["env_added"])
        assert before[2] != auto[2]
    assert _facts(on[IQ3_24 + "drafter"])[1:3] == (186112, 1)
    for name, slots in (("drafter_4slots", 4), ("drafter_server8", 8)):
        cell = IQ3_24 + name
        assert on[cell][2] == off[cell][2] and _facts(on[cell])[2] == slots


def test_more_context_is_not_worth_slots(plans):
    on, off = plans
    # Auto has more context there, but one slot for it: today's four slots stay.
    assert _facts(on[MUSE + "auto"])[1:3] == (55040, 1)
    assert on[MUSE + "kv"][2] == off[MUSE + "kv"][2]
    assert _facts(on[MUSE + "kv"])[2] == 4


def test_own_slots_and_a_longer_context_are_not_touched(plans):
    on, off = plans
    for cell in (MUSE + "kv_4slots", QWEN38 + "double"):
        assert on[cell][2] == off[cell][2]
        assert on[cell][1] == off[cell][1]
    assert _facts(on[MUSE + "kv_4slots"])[2] == 4
    assert _facts(on[QWEN38 + "ctx_4slots"])[1:3] == (32768, 4)
    assert _facts(on[QWEN38 + "double"])[1] == 65536
    assert H.flag(on[R9700 + "ub_1024"][2], "--ubatch-size") == "1024"
    assert H.flag(on[R9700 + "ub_1024"][2], "-c") == H.flag(on[R9700 + "auto"][2], "-c")


def test_two_slots_with_the_same_arguments_get_autos_prompt_kernels(plans):
    on, off = plans
    auto, hand, before = on[QWEN4_16 + "auto"], on[QWEN4_16 + "ctx64"], off[QWEN4_16 + "ctx64"]
    assert (hand[2], hand[0]["env_added"]) == (auto[2], auto[0]["env_added"])
    assert _facts(hand) == _facts(before) == (2, 65536, 2, "f16")
    # What is left in RAM decides the size of the parking space.
    same = lambda row: L._argv_without_run_values(row[2], {"--fit-target", "--preempt-ram"})
    assert same(hand) == same(before)
    pool, graphs = "LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB"
    assert [before[0]["env_added"].get(k) for k in (pool, graphs)] == ["192", None]
    assert [hand[0]["env_added"].get(k) for k in (pool, graphs)] == ["288", "224"]


def test_more_than_one_slot_keeps_every_argument(plans):
    on, off = plans
    autos_drafter = (IQ3_24 + "drafter", QWEN4_24 + "dflash")
    cells = [c for c in off if _facts(off[c])[2] > 1 and c not in autos_drafter]
    changed = set()
    for cell in cells:
        env, before = on[cell][0]["env_added"], off[cell][0]["env_added"]
        if on[cell][1:] == off[cell][1:] and env == before:
            continue
        changed.add(cell)
        same = [
            [
                a
                for a in L._argv_without_run_values(row[2], {"--fit-target", "--preempt-ram"})
                if a not in ("--fit-ctx",)
            ]
            for row in (on[cell], off[cell])
        ]
        assert same[0] == same[1] and _facts(on[cell]) == _facts(off[cell]), cell
        assert before.keys() <= env.keys(), "no switch is lost"
    assert {QWEN4_16 + "ctx64", QWEN38_24 + "two_slots"} <= changed
    by_hand = {QWEN38 + "half", QWEN38_24 + "two_slots", GEMMA_AMD + "gemma_ctx"}
    assert by_hand <= set(cells)
    assert {_facts(off[c])[2] for c in by_hand} == {2, 4}


def test_a_drafter_set_by_hand_is_not_loaded_again(plans):
    on, _off = plans
    assert on[IQ3 + "runs_drafter"][1] == on[IQ3 + "drafter_ctx"][1], "Auto's launch is what runs"
    assert on[IQ3 + "runs_drafter"][0]["started"]["reused"]


def test_a_started_server_records_what_the_user_set(plans):
    on, _off = plans
    auto, both, half = (on[IQ3 + f"runs_{k}"][0]["started"] for k in ("auto", "both", "half"))
    assert auto["reused"] and both["reused"] and half["reused"]
    assert (auto["requested_n_ctx"], auto["cache_type_kv"]) == (0, None)
    assert (both["requested_n_ctx"], both["cache_type_kv"]) == (32768, "q8_0")
    assert (half["requested_n_ctx"], half["cache_type_kv"]) == (16384, None)
    assert half["context_length"] == 16384
    assert half["max_context_length"] > 16384, "a longer one is still offered"


OWN = L._LaunchFacts(False, False, True, 32768, 1, 0, 2.0, False, 0, 512, launch = (("own",),))
AUTO_FACTS = L._LaunchFacts(True, False, True, 32768, 1, 2, 1.0, False, 0, 1024, ("q8_0", "q8_0"))


def _verdict(
    plan,
    facts,
    ctx = 32768,
    kv = None,
):
    try:
        plan.settle(facts, ctx, kv)
    except L._AsAutoPlan as again:
        return [tuple(t)[:3] for t in again.tries] or "own"
    return "auto"


@pytest.mark.parametrize(
    "changes, ctx, kv, want",
    [
        ({}, 32768, None, "auto"),
        ({}, 32768, "q8_0", "auto"),
        ({}, 0, "q8_0", "auto"),
        ({}, 0, "f16", "own"),
        ({}, 32768, "f16", [(32768, True, 0), (0, True, 0)]),
        ({}, 16384, None, [(16384, False, 0)]),
        ({}, 16384, "f16", [(16384, False, 0), (16384, True, 0), (0, True, 0)]),
        ({}, 65536, None, "own"),
    ],
)
def test_which_plan_starts(changes, ctx, kv, want):
    assert _verdict(L._AsAutoPlan(OWN), AUTO_FACTS._replace(**changes), ctx, kv) == want


def test_a_kv_type_beside_extra_arguments_drops_no_other_try():
    args = ("--top-k", "20")
    rest = (L._AsAutoTry(auto_batch = True), L._AsAutoTry())
    first = L._AsAutoTry(extra_args = args)
    with pytest.raises(L._AsAutoPlan) as again:
        L._AsAutoPlan(OWN, (first, *rest)).settle(AUTO_FACTS._replace(argv = args), 65536, "f16")
    assert again.value.tries == (first._replace(keep_kv = True), *rest)


def test_a_plan_made_again_for_its_start_still_has_the_users_values():
    plan = L._AsAutoPlan(OWN._replace(slots = 1))
    f16 = AUTO_FACTS._replace(kv_types = ("f16", "f16"))
    assert plan.starts(AUTO_FACTS, 32768, "q8_0") and plan.starts(f16, 32768, None)
    # Free memory moved since the trial.
    assert not plan.starts(AUTO_FACTS, 32768, "f16")
    assert not plan.starts(AUTO_FACTS, 16384, "q8_0")
    own = plan.own._replace(ubatch = AUTO_FACTS.ubatch)
    tried = L._AsAutoPlan(own, (L._AsAutoTry(auto_slots = True, auto_batch = True),))
    assert tried.starts(AUTO_FACTS, 32768, None)
    for moved in ({"slots": 2}, {"ubatch": 2048}):
        assert not tried.starts(AUTO_FACTS._replace(**moved), 32768, None), moved


@pytest.mark.parametrize("slots", [2, 3, 4])
def test_only_one_slot_takes_autos_plan(slots):
    own, auto = OWN._replace(slots = slots), AUTO_FACTS._replace(slots = slots)
    assert _verdict(L._AsAutoPlan(own), auto) == "own"
    assert _verdict(L._AsAutoPlan(OWN), auto) == "own"
    # Same arguments; only memory left free and switches differ.
    env = {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "192"}
    more = {"LLAMA_MOE_LAYER_MAJOR_POOL_MIB": "288", "LLAMA_MOE_PROMPT_CHAIN": "1"}
    auto = auto._replace(args = ("-c", "32768"), launch = ((), frozenset(more.items())))
    own = auto._replace(launch = ((), frozenset(env.items())))
    assert _verdict(L._AsAutoPlan(own), auto) == "auto"
    for other in (
        {"args": ("-c", "65536")},
        {"kv_types": ("f16", "f16")},
        {"resident": True},
        {"experts": 0.5},
        {"prompt_cache_mib": 8192},
        {"launch": ((), frozenset({**env, "LLAMA_KV_LEND": "8192"}.items()))},
        {"launch": auto.launch},
    ):
        assert _verdict(L._AsAutoPlan(own._replace(**other)), auto) == "own", other


def test_slots_context_and_a_drafter_are_never_the_price():
    four = OWN._replace(slots = 4)
    # Auto pays for its drafter with three slots.
    assert _verdict(L._AsAutoPlan(four), AUTO_FACTS) == "own"
    assert _verdict(L._AsAutoPlan(four), AUTO_FACTS, 32768, "q8_0") == "own"
    assert _verdict(L._AsAutoPlan(four), AUTO_FACTS, 16384) == [(16384, False, 4)]
    assert _verdict(L._AsAutoPlan(four), AUTO_FACTS, 0, "q8_0") == "own"
    more = AUTO_FACTS._replace(expert_cache = False, experts = 0.5)
    assert _verdict(L._AsAutoPlan(OWN._replace(experts = 0.3)), more) == "own"
    # Dropped by choice for more experts on the GPU: Auto's drafter is no gain then.
    declined = L._AsAutoPlan(OWN._replace(drafter_declined = True))
    assert _verdict(declined, AUTO_FACTS) == "own"
    # Fully on the GPU with an eighth of the context and half of the slots.
    long = four._replace(ctx = 262144, kv_bytes = 1.0, kv_types = ("q8_0", "q8_0"))
    short = AUTO_FACTS._replace(ctx = 33024, slots = 2, resident = True)
    assert _verdict(L._AsAutoPlan(long), short, 0, "q8_0") == "own"


def test_slots_and_batch_set_by_hand():
    tries = (L._AsAutoTry(auto_slots = True), L._AsAutoTry())
    four = OWN._replace(slots = 4)
    assert _verdict(L._AsAutoPlan(OWN, tries), AUTO_FACTS) == "auto"
    batch = (L._AsAutoTry(auto_batch = True),)
    assert _verdict(L._AsAutoPlan(OWN._replace(ubatch = 1024), batch), AUTO_FACTS, 0) == "auto"
    assert _verdict(L._AsAutoPlan(OWN, batch), AUTO_FACTS, 0) == "own"
    assert _verdict(L._AsAutoPlan(four, tries), AUTO_FACTS) == [(0, False, 0)]
    assert _verdict(L._AsAutoPlan(four, tries[:1]), AUTO_FACTS, 0) == "own"


@pytest.mark.parametrize("setting", [{"n_batch": 3072}, {"n_ubatch": 1536}, {}])
def test_a_blank_batch_field_is_autos_to_fill(setting):
    auto = AUTO_FACTS._replace(batch = 3072, ubatch = 1536)
    both = setting or {"n_batch": 2048, "n_ubatch": 512}
    own = OWN._replace(batch = both.get("n_batch", 2048), ubatch = both.get("n_ubatch", 512))
    intent = L.GgufLoadIntent(model_identifier = "m", n_ctx = 0, n_parallel_from_default = True, **both)
    plan = L._AsAutoPlan(own, L._as_auto_tries(intent))
    # A size that the user typed is never changed, the blank one is what Auto wants.
    assert _verdict(plan, auto, 0) == ("auto" if setting else "own")
    assert plan.starts(auto, 0, None) == bool(setting)
    typed = {f.removeprefix("n_") for f in both}
    for size in ("batch", "ubatch"):
        for other in (auto._replace(**{size: 4096}), auto._replace(**{size: 1024})):
            keeps = bool(setting) and size not in typed
            asked = plan
            if other.ubatch > own.ubatch > 512 and "ubatch" in typed:
                with pytest.raises(L._AsAutoPlan) as capped:
                    plan.settle(other, 0, None)
                asked = capped.value
                assert asked.now.ubatch_cap == own.ubatch
            assert _verdict(asked, other, 0) == ("auto" if keeps else "own"), (size, other)
            assert plan.starts(other, 0, None) == keeps


def test_a_drafter_set_by_hand_is_autos_or_the_users_own():
    kind = (L._AsAutoTry(auto_draft = True),)
    depth = (L._AsAutoTry(auto_draft = True, draft_depth = 2),)
    auto = AUTO_FACTS._replace(draft_kind = "draft-mtp")
    own = auto._replace(experts = 0.2, launch = (1,))
    auto = auto._replace(experts = 0.4)
    for tries in (kind, depth):
        assert _verdict(L._AsAutoPlan(own, tries), auto, 0) == "auto"
        assert L._AsAutoPlan(own, tries).starts(auto, 0, None)
        for other in ({"draft_kind": "draft-dflash"}, {"drafter": False, "draft_kind": ""}):
            assert _verdict(L._AsAutoPlan(own, tries), auto._replace(**other), 0) == "own"
            assert not L._AsAutoPlan(own, tries).starts(auto._replace(**other), 0, None)
    more = own._replace(slots = 4, ctx = 2 * own.ctx, ubatch = own.ubatch // 2)
    whole = L._AsAutoTry(auto_draft = True, all_auto = True, studio_slots = True)
    assert _verdict(L._AsAutoPlan(more, (whole,)), auto, 0) == "auto"
    assert L._AsAutoPlan(more, (whole,)).starts(auto, 0, None)
    for tried in (
        whole._replace(all_auto = False),
        whole._replace(ubatch_cap = 512),
        whole._replace(studio_slots = False),
    ):
        assert _verdict(L._AsAutoPlan(more, (tried,)), auto, 0) == "own"
        assert not L._AsAutoPlan(more, (tried,)).starts(auto, 0, None)
    for gains, want in (
        (more._replace(ubatch = own.ubatch), "own"),
        (own._replace(slots = 4, ctx = 1), "auto"),
    ):
        assert _verdict(L._AsAutoPlan(gains, (whole,)), auto, 0) == want
    slots = whole._replace(auto_slots = True, studio_slots = False)
    assert _verdict(L._AsAutoPlan(more, (slots,)), auto, 0) == "own"
    none = {"drafter": False, "draft_kind": ""}
    assert _verdict(L._AsAutoPlan(own._replace(**none), kind), auto._replace(**none), 0) == "own"
    one = auto._replace(draft_depth = 1)
    assert _verdict(L._AsAutoPlan(own, depth), one, 0) == "own"
    assert _verdict(L._AsAutoPlan(own._replace(experts = 0.4), kind), one, 0) == "auto"
    with pytest.raises(L._AsAutoPlan) as again:
        L._AsAutoPlan(own, (*depth, L._AsAutoTry())).settle(auto, 16384, None)
    assert again.value.tries == (L._AsAutoTry(),)


def test_values_that_are_all_autos_own_start_its_launch():
    own = OWN._replace(drafter = True, draft_depth = 2, ubatch = 2048)
    whole = (L._AsAutoTry(all_auto = True),)
    assert _verdict(L._AsAutoPlan(own, whole), AUTO_FACTS) == "auto"
    assert _verdict(L._AsAutoPlan(own), AUTO_FACTS) == "own"
    switches = {"launch": ((), frozenset({"LLAMA_KV_LEND": "8192"}.items()))}
    for more in ({"slots": 4}, {"drafter_declined": True}, {"resident": True}, switches):
        assert _verdict(L._AsAutoPlan(own._replace(**more), whole), AUTO_FACTS) == "own", more


def test_todays_launch_stays_unless_autos_gives_something_back():
    auto = AUTO_FACTS._replace(experts = 0.40)
    exact = dict(kv_bytes = 2.0, kv_types = ("f16", "f16"))
    own = auto._replace(draft_depth = 3, ubatch = 2048, experts = 0.39, launch = (("own",),), **exact)
    assert _verdict(L._AsAutoPlan(own), auto) == "own"
    for lost in (
        {"drafter": False},
        {"expert_cache": False},
        {"experts": 0.38},
        {"experts": 0.0},
    ):
        assert _verdict(L._AsAutoPlan(own._replace(**lost)), auto) == "auto", lost
    assert _verdict(L._AsAutoPlan(own), auto._replace(prompt_group = 8192)) == "auto"
    assert _verdict(L._AsAutoPlan(own), auto._replace(resident = True)) == "auto"
    longer = auto._replace(ctx = 65536)
    assert _verdict(L._AsAutoPlan(own._replace(kv_types = auto.kv_types)), longer, 0) == "auto"
    assert _verdict(L._AsAutoPlan(auto._replace(draft_depth = 1, launch = (1,))), auto) == "auto"
    smaller = auto._replace(draft_depth = 3, prompt_cache_mib = 4096)
    full = auto._replace(launch = (1,), prompt_cache_mib = 8192)
    assert _verdict(L._AsAutoPlan(full), smaller) == "own", "nothing for a smaller prompt cache"
    same = AUTO_FACTS._replace(launch = (("llama-server",), frozenset()))
    assert _verdict(L._AsAutoPlan(same), same) == "own"


def test_the_launch_key_leaves_out_what_changes_with_every_start():
    argv = ["llama-server", "--port", "1", "-c", "8192", "--fit-ctx", "8192", "--jinja"]
    assert L._argv_without_run_values(argv) == ("llama-server", "-c", "8192", "--jinja")


def test_the_drafter_that_runs_is_never_dropped():
    drafts = OWN._replace(drafter = True, draft_depth = 2)
    off = AUTO_FACTS._replace(drafter = False, draft_depth = 0)
    assert _verdict(L._AsAutoPlan(drafts), off) == "own"


def test_a_shorter_context_takes_autos_plan_only_if_it_is_better():
    tries = (L._AsAutoTry(16384), L._AsAutoTry(16384, True))
    short = AUTO_FACTS._replace(ctx = 16384)
    own = OWN._replace(ctx = 16384)
    assert _verdict(L._AsAutoPlan(own, tries), short, 16384) == "auto"
    assert _verdict(L._AsAutoPlan(own, tries), short._replace(ctx = 8192), 16384) == [
        (16384, True, 0)
    ]
    assert _verdict(L._AsAutoPlan(own, tries[1:]), own, 16384) == "own"
    cached = L._AsAutoPlan(own._replace(expert_cache = False), tries[1:])
    four = L._AsAutoPlan(own._replace(expert_cache = False, slots = 4), tries[1:])
    assert _verdict(four, own, 16384) == "own"
    assert _verdict(cached, own, 16384) == "auto"
    nothing_lost = L._AsAutoPlan(OWN, lacks = False)
    assert _verdict(nothing_lost, AUTO_FACTS, 16384) == "own"
    assert _verdict(nothing_lost, AUTO_FACTS, 32768) == "auto"


def _load(
    outcomes,
    n_ctx = 32768,
    **intent,
):
    """``outcomes``: what each pass gives. Facts end a pass where its server would start."""
    seen = []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = L._AS_AUTO_PLAN.plan
        silent = L._AS_AUTO_PLAN.silent
        seen.append("own" if plan is None or plan.now is None else "trial" if silent else "auto")
        self.passes = seen[-1]
        out = outcomes[len(seen) - 1]
        L.logger.info("pass %s", seen[-1])
        if out == "cancel":
            self._cancel_event.set()
            return False
        if isinstance(out, L._LaunchFacts):
            if silent:
                raise L._AsAutoFacts(out)
            L._AS_AUTO_PLAN.held = []
            L.logger.info("planned %s", seen[-1])
            winner = L._AS_AUTO_PLAN.compare(L._AsAutoPlan(out))
            L._say_held_lines(drop = winner is not None)
            if winner is not None:
                raise winner
            seen.append("started")
            return True
        if isinstance(out, Exception):
            raise out
        return out

    backend = SimpleNamespace(
        _serial_load_lock = threading.RLock(),
        _cancel_event = threading.Event(),
        _cpu_fallback_reason = None,
    )
    intent = L.GgufLoadIntent(
        model_identifier = "m", n_ctx = n_ctx, n_parallel_from_default = True, **intent
    )
    try:
        return L._plan_again_as_auto(load)(backend, intent), seen
    finally:
        state = L._AS_AUTO_PLAN
        assert (state.plan, state.compare, state.held) == (None, None, None)
        assert getattr(backend, "passes", None) != "trial", "a trial works on a copy"


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


def test_the_own_plan_runs_once_unless_autos_wins():
    assert _load([OWN, OWN]) == (True, ["own", "trial", "started"])
    assert _load([OWN, RuntimeError("no plan")]) == (True, ["own", "trial", "started"])
    assert _load([OWN, False]) == (True, ["own", "trial", "started"])
    assert _load([OWN, AUTO_FACTS, True]) == (True, ["own", "trial", "auto"])


def test_only_the_plan_that_starts_speaks(monkeypatch):
    lines = []
    monkeypatch.setattr(L.logger, "info", lambda text, *args: lines.append(text % args))
    _load([OWN, OWN])
    assert lines == ["pass own", "planned own"]
    lines.clear()
    _load([OWN, AUTO_FACTS, True])
    assert lines == ["pass own", "pass auto"]


def test_a_failed_auto_launch_falls_back_to_the_users_own_plan():
    won = [OWN, AUTO_FACTS]
    tried = ["own", "trial", "auto", "own"]
    assert _load([*won, False, True]) == (True, tried)
    assert _load([*won, RuntimeError("no memory"), True]) == (True, tried)
    assert _load([*won, L._AsAutoPlan(OWN), False]) == (False, tried)
    with pytest.raises(RuntimeError, match = "too large"):
        _load([*won, RuntimeError("x"), RuntimeError("too large")])
    with pytest.raises(RuntimeError, match = "first"):
        _load([RuntimeError("first")])
    with pytest.raises(L._AssumedLimitPlan):
        _load([*won, L._AssumedLimitPlan()])


def test_a_cancelled_load_stops():
    assert _load([OWN, AUTO_FACTS, "cancel"]) == (False, ["own", "trial", "auto"])


def test_when_it_does_not_apply(monkeypatch):
    applies = lambda **kw: L._own_values_as_auto(
        L.GgufLoadIntent(**{"model_identifier": "m", "n_parallel_from_default": True, **kw})
    )
    assert applies(n_ctx = 4096)
    assert applies(n_ctx = 0, cache_type_kv = "q8_0")
    assert not applies(n_ctx = 0)
    assert applies(n_ctx = 0, n_parallel = 2, n_parallel_from_default = False)
    assert applies(n_ctx = 0, n_ubatch = 1024)
    assert applies(n_ctx = 0, n_ubatch = 1024, extra_args = ("-ub", "512"))
    assert applies(n_ctx = 0, extra_args = ("--video-fps", "1"))
    assert not applies(n_ctx = 0, extra_args = ("--top-k", "20"))
    assert applies(n_ctx = 0, extra_args = ("--offline",)), "today's launch can give more"
    assert applies(n_ctx = 0, extra_args = ("--cache-ram", "900"))
    for kind in ("mtp", "mtp+ngram", "dspark", "dflash", "eagle3"):
        assert applies(n_ctx = 0, speculative_type = kind)
    assert applies(n_ctx = 0, spec_draft_n_max = 2)
    for kind in (None, "auto", "off", "ngram"):
        assert not applies(n_ctx = 0, speculative_type = kind)
    assert not applies(n_ctx = 0, speculative_type = "off", spec_draft_n_max = 2)
    own_type = ("--spec-type", "draft-mtp")
    assert applies(n_ctx = 0, extra_args = own_type)
    assert not applies(n_ctx = 4096, gpu_memory_mode = "manual")
    assert not applies(n_ctx = 4096, cpu_fallback = True)
    assert applies(n_ctx = 4096, extra_args = ("--top-k", "20"))
    with L._automatic_recovery_load():
        assert not applies(n_ctx = 4096)
    assert not applies(n_ctx = 4096, extra_args = ("--device", "CUDA1"))
    assert not applies(n_ctx = 0, extra_args = ("--device", "CUDA1", "--video-fps", "1"))
    monkeypatch.setenv("LLAMA_ARG_MAIN_GPU", "1")
    assert not applies(n_ctx = 4096)
    monkeypatch.delenv("LLAMA_ARG_MAIN_GPU")
    for off in ("0", "off", "false"):
        monkeypatch.setenv(SWITCH, off)
        assert not applies(n_ctx = 4096)


def test_the_same_request_again_keeps_the_running_server(tmp_path):
    H.needs_fork()
    slots = "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|one_slot"
    f16 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r64|own_f16"
    profiles = {
        "one_slot": {**AUTO, "n_parallel": 1, "server_runs": 1},
        "own_f16": {**AUTO, "kv": "f16", "server_runs": 1},
    }
    on, off = H.plan_variants(
        tmp_path,
        [([slots, f16], {}, RELEASE), ([slots, f16], {SWITCH: "0"}, RELEASE)],
        profiles,
    )
    for cell in (slots, f16):
        assert on[cell][2] != off[cell][2], "Auto's plan was not taken"
        assert on[cell][0]["started"]["reused"], cell
    assert on[f16][0]["started"]["cache_type_kv"] == "f16"


@pytest.mark.parametrize(
    "value, want",
    [("608", 608), ("512/768", 512), ("512,768", 512), ("x", 1024), (None, 1024)],
)
def test_a_fit_target_is_read_as_llama_cpp_reads_it(value, want):
    argv = ["llama-server", "-c", "8192", *(["--fit-target", value] if value else [])]
    assert L._LaunchFacts.read(argv, {}, False).fit_target_mib == want


GEMMA_8 = "cuda-linux|gemma4_26b_a4b_q4kxl|v08|g4|r64|"
REPEATS = {
    "fps": ("--video-fps", "1"),
    "ctx_fps": ("--ctx-size", "32768", "--video-fps", "1", "--top-k", "20"),
    "kv_k": ("-ctk", "q8_0"),
    "offline": ("--offline", "--no-warmup"),
}
NO_PROJECTOR = ("--no-mmproj", "--no-mmproj-auto")
INKLING_8 = "cuda-linux|inkling2_mini_q4kxl_dspark|v08|g4|r64|"
INKLING_16 = "cuda-linux|inkling2_mini_q4kxl_dspark|v16|g4|r64|"
SETTINGS = {
    "q8": {"kv": "q8_0"},
    "f16": {"kv": "f16"},
    "two": {"n_parallel": 2},
    "q8_ctx": {"kv": "q8_0", "ctx": 32768},
}
SWITCHES = {"": (), "_offline": ("--offline",), "_cold": ("--no-warmup",)}
PAIRED = (INKLING_8, INKLING_16, GEMMA_8)
OTHERS = {
    "half": ("-c", "16384"),
    "one_other": ("--video-fps", "1", "--threads", "3"),
    "cache": ("--moe-cache-mib", "auto"),
}


@pytest.fixture(scope = "module")
def typed(tmp_path_factory):
    H.needs_fork()
    profiles = {
        name: {**AUTO, "extra_args": list(args), **runs}
        for name, args in {**REPEATS, **OTHERS}.items()
        for runs in ({"server_runs": 1} if name in ("ctx_fps", "offline") else {},)
    }
    cells = [IQ3 + name for name in profiles]
    cells += [GEMMA_8 + name for name in ("fps", "kv_k", "offline")]
    profiles |= {
        name[2:]: {**AUTO, "extra_args": [name], "server_runs": 1} for name in NO_PROJECTOR
    }
    profiles["vision_off"] = {**AUTO, "disable_vision": True}
    named = {"spec": "mtp", "extra_args": ["--spec-type", "draft-mtp"], "server_runs": 1}
    profiles["drafter_twice"] = {**AUTO, **named}
    cells += [QWEN4_12 + name[2:] for name in NO_PROJECTOR]
    cells.append(QWEN38_6 + "drafter_twice")
    autos = [IQ3 + "auto", GEMMA_8 + "auto", QWEN4_12 + "vision_off"]
    return H.plan_variants(
        tmp_path_factory.mktemp("extra_args"),
        [([*cells, *autos], {}, RELEASE), (cells, {SWITCH: "0"}, RELEASE)],
        profiles,
    )


@pytest.fixture(scope = "module")
def paired(tmp_path_factory):
    H.needs_fork()
    profiles = {
        name + switch: {**AUTO, **own, **({"extra_args": list(args)} if args else {})}
        for name, own in SETTINGS.items()
        for switch, args in SWITCHES.items()
    }
    profiles["q8_offline"]["server_runs"] = 1
    profiles["two_threads"] = {**AUTO, "n_parallel": 2, "extra_args": ["--threads", "3"]}
    cells = [cell + name for cell in PAIRED for name in profiles]
    return H.plan_variants(
        tmp_path_factory.mktemp("paired"),
        [(cells, {}, RELEASE), (cells, {SWITCH: "0"}, RELEASE)],
        profiles,
    )


def _server(row):
    argv = L._argv_without_run_values(row[0]["argv"], ("--fit-target",))
    env = {k: v for k, v in row[0]["env_added"].items() if k != "LD_LIBRARY_PATH"}
    return last_arguments(argv), L._effective_main_cache_types(row[0]["argv"], {}), env


@pytest.mark.parametrize(
    "cell", [*(IQ3 + n for n in REPEATS), *(GEMMA_8 + n for n in ("fps", "kv_k", "offline"))]
)
def test_arguments_that_repeat_auto_leave_autos_launch(typed, cell):
    on, off = typed
    name = cell.rpartition("|")[2]
    auto, now, today = (_server(r) for r in (on[cell[: -len(name)] + "auto"], on[cell], off[cell]))
    beside = {f: "" for f in REPEATS[name] if name == "offline"}
    beside |= {"--top-k": "20"} if name == "ctx_fps" else {}
    assert now == ({**auto[0], **beside}, *auto[1:])
    assert today != now, "nothing to repair"
    assert args_repeat(REPEATS[name], on[cell][0]["argv"]), "the arguments reach the server"


@pytest.mark.parametrize("name", NO_PROJECTOR)
def test_no_projector_by_hand_is_vision_off(typed, name):
    on, off = typed
    cell = QWEN4_12 + name[2:]
    assert _server(on[cell]) == _server(on[QWEN4_12 + "vision_off"]) != _server(off[cell])
    assert on[cell][0]["started"]["reused"], "the switch in the settings was not touched"


@pytest.mark.parametrize("name", OTHERS)
def test_other_arguments_plan_as_before(typed, name):
    on, off = typed
    assert _server(on[IQ3 + name]) == _server(off[IQ3 + name])
    if name == "cache":
        assert _facts(off[IQ3 + name])[1] > _facts(on[IQ3 + "auto"])[1]


@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("cell", PAIRED)
def test_a_setting_beside_a_switch_gives_the_launch_of_the_setting(paired, cell, name):
    on, off = paired
    alone = _server(on[cell + name])
    for switch, args in list(SWITCHES.items())[1:]:
        assert _server(on[cell + name + switch]) == ({**alone[0], args[0]: ""}, *alone[1:])
        assert args[0] in on[cell + name + switch][0]["argv"]
        if cell == INKLING_8:
            today = _facts(off[cell + name + switch])
            now = _facts(on[cell + name + switch])
            assert now[1] >= today[1] and now[2:] == today[2:]
            assert H.flag(on[cell + name + switch][2], "--moe-cache-mib") == "auto"
            assert H.flag(off[cell + name + switch][2], "--moe-cache-mib") is None


def test_a_setting_beside_a_switch_starts_and_plans_the_rest_as_before(paired):
    on, off = paired
    for cell in PAIRED:
        assert on[cell + "q8_offline"][0]["started"]["reused"], cell
        assert on[cell + "q8_offline"][0]["started"]["cache_type_kv"] == "q8_0"
        assert _server(on[cell + "two_threads"]) == _server(off[cell + "two_threads"])


def test_the_same_arguments_again_keep_the_running_server(typed):
    for name in ("ctx_fps", "offline"):
        assert typed[0][IQ3 + name][0]["started"]["reused"], name


def test_a_drafter_in_the_settings_and_the_arguments_keeps_the_running_server(typed):
    on, off = (plans[QWEN38_6 + "drafter_twice"] for plans in typed)
    assert _server(on) != _server(off), "Auto's launch was not used"
    assert on[0]["started"]["reused"] and off[0]["started"]["reused"]


NEMO_24 = "cuda-linux|nemochonk_95b_a7b_q4kxl|v24|g4|r128|"
NEMO_32 = "cuda-linux|nemochonk_95b_a7b_q4kxl|v32|g4|r128|"
QWEN4_24 = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|"
QWEN38_CPU = "cpu-linux|qwen38_27b_q4kxl|v00|g0|r64|"


def test_autos_values_with_more_than_one_slot_or_its_drafter(tmp_path):
    H.needs_fork()
    cells = (NEMO_24, NEMO_32, QWEN4_24)
    auto = H.plan_variants(
        tmp_path, [([c + "auto" for c in (*cells, QWEN38_CPU)], {}, RELEASE)], {"auto": AUTO}
    )[0]
    own, profiles = {}, {"chain": {**AUTO, "spec": "mtp+ngram"}}
    for i, cell in enumerate(cells):
        argv = auto[cell + "auto"][2]
        spec = {"spec": "dflash"} if cell == QWEN4_24 else {}
        assert int(H.flag(argv, "--parallel")) == 2
        profiles[f"typed{i}"] = {**AUTO, "ctx": int(H.flag(argv, "-c")), **spec}
        own[cell] = cell + f"typed{i}"
    own[QWEN38_CPU] = QWEN38_CPU + "chain"
    names = list(own.values())
    on, off = H.plan_variants(
        tmp_path, [(names, {}, RELEASE), (names, {SWITCH: "0"}, RELEASE)], profiles
    )
    # Here the typed context alone already gives Auto's launch; --fit-ctx does nothing beside -c.
    alike = own.pop(NEMO_24)
    for typed in (on[alike], off[alike]):
        flags = [
            {k: v for k, v in _server(row)[0].items() if "--fit-ctx" not in k}
            for row in (typed, auto[NEMO_24 + "auto"])
        ]
        assert flags[0] == flags[1]
        assert _server(typed)[1:] == _server(auto[NEMO_24 + "auto"])[1:]
    for cell, name in own.items():
        assert _server(on[name]) == _server(auto[cell + "auto"]) != _server(off[name]), cell
        assert _facts(on[name])[2] == _facts(off[name])[2], cell


def _tries(**intent):
    return L._as_auto_tries(
        L.GgufLoadIntent(
            **{"model_identifier": "m", "n_ctx": 0, "n_parallel_from_default": True, **intent}
        )
    )


def test_what_is_left_open_beside_extra_arguments():
    fps, both = ("--video-fps", "1"), ("-c", "8192", "--top-k", "20")
    assert _tries(extra_args = fps) == (L._AsAutoTry(extra_args = fps, only_args = True),)
    assert _tries(extra_args = both) == (L._AsAutoTry(extra_args = both, only_args = True),)
    whole = L._AsAutoTry(all_auto = True)
    assert _tries(n_ctx = 4096) == (whole,)
    assert _tries(n_ctx = 4096, extra_args = ("--top-k", "20")) == (whole,)
    settings = lambda args: L._AsAutoTry(extra_args = args, only_args = True, own_settings = True)
    assert _tries(n_ctx = 4096, extra_args = fps) == (
        settings(fps),
        L._AsAutoTry(extra_args = fps, all_auto = True),
        whole,
    )
    for own in (("-c", "8192"), ("--cache-type-k", "f16")):
        assert _tries(n_ctx = 4096, extra_args = own) == (
            settings(own),
            L._AsAutoTry(extra_args = own, all_auto = True),
        )
    named = ("--spec-type", "draft-mtp")
    assert _tries(speculative_type = "mtp", extra_args = named) == (
        settings(named),
        L._AsAutoTry(auto_draft = True, extra_args = named, all_auto = True),
    )
    slots = _tries(n_ctx = 4096, n_parallel = 2, n_parallel_from_default = False)
    assert slots == (L._AsAutoTry(auto_slots = True, all_auto = True), L._AsAutoTry())


def test_settings_that_repeat_auto_give_its_launch_also_with_more_slots():
    whole = (L._AsAutoTry(all_auto = True),)
    own = OWN._replace(slots = 2, expert_cache = False)
    auto = AUTO_FACTS._replace(slots = 2)
    assert _verdict(L._AsAutoPlan(own, whole), auto) == "auto"
    assert L._AsAutoPlan(own, whole).starts(auto, 32768, None)
    assert _verdict(L._AsAutoPlan(own, whole), auto, 65536) == "own"
    assert _verdict(L._AsAutoPlan(own, whole), auto, 0, "f16") == "own"
    assert _verdict(L._AsAutoPlan(own, whole), auto._replace(slots = 3)) == "own"
    assert _verdict(L._AsAutoPlan(own), auto) == "own"
    drafts = own._replace(drafter = True)
    declined = auto._replace(drafter = False, drafter_declined = True)
    assert _verdict(L._AsAutoPlan(drafts, whole), declined) == "auto"
    assert (
        _verdict(L._AsAutoPlan(drafts, whole), declined._replace(drafter_declined = False)) == "own"
    )


def test_settings_without_the_arguments_come_before_autos_launch():
    fps = ("--video-fps", "1")
    alone = L._AsAutoTry(extra_args = fps, only_args = True, own_settings = True)
    both, kept = L._AsAutoTry(extra_args = fps), L._AsAutoTry()

    def ask(
        own,
        facts,
        *tries,
        kv = "q8_0",
    ):
        try:
            L._AsAutoPlan(own, tries).settle(facts, 0, kv)
        except L._AsAutoPlan as again:
            return again
        return "start"

    drafts = OWN._replace(drafter = True, expert_cache = False, kv_types = ("q8_0", "q8_0"))
    cached = AUTO_FACTS._replace(
        drafter = False,
        drafter_declined = True,
        argv = ("llama-server", *fps),
        launch = (("llama-server", "--moe-cache-mib", "auto"),),
    )
    # Alone, the settings drop the drafter for the cache: Auto's cached launch is the reference.
    first = ask(drafts, cached, alone, both, kept)
    assert (first.own, first.tries) == (cached, (both, alone))
    second = ask(cached, cached, both, alone)
    assert second.tries == (alone,)
    assert ask(second.own, cached, *second.tries) == "start" and second.starts(cached, 0, "q8_0")
    for worse in ({"ctx": 16384}, {"drafter_declined": False}, {"slots": 0}):
        same = ask(drafts, cached._replace(**worse), alone, both, kept)
        assert (same.own, same.tries) == (drafts, (both, kept)), worse
    other = cached._replace(argv = ("llama-server",))
    assert ask(drafts, other, alone, both, kept).tries == (kept,)
    assert ask(cached, other, both, alone).tries == (alone,)


def test_a_projector_from_the_environment_is_not_vision_off(monkeypatch):
    args = ("--no-mmproj",)
    for name in ("LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL"):
        monkeypatch.delenv(name, raising = False)
    assert _tries(extra_args = args) == (L._AsAutoTry(extra_args = args, only_args = True),)
    for name in ("LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL"):
        with monkeypatch.context() as env:
            env.setenv(name, "projector.gguf")
            assert _tries(extra_args = args) == ()
            assert _tries(extra_args = ("--offline",)), "llama-server loads it on Auto too"
            assert _tries(n_ctx = 4096, extra_args = args) == (L._AsAutoTry(all_auto = True),)


COMMAND = (
    "llama-server -c 32768 -ub 1024 --video-fps 1.0 --no-mmproj-offload --no-mmproj-auto -ngl -1 --kv-unified --spec-default "
    "--spec-draft-override-tensor a=CPU --cache-ram 900 --load-mode none --load-mode mmap"
).split()


@pytest.mark.parametrize(
    "args, want",
    [
        ("-c 32768", True),
        ("--ctx-size 32768 --ubatch-size 1024", True),
        ("-c 32768 --top-k 20 --offline --no-warmup", True),
        ("--video-fps 1", True),
        ("--gpu-layers -1", True),
        ("-kvu --spec-default --no-mmproj-offload", True),
        ("-otd a=CPU", True),
        ("-lm mmap", True),
        ("--top-k 20", True),
        ("-cram 900", True),
        ("--cache-ram 901", False),
        ("-c 16384", False),
        ("-c 32768 -c 16384", False),
        ("-c 16384 -c 32768", True),
        ("-c 32768 --threads 3", False),
        ("--no-kv-unified", False),
        ("--mmproj-offload", False),
        ("--no-mmproj --offline", True),
        ("--no-mmproj-auto", True),
        ("--no-mmproj --mmproj-auto", False),
        ("--no-mmproj --mmproj p.gguf", False),
        ("-otd b=CPU", False),
        ("--load-mode none", False),
    ],
)
def test_an_argument_repeats_autos_command(args, want):
    assert args_repeat(args.split(), COMMAND) is want


def test_every_typed_drafter_kind_must_be_in_autos_command():
    mtp = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    chain = ["--spec-type", "ngram-mod", *mtp]
    assert args_repeat(mtp, mtp)
    assert args_repeat(chain, chain)
    assert not args_repeat(chain, mtp), "llama-server adds up every --spec-type"


def test_values_that_llama_server_uses_anyway_repeat_auto():
    server = ["llama-server", "--flash-attn", "on", "--load-mode", "none"]
    for args in ("--no-mmap", "-no-mmap", "-b 2048", "-ub 512", "-b 2048 --no-mmap", "-ctk f16"):
        assert args_repeat(args.split(), server), args
        assert args_are_server_defaults(args.split(), 6, "none"), args
    for args in ("--mmap", "-dio", "-b 1024", "-ub 1024", "-fa off"):
        assert not args_repeat(args.split(), server), args
    assert not args_repeat(["-ub", "512"], [*server, "--ubatch-size", "1024"])
    assert not args_repeat(["-ctk", "f16"], [*server, "--cache-type-k", "q8_0"])
    assert not args_repeat(["-b", "2048"], [*server, "--batch-size", "3072"])
    assert args_repeat(["-fa", "auto"], server, None, True)
    assert not args_repeat(["-fa", "auto"], server), "a card where llama-server may choose off"
    assert not args_repeat(["-fa", "off"], server, None, True)
    prio = ["--prio", "2", "--poll", "0", "--prio-batch", "1", "--poll-batch", "0"]
    assert args_that_plan(prio) == args_set_by_hand(prio) == []


DEFAULTS = {
    "fa": ("-fa", "auto"),
    "no_mmap": ("--no-mmap",),
    "batch": ("-b", "2048"),
    "prio": ("--prio", "2"),
}


def test_defaults_typed_by_hand_leave_autos_launch(tmp_path):
    cards = (
        "cuda-linux|gemma4_26b_a4b_q4kxl|v12",
        "cuda-win|qwen36_35b_a3b_q4kxl|v08",
        "cpu-linux|gemma4_26b_a4b_q4kxl|v08",
    )
    radeon = "vulkan-linux|qwen36_35b_a3b_q4kxl|v16|g4|r64|"
    profiles = {n: {**AUTO, "extra_args": list(a)} for n, a in DEFAULTS.items()}
    cells = [f"{card}|g4|r64|{n}" for card in cards for n in (*DEFAULTS, "auto")]
    on, off = H.plan_variants(
        tmp_path,
        [([*cells, radeon + "fa"], {}, RELEASE), ([radeon + "fa"], {SWITCH: "0"}, RELEASE)],
        profiles,
    )
    for card in cards:
        auto = on[f"{card}|g4|r64|auto"]
        for name in DEFAULTS:
            argv = on[f"{card}|g4|r64|{name}"][2]
            if name == "prio":
                at = argv.index("--prio")
                assert argv[at + 1] == "2"
                argv = argv[:at] + argv[at + 2 :]
            assert argv == auto[2], (card, name)
    assert on[radeon + "fa"][2] == off[radeon + "fa"][2], "llama-server decides there"


def test_typed_values_that_need_no_more_memory_than_autos():
    auto = "llama-server --spec-type draft-mtp --spec-draft-n-max 2 --batch-size 3072".split()
    q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    for args, want in (
        ("-b 2048 -ub 1536", {"batch": "2048"}),
        ("--draft-max 3", {"depth": "3"}),
        ("--spec-draft-n-max 1 -b 2048", {"batch": "2048", "depth": "1"}),
        ("-ctk q8_0 -ctv q8_0", {"kv": "q8_0"}),
        ("--spec-draft-n-max 2", {}),
        ("--spec-draft-n-max 8", {}),
        ("--spec-draft-n-max x", {}),
        ("-b 4096", {}),
        ("-b 1024", {}),
        ("-ub 2048", {}),
        ("-ctk q8_0", {}),
        ("-ctk f16 -ctv f16", {}),
        ("-np 4 --fit-target 512", {}),
    ):
        assert args_beside_autos_memory(args.split(), auto) == want, args
    assert args_beside_autos_memory(["-ctk", "q8_0", "-ctv", "q8_0"], auto + q8) == {}
    assert args_beside_autos_memory(["-b", "2048"], ["llama-server"]) == {}
    assert args_beside_autos_memory(["--draft-max", "3"], ["llama-server"]) == {}, "no drafter"
    assert args_repeat(["-np", "1"], ["llama-server", "--parallel", "1"])
    assert not args_repeat(["-np", "2"], ["llama-server", "--parallel", "1"])


BESIDE = "UNSLOTH_OWN_VALUES_BESIDE_AUTO"
WIN_12 = {
    "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
    "free_mib": 11496,
    "avail_mib": 55000,
}
TYPED_AND_SET = {
    "depth": (["--spec-draft-n-max", "3"], {"depth": 3}),
    "batch": (["-b", "2048", "-ub", "1536"], {"n_batch": 2048, "n_ubatch": 1536}),
    "kv": (["-ctk", "q8_0", "-ctv", "q8_0"], {"kv": "q8_0"}),
    "np": (["-np", "1"], {"n_parallel": 1}),
}
KEEPS = (
    ("cuda-linux|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|", {}, ("depth", "batch", "np")),
    ("cuda-linux|qwen4_35b_a3b_iq3xxs_v35|v12|g4|r64|", {}, ("depth", "batch", "kv", "np")),
    ("cuda-win|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|", WIN_12, ("depth", "batch", "np")),
    ("cuda-linux|inkling2_mini_q4kxl|v12|g4|r64|", {}, ("np",)),
)

TYPED_BESIDE_PAGE = {
    "batch": ["-b", "2048", "-ub", "1536"],
    "depth": ["--spec-draft-n-max", "1"],
    "kv": ["-ctk", "q8_0", "-ctv", "q8_0"],
    "np_depth": ["-np", "1", "--spec-draft-n-max", "3"],
}


@pytest.fixture(scope = "module")
def beside(tmp_path_factory):
    H.needs_fork()
    profiles, on, off = {}, [], []
    for i, (cell, own, names) in enumerate(KEEPS):
        profiles[f"auto{i}"] = {**AUTO, **own}
        on.append(f"{cell}auto{i}")
        for name in names:
            typed, setting = TYPED_AND_SET[name]
            profiles[f"typed_{name}{i}"] = {**AUTO, **own, "extra_args": typed}
            profiles[f"set_{name}{i}"] = {**AUTO, **own, **setting}
            on += [f"{cell}typed_{name}{i}", f"{cell}set_{name}{i}"]
            off.append(f"{cell}typed_{name}{i}")
    batch = TYPED_AND_SET["batch"][1]
    for name, args in TYPED_BESIDE_PAGE.items():
        profiles[f"both_{name}"] = {**AUTO, **batch, "extra_args": args, "server_runs": 1}
        on.append(f"{KEEPS[0][0]}both_{name}")
    for name in TYPED_AND_SET:
        profiles[f"typed_{name}1"]["server_runs"] = 1
    return H.plan_variants(
        tmp_path_factory.mktemp("beside"),
        [(on, {}, RELEASE), (off, {BESIDE: "0"}, RELEASE)],
        profiles,
    )


@pytest.mark.parametrize("i, name", [(i, n) for i, k in enumerate(KEEPS) for n in k[2]])
def test_a_typed_value_keeps_autos_context(beside, i, name):
    on, off = beside
    cell = KEEPS[i][0]
    auto, typed, chosen = (on[f"{cell}{n}{i}"] for n in ("auto", f"typed_{name}", f"set_{name}"))
    assert H.flag(typed[2], "-c") == H.flag(auto[2], "-c")
    assert H.flag(typed[2], "--spec-type") == H.flag(auto[2], "--spec-type")
    if name == "kv":
        # On the page an 8-bit context may raise the micro-batch, which takes more memory than Auto's.
        assert int(H.flag(typed[2], "--ubatch-size")) <= int(H.flag(auto[2], "--ubatch-size"))
    else:
        assert last_arguments(typed[2]) == last_arguments(chosen[2])
        assert typed[0]["env_added"] == chosen[0]["env_added"]
    assert args_repeat(TYPED_AND_SET[name][0], typed[2])
    if name != "np":
        assert int(H.flag(off[f"{cell}typed_{name}{i}"][2], "-c")) < int(H.flag(auto[2], "-c"))


@pytest.mark.parametrize("name", TYPED_BESIDE_PAGE)
def test_a_typed_value_beside_a_page_setting_keeps_autos_context(beside, name):
    cell = KEEPS[0][0]
    auto = beside[0][f"{cell}auto0"][2]
    row, _summary, both = beside[0][f"{cell}both_{name}"]
    assert row["started"]["reused"]
    assert H.flag(both, "-c") == H.flag(auto, "-c")
    assert args_repeat([*TYPED_BESIDE_PAGE[name], "-b", "2048", "-ub", "1536"], both)


@pytest.mark.parametrize("name", TYPED_AND_SET)
def test_the_same_typed_value_again_keeps_the_running_server(beside, name):
    on, off = (rows[f"{KEEPS[1][0]}typed_{name}1"][0]["started"] for rows in beside)
    assert on["reused"] and off["reused"]
    assert (on["requested_n_ctx"], on["cache_type_kv"]) == (0, off["cache_type_kv"])


def test_fewer_chats_than_auto_keep_the_context_of_all_of_them():
    q8, f16 = ("q8_0", "q8_0"), ("f16", "f16")
    own = OWN._replace(ctx = 32768, experts = 0.5, kv_types = f16)
    auto = AUTO_FACTS._replace(ctx = 65536, slots = 2, experts = 0.42, kv_types = f16)
    tries = (L._AsAutoTry(auto_slots = True, all_auto = True),)

    def _next(
        auto,
        ctx = 0,
        kv = None,
        own = own,
    ):
        with pytest.raises(L._AsAutoPlan) as again:
            L._AsAutoPlan(own, tries).settle(auto, ctx, kv)
        return again.value

    plan = _next(auto)
    assert plan.now[-5:] == (0, "", 1, 65536, 0.42)
    one = auto._replace(slots = 1, experts = 0.44)
    assert _verdict(plan, one, 0) == "auto"
    assert (
        _verdict(plan, one._replace(experts = 0.38), 0) == "own"
    ), "a smaller expert cache than Auto's"
    longer = _next(auto, own = own._replace(ctx = 56832, kv_types = q8))
    assert (longer.now.keep_slots, longer.now.keep_kv_type) == (1, "")
    assert _verdict(longer, one, 0) == "auto"
    eight = _next(auto._replace(kv_types = q8))
    assert eight.now.keep_kv_type == "q8_0"
    assert _verdict(eight, one._replace(kv_types = q8), 0) == "auto"
    for _ in range(3):
        if eight.now is None:
            break
        with pytest.raises(L._AsAutoPlan) as again:
            eight.settle(one._replace(kv_types = q8), 0, "f16")
        eight = again.value
    assert eight.now is None and eight.own == own
    for other in (
        _next(auto._replace(ctx = 32768)),
        _next(auto, own = own._replace(ctx = 65536)),
        _next(auto._replace(ctx = 131072), own = own._replace(ctx = 98304)),
        _next(auto, 32768),
    ):
        assert other.now is None


ONE_CHAT = {
    "cuda-win|qwen4_35b_a3b_iq3xxs_v35|v16|g4|r32|": (16380, 15000, 24000, 32768),
    "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v16|g4|r64|": (16380, 15000, 55000, 32768),
    # A nearly empty card: one chat got less than two share, and with 8 bits.
    "cuda-linux|qwen4_35b_a3b_iq3xxs_v35|v16|g4|r64|": (16380, 15700, 55000, 50688),
    # Here Auto itself steps the K/V cache to 8 bits.
    "cuda-win|qwen4_35b_a3b_q4kxl_v35|v16|g4|r32|": (16380, 15000, 24000, 32768),
}


def test_one_chat_on_a_16_gb_card_has_autos_context(tmp_path):
    H.needs_fork()
    profiles, cells = {}, []
    for i, (cell, (total, free, ram, _short)) in enumerate(ONE_CHAT.items()):
        card = {
            "cuda_card": ("NVIDIA GeForce RTX 4060 Ti", "8.9"),
            "total_mib": total,
            "free_mib": free,
            "avail_mib": ram,
        }
        profiles[f"auto{i}"] = {**AUTO, **card, "server_runs": 1}
        profiles[f"one{i}"] = {**AUTO, **card, "n_parallel": 1, "server_runs": 1}
        cells += [f"{cell}auto{i}", f"{cell}one{i}"]
    f16 = "cuda-linux|qwen4_35b_a3b_iq3xxs_v35|v12|g4|r64|"
    profiles["f16"] = {**AUTO, "extra_args": ["-ctk", "f16", "-ctv", "f16"]}
    on, off = H.plan_variants(
        tmp_path,
        [
            ([*cells, f16 + "f16", f16 + "auto"], {}, RELEASE),
            (cells[1::2], {BESIDE: "0"}, RELEASE),
        ],
        profiles,
    )
    assert on[f16 + "f16"][2] == on[f16 + "auto"][2]
    for i, (cell, (*_card, short)) in enumerate(ONE_CHAT.items()):
        auto, one = (on[f"{cell}{n}{i}"][2] for n in ("auto", "one"))
        assert (H.flag(auto, "--parallel"), H.flag(one, "--parallel")) == ("2", "1")
        assert H.flag(one, "-c") == H.flag(auto, "-c") == "65536"
        assert H.flag(one, "--spec-type") == H.flag(auto, "--spec-type")
        assert H.flag(off[f"{cell}one{i}"][2], "-c") == str(short)
        now, ran = (on[f"{cell}{n}{i}"][0]["started"] for n in ("auto", "one"))
        assert ran["reused"]
        for key in ("cache_type_kv", "effective_cache_type_kv", "cache_type_kv_auto_stepped"):
            assert ran[key] == now[key], key
        assert ran["cache_type_kv"] is None
        assert ran["cache_type_kv_auto_stepped"] is (H.flag(one, "--cache-type-k") == "q8_0")
    assert ran["cache_type_kv_auto_stepped"], "the last case is the one with 8 bits"


def test_the_arguments_that_stay_beside_autos_plan():
    args = ["-fa", "on", "-c", "8192", "--top-k", "20", "-fa", "auto", "--offline"]
    assert args_that_plan(args) == ["-c", "8192", "-fa", "auto", "--offline"]
    assert args_beside_auto(args) == (["-fa", "on", "--top-k", "20"], ["--offline"])
    assert args_beside_auto(None) == ([], [])
    ram = ["--cache-ram", "900", "--metrics"]
    assert (args_that_plan(ram), args_set_by_hand(ram)) == ([], ram[:2])
    assert args_beside_auto(ram) == (["--metrics"], [])


def test_an_argument_given_twice_starts_the_same_server():
    one = AUTO_FACTS._replace(launch = (("s", "-c", "8192", "-otd", "a=CPU"), frozenset()))
    twice = one._replace(launch = (("s", *one.launch[0][1:], "-c", "8192"), frozenset()))
    assert one.same_server(twice)
    for other in (
        {"launch": (("s", "-c", "4096", *one.launch[0][1:], "-c", "4096"), frozenset())},
        {"launch": (one.launch[0], frozenset({("A", "1")}))},
        {"kv_types": ("f16", "f16")},
        {"prompt_cache_mib": 1},
    ):
        assert not one.same_server(twice._replace(**other)), other


def test_arguments_that_repeat_auto_give_autos_launch_or_todays():
    fps = ("--video-fps", "1")
    only = (L._AsAutoTry(extra_args = fps, only_args = True),)
    auto = AUTO_FACTS._replace(argv = ("llama-server", *fps), launch = (("auto",),))
    own = OWN._replace(expert_cache = False)
    for slots in (1, 4):
        less, more = own._replace(slots = slots), auto._replace(slots = slots)
        assert _verdict(L._AsAutoPlan(less, only), more, 0) == "auto"
        assert L._AsAutoPlan(less, only).starts(more, 0, None)
    for today in (
        {"ctx": 65536},
        {"slots": 2},
        {"drafter": True, "expert_cache": True, "ctx": 65536},
        {"drafter_declined": True},
    ):
        assert _verdict(L._AsAutoPlan(own._replace(**today), only), auto, 0) == "own", today
    drafts = own._replace(drafter = True)
    left_out = auto._replace(drafter = False, drafter_declined = True)
    assert _verdict(L._AsAutoPlan(drafts, only), left_out, 0) == "auto"
    for no in ({"ctx": 16384}, {"slots": 2}, {"drafter_declined": False}):
        assert _verdict(L._AsAutoPlan(drafts, only), left_out._replace(**no), 0) == "own", no
    same = auto._replace(launch = (("own",),), prompt_cache_mib = 8192)
    assert _verdict(L._AsAutoPlan(same, only), auto, 0) == "auto"
    assert not auto.gives_back(same)
    wider = auto._replace(ubatch = 2048, launch = (("own",),))
    assert _verdict(L._AsAutoPlan(wider, only), auto, 0) == "own"
    other = auto._replace(argv = ("llama-server", "--video-fps", "2"))
    assert _verdict(L._AsAutoPlan(own, only), other, 0) == "own"
    assert not L._AsAutoPlan(own, only).starts(other, 0, None)
    tries = (L._AsAutoTry(extra_args = fps), L._AsAutoTry())
    with pytest.raises(L._AsAutoPlan) as again:
        L._AsAutoPlan(own, tries).settle(auto, 16384, None)
    assert again.value.tries == (L._AsAutoTry(16384, extra_args = fps), L._AsAutoTry())
    assert _verdict(L._AsAutoPlan(own, tries), other, 32768) == [(0, False, 0)]


def test_a_drafter_file_in_the_arguments_is_one_auto_can_use():
    named = ("--spec-type", "draft-mtp", "-md", "mtp.gguf")
    assert L._drafters_named_in(named, (None, None, None)) == ("mtp.gguf", None, None)
    assert L._drafters_named_in(named, ("a", None, "b")) == ("a", None, "b")
    assert L._drafters_named_in(named[2:], (None, None, None)) == (None, None, None)
    assert L._drafters_named_in(("-c", "8192"), ("a", None, None)) == ("a", None, None)


IQ3_16_R16 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g4|r16|"
CACHE_RAM_FORMS = {
    "long": ["--cache-ram", "auto"],
    "short": ["-cram", "auto"],
    "inline": ["--cache-ram=auto"],
    "no_limit": ["-cram", "-1"],
    "off": ["-cram", "0"],
    "number": ["-cram=900"],
}


def test_every_form_of_the_prompt_cache_size_loads(tmp_path):
    H.needs_fork()
    profiles = {
        **{
            name: {**AUTO, "avail_mib": 9216, "extra_args": args}
            for name, args in CACHE_RAM_FORMS.items()
        },
        "none": {**AUTO, "avail_mib": 9216},
        "ctx_long": {**AUTO, "ctx": 65536, "extra_args": ["--cache-ram", "auto"]},
    }
    cells = [IQ3_16_R16 + name for name in ("none", *CACHE_RAM_FORMS)] + [QWEN4_16 + "ctx_long"]
    typed, by_env = H.plan_variants(
        tmp_path,
        [(cells, {}, RELEASE), ([IQ3_16_R16 + "none"], {"LLAMA_ARG_CACHE_RAM": "auto"}, RELEASE)],
        profiles,
    )
    auto = typed[IQ3_16_R16 + "none"][2]
    assert H.flag(auto, "--spec-type") == "draft-dflash"
    assert by_env[IQ3_16_R16 + "none"][0]["argv"]
    for name, args in CACHE_RAM_FORMS.items():
        argv = typed[IQ3_16_R16 + name][0]["argv"]
        assert args_repeat(args, argv), (name, argv)
        assert H.flag(argv, "--spec-type") == "draft-dflash", (name, argv)
    assert args_repeat(["--cache-ram", "auto"], typed[QWEN4_16 + "ctx_long"][0]["argv"])


def test_launch_facts_read_every_spelling():
    base = ["llama-server", "-c", "8192", "--spec-type", "draft-mtp"]

    def facts(*args, **env):
        return L._LaunchFacts.read([*base, *args], env, False, 0.35)

    sizes = {name: facts(*args).prompt_cache_mib for name, args in CACHE_RAM_FORMS.items()}
    default = L._LLAMA_CACHE_RAM_DEFAULT_MIB
    assert sizes == {
        "long": default,
        "short": default,
        "inline": default,
        "no_limit": math.inf,
        "off": 0,
        "number": 900,
    }
    assert facts(LLAMA_ARG_CACHE_RAM = "auto").prompt_cache_mib == default
    assert facts(LLAMA_ARG_CACHE_RAM = "-1").prompt_cache_mib == math.inf
    switched = facts("--cache-ram", "0", LLAMA_KV_LEND = "1")
    assert switched.gives_back(facts("-cram", "0"))
    assert not switched.gives_back(facts("-cram", "-1"))
    short = facts("-ctk", "q8_0", "-ctv=q8_0", "-cram=900", "-fitt", "608")
    assert short.args == tuple(base) and short.fit_target_mib == 608
    odd = facts("--spec-draft-n-max", "x", **{L._LM_BATCH_ENV: "auto"})
    assert odd.draft_depth == odd.prompt_group == 0


def test_room_for_a_prompt_is_no_switch_to_keep():
    room = dict.fromkeys(L._PROMPT_ROOM_ENVS, "224")
    own = OWN._replace(launch = ((), {**room, "LLAMA_KV_LEND": "1"}))
    assert AUTO_FACTS._replace(launch = ((), {"LLAMA_KV_LEND": "1"})).keeps_switches(own)
    assert not AUTO_FACTS._replace(launch = ((), room)).keeps_switches(own)


def test_a_smaller_micro_batch_in_the_extra_arguments_keeps_lending(tmp_path):
    H.needs_fork()
    profiles = {"ub_args": {**AUTO, "extra_args": ["--ubatch-size", "1024"]}}
    rows = H.plan_variants(
        tmp_path, [([QWEN4_12 + n for n in ("auto", "ub_args")], {}, RELEASE)], profiles
    )[0]
    auto, small = (rows[QWEN4_12 + n] for n in ("auto", "ub_args"))
    assert (H.flag(auto[2], "--ubatch-size"), H.flag(small[2], "--ubatch-size")) == ("1536", "1024")
    assert H.flag(small[2], "-c") == H.flag(auto[2], "-c") == "131072"
    assert small[0]["env_added"]["LLAMA_KV_LEND"] == auto[0]["env_added"]["LLAMA_KV_LEND"]


@pytest.mark.parametrize(
    "cap, raised, held, wants",
    [
        (0, (2048, 2048), (None, None), (2048, 2048)),
        (2048, (2048, 2048), (None, None), (2048, 2048)),
        (1300, (2048, 2048), (None, None), (2048, 1300)),
        (1024, (4096, 4096), (None, 512), (4096, 1024)),
        (1024, (2048, 2048), (2048, 1120), (2048, 1120)),
        (1024, (None, None), (None, None), (None, None)),
    ],
)
def test_a_raise_stops_at_the_users_micro_batch(cap, raised, held, wants):
    assert L._raise_up_to(cap, raised, held) == wants


SMALLER = {
    "cuda-linux|gemma4_26b_a4b_q4kxl|v12|g4|r64|": 1536,
    "cuda-linux|qwen36_35b_a3b_q4kxl|v16|g4|r64|": 1300,
    "cuda-win|inkling2_mini_q4kxl|v8|g4|r64|": 1024,
    "rocm-linux|qwen4_35b_a3b_q4kxl|v32|g4|r64|": 1536,
}


@pytest.fixture(scope = "module")
def smaller(tmp_path_factory):
    H.needs_fork()
    profiles = {"auto": AUTO, **{f"ub{n}": {**AUTO, "n_ubatch": n} for n in SMALLER.values()}}
    cells = [cell + name for cell, n in SMALLER.items() for name in ("auto", f"ub{n}")]
    return H.plan_variants(tmp_path_factory.mktemp("smaller"), [(cells, {}, RELEASE)], profiles)[0]


@pytest.mark.parametrize("cell", SMALLER)
def test_a_smaller_micro_batch_keeps_autos_context(smaller, cell):
    auto, small = (smaller[cell + name][2] for name in ("auto", f"ub{SMALLER[cell]}"))
    assert H.flag(small, "--ubatch-size") == str(SMALLER[cell])
    assert int(H.flag(auto, "--ubatch-size")) > SMALLER[cell]
    assert int(H.flag(small, "-c")) >= int(H.flag(auto, "-c"))
    assert H.flag(small, "--parallel") == H.flag(auto, "--parallel")
    assert H.flag(small, "--spec-type") == H.flag(auto, "--spec-type")


RTX5060TI = {
    "cuda_card": ("NVIDIA GeForce RTX 5060 Ti", "12.0"),
    "total_mib": 16311,
    "free_mib": 15850,
    "width": 8,
}
KV_8_BIT = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
TYPED_KV = {
    "auto": {},
    "q8": {"kv": "q8_0"},
    "q5": {"kv": "q5_1"},
    "q4": {"kv": "q4_0"},
    "q8_args": {"extra_args": KV_8_BIT},
    "q8_saved": {"kv": "q8_0", "ctx": 65536, "n_ubatch": 1024, "n_parallel": 2},
    "bf16": {"kv": "bf16"},
    "x16": {"width": 16},
    "x16_q8": {"width": 16, "kv": "q8_0"},
    "one_chat": {"width": 16, "n_parallel": 1},
    "one_chat_1024": {"width": 16, "n_parallel": 1, "n_ubatch": 1024},
    "one_chat_2048": {"width": 16, "n_parallel": 1, "n_ubatch": 2048},
    "one_chat_less_free": {"width": 16, "n_parallel": 1, "free_mib": 14800},
    "one_chat_x8": {"n_parallel": 1},
    "three_chats": {"width": 16, "n_parallel": 3},
    "four_chats": {"width": 16, "n_parallel": 4},
    "four_chats_x8": {"n_parallel": 4},
    "x16_ctx": {"width": 16, "extra_args": ["-c", "65536"]},
    "x16_fit": {"width": 16, "extra_args": ["--fit-target", "736"]},
    "x16_long": {"width": 16, "ctx": 131072},
    "x8_long_f16": {"ctx": 131072, "kv": "f16"},
    "x16_long_less_free": {
        "width": 16,
        "ctx": 131072,
        "kv": "f16",
        "n_parallel": 1,
        "free_mib": 14800,
    },
}
RTX4060TI = {"cuda_card": ("NVIDIA GeForce RTX 4060 Ti", "8.9"), "total_mib": 16380}
RTX40 = {"rtx40": RTX4060TI, "rtx40_q8": {**RTX4060TI, "kv": "q8_0"}}
OTHER_16GB = {
    "rtx40_q5": {**RTX4060TI, "kv": "q5_1"},
    "rtx40_q4": {**RTX4060TI, "kv": "q4_0"},
    "rtx_a4000_q8": {"cuda_card": ("NVIDIA RTX A4000", "8.6"), "total_mib": 16376, "kv": "q8_0"},
}


@pytest.fixture(scope = "module")
def typed_kv(tmp_path_factory):
    H.needs_fork()
    more = {**TYPED_KV, **RTX40, **OTHER_16GB}
    profiles = {name: {**RTX5060TI, **card} for name, card in more.items()}
    cells = [QWEN4_16 + name for name in profiles]
    on, off = H.plan_variants(
        tmp_path_factory.mktemp("typed_kv"),
        [(cells, {}, RELEASE), (cells, {"UNSLOTH_QWEN4_16GB_LEND": "off"}, RELEASE)],
        profiles,
    )
    return {name: (on[QWEN4_16 + name], off[QWEN4_16 + name]) for name in profiles}


def _without_kv(argv):
    out, skip = [], ("--cache-type-k", "--cache-type-v", "--preempt-ram")
    for i, arg in enumerate(argv):
        if arg not in skip and (not i or argv[i - 1] not in skip):
            out.append(arg)
    return out


@pytest.mark.parametrize("name", ["q8", "q8_args", "q8_saved", "q5"])
def test_8_and_5_bit_kv_keep_the_launch_that_lends_chat_memory(typed_kv, name):
    (auto, _), (own, _) = typed_kv["auto"], typed_kv[name]
    kv = (H.flag(own[2], "--cache-type-k"), H.flag(own[2], "--cache-type-v"))
    assert kv == (("q5_1", "q5_1") if name == "q5" else ("q8_0", "q8_0"))
    assert auto[0]["env_added"]["LLAMA_KV_LEND"] == "8192" and "--cpu-moe" in auto[2]
    assert own[0]["env_added"] == auto[0]["env_added"]
    assert sorted(_without_kv(own[2])) == sorted(_without_kv(auto[2]))


@pytest.mark.parametrize("name", ["q8", "q8_saved", "q5"])
def test_8_and_5_bit_kv_have_no_less_context_and_an_off_switch(typed_kv, name):
    on, off = typed_kv[name]
    assert int(H.flag(on[2], "-c")) >= int(H.flag(off[2], "-c"))
    assert H.flag(on[2], "--parallel") == H.flag(off[2], "--parallel")
    assert "LLAMA_KV_LEND" not in off[0]["env_added"] and "--cpu-moe" not in off[2]
    assert off[0]["env_added"]["LLAMA_MOE_LAYER_MAJOR_POOL_MIB"] == "192"
    assert H.flag(off[2], "--fit-target") == "512"


BESIDE_KV = {
    "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|": {"n_ubatch": 2048},
    "cuda-win|qwen4_35b_a3b_q4kxl|v16|g4|r64|": {"ctx": 65536},
    "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|": {"n_ubatch": 2048},
}


@pytest.fixture(scope = "module")
def beside_kv(tmp_path_factory):
    H.needs_fork()
    profiles = {"kv_alone": {"kv": "q8_0"}}
    cells = []
    for i, (cell, value) in enumerate(BESIDE_KV.items()):
        profiles[f"kv_and_{i}"] = {"kv": "q8_0", **value}
        cells += [cell + "kv_alone", f"{cell}kv_and_{i}"]
    work = tmp_path_factory.mktemp("beside_kv")
    rows = H.plan_variants(work, [(cells, {}, RELEASE)], profiles)[0]
    return [(rows[c + "kv_alone"], rows[f"{c}kv_and_{i}"]) for i, c in enumerate(BESIDE_KV)]


@pytest.mark.parametrize("i", range(len(BESIDE_KV)))
def test_a_value_of_auto_beside_a_kv_type_costs_nothing(beside_kv, i):
    alone, both = beside_kv[i]
    assert both[2] == alone[2] and both[0]["env_added"] == alone[0]["env_added"]


def test_8_bit_kv_keeps_autos_launch_behind_a_fast_link(typed_kv):
    (auto, _), (own, _) = typed_kv["x16"], typed_kv["x16_q8"]
    assert auto[0]["env_added"]["LLAMA_KV_LEND"] == "8192"
    assert own[0]["env_added"] == auto[0]["env_added"]
    assert sorted(_without_kv(own[2])) == sorted(_without_kv(auto[2]))


def _without_slots(argv):
    argv, several = _without_kv(argv), ("--parallel", "--ctx-checkpoints")
    return [
        a
        for i, a in enumerate(argv)
        if a not in (*several, "--kv-unified") and argv[i - 1] not in several
    ]


@pytest.mark.parametrize("name", ["one_chat", "one_chat_1024", "one_chat_less_free"])
def test_one_chat_lends_its_memory_like_two(typed_kv, name):
    (two, _), (one, off) = typed_kv["x16"], typed_kv[name]
    assert H.flag(one[2], "--parallel") == H.flag(off[2], "--parallel") == "1"
    ctx = "65536" if name == "one_chat_less_free" else "131072"
    assert (H.flag(one[2], "-c"), H.flag(off[2], "-c")) == (ctx, "65536")
    assert H.flag(one[2], "--ubatch-size") == "1024" and H.flag(one[2], "--batch-size") is None
    share = "LLAMA_SERVER_PROMPT_SHARE"
    env = {k: v for k, v in two[0]["env_added"].items() if k != share}
    assert one[0]["env_added"] == env and env["LLAMA_KV_LEND"] == "8192"
    if ctx == "131072":
        assert _without_slots(one[2]) == _without_slots(two[2])
    assert "LLAMA_KV_LEND" not in off[0]["env_added"]


@pytest.mark.parametrize("name", ["three_chats", "four_chats", "four_chats_x8"])
def test_three_or_four_chats_that_share_a_long_context_keep_their_launch(typed_kv, name):
    on, off = typed_kv[name]
    assert int(H.flag(on[2], "-c")) > 65536 and H.flag(on[2], "--fit-target") == "512"
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]
    assert "LLAMA_KV_LEND" not in on[0]["env_added"]


@pytest.mark.parametrize("name", ["x16_ctx", "x16_fit"])
def test_typing_a_value_of_the_shorter_launch_keeps_it_lending(typed_kv, name):
    (auto, _), (own, _) = typed_kv["x16"], typed_kv[name]
    assert H.flag(own[2], "-c") == "65536" and H.flag(own[2], "--fit-target") == "736"
    assert own[0]["env_added"] == auto[0]["env_added"]


def test_typing_the_longer_context_is_autos_launch(typed_kv):
    (auto, _), (own, _) = typed_kv["x16"], typed_kv["x16_long"]
    assert H.flag(own[2], "-c") == H.flag(auto[2], "-c") == "131072"
    assert own[2] == auto[2] and own[0]["env_added"] == auto[0]["env_added"]


@pytest.mark.parametrize("name", ["x8_long_f16", "x16_long_less_free"])
def test_the_longer_context_set_by_hand_lends_only_where_it_was_measured(typed_kv, name):
    on, off = typed_kv[name]
    assert H.flag(on[2], "-c") == "131072" and "LLAMA_KV_LEND" not in on[0]["env_added"]
    assert on[2] == off[2]


def test_one_chat_needs_a_fast_link_and_no_larger_micro_batch_of_the_user(typed_kv):
    for name in ("one_chat_x8", "one_chat_2048"):
        on, off = typed_kv[name]
        assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"], name
        assert H.flag(on[2], "--ubatch-size") == "2048", name


RTX5070TI = {"cuda_card": ("NVIDIA GeForce RTX 5070 Ti", "12.0"), "width": 16}
TYPED_65536 = {"n_parallel": 1, "ctx": 65536}
NO_LENDING = {
    "kv": {**TYPED_65536, "extra_args": ["-ctk", "q8_0", "-ctv", "q8_0"]},
    "cache": {**TYPED_65536, "extra_args": ["--moe-cache-mib", "auto"]},
    "drafter": {**TYPED_65536, "extra_args": ["--spec-type", "draft-mtp"]},
    "room": {**TYPED_65536, "extra_args": ["--fit-target", "1024"], "free_mib": 14700},
    "three": {"n_parallel": 3, "ctx": 65536, "free_mib": 14500},
    "four": {"n_parallel": 4, "ctx": 65536, "free_mib": 15360},
    "graphs": {"env": {"GGML_CUDA_GRAPH_RESERVE_MIB": "0"}},
    "chain": {"env": {"LLAMA_MOE_PROMPT_CHAIN": "0"}},
    "laptop": {
        "cuda_card": ("NVIDIA GeForce RTX 5090 Laptop GPU", "12.0"),
        "total_mib": 24463,
        "free_mib": 15000,
    },
    "larger": {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "total_mib": 32607,
        "free_mib": 15300,
    },
}


@pytest.fixture(scope = "module")
def fast_link(tmp_path_factory):
    H.needs_fork()
    profiles = {name: {**RTX5060TI, **RTX5070TI, **more} for name, more in NO_LENDING.items()}
    profiles["one"] = {**RTX5060TI, **RTX5070TI, "n_parallel": 1}
    cells = [QWEN4_16 + name for name in profiles]
    off, no_pictures = {"UNSLOTH_QWEN4_16GB_LEND": "off"}, {"LAUNCH_PLAN_TEXTONLY_RETRY": "1"}
    return H.plan_variants(
        tmp_path_factory.mktemp("fast_link"),
        [
            (cells, {}, RELEASE),
            (cells, off, RELEASE),
            ([QWEN4_16 + "one"], {}, {**RELEASE, **no_pictures}),
            ([QWEN4_16 + "one"], off, {**RELEASE, **no_pictures}),
        ],
        profiles,
    )


@pytest.mark.parametrize("name", NO_LENDING)
def test_launches_that_were_not_timed_do_not_lend_behind_a_fast_link(fast_link, name):
    on, off = (rows[QWEN4_16 + name] for rows in fast_link[:2])
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]
    assert "LLAMA_KV_LEND" not in on[0]["env_added"]


def test_one_chat_keeps_its_context_when_the_projector_cannot_load(fast_link):
    on, off = (rows[QWEN4_16 + "one"][0] for rows in fast_link[2:])
    assert on["env_added"]["LLAMA_KV_LEND"] == "8192"
    for flag in ("-c", "--parallel", "--ubatch-size", "--fit-target", "--moe-cache-mib"):
        assert H.flag(on["retry_argv"], flag) == H.flag(off["retry_argv"], flag), flag
    assert "--mmproj" not in on["retry_argv"]
    assert H.flag(on["retry_argv"], "-c") == "65536"


def test_8_bit_kv_keeps_autos_launch_on_a_16_gb_rtx_40(typed_kv):
    (auto, _), (own, off) = typed_kv["rtx40"], typed_kv["rtx40_q8"]
    assert own[0]["env_added"] == auto[0]["env_added"]
    assert own[0]["env_added"]["LLAMA_MOE_PROMPT_CHAIN"] == "1"
    assert sorted(_without_kv(own[2])) == sorted(_without_kv(auto[2]))
    assert "LLAMA_MOE_PROMPT_CHAIN" not in off[0]["env_added"]
    assert [H.flag(r[2], "--fit-target") for r in (own, off)] == ["608", "512"]
    assert H.flag(own[2], "-c") == H.flag(off[2], "-c") == "65536"


@pytest.mark.parametrize("name", ["bf16", "q4", *OTHER_16GB])
def test_other_kv_types_and_cards_do_not_move(typed_kv, name):
    on, off = typed_kv[name]
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]


def test_the_trials_use_what_the_own_plan_read_after_its_wait(monkeypatch):
    asked, seen, free, notes = [], [], [1000], []  # a trial swallows a failed assert

    @L._cards_once_for_trials
    def read(binary = None, *, for_llama_server = False):
        asked.append(for_llama_server)
        L.LlamaCppBackend._GPU_IDS_ARE_PCI_INDICES = for_llama_server
        L.LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB[0] = free[0] if for_llama_server else 1
        return [(0, free[0], 16000)]

    def plan(self, _intent, **_kwargs):
        if L._AS_AUTO_PLAN.silent:
            notes.append(self._last_kill_monotonic)
            seen.append(read("server", for_llama_server = True)[0][1])
            notes.append(L.LlamaCppBackend._GPU_IDS_ARE_PCI_INDICES)
            notes.append(dict(L.LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB))
            L.LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB[0] = 1
            read("server", for_llama_server = True).clear()
            notes.append(dict(L.LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB))
            raise L._AsAutoFacts(None)
        read("server", for_llama_server = True)
        L._AS_AUTO_PLAN.cards.clear()  # as the load does behind its wait
        free[0] = 9000
        seen.append(read("server", for_llama_server = True)[0][1])
        read("server")  # a reading of another kind leaves its own commit figure
        notes.append(dict(L.LlamaCppBackend._WINDOWS_COMMIT_FREE_MIB))
        L._AS_AUTO_PLAN.compare(SimpleNamespace(now = True, settle = lambda *_a: None))
        return "started"

    monkeypatch.setattr(L.LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", None)
    monkeypatch.setattr(L.LlamaCppBackend, "_WINDOWS_COMMIT_FREE_MIB", {})
    monkeypatch.setattr(L, "_own_values_as_auto", lambda _intent: True)
    backend = SimpleNamespace(
        _last_kill_monotonic = 12.0,
        _cpu_fallback_runtime = None,
        _cpu_fallback_reason = None,
        _cancel_event = threading.Event(),
        _serial_load_lock = threading.RLock(),
    )
    intent = SimpleNamespace(n_ctx = 4096, cache_type_kv = None, extra_args = None)
    assert L._plan_again_as_auto(plan)(backend, intent) == "started"
    assert notes == [{0: 1}, 0.0, True, {0: 9000}, {0: 9000}]
    assert seen == [9000, 9000] and asked == [True, True, False]
    assert backend._last_kill_monotonic == 12.0 and L._AS_AUTO_PLAN.cards is None
    read("server", for_llama_server = True)
    assert len(asked) == 4
