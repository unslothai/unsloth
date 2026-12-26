# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Setting by hand the context, K/V type, slots or batch size that Auto would choose must not start a worse launch than Auto."""

from __future__ import annotations

import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402

pytestmark = pytest.mark.xdist_group("own_values_as_auto")

SWITCH = "UNSLOTH_OWN_VALUES_AS_AUTO"
QWEN38 = "cuda-linux|qwen38_27b_q4kxl|v16|g4|r64|"
QWEN38_AMD = "rocm-win|qwen38_27b_q4kxl|v16|g4|r64|"
QWEN38_24 = "cuda-linux|qwen38_27b_q4kxl|v24|g4|r64|"
GEMMA_24 = "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|"
QWEN4_WIN = "cuda-win|qwen4_35b_a3b_q4kxl|v10|g4|r32|"
IQ3_12 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v12|g4|r64|"
R9700 = "rocm-linux|qwen4_35b_a3b_iq3xxs|v32|g4|r32|"
IQ3 = "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g3|r32|"
QWEN4_12 = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|"
MUSE = "cuda-linux|muse_glimmer_q4kxl|v16|g4|r64|"
GEMMA_AMD = "rocm-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|"
# With the published libraries, as golden.txt is planned.
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
AUTO = H.PROFILES["auto"]
GEMMA = H.PROFILES["hip_auto_lib"]
PROFILES = {
    "ctx": {"ctx": 32768},
    "kv": {"kv": "q8_0"},
    "both": {"ctx": 32768, "kv": "q8_0"},
    "f16": {"ctx": 32768, "kv": "f16"},
    "half": {"ctx": 16384},
    "half_kv": {"ctx": 16384, "kv": "q8_0"},
    "half_long": {"ctx": 65536},
    "double": {"ctx": 65536},
    "kv_4slots": {"kv": "q8_0", "n_parallel": 4},
    "ctx_4slots": {"ctx": 32768, "n_parallel": 4},
    "one_slot": {"n_parallel": 1},
    "two_slots": {"n_parallel": 2},
    "kv_f16": {"kv": "f16"},
    "ub": {"n_ubatch": 2048},
    "ub_1024": {"n_ubatch": 1024},
    "gemma": GEMMA,
    "runs_auto": {"server_runs": 1},
    "runs_both": {"server_runs": 1, "ctx": 32768, "kv": "q8_0"},
    "runs_half": {"server_runs": 1, "ctx": 16384},
}
# What the user sets is what Auto chooses there.
SAME = (
    (QWEN38, "ctx"),
    (QWEN38, "kv"),
    (QWEN38, "both"),
    # Without the repair: no K/V lending.
    (IQ3_12, "kv_f16"),
    # ... 12,800 tokens less.
    (GEMMA_24, "one_slot"),
    # ... two settings of the drafter's kernels less.
    (QWEN38_24, "two_slots"),
    # ... tens of thousands of tokens less.
    (R9700, "ub"),
)
# (what the user sets, the drafter's depth, tokens, slots, K/V type)
WANT = {
    QWEN38 + "ctx": (1, 32768, 1, "q8_0"),
    QWEN38 + "kv": (1, 32768, 1, "q8_0"),
    QWEN38 + "both": (1, 32768, 1, "q8_0"),
    # A shorter context keeps the slots too when the drafter fits beside them.
    QWEN38 + "half": (1, 16384, 4, "q8_0"),
    QWEN38_AMD + "ctx": (1, 32768, 1, "q8_0"),
    IQ3 + "ctx": (2, 32768, 1, "q8_0"),
    IQ3 + "f16": (2, 32768, 1, "f16"),
    IQ3 + "half_kv": (2, 16384, 1, "q8_0"),
    QWEN4_12 + "half_long": (1, 65536, 1, "q8_0"),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    auto = [
        p + "auto" for p in (QWEN38, QWEN38_AMD, IQ3, QWEN4_12, MUSE, *{c for c, _ in SAME[3:]})
    ] + [GEMMA_AMD + "gemma"]
    own = [
        *dict.fromkeys([*WANT, *(c + o for c, o in SAME)]),
        *(
            p
            for p in (
                QWEN4_WIN + "ctx",
                QWEN38 + "double",
                QWEN38 + "ctx_4slots",
                R9700 + "ub_1024",
            )
        ),
        MUSE + "kv",
        MUSE + "kv_4slots",
    ]
    runs = [QWEN38 + "runs_auto", QWEN38 + "runs_both", QWEN38 + "runs_half"]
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


@pytest.mark.parametrize("cell, own", SAME)
def test_autos_values_by_hand_give_autos_command(plans, cell, own):
    on, off = plans
    auto, hand = on[cell + "auto"], on[cell + own]
    # A type the user names is on the command line even where it is llama.cpp's own.
    named = [a for a in hand[2] if a not in ("--cache-type-k", "--cache-type-v", "f16")]
    assert named == [a for a in auto[2] if a not in ("--cache-type-k", "--cache-type-v", "f16")]
    assert (auto[0]["env_added"], _facts(auto)) == (hand[0]["env_added"], _facts(hand))
    assert off[cell + own][1] != auto[1], "without the repair the launch differs here"


def test_a_chosen_kv_type_keeps_the_context(plans):
    on, off = plans
    auto = _facts(on[MUSE + "auto"])
    assert _facts(on[MUSE + "kv"]) == auto
    assert _facts(off[MUSE + "kv"])[1] < auto[1] // 2


def test_own_slots_and_a_longer_context_are_not_touched(plans):
    on, off = plans
    # Auto's launch would only take f16 away on QWEN4_WIN.
    for cell in (MUSE + "kv_4slots", QWEN38 + "double", R9700 + "ub_1024", QWEN4_WIN + "ctx"):
        assert on[cell][2] == off[cell][2]
        assert on[cell][1] == off[cell][1]
    assert _facts(on[MUSE + "kv_4slots"])[2] == 4
    assert _facts(on[QWEN38 + "ctx_4slots"])[1:3] == (32768, 4)
    assert _facts(on[QWEN38 + "double"])[1] == 65536
    assert H.flag(on[R9700 + "ub_1024"][2], "--ubatch-size") == "1024"


def test_prompt_groups_stay_with_autos_context(plans):
    on, off = plans
    group = "LLAMA_MOE_LAYER_MAJOR_BATCH"
    auto = on[GEMMA_AMD + "gemma"][0]["env_added"]
    assert auto.get(group)
    assert on[GEMMA_AMD + "gemma_ctx"][0]["env_added"].get(group) == auto[group]
    assert group not in off[GEMMA_AMD + "gemma_ctx"][0]["env_added"]


def test_a_started_server_records_what_the_user_set(plans):
    on, _off = plans
    auto, both, half = (on[QWEN38 + f"runs_{k}"][0]["started"] for k in ("auto", "both", "half"))
    assert auto["reused"] and both["reused"] and half["reused"]
    assert (auto["requested_n_ctx"], auto["cache_type_kv"]) == (0, None)
    assert (both["requested_n_ctx"], both["cache_type_kv"]) == (32768, "q8_0")
    assert (half["requested_n_ctx"], half["cache_type_kv"]) == (16384, None)
    assert half["context_length"] == 16384
    assert half["max_context_length"] == auto["max_context_length"], "a longer one is still offered"


OWN = L._LaunchFacts(False, False, True, 32768, 4, 0, 2.0, False, 0, 512, launch = (("own",),))
AUTO_FACTS = L._LaunchFacts(True, False, True, 32768, 1, 2, 1.0, False, 0, 1024, ("q8_0", "q8_0"))


def _verdict(
    plan,
    facts,
    ctx = 32768,
    kv = None,
):
    """auto: start it, own: the user's own plan, else what is tried next."""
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
        ({}, 32768, "f16", [(32768, True, 4), (32768, True, 0)]),
        ({}, 16384, None, [(16384, False, 4), (16384, False, 0)]),
        ({"slots": 4}, 16384, "f16", [(16384, False, 0), (16384, True, 0)]),
        ({}, 65536, None, "own"),
    ],
)
def test_which_plan_starts(changes, ctx, kv, want):
    assert _verdict(L._AsAutoPlan(OWN), AUTO_FACTS._replace(**changes), ctx, kv) == want


def test_slots_and_batch_set_by_hand():
    tries = (L._AsAutoTry(auto_slots = True), L._AsAutoTry())
    one = OWN._replace(slots = 1)
    assert _verdict(L._AsAutoPlan(one, tries), AUTO_FACTS) == "auto"
    batch = (L._AsAutoTry(auto_batch = True),)
    assert _verdict(L._AsAutoPlan(OWN._replace(ubatch = 1024), batch), AUTO_FACTS, 0) == "auto"
    assert _verdict(L._AsAutoPlan(OWN, batch), AUTO_FACTS, 0) == "own"
    # Auto would take one slot, the user set four: only the context is compared then.
    assert _verdict(L._AsAutoPlan(OWN, tries), AUTO_FACTS) == [(0, False, 0)]
    assert _verdict(L._AsAutoPlan(OWN, tries[:1]), AUTO_FACTS, 0) == "own"


def test_todays_launch_stays_unless_autos_gives_something_back():
    auto = AUTO_FACTS._replace(experts = 0.40)
    # Slots, K/V type, draft depth and micro-batch alone are only taken away.
    exact = dict(kv_bytes = 2.0, kv_types = ("f16", "f16"))
    own = auto._replace(
        slots = 4, draft_depth = 3, ubatch = 2048, experts = 0.39, launch = (("own",),), **exact
    )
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
    # Only the K/V type was set: a longer context counts.
    longer = auto._replace(ctx = 65536)
    assert _verdict(L._AsAutoPlan(own._replace(kv_types = auto.kv_types)), longer, 0) == "auto"
    # Better in some points and worse in none.
    assert _verdict(L._AsAutoPlan(auto._replace(draft_depth = 1, launch = (1,))), auto) == "auto"
    same = AUTO_FACTS._replace(launch = (("llama-server",), frozenset()))
    assert _verdict(L._AsAutoPlan(same), same) == "own"


def test_the_launch_key_leaves_out_what_changes_with_every_start():
    argv = ["llama-server", "--port", "1", "-c", "8192", "--fit-ctx", "8192", "--jinja"]
    assert L._argv_without_run_values(argv) == ("llama-server", "-c", "8192", "--jinja")


def test_the_users_drafter_is_never_dropped():
    drafts = OWN._replace(drafter = True, draft_depth = 2)
    off = AUTO_FACTS._replace(drafter = False, draft_depth = 0)
    assert _verdict(L._AsAutoPlan(drafts), off) == "own"


def test_a_shorter_context_takes_autos_plan_only_if_it_is_better():
    tries = (L._AsAutoTry(16384, False, 4), L._AsAutoTry(16384))
    short = AUTO_FACTS._replace(ctx = 16384)
    assert _verdict(L._AsAutoPlan(OWN, tries), short, 16384) == "auto"
    assert _verdict(L._AsAutoPlan(OWN, tries), short._replace(ctx = 8192), 16384) == [
        (16384, False, 0)
    ]
    own = OWN._replace(ctx = 16384)
    assert _verdict(L._AsAutoPlan(own, tries[1:]), own, 16384) == "own"
    # Fewer slots only for a drafter.
    cached = L._AsAutoPlan(own._replace(expert_cache = False), tries[1:])
    assert _verdict(cached, own._replace(slots = 1), 16384) == "own"
    assert _verdict(cached, own, 16384) == "auto"
    nothing_lost = L._AsAutoPlan(OWN, lacks = False)
    assert _verdict(nothing_lost, AUTO_FACTS, 16384) == "own"
    assert _verdict(nothing_lost, AUTO_FACTS, 32768) == "auto"


def _load(
    outcomes,
    n_ctx = 32768,
    **intent,
):
    """Runs the decorator over a load that gives ``outcomes`` in turn; returns what it returned and the plans it saw."""
    seen = []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = getattr(L._AS_AUTO_PLAN, "plan", None)
        seen.append("own" if plan is None or plan.now is None else "auto")
        out = outcomes[len(seen) - 1]
        if out == "cancel":
            self._cancel_event.set()
            out = L._AsAutoPlan(OWN)
        if isinstance(out, Exception):
            raise out
        return out

    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    intent = L.GgufLoadIntent(
        model_identifier = "m", n_ctx = n_ctx, n_parallel_from_default = True, **intent
    )
    try:
        return L._plan_again_as_auto(load)(backend, intent), seen
    finally:
        assert getattr(L._AS_AUTO_PLAN, "plan", None) is None


@pytest.fixture(autouse = True)
def _default_switch(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


def test_a_failed_auto_launch_falls_back_to_the_users_own_plan():
    again = L._AsAutoPlan(OWN)
    assert _load([again, True]) == (True, ["own", "auto"])
    assert _load([again, False, True]) == (True, ["own", "auto", "own"])
    assert _load([again, RuntimeError("no memory"), True]) == (True, ["own", "auto", "own"])
    assert _load([again, again.again(tries = ()), False]) == (False, ["own", "auto", "own"])
    with pytest.raises(RuntimeError, match = "too large"):
        _load([again, RuntimeError("x"), RuntimeError("too large")])
    with pytest.raises(RuntimeError, match = "first"):
        _load([RuntimeError("first")])
    # Handled further out: the whole comparison starts again within the limit.
    with pytest.raises(L._AssumedLimitPlan):
        _load([again, L._AssumedLimitPlan()])


def test_a_cancelled_load_stops():
    assert _load(["cancel"]) == (False, ["own"])


def test_when_it_does_not_apply(monkeypatch):
    applies = lambda **kw: L._own_values_as_auto(
        L.GgufLoadIntent(**{"model_identifier": "m", "n_parallel_from_default": True, **kw})
    )
    assert applies(n_ctx = 4096)
    assert applies(n_ctx = 0, cache_type_kv = "q8_0")
    assert not applies(n_ctx = 0)
    assert applies(n_ctx = 0, n_parallel = 2, n_parallel_from_default = False)
    assert applies(n_ctx = 0, n_ubatch = 1024)
    assert not applies(n_ctx = 0, n_ubatch = 1024, extra_args = ("-ub", "512"))
    assert not applies(n_ctx = 4096, gpu_memory_mode = "manual")
    assert not applies(n_ctx = 4096, cpu_fallback = True)
    assert applies(n_ctx = 4096, extra_args = ("--top-k", "20"))
    assert not applies(n_ctx = 4096, extra_args = ("-c", "8192"))
    assert not applies(n_ctx = 4096, extra_args = ("--cache-type-k", "f16"))
    with L._automatic_recovery_load():
        assert not applies(n_ctx = 4096)
    assert not applies(n_ctx = 4096, extra_args = ("--device", "CUDA1"))
    monkeypatch.setenv("LLAMA_ARG_MAIN_GPU", "1")
    assert not applies(n_ctx = 4096)
    monkeypatch.delenv("LLAMA_ARG_MAIN_GPU")
    for off in ("0", "off", "false"):
        monkeypatch.setenv(SWITCH, off)
        assert not applies(n_ctx = 4096)
