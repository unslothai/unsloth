# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402
from core.inference import auto_one_card, llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_spill_edge_context")

_IQ3 = "qwen4_35b_a3b_iq3xxs"
_Q4 = "qwen4_35b_a3b_q4kxl"
# (group, model, free MiB): (context, slots) of v0.1.940, before #25213.
_BEFORE = {
    ("cuda-linux", _IQ3, 17200): (131072, 4),
    ("cuda-linux", _IQ3, 17360): (186368, 4),
    ("cuda-linux", _IQ3, 17500): (193536, 4),
    ("cuda-linux", _IQ3, 17600): (141824, 2),
    ("cuda-linux", _IQ3, 17760): (65536, 2),
    ("cuda-linux", _IQ3, 17900): (65536, 2),
    ("cuda-win", _IQ3, 17500): (131072, 4),
    ("cuda-win", _IQ3, 17700): (189184, 4),
    ("cuda-win", _IQ3, 17800): (194304, 4),
    ("cuda-win", _IQ3, 18000): (65536, 2),
    ("cuda-win", _IQ3, 18100): (65536, 2),
    ("cuda-linux", _Q4, 24160): (139008, 4),
    ("cuda-linux", _Q4, 24500): (178432, 4),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    ids = {k: f"{k[0]}|{k[1]}|v24|g4|r64|free_{k[2]}" for k in _BEFORE}
    (got,) = H.plan_variants(
        tmp_path_factory.mktemp("spill_edge"),
        [(list(ids.values()), {})],
        profiles = {f"free_{k[2]}": {"free_mib": k[2], "total_mib": 24564} for k in _BEFORE},
    )
    out = {}
    for key, cid in ids.items():
        argv = got[cid][2]
        out[key] = SimpleNamespace(
            ctx = int(H.flag(argv, "-c", "--ctx-size")),
            slots = int(H.flag(argv, "--parallel", "-np")),
            drafter = str(H.flag(argv, "--spec-type") or "").startswith("draft-"),
            kv = H.flag(argv, "--cache-type-k"),
            ubatch = int(H.flag(argv, "--ubatch-size") or 512),
            reserve = int(H.flag(argv, "--fit-target") or 0),
            cache = H.flag(argv, "--moe-cache-mib"),
        )
    return out


def test_every_plan_at_the_edge_keeps_the_context_and_drafts(plans):
    worse = {
        key: (ctx, plan)
        for key, (ctx, _slots) in _BEFORE.items()
        for plan in (plans[key],)
        if plan.ctx < ctx or not plan.drafter or plan.cache != "auto"
    }
    assert not worse


def test_the_longer_context_changes_nothing_else(plans):
    plan = plans["cuda-linux", _IQ3, 17360]
    assert (plan.ctx, plan.slots, plan.kv, plan.ubatch) == (186368, 4, "q8_0", 1536)
    # The 17,200 MiB plan's margin plus the edge reserve; drafter share grows with slots and tokens.
    kept = plans["cuda-linux", _IQ3, 17200].reserve
    assert plan.reserve >= kept + lc._SPILL_EDGE_RESERVE_MIB


def test_the_plans_25213_was_made_for_stay(plans):
    plan = plans["cuda-linux", _Q4, 24160]
    assert (plan.slots, plan.drafter) == (2, True) and plan.ctx > 139008


_ONE_CHAT_FREE = (24000, 24092, 24250, 24270, 24500)


@pytest.fixture(scope = "module")
def one_chat(tmp_path_factory):
    base = {**H.PROFILES["rtx3090"], "n_parallel": 1}
    profiles = {f"one_{free}": {**base, "free_mib": free} for free in _ONE_CHAT_FREE}
    profiles["q8_24092"] = {**profiles["one_24092"], "kv": "q8_0"}
    profiles["two_24092"] = {**profiles["one_24092"], "n_parallel": 2}
    profiles["ub_24270"] = {**profiles["one_24270"], "extra_args": ("-ub", "1024")}
    profiles["wsl_24092"] = {**profiles["one_24092"], "wsl": True}
    profiles["ram_24092"] = {**profiles["one_24092"], "ram_mib": 32000, "avail_mib": 26000}
    profiles["lend_24092"] = {**profiles["one_24092"], "env": {"UNSLOTH_KV_LEND": "0"}}
    profiles["own_24092"] = {**profiles["one_24092"], "env": {"LLAMA_KV_LEND": "0"}}
    cids = [f"cuda-linux|qwen4_35b_a3b_q4kxl_v35|v24|g4|r64|{p}" for p in profiles]
    cids.append(cids[1].replace("|g4|", "|g3|"))
    rows = H.plan_variants(
        tmp_path_factory.mktemp("one_chat"),
        [
            (cids, env, {"LAUNCH_PLAN_RELEASE": "1"})
            for env in ({}, {lc._CARD24_ONE_CHAT_CTX_ENV: "0"})
        ],
        profiles = profiles,
    )
    return [{cid.split("|", 2)[2]: row[2] for cid, row in got.items()} for got in rows]


def test_one_chat_on_a_24_gb_rtx_30_gets_a_longer_context(one_chat):
    now, off = one_chat
    ctx, old = (
        [int(H.flag(got[f"v24|g4|r64|one_{free}"], "-c")) for free in _ONE_CHAT_FREE]
        for got in (now, off)
    )
    assert ctx[1] == 204544 and old[1] == 178944
    assert ctx == sorted(ctx) and all(new > was for new, was in zip(ctx, old))


def test_only_the_context_of_that_launch_changes(one_chat):
    now, off = one_chat
    for cid, argv in now.items():
        if "|g4|" in cid and "|one_" in cid:
            at = argv.index("-c") + 1
            assert argv[:at] + argv[at + 1 :] == off[cid][:at] + off[cid][at + 1 :]
        else:
            assert argv == off[cid]


def _plan(
    ctx,
    slots = 2,
    drafter = True,
    full_kv = False,
):
    return auto_one_card.Plan(ctx, slots, drafter, full_kv, False)


@pytest.mark.parametrize(
    "early, plan, keeps",
    [
        ((150000, True), (131072, True), True),
        ((131071, True), (131072, True), False),
        ((90000, True), (100000, False), True),
        ((89000, True), (100000, False), False),
        ((90000, False), (100000, False), False),
        ((90000, True), (100000, True), False),
    ],
)
def test_only_a_new_drafter_may_take_context(early, plan, keeps):
    early, plan = (_plan(ctx, drafter = drafter) for ctx, drafter in (early, plan))
    assert lc._spill_edge_keeps_context(early, plan) is keeps


def test_the_older_plan_never_costs_a_slot(tmp_path):
    """Main fits in 2 slots on GPU; the older plan spilled for 2,048 more tokens."""
    cid = f"cuda-linux|{_IQ3}|v24|g4|r64|two"
    second = "NVIDIA GeForce RTX 3060|12288|300|8.6"
    profiles = {"two": {"free_mib": 17600, "total_mib": 24564, "second_gpu": second}}
    (got,) = H.plan_variants(tmp_path, [([cid], {})], profiles = profiles)
    argv = got[cid][2]
    assert (H.flag(argv, "--parallel", "-np"), H.flag(argv, "--fit")) == ("2", "off")


def _backend():
    return SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())


def _load(early, plain, asked):
    """asked(plan) returns the third pass's plan and the longest context its expert cache can pay for."""
    passes = []

    @lc._plan_again_at_spill_edge
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        edge = getattr(lc._SPILL_EDGE_PLAN, "plan", None)
        if edge is None:
            passes.append("early")
            raise lc._SpillEdgePlan(early, ubatch = 1024, kv_type = "q8_0")
        assert (edge.ubatch, edge.kv_type) == (1024, "q8_0")
        if edge.asked:
            plan, held = asked(edge.asked)
            passes.append(edge.asked.ctx)
        else:
            plan, held = (plain, 0) if edge.weights_only else (early, 0)
            passes.append("plain" if edge.weights_only else "early")
        edge.settle(plan, lambda: held)
        return plan

    try:
        return load(_backend(), None), passes
    finally:
        assert lc._SPILL_EDGE_PLAN.plan is None


def test_the_drafter_joins_the_longer_context():
    early, plain = _plan(57856, 1), _plan(65536, 1, False, True)
    got, passes = _load(early, plain, lambda p: (p, p.ctx))
    assert got == _plan(65536, 1) and passes == ["early", "plain", 65536]
    got, _ = _load(_plan(89088, 2), _plan(131072, 4), lambda p: (p, p.ctx))
    assert got == _plan(131072, 4)
    got, _ = _load(_plan(40960, 2, False), _plan(65536, 2, False, True), lambda p: (p, p.ctx))
    assert got == _plan(65536, 2)


def test_a_stepped_kv_cache_of_either_plan_is_kept():
    for early_kv, plain_kv in ((None, "q8_0"), ("q8_0", None), ("q8_0", "q8_0"), (None, None)):
        edge = lc._SpillEdgePlan(_plan(60000, full_kv = not early_kv), kv_type = early_kv)
        with pytest.raises(lc._SpillEdgePlan) as again:
            edge.settle(_plan(100000, 4, False, not plain_kv), kv_type = plain_kv)
        assert again.value.kv_type == (early_kv or plain_kv)
        assert again.value.asked == _plan(100000, 4, True, not (early_kv or plain_kv))


def test_an_early_plan_with_the_context_stays():
    got, passes = _load(_plan(150000), _plan(131072, 4), lambda p: pytest.fail("asked"))
    assert got == _plan(150000) and passes == ["early", "plain", "early"]


def test_a_short_expert_cache_shortens_the_context():
    held = lambda p: (p, 80128)
    got, passes = _load(_plan(60000), _plan(100000, 2, False, True), held)
    assert got == _plan(80128) and passes == ["early", "plain", 100000, 80128]


@pytest.mark.parametrize(
    "early, kept",
    [(_plan(60000), "plain"), (_plan(95000), "early")],
)
def test_a_cut_of_more_than_a_quarter_is_not_taken(early, kept):
    plain = _plan(100000, 2, False, True)
    got, _ = _load(early, plain, lambda p: (p, 74752))
    assert got == {"plain": plain, "early": early}[kept]


@pytest.mark.parametrize(
    "worse", [{"drafter": False}, {"slots": 1}, {"ctx": 90000}, {"full_kv": False}]
)
def test_a_third_plan_that_lost_something_is_not_taken(worse):
    early, plain = _plan(60000, full_kv = True), _plan(100000, 2, False, True)
    got, _ = _load(early, plain, lambda p: (p._replace(**worse), p.ctx))
    assert got == plain


@pytest.mark.parametrize("most", [0, 255, 256, 99840, 99999, 100000])
def test_the_longest_context_in_whole_steps(most):
    want = 100000 if most >= 100000 else most // 256 * 256
    assert lc._largest_step(100000, lambda c: c <= most) == want


def test_a_cancel_between_the_plans_stops_the_load():
    backend, calls = _backend(), []

    @lc._plan_again_at_spill_edge
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        calls.append(1)
        self._cancel_event.set()
        raise lc._SpillEdgePlan(_plan(1, 1, False))

    assert load(backend, None) is False and calls == [1]
    assert lc._SPILL_EDGE_PLAN.plan is None
