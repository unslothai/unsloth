# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows CUDA: a model without experts goes whole on the card if 768 MiB stay free and context, chats and drafter stay."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402

ENV = L._WINDOWS_WHOLE_CARD_ENV
Q9, G12, E4 = "qwen35_9b_q4kxl", "gemma4_12b_q4kxl", "gemma4_e4b_q4kxl"
linux_only = pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")


def _profiles(*rows):
    return {f"free{free}": {"total_mib": total, "free_mib": free} for total, free in rows}


def _cell(
    model,
    name,
    vram = 8,
    group = "cuda-win",
):
    return f"{group}|{model}|v{vram:02d}|g4|r64|{name}"


def _facts(argv):
    spec = H.flag(argv, "--spec-type") or ("default" if "--spec-default" in argv else "")
    return H.flag(argv, "-c"), H.flag(argv, "--parallel"), spec


@linux_only
def test_whole_on_the_card_with_the_same_context(tmp_path):
    cids = [_cell(Q9, "free7120"), _cell(Q9, "free7251")]
    new, off = H.plan_variants(
        tmp_path,
        [(cids, {}), (cids, {ENV: "0"})],
        profiles = _profiles((8151, 7120), (8151, 7251)),
    )
    for cid in cids:
        a, b = new[cid][2], off[cid][2]
        assert _facts(a) == _facts(b) == ("32768", "1", "default"), (new[cid][1], off[cid][1])
        assert H.flag(b, "--fit") == "on" and H.flag(b, "--cache-type-k") is None, off[cid][1]
        assert H.flag(a, "--fit") == "off" and H.flag(a, "-ngl") == "-1", new[cid][1]
        assert H.flag(a, "--cache-type-k") == "q8_0", new[cid][1]


@linux_only
def test_every_other_plan_stays(tmp_path):
    """Too little free, already whole, 16 GB, other models, experts, other systems."""
    cids = [
        *(_cell(Q9, f"free{free}") for free in (6900, 7000, 7400, 7548)),
        *(_cell(m, f"free{free}") for m in (G12, E4) for free in (7120, 7400)),
        _cell(G12, "free9900", 12),
        "cuda-win|qwen38_27b_q4kxl|v16|g4|r64|auto",
        _cell("muse_glimmer_q4kxl", "free15880", 16),
        "cuda-win|gemma4_26b_a4b_q4kxl|v08|g4|r32|auto",
        "cuda-win|qwen4_35b_a3b_q4kxl|v12|g4|r64|auto",
        _cell(Q9, "free7120", group = "cuda-linux"),
        _cell(Q9, "free7120", group = "vulkan-win"),
    ]
    rows = [(8151, free) for free in (6900, 7000, 7120, 7400, 7548)] + [
        (11264, 9900),
        (16311, 15880),
    ]
    new, off = H.plan_variants(
        tmp_path, [(cids, {}), (cids, {ENV: "off"})], profiles = _profiles(*rows)
    )
    for cid in cids:
        assert new[cid][2] == off[cid][2], (cid, new[cid][1], off[cid][1])
        assert new[cid][0]["env_added"] == off[cid][0]["env_added"], cid


@linux_only
def test_a_fit_or_reserve_set_by_hand_stays(tmp_path):
    by_hand = {
        "fit": {"extra_args": ["--fit", "on"]},
        "target": {"extra_args": ["--fit-target", "2048"]},
        "env_fit": {"env": {"LLAMA_ARG_FIT": "on"}},
        "env_target": {"env": {"LLAMA_ARG_FIT_TARGET": "2048"}},
        "reserve": {"env": {"UNSLOTH_WINDOWS_SYSMEM_RESERVE_MIB": "3000"}},
    }
    profiles = {k: {"total_mib": 8151, "free_mib": 7120, **v} for k, v in by_hand.items()}
    cids = [_cell(Q9, name) for name in by_hand]
    new, off = H.plan_variants(tmp_path, [(cids, {}), (cids, {ENV: "0"})], profiles = profiles)
    for cid in cids:
        assert new[cid][2] == off[cid][2], (cid, new[cid][1], off[cid][1])


def _backend():
    return SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())


@pytest.mark.parametrize("by", ["unload", "request"])
def test_a_cancelled_load_does_not_plan_again(by):
    backend, request, passes = _backend(), threading.Event(), []

    @L._plan_again_whole_on_card
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        passes.append(L._WHOLE_CARD_PLAN.plan)
        (self._cancel_event if by == "unload" else request).set()
        raise L._WholeCardPlan(L._one_card.Plan(32768, 1, False, True, False))

    assert load(backend, None, load_cancel_event = request) is False
    assert passes == [None] and L._WHOLE_CARD_PLAN.plan is None


def test_the_load_again_for_the_cpu_starts_without_the_second_plan():
    seen = []

    @L._plan_again_whole_on_card
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = L._WHOLE_CARD_PLAN.plan
        seen.append(None if plan is None else plan.on)
        if intent == "cpu":
            return True
        if plan is None:
            raise L._WholeCardPlan(L._one_card.Plan(32768, 1, False, True, False))
        return load(self, "cpu")

    assert load(_backend(), "card") is True
    assert seen == [None, True, None]


def test_only_the_second_plan_leaves_768_free(monkeypatch):
    today = L._one_card.Plan(32768, 1, False, True, False)
    floor = lambda **k: L._vram_reserve_floor_mib(8188, **k)  # noqa: E731
    usual, other_systems = floor(sysmem_fallback = True), floor()
    assert usual == pytest.approx(1023.5)
    monkeypatch.setattr(L._WHOLE_CARD_PLAN, "plan", L._WholeCardPlan(today), raising = False)
    assert floor(sysmem_fallback = True) == 768 and floor() == other_systems
    # A small card keeps an eighth of its memory.
    assert L._vram_reserve_floor_mib(4096, sysmem_fallback = True) == 512
    with pytest.raises(L._WholeCardPlan) as back:
        L._WHOLE_CARD_PLAN.plan.settle(today, spilled = True)
    monkeypatch.setattr(L._WHOLE_CARD_PLAN, "plan", back.value)
    assert floor(sysmem_fallback = True) == usual
    back.value.settle(today, spilled = True)


@pytest.mark.parametrize(
    "plan, keeps",
    [
        ((32768, 1, False, False, False), True),
        ((32512, 1, False, False, False), False),
        ((32768, 0, False, False, False), False),
    ],
)
def test_a_plan_that_loses_something_is_dropped(plan, keeps):
    again = L._WholeCardPlan(L._one_card.Plan(32768, 1, False, True, False))
    if keeps:
        again.settle(L._one_card.Plan(*plan), spilled = False)
        return
    with pytest.raises(L._WholeCardPlan) as back:
        again.settle(L._one_card.Plan(*plan), spilled = False)
    assert not back.value.on


def test_a_drafter_of_today_has_to_stay():
    again = L._WholeCardPlan(L._one_card.Plan(32768, 1, True, True, False))
    with pytest.raises(L._WholeCardPlan):
        again.settle(L._one_card.Plan(32768, 1, False, False, False), spilled = False)
