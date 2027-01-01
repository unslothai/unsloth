# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A few MiB more free memory must not swap a long context for the whole model on the card."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from core.inference import auto_one_card as one_card  # noqa: E402


SWITCH = "UNSLOTH_NEMOCHONK_CTX_FLOOR"
SHORT = one_card.Plan(14848, 2, False, False, False)
LONG = one_card.Plan(488704, 2, True, True, False)


@pytest.mark.parametrize(
    "plan, cached, kept",
    [
        (LONG, True, True),
        (LONG, False, False),
        (LONG._replace(ctx = 32767), True, False),
        (LONG._replace(full_kv = False), True, True),
    ],
)
def test_only_a_long_plan_with_the_expert_cache_wins(plan, cached, kept):
    again = lc._WholeMoeCtxPlan(SHORT)
    assert again.cut_mib == lc._WHOLE_MOE_CTX_CUT_MIB
    if kept:
        again.settle(plan, cached)
        return
    with pytest.raises(lc._WholeMoeCtxPlan) as today:
        again.settle(plan, cached)
    assert today.value.off and not today.value.cut_mib
    today.value.settle(SHORT, False)


def test_never_less_precision_and_no_lost_drafter():
    again = lc._WholeMoeCtxPlan(SHORT._replace(full_kv = True, drafter = True))
    for worse in (dict(full_kv = False), dict(drafter = False)):
        with pytest.raises(lc._WholeMoeCtxPlan):
            again.settle(LONG._replace(**worse), True)


@pytest.mark.parametrize("reach, want", [(488704, [0, 512]), (16384, [0, 512, 0])])
def test_plans_at_most_three_times(reach, want):
    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    cuts = []

    @lc._plan_again_below_whole_moe
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = getattr(lc._WHOLE_MOE_CTX_PLAN, "plan", None)
        cuts.append(plan.cut_mib if plan else 0)
        if plan is None:
            raise lc._WholeMoeCtxPlan(SHORT)
        plan.settle(LONG._replace(ctx = reach) if plan.cut_mib else SHORT, bool(plan.cut_mib))
        return True

    assert load(backend, None) and cuts == want
    assert lc._WHOLE_MOE_CTX_PLAN.plan is None
    backend._cancel_event.set()
    assert load(backend, None) is False


@pytest.mark.parametrize("error", [None, RuntimeError("failed to allocate buffer for kv cache")])
@pytest.mark.parametrize("cancel", [False, True])
def test_a_longer_context_that_does_not_start_goes_back_to_todays_launch(error, cancel):
    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    cuts = []

    @lc._plan_again_below_whole_moe
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = getattr(lc._WHOLE_MOE_CTX_PLAN, "plan", None)
        cuts.append(plan.cut_mib if plan else 0)
        if plan is None:
            raise lc._WholeMoeCtxPlan(SHORT)
        plan.settle(LONG if plan.cut_mib else SHORT, bool(plan.cut_mib))
        if not plan.cut_mib:
            return True
        if cancel:
            self._cancel_event.set()
        if error:
            raise error
        return False

    if cancel and error:
        with pytest.raises(RuntimeError):
            load(backend, None)
    else:
        assert load(backend, None) is not cancel
    assert cuts == ([0, 512] if cancel else [0, 512, 0])
    assert lc._WHOLE_MOE_CTX_PLAN.plan is None


@pytest.mark.parametrize("result", [False, RuntimeError("no such file"), lc._OneCardPlan])
def test_other_failures_are_not_tried_again(result):
    backend = SimpleNamespace(_serial_load_lock = threading.RLock(), _cancel_event = threading.Event())
    calls = []

    @lc._plan_again_below_whole_moe
    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        calls.append(1)
        plan = getattr(lc._WHOLE_MOE_CTX_PLAN, "plan", None)
        if result is lc._OneCardPlan:
            # Another planner's own signal goes through, also while the longer context is in use.
            if plan is None:
                raise lc._WholeMoeCtxPlan(SHORT)
            plan.settle(LONG, True)
            raise result.__new__(result)
        if result:
            raise result
        return False

    if result:
        with pytest.raises(result if isinstance(result, type) else RuntimeError):
            load(backend, None)
    else:
        assert load(backend, None) is False
    assert len(calls) == (2 if result is lc._OneCardPlan else 1)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_a_failed_longer_start_ends_in_the_whole_model(tmp_path):
    card = {"total_mib": 65536, "free_mib": 53064, "cuda_card": ("NVIDIA RTX PRO 5500", "12.0")}
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v64|g4|r128|"
    cells = [cell + "good", cell + "failed"]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path,
        [(cells, {}, release), (cells, {SWITCH: "0"}, release)],
        profiles = {"good": card, "failed": {**card, "first_start_fails": True}},
    )
    ctx = lambda argv: int(H.flag(argv, "-c", "--ctx-size"))
    last = on[cell + "failed"]
    assert ctx(on[cell + "good"][2]) >= 32768 > ctx(last[2])
    assert last[2] == off[cell + "good"][2]
    assert last[0]["env_added"] == off[cell + "good"][0]["env_added"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux launch harness")
def test_the_launch_is_the_one_with_less_free_memory(tmp_path):
    # UD-Q4_K_XL only just fits a 64 GB card here, as UD-IQ2_XXS does a 32 GB one.
    card = {"total_mib": 65536, "cuda_card": ("NVIDIA RTX PRO 5500", "12.0")}
    edges = (53064, 53320)
    frees = sorted({f - d for f in edges for d in (0, lc._WHOLE_MOE_CTX_CUT_MIB)} | {53256})
    profiles = {str(f): {**card, "free_mib": f} for f in frees}
    profiles["typed"] = {**profiles["53064"], "ctx": 16384}
    cell = "cuda-linux|nemochonk_95b_a7b_q4kxl|v64|g4|r128|"
    cells = [cell + name for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    on, off = H.plan_variants(
        tmp_path, [(cells, {}, release), (cells, {SWITCH: "0"}, release)], profiles = profiles
    )
    ctx = lambda rows, name: int(H.flag(rows[cell + str(name)][2], "-c", "--ctx-size"))
    for free in edges:
        assert ctx(off, free) < 32768 < ctx(on, free)
        less = off[cell + str(free - lc._WHOLE_MOE_CTX_CUT_MIB)]
        assert on[cell + str(free)][2] == less[2]
        assert on[cell + str(free)][0]["env_added"] == less[0]["env_added"]
    for name in set(profiles) - {str(f) for f in edges}:
        assert on[cell + name][2] == off[cell + name][2], name
