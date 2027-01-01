# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import auto_one_card as A  # noqa: E402
from core.inference import llama_cpp as L  # noqa: E402
from utils.hardware import nvidia  # noqa: E402

pytestmark = pytest.mark.xdist_group("auto_one_card")

CELL = "cuda-linux|%s|v%02d|g4|r64|%s"
GEMMA = CELL % ("gemma4_26b_a4b_q4kxl", 24, "%s")
MUSE = CELL % ("muse_glimmer_q4kxl", 24, "%s")
E4B = CELL % ("gemma4_e4b_q4kxl", 12, "rtx3080ti+rtx3060")
GEMMA12 = CELL % ("gemma4_12b_q4kxl", 12, "rtx3080ti+rtx3060")
IQ3_SPLIT = CELL % ("qwen4_35b_a3b_iq3xxs", 16, "rtx4070tis+rtx3060")
MODELS = (
    "gemma4_12b_q4kxl",
    "gemma4_26b_a4b_q4kxl",
    "gemma4_e4b_q4kxl",
    "muse_glimmer_q4kxl",
    "qwen35_9b_q4kxl",
    "qwen38_27b_q4kxl",
)
PAIRS = (
    (12, "rtx3080ti+rtx3060"),
    (16, "rtx4080+rtx4060ti"),
    (24, "rtx4090+gtx1660"),
    (24, "rtx4090+rtx3090"),
)
R4090_3090 = H.PROFILES["rtx4090+rtx3090"]
PROFILES = {
    "busy": {**R4090_3090, "free_mib": 19000},
    "picked": {**R4090_3090, "gpu_ids": [1]},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    off = [CELL % (m, vram, pair) for m in MODELS for vram, pair in PAIRS] + [IQ3_SPLIT]
    on = off + [CELL % ("gemma4_e4b_q4kxl", 24, p) for p in PROFILES]
    on += [GEMMA % "rtx4090", MUSE % "rtx4090"]
    results = H.plan_variants(
        tmp_path_factory.mktemp("one_card"),
        [(on, {}), (off, {A.AUTO_ONE_CARD_ENV: "0"})],
        profiles = PROFILES,
    )
    return dict(zip(("on", "off"), results))


def _plan(plans, arm, cid):
    row, _summary, argv = plans[arm][cid]
    spec = H.flag(argv, "--spec-type") or "none"
    kv = [H.flag(argv, f"--cache-type-{x}") or "f16" for x in "kv"]
    return SimpleNamespace(
        card = (row["env_added"] or {}).get("CUDA_VISIBLE_DEVICES", ""),
        keeps = A.Plan(
            int(H.flag(argv, "-c")),
            int(H.flag(argv, "--parallel") or 1),
            "draft-" in spec,
            kv == ["f16", "f16"],
            bool(H.flag(argv, "--mmproj")) and "--no-mmproj-offload" not in argv,
        ),
        spec = spec,
        argv = argv,
        env = {k: v for k, v in row["env_added"].items() if k.startswith(("LLAMA_", "GGML_"))},
    )


def _without(argv, *flags):
    return [a for i, a in enumerate(argv) if a not in flags and (not i or argv[i - 1] not in flags)]


def test_no_plan_loses_anything(plans):
    changed = 0
    for cid in plans["off"]:
        today, now = _plan(plans, "off", cid), _plan(plans, "on", cid)
        changed += today.argv != now.argv or today.card != now.card
        assert now.keeps.keeps(today.keeps), (cid, today.keeps, now.keeps)
    assert changed >= 5


def test_a_split_stays_a_split(plans):
    split = _plan(plans, "on", IQ3_SPLIT)
    assert split.card == "0,1" and H.flag(split.argv, "-ngl") == "-1"


def test_the_faster_card_runs_a_model_both_hold(plans):
    assert _plan(plans, "off", E4B).card == "1"
    assert _plan(plans, "on", E4B).card == "0"


def test_a_shorter_context_keeps_the_roomier_card(plans):
    today, now = (_plan(plans, arm, GEMMA12) for arm in ("off", "on"))
    assert today.card == now.card == "1"
    # A plan for one card gives Gemma-4-12B the memory its drafter leaves; nothing else differs.
    ctx = [int(H.flag(plan.argv, "-c")) for plan in (today, now)]
    assert ctx[0] < ctx[1]
    same = [[a for a in plan.argv if a != str(c)] for plan, c in zip((today, now), ctx)]
    assert same[0] == same[1]


@pytest.mark.parametrize("model", [GEMMA, MUSE])
def test_a_model_on_one_card_gets_the_one_card_plan(plans, model):
    alone, two = (_plan(plans, "on", model % p) for p in ("rtx4090", "rtx4090+gtx1660"))
    assert two.card == "0" and two.env == alone.env
    if model == MUSE:
        # The measured drafter reserve is for a lone card: only the context and the RAM caches follow it.
        assert int(H.flag(two.argv, "-c")) < int(H.flag(alone.argv, "-c"))
        sized = [_without(plan.argv, "-c", "--cache-ram", "--preempt-ram") for plan in (alone, two)]
        assert sized[0] == sized[1]
    else:
        # Studio picks a BF16 projector when any card is as old as a GTX 1660.
        assert _without(two.argv, "--mmproj") == _without(alone.argv, "--mmproj")
        assert two.keeps == alone.keeps


def test_a_second_card_no_longer_costs_muse_its_drafter(plans):
    today, now = (_plan(plans, arm, MUSE % "rtx4090+gtx1660") for arm in ("off", "on"))
    assert today.spec == "ngram-mod"
    assert "draft-dflash" in now.spec


@pytest.mark.parametrize("profile", PROFILES)
def test_a_busy_or_picked_card_is_left_alone(plans, profile):
    assert _plan(plans, "on", CELL % ("gemma4_e4b_q4kxl", 24, profile)).card == "1"


ROWS, TOTALS = [(0, 11300), (1, 12020)], {0: 12288, 1: 12288}
RTX3080TI, RTX3060 = (912.0, 133.0), (360.0, 50.0)


def test_lead_card():
    room, speeds = dict(ROWS), {0: RTX3080TI, 1: RTX3060}
    assert A.lead_card(ROWS, TOTALS, room, speeds, 1) == 0
    assert A.lead_card(ROWS, TOTALS, room, speeds, 0) == 0
    assert A.lead_card(ROWS, TOTALS, room, {}, 1) == 1
    assert A.lead_card(ROWS, TOTALS, room, {0: RTX3080TI}, 1) == 1
    assert A.lead_card(ROWS, TOTALS, {0: 79.0, 1: 100.0}, speeds, 1) == 1
    busy = [(0, 9000), (1, 9500)]
    assert A.lead_card(busy, TOTALS, dict(busy), speeds, 1) == 1


@pytest.mark.parametrize(
    "a, b, faster",
    [
        (RTX3080TI, RTX3060, True),
        (RTX3060, RTX3080TI, False),
        (RTX3060, RTX3060, False),
        ((504.0, 114.0), (616.0, 105.0), False),
        ((0.0, 133.0), RTX3060, False),
        (None, RTX3060, False),
    ],
)
def test_is_faster(a, b, faster):
    assert A.is_faster(a, b) is faster


TODAY = A.Plan(131072, 2, True, True, True)


@pytest.mark.parametrize(
    "change, keeps",
    [
        ({}, True),
        ({"ctx": 200000, "slots": 4}, True),
        ({"ctx": 131071}, False),
        ({"slots": 1}, False),
        ({"drafter": False}, False),
        ({"full_kv": False}, False),
        ({"gpu_projector": False}, False),
    ],
)
def test_a_worse_plan_falls_back(change, keeps):
    plan = TODAY._replace(**change)
    assert plan.keeps(TODAY) is keeps
    for card, then in ((0, 1), (1, None)):
        one = L._OneCardPlan(card, 1, TODAY)
        if keeps:
            one.settle(plan)
            assert one.settled
            continue
        with pytest.raises(L._OneCardPlan) as again:
            one.settle(plan)
        assert (again.value.card, again.value.chosen, again.value.today) == (then, 1, TODAY)
    with pytest.raises(L._OneCardPlan):
        L._OneCardPlan(0, 1, TODAY).settle(None)
    L._OneCardPlan(None, 1, TODAY).settle(None)


def _owner_and_calls(steps):
    calls = []

    def load(
        self,
        intent,
        load_cancel_event = None,
    ):
        plan = getattr(L._ONE_CARD_PLAN, "plan", None)
        calls.append(plan and plan.card)
        step = steps[len(calls) - 1]
        if isinstance(step, Exception):
            raise step
        if step == "settled, then no server":
            plan.settle(TODAY)
            raise RuntimeError("no server")
        return step

    owner = SimpleNamespace(_cancel_event = threading.Event(), _serial_load_lock = threading.RLock())
    return owner, calls, L._plan_again_on_one_card(load)


def test_a_refusal_on_one_card_falls_back():
    first = L._OneCardPlan(0, 1, TODAY)
    refused = RuntimeError("does not fit")
    owner, calls, load = _owner_and_calls([first, refused, refused, True])
    assert load(owner, None) is True
    assert calls == [None, 0, 1, None]
    assert L._ONE_CARD_PLAN.plan is None


def test_other_errors_are_not_swallowed():
    owner, calls, load = _owner_and_calls([RuntimeError("no server")])
    with pytest.raises(RuntimeError):
        load(owner, None)
    first = L._OneCardPlan(0, 1, TODAY)
    owner, calls, load = _owner_and_calls([first, "settled, then no server"])
    with pytest.raises(RuntimeError):
        load(owner, None)
    assert calls == [None, 0]
    assert L._ONE_CARD_PLAN.plan is None


def test_no_other_load_starts_between_the_passes():
    owner, calls, load = _owner_and_calls([L._OneCardPlan(0, 1, TODAY), True])
    free = []

    class Lock:
        def __enter__(self):
            free.append(len(calls))

        def __exit__(self, *_exc):
            free.append(len(calls))

    owner._serial_load_lock = Lock()
    assert load(owner, None) is True
    assert calls == [None, 0] and free == [0, 2]


def test_a_cancelled_load_is_not_planned_again():
    owner, calls, load = _owner_and_calls([L._OneCardPlan(0, 1, TODAY)])
    owner._cancel_event.set()
    assert load(owner, None) is False
    assert calls == [None]


AUTO = dict(
    backends = ["cuda", "cpu"],
    gpu_memory_mode = "auto",
    tensor_parallel = False,
    tensor_split = None,
    gpu_ids = None,
    extra_args = ["--temp", "0.7"],
    env = {},
    gpus = ROWS,
    total_by_idx = TOTALS,
    busy = {},
)


@pytest.mark.parametrize(
    "change",
    [
        {"backends": ["hip"]},
        {"backends": ["vulkan"]},
        {"gpu_memory_mode": "manual"},
        {"tensor_parallel": True},
        {"gpu_ids": [0]},
        {"extra_args": ["-ts", "1,0"]},
        {"extra_args": ["-ot", "exps=CPU"]},
        {"extra_args": ["-devd", "CUDA1"]},
        {"extra_args": ["--mmproj-device=CUDA1"]},
        {"env": {"CUDA_VISIBLE_DEVICES": "1,0"}},
        {"env": {"LLAMA_ARG_MAIN_GPU": "1"}},
        {"env": {"MTMD_BACKEND_DEVICE": "CUDA1"}},
        {"gpus": ROWS[:1]},
        {"total_by_idx": {0: 12288, 1: 0}},
        {"busy": {1: 4000}},
    ],
)
def test_only_autos_own_choice(change):
    assert A.auto_places_cards(**AUTO)
    assert not A.auto_places_cards(**{**AUTO, **change})


def test_card_speeds(monkeypatch):
    out = "0000:01:00.0 384 9501000 80 1665000\n0000:02:00.0 192 7501000 28 1777000\n0000:03:00.0 0 0 10 1000\nbad\n"
    runs = []

    def run(argv, **_kw):
        runs.append(argv)
        return SimpleNamespace(returncode = 0, stdout = out, stderr = "")

    monkeypatch.setattr(nvidia.subprocess, "run", run)
    monkeypatch.setattr(nvidia, "_CUDA_CARD_SPEED_CACHE", {})
    bus = {i: nvidia._normalize_bus_id(f"00000000:0{i + 1}:00.0") for i in range(3)}
    monkeypatch.setattr(nvidia, "get_pci_bus_ids", lambda: {0: bus[1], 1: bus[0], 2: bus[2]})
    speeds = nvidia.get_cuda_card_speeds()
    assert set(speeds) == {0, 1}
    assert speeds[1] == pytest.approx((912.1, 133.2), rel = 1e-3)
    assert A.is_faster(speeds[1], speeds[0])
    nvidia.get_cuda_card_speeds()
    assert len(runs) == 1


def test_card_speeds_unknown(monkeypatch):
    monkeypatch.setattr(nvidia, "_CUDA_CARD_SPEED_CACHE", {})
    monkeypatch.setattr(
        nvidia.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode = 3, stdout = "")
    )
    assert nvidia.get_cuda_card_speeds() == {}
