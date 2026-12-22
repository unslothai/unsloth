# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An image load on an RTX 30 card whose Triton int8 GEMM lost its latency check races CUTLASS after the load, not
inside it (CPU, fakes only).

sm_86 is an unlisted arch: its fused-dequant Triton tile must beat cuBLAS in a latency check, which it lost on 13 of 16
image loads of an RTX 3060 (by 0.3-3.7%). A lost check left no Triton kernel to serve the shapes, so ``_plan_or_defer``
raced every CUTLASS shape inside the load: 22-25 s before the first image (FLUX.3 klein load 41.4 vs 18.3 s). The race
now runs right after the load returns (``defer.hold``), cuBLAS serving the shapes until it ends; only a render that
arrives before it ended waits for the rest, later renders never wait, and the verdicts persist as before."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_TILE = (256, 128, 128, 8, 8, 3)
_WINNERS = {512: None, 4096: 1, 4224: 8, 16384: 2}
_LOST_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_LOST"
_WON_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_WON"
_UNLISTED = ("_UNLISTED_PROBE", "_UNLISTED_OK", "_UNLISTED_LOST", "_UNLISTED_KEY", "_DEVICE_CFG")


def _held(*owner):
    fn = getattr(defer, "held", None)
    return bool(fn(*owner)) if fn is not None else False


def _dicts():
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)] + [
        cut._PROBED
    ]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        cut.ROW_RACE_ENV,
        cut.HUGE_RACE_ENV,
        cut.LIVE_RACE_ENV,
        cut.CUTLASS_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        defer.PER_RENDER_ENV,
        _LOST_ENV,
        _WON_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    saved = {n: dict(getattr(g8, n)) for n in _UNLISTED}
    cards = set(g8._UNLISTED_CARDS)
    for d in _dicts():
        d.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    for d in _dicts():
        d.clear()
    for n, v in saved.items():
        getattr(g8, n).clear()
        getattr(g8, n).update(v)
    g8._UNLISTED_CARDS.clear()
    g8._UNLISTED_CARDS.update(cards)


class _W:
    def __init__(self, n, k):
        self.qdata = torch.zeros(n, k, dtype = torch.int8)
        self.scale = torch.ones(n, 1, dtype = torch.bfloat16)


def _rec(n = 64, k = 32):
    return (torch.nn.Linear(k, n, bias = False), ("v2", None, None, _W(n, k), True))


def _key(n = 64, k = 32):
    return g8._cut_key(n, k, torch.float32, torch.bfloat16, False)


def _call(
    m,
    n = 64,
    k = 32,
):
    return (
        torch.zeros(m, k, dtype = torch.int8),
        torch.zeros(n, k, dtype = torch.int8),
        torch.ones(m, dtype = torch.float32),
        torch.ones(n, dtype = torch.bfloat16),
        None,
    )


def _env(
    monkeypatch,
    table,
    winners = None,
    gate = None,
):
    winners = winners or {}
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 8))
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: None)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    monkeypatch.setattr(
        g8,
        "_cut_cache_read",
        lambda: {k_: dict(v) if isinstance(v, dict) else v for k_, v in table.items()},
    )
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.clear() or table.update(t))
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: True)
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a_, **k_: self
        if a_ and isinstance(a_[0], torch.device)
        else to(self, *a_, **k_),
    )
    raced = []

    def fake_race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        if gate is not None:
            gate(int(w.shape[0]), m)
        raced.append((int(w.shape[0]), m, today is None))
        tile = winners.get(int(w.shape[0]), _WINNERS)[m]
        return {"tile": tile, "us": {"8": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", fake_race)
    return raced


def _rtx3060(
    index = 0,
    lost = True,
    probe = True,
):
    """Card ``index`` as ``unlisted_config`` leaves an RTX 3060: probed tile, latency check lost (or won)."""
    key = (index, "auto", _TILE)
    g8._UNLISTED_CARDS.add(index)
    g8._UNLISTED_PROBE[index] = probe
    if probe:
        g8._UNLISTED_KEY[index] = key
        g8._UNLISTED_OK[key] = not lost
        g8._UNLISTED_LOST[key] = lost
    g8._DEVICE_CFG[index] = None if lost else _TILE


def _image_load(
    index,
    recs,
    triton = False,
):
    """An image load's plan; returns (plan, what raced inside the load). The load returns when ``allow`` exits."""
    g8._CUT_TRITON_ON[index] = triton
    with defer.allow():
        plan = g8._plan_or_defer(index, recs, triton, False)
        inside = len(_RACED[0]) if _RACED else 0
    return plan, inside


_RACED: list = []


def _wait_state(*states, timeout = 10.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        st = defer.status()
        if st["state"] in states and not st["running"]:
            return st
        time.sleep(0.01)
    raise AssertionError(f"deferred race stuck: {defer.status()}")


@pytest.fixture
def raced_ref():
    _RACED.clear()
    yield _RACED
    _RACED.clear()


def test_a_lost_check_races_nothing_inside_the_load(monkeypatch, raced_ref):
    table: dict = {}
    go = threading.Event()
    raced = _env(monkeypatch, table, gate = lambda n, m: go.wait(10))
    raced_ref.append(raced)
    _rtx3060()
    plan, inside = _image_load(0, [_rec()])
    # main raced (64, 512), (64, 4096), (64, 16384) here, inside the load
    assert inside == 0 and plan == {}
    assert getattr(g8, "_CUT_LOST", {}).get(0) is True and _key() in g8._CUT_DEFER_KEYS[0]
    # until the race ends the shape runs cuBLAS: no CUTLASS tile, no Triton tile (the op falls to ``reference``)
    assert g8._cutlass_tile(0, *_call(4096)) is None
    assert g8.tile_for(0, 4096, 64, 32) is None
    go.set()
    _wait_state("done")


def test_the_race_runs_after_the_load_with_no_render_and_persists(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _rtx3060()
    _image_load(0, [_rec()])
    st = _wait_state("done")
    # cuBLAS is the incumbent at large rows (today None), as in the load-time race; the 16384-row point waits for a
    # call that needs it, as on a card whose Triton GEMM won
    assert raced == [(64, 512, False), (64, 4096, True)]
    assert st["shapes"] == 1 and st["won"] == 1 and st["waits"] == 0
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4096: 1, 16384: None}
    assert g8._cutlass_tile(0, *_call(4096)) == 1
    assert table["ck"][repr(_key())] == {"512": None, "4096": 1, "16384": "unseen"}
    assert not g8._CUT_DEFER_KEYS.get(0)


def test_a_render_arriving_first_waits_for_the_rest_and_later_renders_never_wait(monkeypatch):
    table: dict = {}
    go = threading.Event()
    started = threading.Event()

    def gate(n, m):
        started.set()
        assert go.wait(10)

    raced = _env(monkeypatch, table, gate = gate)
    _rtx3060()
    _image_load(0, [_rec()])
    assert started.wait(5)  # racing right after the load, before any render
    done = {}

    def first_render():
        t0 = time.perf_counter()
        done["refresh"] = defer.render_begin()
        done["waited"] = time.perf_counter() - t0

    th = threading.Thread(target = first_render)
    th.start()
    time.sleep(0.3)
    assert th.is_alive()  # the first render waits for the race in flight
    go.set()
    th.join(5)
    assert not th.is_alive() and done["waited"] >= 0.25
    assert raced == [(64, 512, False), (64, 4096, True)]
    assert g8._cutlass_tile(0, *_call(4096)) == 1  # the first render runs the winner
    defer.render_end()
    for _ in range(4):
        t0 = time.perf_counter()
        defer.render_begin()
        assert time.perf_counter() - t0 < 0.5
        defer.render_end()
    st = defer.status()
    assert st["state"] == "done" and st["waits"] == 1 and st["yields"] == 0


def test_renders_after_the_race_never_wait(monkeypatch):
    table: dict = {}
    _env(monkeypatch, table)
    _rtx3060()
    _image_load(0, [_rec()])
    _wait_state("done")
    for _ in range(5):
        t0 = time.perf_counter()
        defer.render_begin()
        g8._defer_note_rows(0, *_call(4176))
        assert g8._cutlass_tile(0, *_call(4176)) == 1
        defer.render_end()
        assert time.perf_counter() - t0 < 0.5
    st = defer.status()
    assert st["waits"] == 0 and st["max_wait_ms"] == 0.0


@pytest.mark.parametrize("fresh_process", [False, True])
def test_a_second_load_plans_from_the_stored_verdicts_with_no_race(
    monkeypatch, fresh_process, raced_ref
):
    table: dict = {}
    raced = _env(monkeypatch, table)
    raced_ref.append(raced)
    _rtx3060()
    _image_load(0, [_rec()])
    _wait_state("done")
    first = list(raced)
    defer.cancel()  # unload
    g8.cancel_deferred_race()
    if fresh_process:
        for d in _dicts():
            d.clear()
        _rtx3060()
    plan, inside = _image_load(0, [_rec()])
    assert inside == len(first) and raced == first  # nothing raced, in the load or after it
    assert plan[_key()] == {512: None, 4096: 1, 16384: None}
    assert not _held() and not defer.pending() and not g8._CUT_DEFER_KEYS.get(0)


def test_a_won_check_races_right_after_the_load_and_later_renders_never_wait(
    monkeypatch, raced_ref
):
    table: dict = {}
    go = threading.Event()
    started = threading.Event()

    def gate(n, m):
        started.set()
        assert go.wait(10)

    raced = _env(monkeypatch, table, gate = gate)
    raced_ref.append(raced)
    _rtx3060(lost = False)
    plan, inside = _image_load(0, [_rec()], triton = True)
    assert inside == 0 and plan == {}
    assert started.wait(5)  # with no render yet
    assert g8._cutlass_tile(0, *_call(4096)) is None  # the Triton kernel serves the shape meanwhile
    go.set()
    st = _wait_state("done")
    assert st["won"] == 1 and _key() in g8._CUT_PLAN[0] and not g8._CUT_DEFER_KEYS.get(0)
    assert table["ck"][repr(_key())]["4096"] == g8._CUT_PLAN[0][_key()][4096]
    first = list(raced)
    for _ in range(5):
        defer.render_begin()
        defer.render_end()
    st = defer.status()
    assert raced == first and st["waits"] == 0 and st["yields"] == 0


def test_a_won_check_s_race_gives_way_to_the_first_render_and_only_the_next_waits(monkeypatch):
    table: dict = {}
    started, first, go = threading.Event(), threading.Event(), threading.Event()

    def gate(n, m):
        started.set()
        while not first.is_set():  # a timing check stops the unit once the first render begins
            cut._race_check()
            time.sleep(0.005)
        assert go.wait(10)

    raced = _env(monkeypatch, table, gate = gate)
    _rtx3060(lost = False)
    _image_load(0, [_rec(), _rec(n = 96)], triton = True)
    assert started.wait(5)
    t0 = time.perf_counter()
    defer.render_begin()
    assert time.perf_counter() - t0 < 0.5  # the first image does not wait for the race, as before
    assert raced == [] and g8._cutlass_tile(0, *_call(4096)) is None
    first.set()
    time.sleep(0.1)
    assert raced == [] and not defer.status()["running"]  # nothing races under it
    defer.render_end()
    out = {}
    th = threading.Thread(target = lambda: out.update(refresh = defer.render_begin()))
    th.start()
    time.sleep(0.3)
    assert th.is_alive()  # the second render waits for all that is left
    go.set()
    th.join(5)
    assert not th.is_alive() and out["refresh"] is True  # and re-records on the winners
    assert {_key(), _key(96)} <= set(g8._CUT_PLAN[0]) and not defer.pending()
    defer.render_end()
    waits = defer.status()["waits"]
    for _ in range(4):
        assert defer.render_begin() is False
        defer.render_end()
    assert defer.status()["waits"] == waits and not defer._STATE["lead_next"]


def test_a_won_check_s_race_never_drains_into_a_background_compile(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "30")
    table: dict = {}
    go = threading.Event()

    def gate(n, m):
        while not go.is_set():
            cut._race_check()
            time.sleep(0.005)

    raced = _env(monkeypatch, table, gate = gate)
    _rtx3060(lost = False)
    _image_load(0, [_rec()], triton = True)
    compiling = [True]
    for _ in range(2):
        t0 = time.perf_counter()
        defer.render_begin()
        go.set()
        assert time.perf_counter() - t0 < 0.5
        defer.render_end(busy = lambda: compiling[0])
        time.sleep(0.1)
        assert raced == []
    compiling[0] = False
    defer.render_begin()
    defer.render_end(busy = lambda: compiling[0])
    _wait_state("done")
    assert _key() in g8._CUT_PLAN[0]


def test_a_won_check_s_finished_race_leaves_no_drain_for_later_races():
    compiling, ran, checking = [True], [], threading.Event()

    def step():
        checking.set()
        while not defer.should_yield():
            time.sleep(0.005)
        return False

    nop = lambda: True  # noqa: E731
    queue_step = lambda: defer.schedule(0, [step], None, nop, nop, owner = 1, drain = False)  # noqa: E731
    defer.hold(0, [lambda: ran.append("race")], None, nop, queue_step, owner = 1, give_way = True)
    defer.render_begin()
    defer._release_held(1)
    defer.render_end(busy = lambda: compiling[0])
    compiling[0] = False
    assert checking.wait(5) and ran == [
        "race"
    ]  # an idle spell ran it; its whole-step check is still queued
    defer.render_begin()
    defer.schedule(0, [lambda: ran.append("live")] * 2, None, nop, nop, owner = 2)
    defer.render_end(busy = lambda: compiling[0])
    assert not defer._STATE["drain"] and not defer._STATE["lead_next"]


@pytest.mark.parametrize(
    "case",
    [
        "kill_switch",
        "no_idle_yield",
        "idle_only",
        "slow_race",
        "force",
        "sm_80",
        "sm_89",
        "listed_card",
    ],
)
def test_other_won_cards_keep_the_race_after_the_first_image(monkeypatch, case):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _rtx3060(lost = False)
    caps = {"sm_80": (8, 0), "sm_89": (8, 9)}
    if case == "kill_switch":
        monkeypatch.setenv(_WON_ENV, "0")
    elif case == "no_idle_yield":
        monkeypatch.setenv(defer.RACE_IDLE_ENV, "0")
    elif case == "idle_only":
        monkeypatch.setenv(defer.PER_RENDER_ENV, "0")
    elif case == "slow_race":
        monkeypatch.setenv(cut.QUICK_RACE_ENV, "0")
    elif case == "force":
        key = (0, "force", _TILE)
        g8._UNLISTED_KEY[0] = key
        g8._UNLISTED_OK[key], g8._UNLISTED_LOST[key] = True, False
    elif case == "listed_card":
        g8._UNLISTED_CARDS.discard(0)
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: caps[case])
    plan, _inside = _image_load(0, [_rec()], triton = True)
    assert plan == {} and not getattr(g8, "_CUT_LOST", {}).get(0)
    # main's schedule: queued now, raced only once a render ended
    assert defer.status()["state"] == "pending" and not _held()
    time.sleep(0.2)
    assert raced == []
    defer.render_begin()
    defer.render_end()
    _wait_state("done")
    assert raced and raced[0] == (64, 512, False)


def test_the_kill_switch_races_inside_the_load(monkeypatch, raced_ref):
    monkeypatch.setenv(_LOST_ENV, "0")
    table: dict = {}
    raced = _env(monkeypatch, table)
    raced_ref.append(raced)
    _rtx3060()
    plan, inside = _image_load(0, [_rec()])
    assert inside == 3 and raced == [(64, 512, False), (64, 4096, True), (64, 16384, True)]
    assert plan[_key()] == {512: None, 4096: 1, 16384: 2}
    assert not defer.pending() and not _held() and not getattr(g8, "_CUT_LOST", {}).get(0)


@pytest.mark.parametrize("case", ["probe_failed", "listed_card", "inside_a_render"])
def test_other_cuBLAS_cards_race_inside_the_load_as_before(monkeypatch, case, raced_ref):
    table: dict = {}
    raced = _env(monkeypatch, table)
    raced_ref.append(raced)
    if case == "probe_failed":
        _rtx3060(probe = False)
    elif case == "listed_card":
        _rtx3060()
        g8._UNLISTED_CARDS.discard(0)
    else:
        _rtx3060()
    if case == "inside_a_render":
        # a merged Q/K/V shape planned by the first forward races there, as on main
        defer.render_begin()
    try:
        plan, inside = _image_load(0, [_rec()])
    finally:
        if case == "inside_a_render":
            defer.render_end()
    assert inside == 3 and plan[_key()] == {512: None, 4096: 1, 16384: 2}
    assert not getattr(g8, "_CUT_LOST", {}).get(0)


def test_a_shape_no_tile_won_goes_back_to_the_stock_forward(monkeypatch):
    table: dict = {}
    _env(monkeypatch, table, winners = {96: {512: 2, 4096: None, 16384: None}})
    _rtx3060()
    won, lost = _rec(), _rec(n = 96)
    for module, rec in (won, lost):
        # as ``_swap_on`` installs a waiting shape: the op serves it (cuBLAS, then the winner)
        module.__dict__[g8._REC] = (rec[0], rec[1], False, rec[3], True)
    _image_load(0, [won, lost])
    _wait_state("done")
    assert won[0].__dict__[g8._REC][4] is True
    assert lost[0].__dict__[g8._REC][4] is False  # main never put a lost shape on the op


def test_a_shape_that_lost_4096_rows_still_races_its_16384_row_point(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table, winners = {96: {512: None, 4096: None, 16384: 2}})
    _rtx3060()
    lost = _rec(n = 96)
    lost[0].__dict__[g8._REC] = (lost[1][0], lost[1][1], False, lost[1][3], True)
    _image_load(0, [lost])
    _wait_state("done")
    # the stock forward never calls ``_huge_later``: main raced this point at load, so the held race does too
    assert (96, 16384, True) in raced
    assert g8._CUT_PLAN[0][_key(96)][16384] == 2
    assert lost[0].__dict__[g8._REC][4] is True
    assert table["ck"][repr(_key(96))]["16384"] == 2


def test_a_failed_load_drops_its_held_race(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _rtx3060()
    g8._CUT_TRITON_ON[0] = False
    with defer.allow():
        g8._plan_or_defer(0, [_rec()], False, False)
        assert _held(defer.current_owner())
        g8.cancel_deferred_race(owner = defer.current_owner())
    time.sleep(0.2)
    assert raced == [] and not _held() and not defer.pending()


def test_a_render_begun_before_the_load_returned_starts_the_race_when_it_ends(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _rtx3060()
    g8._CUT_TRITON_ON[0] = False
    with defer.allow():
        g8._plan_or_defer(0, [_rec()], False, False)
        defer.render_begin()  # the client saw "ready" before the load's own context closed
    time.sleep(0.2)
    assert raced == []  # nothing races under that render
    defer.render_end()
    _wait_state("done")
    assert raced == [(64, 512, False), (64, 4096, True)]
