# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An image load's 16384-row CUTLASS race point runs only in idle spells (CPU, fakes only).

A request of 4 images at 1024^2 is 16-18k rows a call, so the image load's eager race also took the 16384-row point,
timed sustained and paired (~4 s a shape on an L4): longer than any gap between back-to-back renders, so most renders
of a back-to-back client waited 3-5 s on it. That point now waits for an idle spell, as it already did when the first
image had no call of 8192+ rows; those calls run the Triton kernel (same output) until it has run."""

from __future__ import annotations

import contextlib
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_WINNERS = {512: None, 4224: 8, 16384: 2}


def _cut_dicts():
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        cut.ROW_RACE_ENV,
        cut.HUGE_RACE_ENV,
        cut.LIVE_RACE_ENV,
        cut.CUTLASS_ENV,
        cut.QUICK_RACE_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
        defer.PER_RENDER_ENV,
        defer.RACE_IDLE_ENV,
        defer.HUGE_IDLE_ENV,
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_LATER",
        defer.RENDER_CHECK_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell unless a test asks for one
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    dicts = (*_cut_dicts(), cut._PROBED)
    for d in dicts:
        d.clear()
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    getattr(defer, "_AFTER_RENDER", []).clear()
    for d in dicts:
        d.clear()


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
    a = torch.zeros(m, k, dtype = torch.int8)
    w = torch.zeros(n, k, dtype = torch.int8)
    return a, w, torch.ones(m, dtype = torch.float32), torch.ones(n, dtype = torch.bfloat16), None


def _env(
    monkeypatch,
    table,
    stored = None,
    huge_s = 0.0,
    point_s = 0.0,
    starts = None,
):
    """Fake card and race; a 16384-row race takes ``huge_s`` (other points ``point_s``) and gives way at its stop as
    a real one does; ``starts`` collects every race point started, including ones that gave way."""
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 8))
    monkeypatch.setattr(cut, "eligible", lambda *a_: True)
    monkeypatch.setattr(cut, "_stored_tiles", lambda index, fam: stored)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "ck")
    monkeypatch.setattr(
        g8,
        "_cut_cache_read",
        lambda: {k_: dict(v) if isinstance(v, dict) else v for k_, v in table.items()},
    )
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: table.clear() or table.update(t))
    monkeypatch.setattr(g8, "_xs_dtype", lambda *a_: torch.float32)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: True)
    real_gen, real_randint, real_rand, real_randn = (
        torch.Generator,
        torch.randint,
        torch.rand,
        torch.randn,
    )
    cpu = lambda k_: {**k_, "device": "cpu"} if "device" in k_ else k_  # noqa: E731
    monkeypatch.setattr(torch, "Generator", lambda device = "cpu": real_gen(device = "cpu"))
    monkeypatch.setattr(torch, "randint", lambda *a_, **k_: real_randint(*a_, **cpu(k_)))
    monkeypatch.setattr(torch, "rand", lambda *a_, **k_: real_rand(*a_, **cpu(k_)))
    monkeypatch.setattr(torch, "randn", lambda *a_, **k_: real_randn(*a_, **cpu(k_)))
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
        if starts is not None:
            starts.append(m)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < (huge_s if m == cut._RACE_M_HUGE else point_s):
            time.sleep(0.01)
            cut._race_check()
        raced.append((int(w.shape[0]), m))
        return {"tile": _WINNERS[m], "us": {"8": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", fake_race)
    return raced


def _image_load(index, recs):
    g8._CUT_TRITON_ON[index] = True
    with defer.allow():
        return g8._plan_or_defer(index, recs, True, False)


def _wait_jobs(pred, timeout = 10.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        with defer._COND:
            if pred() and not defer._STATE["running"]:
                return
        time.sleep(0.01)
    raise AssertionError(f"deferred race stuck: {defer.status()}")


def _no_eager_job():
    return not any(j.eager for j in defer._JOBS.values())


def _render(*calls):
    """One render whose int8 calls have ``calls`` rows: (render_begin wait s, refresh)."""
    t = time.perf_counter()
    refresh = defer.render_begin()
    waited = time.perf_counter() - t
    for m in calls:
        a, w, xs, ws, bias = _call(m)
        g8._defer_note_rows(0, a, w, xs, ws, bias)
        if g8._CUT_HUGE_UNSEEN.get(0) and m >= g8._CUT_HUGE_M:
            g8._huge_later(0, w, xs, ws, bias)
    time.sleep(0.05)
    defer.render_end()
    return waited, refresh


def _idle_spell(monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()
    _wait_jobs(lambda: not defer._JOBS)
    monkeypatch.setenv(defer.IDLE_ENV, "600")


def test_a_batch_request_s_eager_race_leaves_the_16384_row_point_to_idle_spells(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table, huge_s = 0.5)
    _image_load(0, [_rec()])
    # the first request of 4 images: its text calls are large rows, its image and joint calls 16-18k rows
    _render(4176, 16400)
    _wait_jobs(_no_eager_job)
    assert raced == [(64, 512), (64, 4224)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: None}
    assert (
        g8._cutlass_tile(0, *_call(16400)) is None
    )  # Triton at 8192+ rows until the point is raced
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": "unseen"}
    assert table["ck|rows"] == {repr(_key()): [4224, 16384]}
    # back to back: the 16384-row point never runs, so no render waits on it
    got = [_render(4176, 16400) for _ in range(6)]
    assert max(w for w, _ in got) < 0.1, got
    assert raced == [(64, 512), (64, 4224)]
    # an idle spell races it; the next render re-records its graphs on the winner
    _idle_spell(monkeypatch)
    assert raced[2:] == [(64, 16384)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}
    assert g8._cutlass_tile(0, *_call(16400)) == 2
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": 2}
    assert _render(4176, 16400)[1] is True


def test_a_render_arriving_in_the_idle_16384_row_race_stops_it_and_it_runs_again(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table, huge_s = 0.5)
    _image_load(0, [_rec()])
    _render(4176, 16400)
    _wait_jobs(_no_eager_job)
    _render(16400)  # asks for the point after this render
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()
    deadline = time.perf_counter() + 5.0
    while not defer._STATE["running"] and time.perf_counter() < deadline:
        time.sleep(0.005)
    assert defer._STATE["running"]
    time.sleep(0.1)  # the 16384-row point is timing
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    waited, _ = _render(16400)
    assert waited < 0.1
    assert (64, 16384) not in raced and defer.status()["pending_units"] >= 1
    assert g8._CUT_PLAN[0][_key()][16384] is None
    _idle_spell(monkeypatch)
    assert raced[-1] == (64, 16384) and g8._CUT_PLAN[0][_key()][16384] == 2


def test_a_stored_8192_row_call_leaves_nothing_for_the_eager_race(monkeypatch):
    """The next load of a batch client: only the 16384-row point is unseen, so nothing is deferred to the eager race
    (no render waits, no render check) and the point waits for an idle spell."""
    skey = repr(_key())
    table = {
        "ck": {skey: {"512": None, "4224": 8, "16384": "unseen"}},
        "ck|rows": {skey: [4224, 16384]},
    }
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: None}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    got = [_render(4176, 16400) for _ in range(4)]
    assert max(w for w, _ in got) < 0.1 and raced == []
    _idle_spell(monkeypatch)
    assert raced == [(64, 16384)] and g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}


def test_a_single_image_load_is_unchanged(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    _render(4176)
    _wait_jobs(lambda: not defer._JOBS)
    assert raced == [(64, 512), (64, 4224)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: None}
    assert table["ck|rows"] == {repr(_key()): [4224]}


@pytest.mark.parametrize(
    "env",
    [
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_LATER", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_IDLE", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE", "0"),
        ("UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_PER_RENDER", "0"),
    ],
)
def test_the_switches_race_the_16384_row_point_in_the_load_s_race(monkeypatch, env):
    monkeypatch.setenv(*env)
    assert not getattr(defer, "huge_later", lambda: False)()
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    _render(4176, 16400)
    if env[1] == "0" and "PER_RENDER" in env[0]:
        _idle_spell(monkeypatch)  # idle spells only
    else:
        _render()  # a quota unit (switches off the eager schedule) runs at this render's start at the latest
    _wait_jobs(lambda: not defer._JOBS)
    assert raced == [(64, 512), (64, 4224), (64, 16384)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}


def test_huge_later_defaults_on():
    assert defer.huge_later()


def test_renders_replaying_cuda_graphs_still_get_the_idle_16384_row_race(monkeypatch):
    """A later render that replays its CUDA graphs runs no Python GEMM call, so ``_huge_later`` never fires: the eager
    race asks for the point itself when the first image already ran 8192+ row calls."""
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    _render(4176, 16400)
    _wait_jobs(_no_eager_job)
    for _ in range(3):
        _render()  # graph replays: no int8 call reaches Python
    assert raced == [(64, 512), (64, 4224)]
    _idle_spell(monkeypatch)
    assert raced[2:] == [(64, 16384)] and g8._CUT_PLAN[0][_key()][16384] == 2


def test_an_idle_win_waits_with_winners_the_render_check_holds_back(monkeypatch):
    """Winners staged for the render check's Triton side: an idle-spell win must not re-record the graphs early, or
    the renders timed as Triton would run on CUTLASS."""
    assert defer.verify(lambda *a_: None)
    defer.schedule(
        0, [lambda: 1], None, before = lambda: True, after = lambda: None, owner = "i", drain = False
    )
    defer._STATE["staged"] = True
    defer.render_begin()
    defer.render_end()
    _idle_spell(monkeypatch)
    assert defer.status()["won"] == 1
    assert defer.render_begin() is False
    defer.render_end()
    assert defer._STATE["staged"] is True


def test_a_16384_row_point_skipped_for_memory_leaves_nothing_for_the_eager_race(monkeypatch):
    skey = repr(_key())
    table = {
        "ck": {skey: {"512": None, "4224": 8, "16384": "skipped"}},
        "ck|rows": {skey: [4224, 16384]},
    }
    raced = _env(monkeypatch, table, stored = (1, 2, 8))
    plan = _image_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: None}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    _render(4176, 16400)
    _idle_spell(monkeypatch)
    assert raced == [(64, 16384)]


def test_back_to_back_batch_requests_under_the_default_first_wait_and_pacing(monkeypatch):
    """The default schedule (``FIRST_WAIT_S`` 4, pacing): render 2 waits once for the quick race only; no render
    waits for the 16384-row point, which a sustained race made last ~4 s a shape."""
    monkeypatch.delenv(defer.FIRST_WAIT_ENV, raising = False)
    table: dict = {}
    raced = _env(monkeypatch, table, huge_s = 2.0)
    _image_load(0, [_rec()])
    got = [_render(4176, 16400) for _ in range(6)]
    assert max(w for w, _ in got) < 1.0, got
    assert raced == [(64, 512), (64, 4224)]
    assert g8._CUT_PLAN[0][_key()][16384] is None


def test_a_16384_row_race_with_no_room_leaves_the_point_unseen(monkeypatch):
    table: dict = {}
    raced = _env(monkeypatch, table)
    _image_load(0, [_rec()])
    _render(4176, 16400)
    _wait_jobs(_no_eager_job)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a_: False)
    _idle_spell(monkeypatch)
    assert (64, 16384) not in raced and _key() in g8._CUT_HUGE_UNSEEN[0]
    assert g8._CUT_PLAN[0][_key()][16384] is None


def test_one_wait_per_load_when_units_give_way_to_back_to_back_batch_requests(monkeypatch):
    """Vast RTX 4090, Qwen-Image-2.1-Turbo INT8, one request of 4 images on #21598: units gave way to renders and
    started over, and two renders waited ~3.6-3.9 s (the first wait, then a paced wait for the unit holding the
    sustained 16384-row point). Now one render waits, once per load; the 16384-row point never starts in the eager
    race, so no render waits for it and no cut attempt restarts it there."""
    monkeypatch.delenv(defer.FIRST_WAIT_ENV, raising = False)
    table: dict = {}
    starts: list = []
    raced = _env(monkeypatch, table, huge_s = 1.5, point_s = 0.2, starts = starts)
    recs = [_rec(64 * (i + 1)) for i in range(4)]
    _image_load(0, recs)
    got = []
    for _ in range(12):
        t = time.perf_counter()
        defer.render_begin()
        got.append(time.perf_counter() - t)
        for i in range(4):
            for m in (4176, 16400):
                a, w, xs, ws, bias = _call(m, n = 64 * (i + 1))
                g8._defer_note_rows(0, a, w, xs, ws, bias)
        time.sleep(0.15)  # a short render: the eager units give way to the next one
        defer.render_end()
        time.sleep(0.02)  # a back-to-back client
    waited = [round(w, 2) for w in got if w > 0.1]
    assert len(waited) <= 1, got
    assert cut._RACE_M_HUGE not in starts
    assert {m for _n, m in raced} == {512, 4224}
