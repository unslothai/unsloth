# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The 16384-row race point runs in idle spells (~4 s a shape on an L4); a client that never pauses gets it paced."""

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
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    # pacing off here (K=100); its tests use the default
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_PACE_AFTER", "100")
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
    """Fake card and race: the 16384-row race runs ``huge_s`` s, others ``point_s``; both give way at stop checks."""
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
    # a 4-image request: 4176-row calls, then 16400-row ones
    _render(4176, 16400)
    _wait_jobs(_no_eager_job)
    assert raced == [(64, 512), (64, 4224)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: None}
    assert (
        g8._cutlass_tile(0, *_call(16400)) is None
    )  # Triton at 8192+ rows until the point is raced
    assert table["ck"][repr(_key())] == {"512": None, "4224": 8, "16384": "unseen"}
    assert table["ck|rows"] == {repr(_key()): [4224, 16384]}
    got = [_render(4176, 16400) for _ in range(6)]
    assert max(w for w, _ in got) < 0.1, got
    assert raced == [(64, 512), (64, 4224)]
    # the next render re-records its graphs on the winner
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
    time.sleep(0.1)
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    waited, _ = _render(16400)
    assert waited < 0.1
    assert (64, 16384) not in raced and defer.status()["pending_units"] >= 1
    assert g8._CUT_PLAN[0][_key()][16384] is None
    _idle_spell(monkeypatch)
    assert raced[-1] == (64, 16384) and g8._CUT_PLAN[0][_key()][16384] == 2


def test_a_stored_8192_row_call_leaves_nothing_for_the_eager_race(monkeypatch):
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
        _idle_spell(monkeypatch)
    else:
        _render()  # a quota unit runs at this render's start at the latest
    _wait_jobs(lambda: not defer._JOBS)
    assert raced == [(64, 512), (64, 4224), (64, 16384)]
    assert g8._CUT_PLAN[0][_key()] == {512: None, 4224: 8, 16384: 2}


def test_huge_later_defaults_on():
    assert defer.huge_later()


def test_renders_replaying_cuda_graphs_still_get_the_idle_16384_row_race(monkeypatch):
    """Graph replays call no ``_huge_later``, so the eager race asks for the point itself."""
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
    """Staged winners wait for the render check: an earlier re-record would time its Triton renders on CUTLASS."""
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
    """Units that gave way and started over made two renders wait ~3.6-3.9 s; at most one render waits now."""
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
        time.sleep(0.15)
        defer.render_end()
        time.sleep(0.02)
    waited = [round(w, 2) for w in got if w > 0.1]
    assert len(waited) <= 1, got
    assert cut._RACE_M_HUGE not in starts
    assert {m for _n, m in raced} == {512, 4224}


def _batch_session(
    monkeypatch,
    shapes = 3,
    huge_s = 0.4,
    check = False,
    pace_after = 2,
):
    """Returns (raced, starts). The render check stays off unless ``check``: kindless renders hold it before pacing.
    ``pace_after``: the pacing machinery at an explicit K (None = the default)."""
    if pace_after is None:
        monkeypatch.delenv(defer.HUGE_PACE_AFTER_ENV, raising = False)
    else:
        monkeypatch.setenv(defer.HUGE_PACE_AFTER_ENV, str(pace_after))
    if not check:
        monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")
    table: dict = {}
    starts: list = []
    raced = _env(monkeypatch, table, huge_s = huge_s, starts = starts)
    _image_load(0, [_rec(64 * (i + 1)) for i in range(shapes)])
    defer.render_begin()
    for i in range(shapes):
        for m in (4176, 16400):
            a, w, xs, ws, bias = _call(m, n = 64 * (i + 1))
            g8._defer_note_rows(0, a, w, xs, ws, bias)
    time.sleep(0.05)
    defer.render_end()
    _wait_jobs(_no_eager_job)
    return raced, starts


def _huge_done(shapes):
    plan = g8._CUT_PLAN.get(0) or {}
    return all(
        (plan.get(_key(64 * (i + 1))) or {}).get(cut._RACE_M_HUGE) == 2 for i in range(shapes)
    )


def test_an_idle_gap_races_the_16384_row_point_with_no_paced_wait(monkeypatch):
    raced, starts = _batch_session(monkeypatch)
    _render()
    _idle_spell(monkeypatch)
    assert _huge_done(3) and starts.count(cut._RACE_M_HUGE) == 3
    got = [_render() for _ in range(2 * defer.huge_pace_after())]
    assert max(w for w, _ in got) < 0.1, got
    assert not any(j.pace_after for j in defer._JOBS.values())


def test_the_pause_after_the_first_request_races_the_16384_row_point(monkeypatch):
    raced, starts = _batch_session(monkeypatch)
    _idle_spell(monkeypatch)
    assert _huge_done(3) and starts.count(cut._RACE_M_HUGE) == 3
    got = [_render() for _ in range(2 * defer.huge_pace_after())]
    assert max(w for w, _ in got) < 0.1, got


def test_no_idle_spell_in_k_renders_paces_one_whole_shape_per_render(monkeypatch):
    """Never-pausing client: after K renders, each render waits on at most one 16384-row shape, run to the end."""
    raced, starts = _batch_session(monkeypatch)
    k = defer.huge_pace_after()
    assert k == 2
    got, done_at = [], None
    for i in range(k + 3 + 6):
        got.append(_render())
        if done_at is None and _huge_done(3):
            done_at = i
    waits = [w for w, _ in got]
    paced = next(i for i, w in enumerate(waits) if w > 0.1)
    assert paced == k, waits
    assert max(waits) < 0.4 + 0.3, waits
    assert done_at is not None and done_at <= paced + 3, (done_at, waits)
    assert starts.count(cut._RACE_M_HUGE) == 3
    # graphs re-record after the last shape and once more on the next render (graphs recorded at the render that
    # switches kernels ran slower than ones recorded a render later)
    flips = [i for i, (_, r) in enumerate(got) if r and i >= paced]
    assert len(flips) == 2 and flips[1] == flips[0] + 1, flips
    assert max(waits[done_at + 2 :]) < 0.1, waits
    assert g8._cutlass_tile(0, *_call(16400, n = 64)) == 2


def test_a_finished_idle_shape_restarts_the_count(monkeypatch):
    monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")  # counting starts at once
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3)
    k = defer.huge_pace_after()
    _render()  # the paced 16384-row race is queued after this render (1 of k)
    job = next(j for j in defer._JOBS.values() if j.pace_after)
    assert job.idle_renders == 1 and not job.drain
    # an idle spell long enough for one shape: the client does pause
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()

    def won():
        plan = g8._CUT_PLAN.get(0) or {}
        return sum(
            (plan.get(_key(64 * (i + 1))) or {}).get(cut._RACE_M_HUGE) == 2 for i in range(3)
        )

    deadline = time.perf_counter() + 5
    while won() < 1 and time.perf_counter() < deadline:
        time.sleep(0.01)
    with defer._COND:
        assert job.idle_renders == 0  # a finished shape restarted the count
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    _render()  # stops the next shape, if any started
    assert won() >= 1 and job.idle_renders <= 1 and not job.drain
    for _ in range(k - 1 - job.idle_renders):
        _render()
    assert not job.drain or not any(j is job for j in defer._JOBS.values())


def test_the_paced_16384_row_race_converges_under_an_opt_in_drain_and_no_idle_threshold(
    monkeypatch,
):
    """A paced unit runs to the end whatever started it: an opt-in drain (``MAX_RENDERS``) or a zero idle threshold
    ran it as a cut-able idle unit, which started over at every render."""
    monkeypatch.setenv(defer.MAX_RENDERS_ENV, "2")
    monkeypatch.setattr(defer, "_WAIT_MAX_S", 5.0)
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3)
    for _ in range(defer.huge_pace_after() + 5):
        _render()
        if _huge_done(3):
            break
    assert _huge_done(3) and defer.status()["gave_up"] == 0


def test_paced_units_are_not_cut_with_no_idle_threshold(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    for _ in range(defer.huge_pace_after() + 8):
        _render()
        if _huge_done(3):
            break
    assert _huge_done(3)


def test_a_render_check_veto_stops_the_16384_row_race(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3)
    k = defer.huge_pace_after()
    for _ in range(k + 1):
        _render()  # paced: one shape is under way
    n = starts.count(cut._RACE_M_HUGE)
    g8._render_verdict(0, None, False, 1.0, 2.0)
    got = [_render() for _ in range(4)]
    assert max(w for w, _ in got[1:]) < 0.1, got
    assert starts.count(cut._RACE_M_HUGE) <= n + 1


def test_a_shape_first_needing_the_point_later_stays_idle_only_as_on_main(monkeypatch):
    """N=1 first, a request of 4 images later: main keeps that point on idle spells (no wait, Triton at 8192+ rows),
    and so does this: only points main's eager race took are paced."""
    monkeypatch.delenv(defer.HUGE_PACE_AFTER_ENV, raising = False)
    table: dict = {}
    starts: list = []
    raced = _env(monkeypatch, table, huge_s = 0.3, starts = starts)
    _image_load(0, [_rec()])
    _render(4176)
    _wait_jobs(_no_eager_job)
    got = [_render(4176, 16400) for _ in range(10)]
    assert max(w for w, _ in got) < 0.1, got
    assert cut._RACE_M_HUGE not in starts
    assert all(not j.pace_after for j in defer._JOBS.values())


def test_renders_during_a_background_compile_do_not_count_toward_pacing(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3)
    for _ in range(3 * defer.huge_pace_after()):
        defer.render_begin()
        time.sleep(0.02)
        defer.render_end(busy = lambda: True)
    assert all(not j.drain for j in defer._JOBS.values() if j.pace_after)


def test_the_pace_switch_keeps_the_16384_row_race_on_idle_spells(monkeypatch):
    raced, starts = _batch_session(monkeypatch, pace_after = 0)
    got = [_render() for _ in range(12)]
    assert max(w for w, _ in got) < 0.1 and cut._RACE_M_HUGE not in starts


def test_one_image_requests_never_pace_or_wait(monkeypatch):
    monkeypatch.delenv(defer.HUGE_PACE_AFTER_ENV, raising = False)
    table: dict = {}
    starts: list = []
    raced = _env(monkeypatch, table, huge_s = 0.4, starts = starts)
    _image_load(0, [_rec()])
    got = [_render(4176) for _ in range(14)]
    assert max(w for w, _ in got) < 0.1, got
    # The point races run on the background worker in idle spells: on a loaded runner they may still be
    # pending after the last render, so wait for them instead of reading the list mid-race.
    _wait_jobs(lambda: len(raced) >= 2)
    assert cut._RACE_M_HUGE not in starts and raced == [(64, 512), (64, 4224)]
    assert not any(j.pace_after for j in defer._JOBS.values())


def test_the_paced_16384_row_race_never_shares_a_job_with_idle_only_units(monkeypatch):
    """The step check's pairs are idle-only units too (drained into a render they held it ~12 s): they must not
    become paced with the 16384-row race, nor keep that race from pacing."""
    defer.schedule(
        0, [lambda: 1], None, before = lambda: True, after = lambda: None, owner = "o", drain = False
    )
    defer.schedule(
        0,
        [lambda: 1],
        None,
        before = lambda: True,
        after = lambda: None,
        owner = "o",
        drain = False,
        pace_after = 6,
    )
    jobs = list(defer._JOBS.values())
    assert len(jobs) == 2 and sorted(j.pace_after for j in jobs) == [0, 6]


def test_pacing_waits_for_the_render_check_to_finish(monkeypatch):
    """Paced waits while the render check times the winners skewed it (A100-40: winners sent back, 2.190 vs 2.174 s);
    pacing counts once its verdict is in, or once its CUTLASS side waited as long as its Triton side may."""
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3, check = True)
    with defer._COND:
        defer._CHECK.update(on = True, phase = "c", fn = [lambda *a_: None], c_seen = 0)
    k, bound = defer.huge_pace_after(), defer._CHECK_HOLD_MAX + defer._CHECK_RENDERS
    got = [_render() for _ in range(bound)]
    assert max(w for w, _ in got) < 0.1 and cut._RACE_M_HUGE not in starts
    assert all(not j.drain for j in defer._JOBS.values() if j.pace_after)
    got = [_render() for _ in range(k + 4)]
    assert (
        cut._RACE_M_HUGE in starts
    )  # no verdict ever came (renders without a kind): it paces after the bound


def test_a_veto_while_a_16384_row_shape_races_publishes_nothing(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.4)
    k = defer.huge_pace_after()
    for _ in range(k + defer._CHECK_HOLD_MAX + 1):
        _render()
        if starts.count(cut._RACE_M_HUGE):
            break
    assert starts.count(cut._RACE_M_HUGE) == 1  # a paced shape is racing now
    g8._render_verdict(0, None, False, 1.0, 2.0)
    _wait_jobs(lambda: True)
    assert all(
        (g8._CUT_PLAN.get(0) or {}).get(_key(64 * (i + 1)), {}).get(cut._RACE_M_HUGE) is None
        for i in range(3)
    )


def test_idle_spell_16384_row_wins_re_record_once(monkeypatch):
    """A client that pauses: each shape won in an idle spell used to re-record the graphs on its own (~0.6 s a render
    on A100-40); now one re-record after the job's last shape, and one more a render later."""
    raced, starts = _batch_session(monkeypatch, huge_s = 0.05)
    _render()  # the race is queued after this render
    _idle_spell(monkeypatch)
    assert _huge_done(3)
    got = [_render() for _ in range(4)]
    assert [r for _, r in got] in ([True, True, False, False],), got


def test_pacing_runs_during_the_render_check_s_triton_side_and_releases_with_the_eager_winners(
    monkeypatch,
):
    """Waiting for the render check's verdict before pacing left Qwen-Image-2.1 batch 4 on Triton at 8192+ rows for
    9 renders (A100-40: 0.5% slower over 41 requests). Its Triton side may pace: the 16384-row winners stay staged
    with the eager race's, the graphs re-record once on all of them, and the check then judges them together."""
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3, check = True)
    k = defer.huge_pace_after()
    got, done_at = [], None
    for i in range(k + 3 + 4):
        got.append(_render())
        if done_at is None and _huge_done(3):
            done_at = i
    waits = [w for w, _ in got]
    paced = next(i for i, w in enumerate(waits) if w > 0.1)
    assert paced == k, waits
    assert done_at is not None and done_at <= paced + 3, (done_at, waits)
    flips = [i for i, (_, r) in enumerate(got) if r]
    assert len(flips) == 1 and flips[0] >= done_at, (flips, done_at)
    assert defer._CHECK["on"] and defer._CHECK["phase"] == "c"
    assert not defer._STATE["again"]  # the check's keep verdict records them once more, not this


def test_a_pausing_client_re_records_once_for_the_eager_and_16384_row_winners(monkeypatch):
    """Main's eager race took the 16384-row point: its winners and the rest re-recorded the graphs once. Released
    apart (eager winners, then the 16384-row ones, then once more) cost 3 re-records against main's 1 (A100-40, FLUX.2
    klein 4B batch 4 with 8 s pauses: 3.9% slower over 10 requests)."""
    raced, starts = _batch_session(monkeypatch, huge_s = 0.05, check = True, pace_after = 100)
    assert defer._STATE[
        "staged"
    ]  # the eager race's winners wait for the render check's Triton side
    # the client pauses within ``_HUGE_HOLD`` back-to-back renders (8 s after each request on A100-40)
    got = [_render() for _ in range(defer._HUGE_HOLD - 1)]
    _idle_spell(monkeypatch)
    assert _huge_done(3)
    got += [_render() for _ in range(6)]
    assert [r for _, r in got].count(True) == 1, got
    assert not defer._STATE["again"]


# The default (``HUGE_PACE_AFTER`` unset): the 16384-row race paces only once the renders it missed would have paid
# for its waits. A100-40 FLUX.2 klein 4B INT8, one request of 4 back to back: pacing after 2 renders made 3 of a
# 4-request window wait 1.5-3.6 s each for winners worth 2.5% of a render (18-20 s of race for 52-58 ms a render).


def test_a_burst_of_4_image_requests_waits_on_no_16384_row_shape(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.4, pace_after = None)
    got = [_render() for _ in range(12)]
    assert max(w for w, _ in got) < 0.1, got
    assert cut._RACE_M_HUGE not in starts
    assert all(not j.drain for j in defer._JOBS.values() if j.pace_after)


def test_an_idle_gap_after_a_burst_still_finishes_the_16384_row_race(monkeypatch):
    raced, starts = _batch_session(monkeypatch, huge_s = 0.05, pace_after = None)
    for _ in range(8):
        _render()
    _idle_spell(monkeypatch)
    assert _huge_done(3) and starts.count(cut._RACE_M_HUGE) == 3
    assert g8._cutlass_tile(0, *_call(16400, n = 64)) == 2  # the same winner as an early race picks
    got = [_render() for _ in range(3)]
    assert got[0][1] is True and max(w for w, _ in got) < 0.1, got


def test_the_staged_winners_stop_waiting_for_the_16384_row_race_after_the_hold(monkeypatch):
    """The eager race's winners waited for the 16384-row race; it paced after 2 renders, so that bounded the hold.
    Now it paces much later: the winners re-record on their own after ``_HUGE_HOLD`` back-to-back renders."""
    monkeypatch.setattr(defer, "_HUGE_PACE_AFTER", 100)
    raced, starts = _batch_session(monkeypatch, huge_s = 0.4, pace_after = None)
    assert defer._STATE["staged"] and not defer._STATE["refresh"]
    hold = getattr(defer, "_HUGE_HOLD", 2)
    got = [_render() for _ in range(hold + 3)]
    flips = [i for i, (_, r) in enumerate(got) if r]
    assert flips == [hold], (flips, got)
    assert max(w for w, _ in got) < 0.1 and cut._RACE_M_HUGE not in starts


def test_a_never_idle_client_paces_once_the_payback_renders_passed(monkeypatch):
    """Guaranteed progress stays: past ``_HUGE_PACE_AFTER`` back-to-back renders each render waits for one whole
    16384-row shape (never longer), and the race ends within a render per shape."""
    monkeypatch.setattr(defer, "_HUGE_PACE_AFTER", 6)
    raced, starts = _batch_session(monkeypatch, huge_s = 0.3, pace_after = None)
    got, done_at = [], None
    for i in range(6 + 3 + 4):
        got.append(_render())
        if done_at is None and _huge_done(3):
            done_at = i
    waits = [w for w, _ in got]
    paced = next(i for i, w in enumerate(waits) if w > 0.1)
    assert paced == 6, waits
    assert max(waits) < 0.3 + 0.3, waits
    assert done_at is not None and done_at <= paced + 3, (done_at, waits)
    assert max(waits[done_at + 1 :]) < 0.1, waits
    assert g8._cutlass_tile(0, *_call(16400, n = 64)) == 2


def test_the_default_paces_far_later_than_two_renders(monkeypatch):
    monkeypatch.delenv(defer.HUGE_PACE_AFTER_ENV, raising = False)
    assert defer.huge_pace_after() >= 100
    monkeypatch.setenv(defer.HUGE_PACE_AFTER_ENV, "0")
    assert defer.huge_pace_after() == 0  # idle spells only, as before


def _checked_session(monkeypatch, huge_units, pace_after):
    """An eager race (one win) that queues a paced 16384-row job of ``huge_units``, with the render check armed.
    Returns (render, verdicts): ``render(variant)`` runs on CUTLASS (0.08 s) once a render re-recorded, else Triton
    (0.04 s), and returns (refresh, phase after the render began)."""
    monkeypatch.setenv(defer.HUGE_PACE_AFTER_ENV, str(pace_after))

    def eager_unit():
        defer.schedule(
            0,
            huge_units,
            None,
            before = lambda: True,
            after = lambda: None,
            owner = 1,
            drain = False,
            pace_after = defer.huge_pace_after(),
        )
        return 1

    defer.schedule(0, [eager_unit], None, before = lambda: True, after = lambda: None, owner = 1)
    assert defer.eager(0, 1)
    verdicts: list = []
    assert defer.verify(lambda keep, t_s, c_s: verdicts.append(keep))
    on_cutlass = [False]

    def render(variant = 0):
        refresh = defer.render_begin(key = "k")
        on_cutlass[0] = on_cutlass[0] or refresh
        phase = defer._CHECK["phase"]
        time.sleep(0.08 if on_cutlass[0] else 0.04)
        defer.render_end(variant = variant)
        return refresh, phase

    render()  # the load's first render: the eager race runs after it
    _wait_jobs(_no_eager_job)
    return render, verdicts


def test_an_idle_shape_after_the_hold_release_still_times_the_released_winners(monkeypatch):
    """The hold released the staged winners, then an idle spell finished one 16384-row shape (paced race queued
    again): the re-recording render still starts the check's CUTLASS side, so slower winners go back."""
    done = []

    def quick():
        done.append(1)
        return 0

    def slow():
        done.append(2)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 5.0:
            if defer.huge_unit_should_yield():
                return False
            time.sleep(0.005)
        return 0

    render, verdicts = _checked_session(monkeypatch, [quick, slow, slow], pace_after = 100)
    render(), render()
    assert defer._STATE["refresh"] and not defer._STATE["staged"]
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()
    deadline = time.perf_counter() + 5.0
    while 2 not in done and time.perf_counter() < deadline:
        time.sleep(0.005)
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    assert done[0] == 1 and any(j.pace_after for j in defer._JOBS.values())
    refresh, phase = render()
    assert refresh and phase == "c"
    for _ in range(3):
        render()
    assert verdicts == [False]


def test_pacing_that_starts_at_the_release_still_times_the_released_winners(monkeypatch):
    """K = 3: the render that releases the staged winners also starts pacing (the paced race is left again)."""
    render, verdicts = _checked_session(
        monkeypatch, [lambda: 0, lambda: 0, lambda: 0], pace_after = 3
    )
    render(variant = 1)
    render(), render()
    refresh, phase = render()
    assert refresh and phase == "c"
    for _ in range(3):
        render()
    assert verdicts == [False]
