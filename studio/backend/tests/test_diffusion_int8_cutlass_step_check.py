# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The sustained whole-step check of the CUTLASS race winners (CPU).

Drives the real deferred image-load path (``_plan_or_defer``, the deferred race units, ``_run``'s dispatch, the
finalizer and the step check) with the timers replaced by a card model (``_Card``). The model's per-shape timings
(short, sustained, paired) let the CUTLASS tiles win, as the race lines on the RTX 6000 Ada imply (150 Linears on
CUTLASS after #19879). Only a whole step of every GEMM, sustained, runs at the clock a render ran at (R10: 1340 MHz on
CUTLASS against 1480 MHz on Triton)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import types

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")


@dataclasses.dataclass(frozen = True)
class _Power:
    boost_mhz: float
    # one weight shape run back to back (the race's sustained / paired timings)
    shape_mhz: dict
    # a whole step of every int8 GEMM, sustained: all on today's path vs all on the CUTLASS tiles
    step_mhz: dict


POWER = {
    # RTX 6000 Ada, 300 W: the tiles win every per-shape timing; the whole step droops on them (tester R10)
    "ada_droop": _Power(
        2505.0,
        {"today": 1480.0, "cutlass": 1470.0, "paired": 1475.0},
        {"today": 1480.0, "cutlass": 1340.0},
    ),
    # a power-capped card where the tiles win sustained too (RTX PRO 6000 / 3090 style)
    "capped_wins": _Power(
        2100.0,
        {"today": 1800.0, "cutlass": 1780.0, "paired": 1790.0},
        {"today": 1800.0, "cutlass": 1770.0},
    ),
    # clock-stable card (A100 style)
    "stable": _Power(
        1410.0,
        {"today": 1410.0, "cutlass": 1410.0, "paired": 1410.0},
        {"today": 1410.0, "cutlass": 1410.0},
    ),
}
# tile speed at equal clock relative to today's path, and rows per tile
_TILE_SPEED = {0: 0.95, 1: 0.96, 2: 0.98}
_TILE_ROWS = {0: 128, 1: 128, 2: 256}

H3I = "MiniMaxH3ImageTransformer2DModel"
# (label, N, K, Linears, rows per call): MiniMax-H3-Image at 2048x2048 (~4100 image + text rows)
INVENTORY = (
    ("qkv", 7168, 5376, 150, 4100),
    ("out", 5376, 7168, 50, 4100),
    ("ff_in", 28672, 5376, 50, 4100),
    ("ff_out", 5376, 14336, 50, 4100),
    ("context", 5376, 5120, 1, 512),
)
IMAGE_LINEARS = sum(c for _l, _n, _k, c, r in INVENTORY if r >= 1024)


class _Card:
    def __init__(self, power: _Power):
        self.p = power
        self.shape = (0, 0, 0)
        self.pairing = False
        self.rounds = 0
        self.recording = None
        self.launches = {"cutlass": 0, "today": 0}

    def begin(self, m, n, k):
        self.shape = (int(m), int(n), int(k))

    def _work(self, name, m, n, k):
        speed = 1.0 if name in ("today", "cublas") else _TILE_SPEED[int(name)]
        return m * n * k * 1e-6 * (speed + (1.0 if self.pairing else 0.0))

    def time_us(
        self,
        fns,
        rounds = 3,
        reps = 3,
        warm = 1,
    ):
        return {name: self._work(name, *self.shape) / self.p.boost_mhz for name in fns}

    def time_sustained_us(
        self,
        fns,
        settle_s = 0.25,
        measure_s = 0.25,
    ):
        out = {}
        for name in fns:
            if self.shape[0] < cut._LARGE_M:
                mhz = self.p.boost_mhz
            elif name in ("today", "cublas"):
                mhz = self.p.shape_mhz["today"]
            else:
                mhz = self.p.shape_mhz["paired" if self.pairing else "cutlass"]
            out[name] = self._work(name, *self.shape) / mhz
        return out

    def time_round_us(
        self,
        fn,
        index = None,
        settle_s = 1.0,
        measure_s = 1.0,
        stop = None,
    ):
        self.rounds += 1
        self.recording = []
        fn()
        calls, self.recording = self.recording, None
        work = {kind: 0.0 for kind in ("today", "cutlass")}
        for tile, m, n, k in calls:
            work["today" if tile is None else "cutlass"] += self._work(
                "today" if tile is None else tile, m, n, k
            )
        share = work["cutlass"] / max(1e-12, sum(work.values()))
        lo, hi = self.p.step_mhz["cutlass"], self.p.step_mhz["today"]
        mhz = hi - (hi - lo) * share
        return {"us": sum(work.values()) / mhz, "mhz": round(mhz), "w": 287.0 if share else 299.0}

    def note(self, tile, a, w):
        if self.recording is not None:
            self.recording.append((tile, int(a.shape[0]), int(w.shape[0]), int(w.shape[1])))
        else:
            self.launches["today" if tile is None else "cutlass"] += 1


def _ns(*shape, dtype = torch.int8):
    t = types.SimpleNamespace(shape = tuple(shape), dtype = dtype, is_cuda = True)
    t.device = types.SimpleNamespace(index = 0, type = "cuda")
    t.stride = lambda dim = None: 1
    t.contiguous = lambda: t
    return t


def _all_state():
    """Every per-device ``_CUT_*`` dict diffusion_int8_gemm keeps (also ones added later), and the probe cache."""
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)] + [
        cut._PROBED
    ]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        getattr(cut, "STEP_CHECK_ENV", "UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK"),
        cut.PAIRED_ENV,
        cut.SUSTAINED_ENV,
        cut.CUTLASS_ENV,
        cut.ROW_RACE_ENV,
        cut.LIVE_RACE_ENV,
        cut.HUGE_RACE_ENV,
        cut.FILL_TIE_ENV,
        defer.DEFER_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    saved = [(d, dict(d)) for d in _all_state()]
    paired = dict(getattr(cut, "_PAIRED_ROWS", {}))
    defer._reset_for_tests()
    yield
    defer._reset_for_tests()
    getattr(defer, "_AFTER_RENDER", []).clear()
    for d, old in saved:
        d.clear()
        d.update(old)
    if hasattr(cut, "_PAIRED_ROWS"):
        cut._PAIRED_ROWS.clear()
        cut._PAIRED_ROWS.update(paired)


class _Studio:
    """One Studio process on a modelled card: image loads, renders, the deferred queue run in order, a disk cache."""

    def __init__(
        self,
        monkeypatch,
        card: str,
        disk: dict,
        image: bool = True,
    ):
        self.mp, self.sim, self.disk, self.image = monkeypatch, _Card(POWER[card]), disk, image
        self.jobs: list = []
        self.drains: list = []
        self.rendering = False
        self.races = {"in_render": 0, "outside": 0}
        for d in _all_state():
            d.clear()
        self._patch()

    def _patch(self):
        mp, sim = self.mp, self.sim
        real_paired = cut.paired_cost_us
        real_race = cut.race

        def race(*a, **k):
            self.races["in_render" if self.rendering else "outside"] += 1
            return real_race(*a, **k)

        mp.setattr(cut, "race", race)

        def paired_cost_us(fns, base_name):
            sim.pairing = True
            try:
                return real_paired(fns, base_name)
            finally:
                sim.pairing = False

        def eligible(a, w, xs, ws, bias, out_dtype):
            sim.begin(a.shape[0], w.shape[0], w.shape[1])
            return True

        def launch(
            a,
            w,
            xs,
            ws,
            bias,
            fam,
            tile,
            out_dtype,
            epilogue = 0,
        ):
            sim.note(tile, a, w)

        def today(index, a, w, xs, ws, bias):
            sim.note(None, a, w)

        def schedule(
            index,
            units,
            logger,
            before,
            after,
            owner = None,
            drain = True,
        ):
            self.jobs.append([before, *units, after])
            self.drains.append(drain)

        tiles = tuple(sorted(_TILE_SPEED))
        to = torch.Tensor.to
        gen = torch.Generator

        def to_device(t, *a, **k):
            if a and isinstance(a[0], (torch.device, str)) and str(a[0]).startswith("cuda"):
                return t
            return to(t, *a, **k)

        def lazy(
            *size,
            generator = None,
            dtype = None,
            device = None,
            **kw,
        ):
            size = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
            return torch.zeros(*size, dtype = dtype or torch.float32)

        def lazy_randint(
            low,
            high,
            size,
            generator = None,
            dtype = None,
            device = None,
            **kw,
        ):
            return torch.zeros(size, dtype = dtype or torch.int64)

        mp.setattr(cut, "paired_cost_us", paired_cost_us)
        mp.setattr(cut, "time_us", sim.time_us)
        mp.setattr(cut, "time_sustained_us", sim.time_sustained_us)
        if hasattr(cut, "time_round_us"):
            mp.setattr(cut, "time_round_us", sim.time_round_us)
        mp.setattr(cut, "eligible", eligible)
        mp.setattr(cut, "launch", launch)
        mp.setattr(cut, "has_kernel", lambda *a, **k: True)
        mp.setattr(cut, "probed_tiles", lambda index: tiles)
        mp.setattr(cut, "_stored_tiles", lambda index, fam: tiles)
        mp.setattr(
            cut, "tiles", lambda fam: tuple((_TILE_ROWS[t], 128, 64, 0, 0, 0, 0, 0) for t in tiles)
        )
        mp.setattr(g8, "cutlass_wanted", lambda cap: True)
        mp.setattr(g8, "_cut_cache_key", lambda index: "modelled card|race key")
        mp.setattr(g8, "_cut_cache_read", lambda: json.loads(json.dumps(self.disk)))
        mp.setattr(g8, "_cut_cache_write", self._write)
        mp.setattr(g8, "_xs_dtype", lambda *a, **k: torch.float32)
        mp.setattr(g8, "_huge_race_fits", lambda *a, **k: True)
        mp.setattr(g8, "_launch_or_ref", today)
        mp.setattr(g8, "reference", lambda a, w, xs, ws, bias: sim.note(None, a, w))
        mp.setattr(defer, "allowed", lambda: self.image)
        mp.setattr(defer, "schedule", schedule)
        mp.setattr(defer, "pending", lambda index = None: bool(self.jobs))
        mp.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 9))
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        mp.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
        mp.setattr(torch.cuda, "empty_cache", lambda: None)
        mp.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (40 << 30, 48 << 30))
        mp.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
        mp.setattr(torch, "Generator", lambda device = None: gen(device = "cpu"))
        mp.setattr(torch, "randint", lazy_randint)
        mp.setattr(torch, "rand", lazy)
        mp.setattr(torch, "randn", lazy)
        mp.setattr(torch.Tensor, "to", to_device)

    def _write(self, table: dict) -> None:
        """The JSON file round trip of ``_cut_cache_write``."""
        table = json.loads(json.dumps(table))
        self.disk.clear()
        self.disk.update(table)

    def load(self, dit: str = H3I):
        """``_swap_on``'s CUTLASS part for this inventory: the family switch, the step-call reset, the plan."""
        if hasattr(cut, "set_paired_rows"):
            cut.set_paired_rows(0, type(dit, (), {})())
        g8._CUT_TRITON_ON[0] = True
        if hasattr(g8, "_step_reset"):
            g8._step_reset(0)
        self.weights, recs = {}, []
        for _label, n, k, _count, _rows in INVENTORY:
            w = types.SimpleNamespace(
                qdata = torch.empty(n, k, dtype = torch.int8),
                scale = torch.empty(n, 1, dtype = torch.bfloat16),
            )
            self.weights[(n, k)] = w
            recs.append((types.SimpleNamespace(bias = None), ("v2", None, False, w, True)))
        with defer.allow() if self.image else contextlib.nullcontext():
            g8._plan_or_defer(0, recs, True, False, None)

    def render(
        self,
        steps: int = 2,
        rows_at: int = 0,
    ) -> dict:
        """One render: every Linear called once per step through ``_run``; returns the step's launches.
        ``rows_at``: the image-row calls' row count (another resolution); 0 keeps the inventory's."""
        self.sim.launches = {"cutlass": 0, "today": 0}
        defer.render_begin()
        self.rendering = True
        try:
            self._steps(steps, rows_at)
        finally:
            self.rendering = False
            defer.render_end()
        return {k_: v // steps for k_, v in self.sim.launches.items()}

    def _steps(
        self,
        steps: int,
        rows_at: int = 0,
    ) -> None:
        for _ in range(steps):
            for _label, n, k, count, rows in INVENTORY:
                rows = rows_at if rows_at and rows >= 1024 else rows
                for _ in range(count):
                    g8._run(
                        _ns(rows, k),
                        _ns(n, k),
                        _ns(rows, dtype = torch.float32),
                        _ns(n, dtype = torch.bfloat16),
                        None,
                    )

    def idle(self):
        """The deferred queue between renders, in order (a finalizer may queue the next job)."""
        while self.jobs:
            for fn in self.jobs.pop(0):
                for _ in range(5):
                    if fn() is not False:
                        break


def _session(
    monkeypatch,
    card: str,
    disk: dict,
    renders: int = 2,
) -> tuple:
    """Load, first render, idle (deferred race + step check), then ``renders`` renders: (studio, CUTLASS calls a step)."""
    s = _Studio(monkeypatch, card, disk)
    s.load()
    first = s.render()
    s.idle()
    after = [s.render()["cutlass"] for _ in range(renders)]
    return s, first["cutlass"], after


def _small_rows_cutlass(studio: _Studio) -> int:
    """CUTLASS calls a step below 1024 rows (the 512-row race, untouched by the step check)."""
    entry = (g8._CUT_PLAN.get(0) or {}).get(
        g8._cut_key(5376, 5120, torch.float32, torch.bfloat16, False)
    ) or {}
    return 1 if entry and cut.slot(512, entry) is not None else 0


def test_droop_card_keeps_triton_on_h3_image_rows(monkeypatch):
    """Ada-style droop: the tiles win the race (alone and paired), the sustained whole step loses on them, so every
    image-row Linear goes back to Triton (origin/main: 300 of 300 on CUTLASS)."""
    disk: dict = {}
    s, first, after = _session(monkeypatch, "ada_droop", disk)
    assert first == 0  # first image: the deferred shapes run Triton
    small = _small_rows_cutlass(s)
    assert after == [small, small], after
    assert s.sim.rounds == 6  # 3 interleaved pairs, one CUTLASS and one Triton round each
    step = g8._CUT_STEP[0]
    assert step["keep"] is False and step["ratio"] > 1.04, step
    # the race itself still picked the tiles: only the step check moved them
    races = g8._CUT_RACES[0]
    assert all(r[4160]["tile"] is not None for k_, r in races.items() if 4160 in r), races


def test_the_step_check_is_idle_work_a_back_to_back_render_never_drains(monkeypatch):
    s = _Studio(monkeypatch, "ada_droop", {})
    s.load()
    s.render()
    assert s.drains == [True]
    s.idle()
    assert len(s.drains) == 2 and g8._CUT_STEP[0]["how"] == "measured"
    assert (
        s.drains[1] is False
    ), "the sustained whole-step check is drained into a back-to-back render"


def test_droop_card_without_the_check_keeps_cutlass(monkeypatch):
    """``UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK=0``: origin/main's routing, nothing timed."""
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    s, _first, after = _session(monkeypatch, "ada_droop", {})
    assert after[-1] == IMAGE_LINEARS + _small_rows_cutlass(s), after
    assert s.sim.rounds == 0


def test_stored_veto_applies_before_the_first_image(monkeypatch):
    """The next process on that card serves Triton from the first image and times nothing."""
    disk: dict = {}
    _session(monkeypatch, "ada_droop", disk)
    s = _Studio(monkeypatch, "ada_droop", disk)
    s.load()
    small = _small_rows_cutlass(s)
    assert s.render()["cutlass"] == small
    s.idle()
    assert s.render()["cutlass"] == small
    assert s.sim.rounds == 0
    assert g8._CUT_STEP[0]["how"] == "stored"


def test_upgrade_with_a_cached_race_checks_after_the_first_image(monkeypatch):
    """A card whose race verdicts were stored before this check (the tester's Ada after an update): the first image
    still runs CUTLASS (no timing on a request), the check runs once it ends, and the next render runs Triton."""
    disk: dict = {}
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    _session(monkeypatch, "ada_droop", disk)
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK")
    s = _Studio(monkeypatch, "ada_droop", disk)
    s.load()
    assert not s.jobs  # nothing queued at load
    small = _small_rows_cutlass(s)
    assert s.render()["cutlass"] == IMAGE_LINEARS + small
    assert s.sim.rounds == 0 and len(s.jobs) == 1  # queued as the first image ended
    s.idle()
    assert s.sim.rounds == 6 and g8._CUT_STEP[0]["keep"] is False
    assert s.render()["cutlass"] == small


@pytest.mark.parametrize("card", ["capped_wins", "stable"])
def test_cards_where_cutlass_wins_sustained_keep_it(monkeypatch, card):
    """The step check runs and keeps every winner: same routing as without it."""
    s, _first, after = _session(monkeypatch, card, {})
    assert s.sim.rounds == 6
    assert g8._CUT_STEP[0]["keep"] is True, g8._CUT_STEP[0]
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    off, _f, off_after = _session(monkeypatch, card, {})
    assert after == off_after and after[-1] >= IMAGE_LINEARS, (after, off_after)


def test_the_check_leaves_the_race_verdicts_alone(monkeypatch):
    """The race cache entries are the same with and without the check (only the step table is new)."""
    on: dict = {}
    off: dict = {}
    _session(monkeypatch, "ada_droop", on)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    _session(monkeypatch, "ada_droop", off)
    step_keys = [k_ for k_ in on if "|step=" in k_]
    assert len(step_keys) == 1
    assert {k_: v for k_, v in on.items() if k_ not in step_keys} == off


def test_video_loads_race_at_load_and_skip_the_check(monkeypatch):
    """Video loads do not defer (no image arm): no step check, routing as before."""
    s = _Studio(monkeypatch, "ada_droop", {}, image = False)
    s.load("MiniMaxH3VideoTransformer3DModel")
    got = s.render()
    s.idle()
    assert s.sim.rounds == 0 and not s.jobs
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    s2 = _Studio(monkeypatch, "ada_droop", {}, image = False)
    s2.load("MiniMaxH3VideoTransformer3DModel")
    assert s2.render() == got


def test_a_new_row_bucket_races_after_the_render_not_inside_it(monkeypatch):
    """A render at another resolution meets a row bucket with no verdict: it keeps the nearest slot and the bucket
    races once it ends, through the deferred queue (origin/main raced it inside the render, before the first call)."""
    disk: dict = {}
    _session(monkeypatch, "capped_wins", disk)
    s = _Studio(monkeypatch, "capped_wins", disk)
    s.load()
    s.render()
    s.idle()
    before = s.races["outside"]
    s.render(rows_at = 2100)  # a smaller image: 2112-row bucket, never raced
    assert s.races["in_render"] == 0
    assert s.jobs  # queued as the render ended
    s.idle()
    assert s.races["outside"] > before
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    assert 2112 in g8._CUT_PLAN[0][key]
    assert s.races["in_render"] == 0


def test_video_loads_keep_the_live_race_at_the_first_call(monkeypatch):
    """Video loads do not defer: a new row bucket races at its first call, as before."""
    s = _Studio(monkeypatch, "capped_wins", {}, image = False)
    s.load("MiniMaxH3VideoTransformer3DModel")
    s.render()
    assert s.races["in_render"] > 0


def test_step_verdict_median_and_margin():
    assert cut.step_verdict([(1.05, 1.0), (1.06, 1.0), (0.90, 1.0)]) == {
        "keep": False,
        "ratio": 1.05,
    }
    assert cut.step_verdict([(1.009, 1.0)] * 3)["keep"] is True  # a near tie keeps the winners
    assert cut.step_verdict([(0.95, 1.0), (0.97, 1.0)])["ratio"] == 0.96
    assert cut.step_verdict([]) == {"keep": True, "ratio": None}


def test_a_new_row_bucket_that_loses_re_records_the_graphs(monkeypatch):
    """The render captured the nearest CUTLASS slot for the new bucket; a deferred race that picks Triton still
    changes that route, so the next render re-records its graphs."""
    disk: dict = {}
    _session(monkeypatch, "capped_wins", disk)
    s = _Studio(monkeypatch, "capped_wins", disk)
    s.load()
    s.render()
    s.idle()
    refreshed: list = []
    monkeypatch.setattr(defer, "request_refresh", lambda: refreshed.append(1))

    def lose(index, a, w, xs, ws, bias):
        key = g8._cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
        b = cut.row_bucket(int(a.shape[0]))
        g8._CUT_LIVE.setdefault(index, set()).add((key, b))
        g8._CUT_PLAN[index][key][b] = None

    monkeypatch.setattr(g8, "_live_row_race", lose)
    s.render(rows_at = 2100)
    s.idle()
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    assert g8._CUT_PLAN[0][key][2112] is None
    assert refreshed


def test_a_merged_deferred_job_runs_every_finalizer(monkeypatch):
    """The step check and a live race queued under one (card, owner) merge into one job: both finalizers run, in
    queue order, so the live race's own step check is not dropped."""
    monkeypatch.setattr(defer, "_JOBS", {})
    monkeypatch.setattr(defer, "_STATUS", dict(defer._STATUS))
    monkeypatch.setattr(defer, "_STATE", dict(defer._STATE))
    calls: list = []
    defer.schedule(
        0, [lambda: 0], None, before = lambda: 0, after = lambda: calls.append("step"), owner = "t"
    )
    defer.schedule(
        0, [lambda: 0], None, before = lambda: 0, after = lambda: calls.append("live"), owner = "t"
    )
    job = defer._JOBS[(0, "t")]
    assert len(job.units) == 3  # one ``before``, both units
    job.after()
    assert calls == ["step", "live"]


def test_a_render_between_step_units_still_completes_the_check(monkeypatch):
    """A render at another already-raced resolution lands between two step units and changes what the step runs:
    the pairs taken so far are dropped, and the units left still finish a full check on the new signature."""
    disk: dict = {}
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    s0 = _Studio(monkeypatch, "ada_droop", disk)
    s0.load()
    s0.render()
    s0.idle()
    s0.render(rows_at = 2100)
    s0.idle()  # both row buckets raced and stored
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK")
    s = _Studio(monkeypatch, "ada_droop", disk)
    s.load()
    s.render()
    (job,) = s.jobs
    s.jobs.clear()
    before, first, *rest = job
    before()
    assert first() is not False
    s.render(rows_at = 2100)  # between units: the step signature moves
    for fn in rest:
        for _ in range(5):
            if fn() is not False:
                break
    step = g8._CUT_STEP.get(0)
    assert step is not None and step.get("how") == "measured", step
    assert len(step.get("us") or []) == cut._STEP_PAIRS, step


def test_another_cached_resolution_gets_its_own_step_check(monkeypatch):
    """Both resolutions' buckets come from the race cache: after the first resolution is checked, a render at the
    other one runs a new step signature, and that gets its own check instead of serving unchecked tiles."""
    disk: dict = {}
    monkeypatch.setenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK", "0")
    s0 = _Studio(monkeypatch, "ada_droop", disk)
    s0.load()
    s0.render()
    s0.idle()
    s0.render(rows_at = 2100)
    s0.idle()
    monkeypatch.delenv("UNSLOTH_DIFFUSION_INT8_CUTLASS_STEP_CHECK")
    s = _Studio(monkeypatch, "ada_droop", disk)
    s.load()
    s.render()
    s.idle()
    assert "@4160" in g8._CUT_STEP[0]["sig"]
    s.render(rows_at = 2100)
    assert s.jobs, "the new signature queued a check"
    s.idle()
    step = g8._CUT_STEP[0]
    assert "@2112" in step["sig"] and step["how"] == "measured", step


def test_a_live_unit_allocates_nothing_while_a_capture_records(monkeypatch):
    from core.inference import diffusion_cuda_graph as graphs

    @contextlib.contextmanager
    def recording(index):
        yield False

    monkeypatch.setattr(graphs, "hold_device_off_capture", recording)

    def no_alloc(*a, **k):
        raise AssertionError("allocated during a capture")

    monkeypatch.setattr(torch, "randint", no_alloc)
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    monkeypatch.setitem(g8._CUT_PLAN, 0, {key: {4160: 0}})
    assert g8._live_unit(0, key, 2112) is False


def test_low_driver_free_memory_backs_off_instead_of_requeueing_every_render(monkeypatch):
    """Low driver-free memory: the step check is retried a few times and logged once, not every render."""
    s = _Studio(monkeypatch, "ada_droop", {})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 << 20, 48 << 30))
    lines: list = []
    log = types.SimpleNamespace(
        info = lambda msg, *a: lines.append(msg % a), debug = lambda *a, **k: None
    )
    queued: list = []
    real = g8._queue_step

    def spy(index, logger, *a, **k):
        got = real(index, log, *a, **k)
        queued.append(got)
        return got

    monkeypatch.setattr(g8, "_queue_step", spy)
    s.load()
    cutlass = []
    for _ in range(6):
        cutlass.append(s.render()["cutlass"])
        s.idle()
    queue_lines = [x for x in lines if "runs after this image" in x]
    skip_lines = [x for x in lines if "not enough free memory" in x]
    assert len(queue_lines) <= 1, queue_lines
    assert len(skip_lines) <= 1, skip_lines
    assert sum(1 for q in queued if q) <= g8._STEP_LOWMEM_TRIES, queued
    assert s.sim.rounds == 0  # never timed: no verdict, the race winners stand
    assert 0 not in g8._CUT_STEP
    assert cutlass[-1] > 0 and cutlass[-1] == max(cutlass[1:])  # CUTLASS winners keep serving


def test_this_suite_imports_its_own_tree():
    import os
    here = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
    for module in (g8, cut, defer):
        assert os.path.realpath(module.__file__).startswith(here + os.sep), module.__file__


_K_A = (7168, 5376, "torch.float32", "torch.float32", False)
_K_B = (5376, 7168, "torch.float32", "torch.float32", False)
_K_C = (3072, 3072, "torch.float32", "torch.float32", False)


def _veto_disk(monkeypatch):
    disk: dict = {}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: json.loads(json.dumps(disk.get("t", {}))))
    monkeypatch.setattr(g8, "_cut_cache_write", lambda table: disk.__setitem__("t", table))
    g8._CUT_CKEY[0] = "card"
    return disk


def test_a_vetoed_workload_does_not_veto_another_workload_sharing_a_shape(monkeypatch):
    """Another model's step veto does not apply to a different workload sharing shape A."""
    _veto_disk(monkeypatch)
    mix_a = [(_K_A, 4096, 0, 150), (_K_B, 4096, 1, 50)]
    g8._step_store(0, mix_a, g8._step_sig(mix_a), {"keep": False, "ratio": 1.08})
    g8._CUT_PLAN[0] = {_K_A: {4096: 0}, _K_C: {4096: 2}}
    assert g8._step_apply(0, None) == 0
    assert g8._CUT_PLAN[0][_K_A][4096] == 0


def test_a_vetoed_workload_whose_tiles_moved_is_not_applied(monkeypatch):
    """The same shapes, but one of them races to another tile since: a different step, so no stored veto."""
    _veto_disk(monkeypatch)
    mix_a = [(_K_A, 4096, 0, 150), (_K_B, 4096, 1, 50)]
    g8._step_store(0, mix_a, g8._step_sig(mix_a), {"keep": False, "ratio": 1.08})
    g8._CUT_PLAN[0] = {_K_A: {4096: 0}, _K_B: {4096: 2}}
    assert g8._step_apply(0, None) == 0
    assert g8._CUT_PLAN[0] == {_K_A: {4096: 0}, _K_B: {4096: 2}}


def test_the_same_vetoed_workload_is_sent_back_at_load(monkeypatch):
    _veto_disk(monkeypatch)
    mix_a = [(_K_A, 4096, 0, 150), (_K_B, 4096, 1, 50)]
    g8._step_store(0, mix_a, g8._step_sig(mix_a), {"keep": False, "ratio": 1.08})
    g8._CUT_PLAN[0] = {_K_A: {4096: 0}, _K_B: {4096: 1}}
    assert g8._step_apply(0, None) == 2
    assert g8._CUT_PLAN[0] == {}


def test_a_vetoed_workload_with_a_triton_shape_is_sent_back_at_load(monkeypatch):
    """A Triton-won shape (no plan entry) still counts toward the workload match."""
    _veto_disk(monkeypatch)
    mix_a = [(_K_A, 4096, 0, 150), (_K_B, 4096, None, 50)]
    g8._step_store(0, mix_a, g8._step_sig(mix_a), {"keep": False, "ratio": 1.08})
    g8._CUT_PLAN[0] = {_K_A: {4096: 0}}
    g8._CUT_DONE[0] = {_K_A, _K_B}
    assert g8._step_apply(0, None) == 1
    assert g8._CUT_PLAN[0] == {}
    # a load that never raced shape B is another workload
    g8._CUT_PLAN[0] = {_K_A: {4096: 0}}
    g8._CUT_DONE[0] = {_K_A}
    assert g8._step_apply(0, None) == 0


def test_other_call_proportions_are_another_workload():
    """Reversed call proportions are a different workload."""
    a = [(_K_A, 4096, 0, 150), (_K_B, 4096, 1, 50)]
    b = [(_K_A, 4096, 0, 50), (_K_B, 4096, 1, 150)]
    assert g8._step_sig(a) != g8._step_sig(b)
    # one more render of the same step (counts double) is the same workload
    assert g8._step_sig(a) == g8._step_sig([(k_, r, t, c * 2) for k_, r, t, c in a])


_QWEN_TE_IDS = (27, 34, 47, 62, 82, 112, 142, 222, 47, 112)
_IMAGE_ROWS = 4096


def _prefix_render(
    studio: _Studio,
    text_rows: int,
    steps: int = 3,
) -> dict:
    studio.sim.launches = {"cutlass": 0, "today": 0}
    defer.render_begin()
    studio.rendering = True
    try:
        studio._steps(1, _IMAGE_ROWS + text_rows)
        studio._steps(steps - 1, _IMAGE_ROWS)
    finally:
        studio.rendering = False
        defer.render_end()
    return dict(studio.sim.launches)


def _decided_session(monkeypatch, render) -> tuple:
    s = _Studio(monkeypatch, "capped_wins", {})
    refreshed: list = []
    monkeypatch.setattr(defer, "request_refresh", lambda: refreshed.append(1))
    s.load()
    render(s)
    assert s.jobs, "the first image queues the deferred race"
    s.idle()
    assert g8._CUT_STEP.get(0), "and its sustained whole-step check"
    refreshed.clear()
    return s, refreshed


def test_prompt_length_changes_race_nothing_once_the_shapes_are_decided(monkeypatch):
    s, refreshed = _decided_session(monkeypatch, lambda s_: _prefix_render(s_, _QWEN_TE_IDS[0]))
    races, sig = s.races["outside"], g8._CUT_STEP[0]["sig"]
    for ids in _QWEN_TE_IDS[1:]:
        _prefix_render(s, ids)
        assert not s.jobs, f"{ids} text rows queued a race / step check"
    assert s.races == {"in_render": 0, "outside": races}
    assert not refreshed, "a later render was told to re-record its graphs"
    assert g8._CUT_STEP[0]["sig"] == sig


def test_joint_rows_moving_with_the_prompt_keep_the_step_verdict(monkeypatch):
    s, refreshed = _decided_session(monkeypatch, lambda s_: s_.render())
    races, sig = s.races["outside"], g8._CUT_STEP[0]["sig"]
    first = s.render()["cutlass"]
    for extra in (60, 120, 200, 400, 900):
        assert s.render(rows_at = 4100 + extra)["cutlass"] == first
        assert not s.jobs, f"+{extra} text rows queued a race / step check"
    assert s.races["outside"] == races and not refreshed
    assert g8._CUT_STEP[0]["sig"] == sig


def test_another_resolution_still_races_its_rows(monkeypatch):
    s, _ = _decided_session(monkeypatch, lambda s_: s_.render())
    s.render(rows_at = 4100 + cut.DECIDED_ROWS + 64)
    assert s.jobs
    s.idle()
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    assert cut.row_bucket(4100 + cut.DECIDED_ROWS + 64) in g8._CUT_PLAN[0][key]


def test_decided_rows_zero_races_every_new_bucket_as_before(monkeypatch):
    monkeypatch.setenv(cut.DECIDED_ROWS_ENV, "0")
    s, _ = _decided_session(monkeypatch, lambda s_: _prefix_render(s_, _QWEN_TE_IDS[0]))
    _prefix_render(s, 82)
    assert s.jobs


def test_slot_point_is_the_point_slot_reads():
    entries = (
        {512: 0, 4096: 1, 16384: 2},
        {512: 0, 4096: 1, 4160: 2, 16384: None},
        {512: 0, 4160: 2, 16384: 1},
        {512: 1, 2112: 0, 4160: 2},
        {4224: 0},
        {512: 0},
        {},
    )
    for entry in entries:
        for m in range(1, 20000, 37):
            p = cut.slot_point(m, entry)
            assert cut.slot(m, entry) == (entry.get(p) if p is not None else None), (m, entry)
            d = cut.decided_point(m, entry)
            if d is not None:
                assert d == p and cut.slot(d, entry) == cut.slot(m, entry), (m, entry)


def test_the_next_load_reads_back_the_buckets_a_prompt_moved(monkeypatch):
    disk: dict = {}
    s = _Studio(monkeypatch, "capped_wins", disk)
    s.load()
    _prefix_render(s, _QWEN_TE_IDS[0])
    s.idle()
    for ids in _QWEN_TE_IDS[1:]:
        _prefix_render(s, ids)
        assert not s.jobs
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    served = cut.slot(_IMAGE_ROWS, g8._CUT_PLAN[0][key])
    cached = disk["modelled card|race key"][repr(key)]
    for ids in (82, 222):
        assert cached[str(cut.row_bucket(_IMAGE_ROWS + ids))] == served
    s2 = _Studio(monkeypatch, "capped_wins", disk)
    s2.load()
    _prefix_render(s2, 222)
    s2.idle()
    assert s2.races == {"in_render": 0, "outside": 0}
    for ids in _QWEN_TE_IDS:
        _prefix_render(s2, ids)
        s2.idle()
    assert s2.races == {"in_render": 0, "outside": 0}


def test_a_step_vetoed_point_is_not_inherited_by_the_buckets_a_prompt_moved(monkeypatch):
    disk: dict = {}
    s = _Studio(monkeypatch, "ada_droop", disk)
    s.load()
    _prefix_render(s, _QWEN_TE_IDS[0])
    s.idle()
    assert g8._CUT_STEP[0]["keep"] is False
    for ids in _QWEN_TE_IDS[1:]:
        _prefix_render(s, ids)
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    cached = disk["modelled card|race key"][repr(key)]
    for ids in (82, 222):
        assert str(cut.row_bucket(_IMAGE_ROWS + ids)) not in cached, cached
    s2 = _Studio(monkeypatch, "ada_droop", disk)
    s2.load()
    plan = g8._CUT_PLAN.get(0) or {}
    for ids in (82, 222):
        assert cut.slot(cut.row_bucket(_IMAGE_ROWS + ids), plan.get(key) or {}) is None


def test_a_step_veto_published_after_inheritance_drops_the_inherited_buckets(monkeypatch):
    disk: dict = {}
    s = _Studio(monkeypatch, "capped_wins", disk)
    s.load()
    _prefix_render(s, _QWEN_TE_IDS[0])
    s.idle()
    for ids in _QWEN_TE_IDS[1:]:
        _prefix_render(s, ids)
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    cached = disk["modelled card|race key"][repr(key)]
    moved = [cut.row_bucket(_IMAGE_ROWS + ids) for ids in (82, 222)]
    assert all(str(b) in cached for b in moved)
    point = cut.slot_point(_IMAGE_ROWS + 82, g8._CUT_PLAN[0][key])
    g8._step_back(0, [(key, point)])
    cached = disk["modelled card|race key"][repr(key)]
    assert all(str(b) not in cached for b in moved), cached
    assert str(point) in cached  # the point's own verdict stays; the step veto covers it


def _inherited_disk(monkeypatch) -> tuple:
    disk: dict = {}
    s = _Studio(monkeypatch, "capped_wins", disk)
    s.load()
    _prefix_render(s, _QWEN_TE_IDS[0])
    s.idle()
    _prefix_render(s, 222)
    s.idle()
    key = g8._cut_key(28672, 5376, torch.float32, torch.bfloat16, False)
    moved = cut.row_bucket(_IMAGE_ROWS + 222)
    point = cut.slot_point(_IMAGE_ROWS + 222, g8._CUT_PLAN[0][key])
    assert point != moved and str(moved) in disk["modelled card|race key"][repr(key)]
    return disk, key, moved, point


def test_decided_rows_zero_races_the_buckets_an_earlier_load_inherited(monkeypatch):
    disk, key, moved, _point = _inherited_disk(monkeypatch)
    monkeypatch.setenv(cut.DECIDED_ROWS_ENV, "0")
    s2 = _Studio(monkeypatch, "capped_wins", disk)
    s2.load()
    _prefix_render(s2, 222)
    s2.idle()
    assert s2.races["in_render"] == 0
    assert s2.races["outside"] > 0, "the inherited buckets were read back as measured winners"
    marked = disk.get("modelled card|race key|inherited", {}).get(repr(key), {})
    assert str(moved) not in marked
    s3 = _Studio(monkeypatch, "capped_wins", disk)
    s3.load()
    _prefix_render(s3, 222)
    s3.idle()
    assert s3.races == {"in_render": 0, "outside": 0}


def test_a_step_veto_in_a_later_load_drops_the_buckets_inherited_from_its_point(monkeypatch):
    disk, key, moved, point = _inherited_disk(monkeypatch)
    s2 = _Studio(monkeypatch, "capped_wins", disk)
    s2.load()
    assert s2.races == {"in_render": 0, "outside": 0}
    assert moved in g8._CUT_PLAN[0][key]
    read_back = [moved]
    g8._step_back(0, [(key, point)])
    cached = disk["modelled card|race key"][repr(key)]
    assert all(str(b) not in cached for b in read_back), cached
    assert str(point) in cached
    plan = g8._CUT_PLAN.get(0) or {}
    assert all(cut.slot(b, plan.get(key) or {}) is None for b in read_back)


def test_a_pair_a_request_interrupts_is_dropped_and_measured_again(monkeypatch):
    """A request arriving mid pair (``cut.StepYield`` out of ``time_round_us``) makes the unit hand the card over:
    the interrupted pair is not kept, the unit is retried, and the verdict is the one an uninterrupted check reaches."""
    ref, _first, _after = _session(monkeypatch, "ada_droop", {})
    want = dict(g8._CUT_STEP[0])
    s = _Studio(monkeypatch, "ada_droop", {})
    timed = s.sim.time_round_us
    calls, stops = [], []

    def interrupted(
        fn,
        index = None,
        settle_s = 1.0,
        measure_s = 1.0,
        stop = None,
    ):
        calls.append(1)
        stops.append(stop)
        if len(calls) in (2, 5):  # the second arm of the first pair, the first arm of a later one
            raise cut.StepYield()
        return timed(fn, index, settle_s, measure_s)

    monkeypatch.setattr(cut, "time_round_us", interrupted)
    s.load()
    s.render()
    s.idle()
    step = g8._CUT_STEP[0]
    assert step["how"] == "measured", step
    assert len(step["us"]) == cut._STEP_PAIRS, step
    assert (step["keep"], step["ratio"], step["us"]) == (want["keep"], want["ratio"], want["us"])
    # 3 full pairs + the dropped ones (pair 1: one timed arm, one interrupted; pair 3: interrupted at once)
    assert len(calls) == 2 * cut._STEP_PAIRS + 3
    assert all(stop is defer.should_yield for stop in stops)


def test_a_pair_interrupted_every_time_runs_to_the_end_after_the_bound(monkeypatch):
    """A client whose idle gaps never fit a pair: after ``_STEP_YIELDS`` interrupted tries the pair ignores waiting
    renders (still honours a cancel), so the check reaches the uninterrupted verdict instead of retrying forever."""
    ref, _first, _after = _session(monkeypatch, "ada_droop", {})
    want = dict(g8._CUT_STEP[0])
    s = _Studio(monkeypatch, "ada_droop", {})
    timed = s.sim.time_round_us
    stops = []

    def interrupted(
        fn,
        index = None,
        settle_s = 1.0,
        measure_s = 1.0,
        stop = None,
    ):
        stops.append(stop)
        if stop is defer.should_yield:
            raise cut.StepYield()
        return timed(fn, index, settle_s, measure_s)

    monkeypatch.setattr(cut, "time_round_us", interrupted)
    s.load()
    s.render()
    s.idle()
    step = g8._CUT_STEP[0]
    assert step["how"] == "measured", step
    assert (step["keep"], step["ratio"], step["us"]) == (want["keep"], want["ratio"], want["us"])
    assert len(stops) == cut._STEP_PAIRS * (cut._STEP_YIELDS + 2)
    blocking = [stop for stop in stops if stop is not defer.should_yield]
    assert len(blocking) == 2 * cut._STEP_PAIRS
    defer._STATE["active"] = 1
    try:
        assert all(stop() is False for stop in blocking)
    finally:
        defer._STATE["active"] = 0
