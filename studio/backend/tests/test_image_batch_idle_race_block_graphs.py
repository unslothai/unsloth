# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The idle batch race only replays block / segment CUDA graphs a user's render recorded: on a cache miss (a graph
reset, an INT8 refresh, an evicted recording) it neither warms up nor records one, and the race skips that size."""

from __future__ import annotations

import threading
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from core.inference import diffusion_batch_idle_race as idle_race
from core.inference import diffusion_batch_race as race
from core.inference import diffusion_block_graph as bg
from core.inference import diffusion_cuda_graph as cg
from core.inference import diffusion_int8_cutlass_defer as defer


@pytest.fixture
def racing():
    token = idle_race._RACING.set(True)
    try:
        yield
    finally:
        idle_race._RACING.reset(token)


@pytest.fixture
def one_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


def _block(trapped: list):
    block = torch.nn.Identity()
    shared = bg._Shared(0, None)
    group = bg.BlockGraphSet(block, shared)
    g = bg.BlockGraph(block, block.forward, shared)
    group.graphs.append(g)
    g.owner = group
    g._record = lambda *a: trapped.append("record")
    first = g._first_sighting

    def sighting(*a):
        trapped.append("first_sighting")
        return first(*a)

    g._first_sighting = sighting
    return group, g


def _run(fn, calls = 3):
    with torch.no_grad(), FakeTensorMode():
        x = torch.empty((1, 64, 16), device = "cuda:0")
        for _ in range(calls):
            fn(x)


def test_an_idle_race_block_miss_runs_eager_and_neither_warms_nor_records(racing):
    trapped: list = []
    _, g = _block(trapped)
    before = bg.race_misses()
    _run(g)
    assert trapped == [], "no warm-up sighting, no recording"
    assert g.seen == {} and len(g.cache) == 0
    assert g.stats["eager_calls"] == 3 and g.stats["captures"] == 0
    assert bg.race_misses() == before + 3


def test_a_user_render_still_warms_and_records_a_block():
    trapped: list = []
    _, g = _block(trapped)
    before = bg.race_misses()
    _run(g, calls = 2)
    assert trapped == ["first_sighting", "record"]
    assert bg.race_misses() == before


def test_an_idle_race_replays_a_block_recording_a_user_render_made(monkeypatch):
    trapped: list = []
    _, g = _block(trapped)
    replayed: list = []

    def record(full, live):
        trapped.append("record")
        g.cache[full] = "entry"
        return "entry"

    g._record = record
    monkeypatch.setattr(g, "_replay", lambda entry, live: replayed.append(entry) or live[0])
    _run(g, calls = 2)  # the user's render: warm-up sighting, then the recording
    assert trapped == ["first_sighting", "record"]
    before = bg.race_misses()
    token = idle_race._RACING.set(True)
    try:
        _run(g)
    finally:
        idle_race._RACING.reset(token)
    assert trapped == ["first_sighting", "record"], "nothing new on the idle path"
    assert replayed == ["entry"] * 4
    assert bg.race_misses() == before


def test_an_idle_race_segment_miss_neither_traces_nor_captures(racing, one_card, monkeypatch):
    monkeypatch.setattr(bg, "_lazy_chain", lambda root: True)
    trapped: list = []
    shared = bg._Shared(0, None)
    blocks = [torch.nn.Identity(), torch.nn.Identity()]
    graphs = [bg.BlockGraph(b, b.forward, shared) for b in blocks]
    for g in graphs:
        g._record = lambda *a: trapped.append("record")
    seg = bg.SegmentGraph(graphs, shared)
    seg._capture = lambda *a: trapped.append("segment_capture")
    before = bg.race_misses()

    def forward(x):
        for g in graphs:
            x = g(x)
        return x

    _run(forward)
    assert trapped == [] and seg.seen == {} and seg.stats["segment_records"] == 0
    assert bg.race_misses() > before


def _state():
    return types.SimpleNamespace(
        cuda_graphs = (bg.BlockGraphSet(torch.nn.Identity(), bg._Shared(0, None)),)
    )


def test_a_race_render_that_missed_a_block_graph_skips_the_size_and_stores_nothing(
    monkeypatch, racing
):
    stored: list = []
    monkeypatch.setattr(race, "record", lambda *a, **k: stored.append(a) or True)
    calls: list = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        **kwargs,
    ):
        calls.append(len(prompts or [prompt]))
        if not prompts and not cg.eager_forced():
            bg._note_race_miss()  # the solo render's blocks found no recording
        return {"images": []}

    report = race.run_race(
        generate,
        _state(),
        idle = lambda: True,
        width = 1024,
        height = 1024,
        steps = 4,
        sizes = (2,),
        accuracy = False,
        persist = False,
        idle_safe = True,
    )
    verdict = report["sizes"]["2"]
    assert verdict["would_record"] and "block CUDA graph" in verdict["skipped"]
    assert verdict["persisted"] is False and stored == []
    assert calls == [1], "stopped after the solo warm-up"


def test_a_served_canvas_whose_block_graphs_were_reset_by_an_int8_refresh_never_records(
    monkeypatch, racing
):
    """The served layout stays served after the refresh render resets the graphs; the idle render must not record."""
    from core.inference import diffusion as d

    layout = ("slot", "neg", 1.0)
    idle_race.note_step(0.01, 1024, 1024, layout, warm = True)
    trapped: list = []
    group, g = _block(trapped)
    state = types.SimpleNamespace(cuda_graphs = (group,))
    backend = types.SimpleNamespace(
        _lock = threading.RLock(), _state = state, _bg_compile_running = lambda: False
    )

    def generate(**kw):
        with d.DiffusionBackend._int8_defer_render(backend):
            cg.set_bypass(state.cuda_graphs, False)
            _run(g, calls = 4)
        return {"images": []}

    g.seen["sentinel"] = None
    monkeypatch.setitem(defer._STATE, "refresh", False)
    defer.request_refresh()
    report = race.run_race(
        generate,
        state,
        idle = lambda: True,
        width = 1024,
        height = 1024,
        steps = 4,
        sizes = (2,),
        accuracy = False,
        persist = False,
        idle_safe = True,
    )
    assert trapped == [], "nothing warmed or recorded on the idle path"
    assert report["sizes"]["2"]["would_record"]


def test_a_pending_int8_refresh_keeps_the_idle_race_off(monkeypatch):
    monkeypatch.setattr(defer, "pending", lambda index = None: False)
    monkeypatch.setitem(defer._STATE, "running", False)
    monkeypatch.setitem(defer._STATE, "staged", False)
    monkeypatch.setitem(defer._STATE, "refresh", False)
    assert not idle_race._int8_defer_busy()
    monkeypatch.setitem(defer._STATE, "refresh", True)
    assert idle_race._int8_defer_busy(), "the next render re-records: it must be a user's"
    monkeypatch.setitem(defer._STATE, "refresh", False)
    monkeypatch.setitem(defer._STATE, "staged", True)
    assert idle_race._int8_defer_busy()


def test_a_compiled_load_without_set_stance_never_races_even_a_size_compiled_before(monkeypatch):
    """Without set_stance nothing refuses a recompile, and a size compiled before recompiles once its guards fail."""
    monkeypatch.setattr(race, "record", lambda *a, **k: True)
    monkeypatch.setattr(race, "stance_supported", lambda: False)
    state = types.SimpleNamespace(cuda_graphs = (), speed_optims = ("compiled",))
    canvas = race.canvas_token(1024, 1024, 1.0, 4, None)
    race._mark_compiled(state, 2, canvas)
    calls: list = []

    def generate(
        prompt = None,
        prompts = None,
        **kwargs,
    ):
        calls.append(len(prompts or [prompt]))
        return {"images": []}

    report = race.run_race(
        generate,
        state,
        idle = lambda: True,
        width = 1024,
        height = 1024,
        steps = 4,
        guidance = 1.0,
        sizes = (2,),
        accuracy = False,
        persist = False,
        idle_safe = True,
    )
    assert "set_stance" in report["sizes"]["2"]["skipped"]
    assert calls == [], "no render ran"
