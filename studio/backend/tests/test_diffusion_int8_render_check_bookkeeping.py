# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The INT8 CUTLASS render check's bookkeeping (CPU, fakes only).

A render-check veto is stored with the whole-step verdicts; ``RENDER_CHECK_ENV=0`` (which its log names) and an edit
to the render check must stop it applying. A failed load's check and a race with no winner must not stay armed. Block
graphs (layer split, pinned offload) record the denoiser's input shapes as whole-step graphs do."""

from __future__ import annotations

import time

import pytest

from core.inference import diffusion_cuda_graph as cg
from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_IDX = 7


def _cut_dicts():
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (
        defer.RENDER_CHECK_ENV,
        defer.FIRST_WAIT_ENV,
        defer.RACE_IDLE_ENV,
        defer.PER_RENDER_ENV,
        cut.STEP_CHECK_ENV,
        "UNSLOTH_DIFFUSION_INT8_CUTLASS_QUICK_RACE",
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell: only render ends race
    defer._reset_for_tests()
    for d in _cut_dicts():
        d.pop(_IDX, None)
    yield
    defer._reset_for_tests()
    for d in _cut_dicts():
        d.pop(_IDX, None)


@pytest.fixture
def disk(monkeypatch):
    store: dict = {}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: dict(store))
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: (store.clear(), store.update(t)))
    monkeypatch.setattr(defer, "request_refresh", lambda: None)
    return store


_KEY = (3072, 3072, torch.bfloat16, torch.bfloat16, False)


def _plan():
    g8._CUT_CKEY[_IDX] = "fake-card"
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}


def _vetoed_by_render_check():
    _plan()
    g8._render_verdict(_IDX, None, False, 0.60, 0.61)
    assert g8._CUT_PLAN.get(_IDX, {}) == {}
    _plan()  # the next load serves the same tiles from the race cache
    return g8._step_sig(g8._step_mix(_IDX))


def test_the_render_check_switch_turns_a_stored_render_veto_off(disk, monkeypatch):
    sig = _vetoed_by_render_check()
    assert g8._step_stored(_IDX, sig) is not None
    monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")  # what the veto's log line says keeps them
    assert g8._step_stored(_IDX, sig) is None
    assert g8._step_apply(_IDX, None) == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}
    monkeypatch.delenv(defer.RENDER_CHECK_ENV)
    assert g8._step_apply(_IDX, None) == 1 and g8._CUT_PLAN.get(_IDX, {}) == {}


def test_an_edit_to_the_render_check_drops_its_stored_vetoes(disk, monkeypatch):
    sig = _vetoed_by_render_check()
    monkeypatch.setattr(g8, "_render_digest", lambda: "edited")
    assert g8._step_stored(_IDX, sig) is None
    assert g8._step_apply(_IDX, None) == 0 and g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_the_render_digest_follows_the_render_check_code():
    names = {n for names in g8._RENDER_SOURCES.values() for n in names}
    assert {"_render_verdict", "_CHECK_MARGIN", "_CHECK_RENDERS", "_check_end"} <= names
    assert "<missing>" not in g8._code(
        defer.__file__, g8._RENDER_SOURCES["diffusion_int8_cutlass_defer"]
    )
    assert "<missing>" not in g8._code(g8.__file__, g8._RENDER_SOURCES["diffusion_int8_gemm"])


def test_a_stored_whole_step_veto_ignores_the_render_check_switch(disk, monkeypatch):
    _plan()
    mix = g8._step_mix(_IDX)
    sig = g8._step_sig(mix)
    g8._step_store(_IDX, mix, sig, {"keep": False, "ratio": 1.1, "us": [], "mhz": [], "w": []})
    monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")
    assert g8._step_stored(_IDX, sig) is not None
    assert g8._step_apply(_IDX, None) == 1


def test_a_failed_load_takes_its_render_check_with_it():
    fired: list = []
    token = defer.arm()
    try:
        failed = defer.current_owner()
        defer.schedule(0, [lambda: 1], None, before = lambda: True, after = lambda: None)
        assert defer.verify(lambda *a: fired.append("failed load"))
    finally:
        defer.disarm(token)
    defer.cancel(owner = failed)
    assert defer._CHECK["on"] is False and defer._CHECK["fn"] is None
    token = defer.arm()
    try:
        assert defer.verify(lambda *a: fired.append("next load"))
        assert len(defer._CHECK["fn"]) == 1
        defer.cancel(owner = failed)  # another load's rollback leaves this check alone
        assert defer._CHECK["on"] is True
    finally:
        defer.disarm(token)


def test_another_loads_check_is_replaced_not_joined():
    token = defer.arm()
    try:
        assert defer.verify(lambda *a: None)
    finally:
        defer.disarm(token)
    token = defer.arm()
    try:
        assert defer.verify(lambda *a: None)
        assert len(defer._CHECK["fn"]) == 1
    finally:
        defer.disarm(token)


def _finish_race(results: dict, cards = (0,)):
    """Eager races (one per card) whose single unit returns ``results[card]``; ends once every job is done."""
    for card in cards:
        defer.schedule(
            card,
            [lambda r = results[card]: r],
            None,
            before = lambda: True,
            after = lambda: None,
            owner = "a",
        )
        assert defer.eager(card, "a")
        assert defer.verify(lambda *a: None)
    defer.render_begin(key = "k")
    defer.render_end()
    deadline = time.perf_counter() + 5
    while defer.status()["state"] != "done" and time.perf_counter() < deadline:
        time.sleep(0.02)
    assert defer.status()["state"] == "done"


def test_a_race_with_no_winner_disarms_the_render_check(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    _finish_race({0: 0})
    assert defer._CHECK["on"] is False
    for _ in range(4):  # later renders leave no Triton samples behind
        defer.render_begin(key = "k")
        defer.render_end()
    assert defer._CHECK["t"] == {}


def test_a_layer_split_check_stays_when_one_card_won(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    _finish_race({0: 1, 1: 0}, cards = (0, 1))
    assert defer._CHECK["on"] is True and len(defer._CHECK["fn"]) == 2


def test_a_race_with_a_winner_keeps_the_render_check(monkeypatch):
    monkeypatch.setenv(defer.FIRST_WAIT_ENV, "0")
    _finish_race({0: 1})
    assert defer._CHECK["on"] is True


def test_block_graph_calls_record_the_denoiser_shapes():
    """Layer-split and pinned-offload INT8 denoisers run per-block graphs: a 64-token and a 512-token text window are
    other denoiser shapes, so the render check must not compare them."""
    from core.inference import diffusion_block_graph as bg

    block = torch.nn.Linear(8, 8)
    graph = bg.BlockGraph(block, block.forward, bg._Shared(None, None))

    def render(tokens):
        began = cg.seen_keys_begin()
        with torch.no_grad():  # a render: graphs run without autograd
            graph(torch.randn(1, tokens, 8))
        return cg.seen_keys_end(began)

    short, long_ = render(64), render(512)
    assert short is not None and long_ is not None and short != long_
    assert render(64) == short


class _Racy(list):
    """``_SEEN_KEYS`` whose render ends (on another thread) between a caller's check and its add."""

    def __init__(self):
        super().__init__([set()])
        self.reads = 0

    def __getitem__(self, i):
        self.reads += 1
        return set() if self.reads == 1 else None


def test_a_render_ending_on_another_thread_never_breaks_a_graph_call(monkeypatch):
    racy = _Racy()
    monkeypatch.setattr(cg, "_SEEN_KEYS", racy)
    cg.note_seen_key(("t", (1, 8)))
    assert racy.reads == 1
