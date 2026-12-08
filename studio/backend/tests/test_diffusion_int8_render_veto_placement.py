# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A render check times whole renders, so its verdict belongs to the placement it ran under: a veto measured while
the denoiser streamed (block-streamed CUDA graphs, encoder groups paged in per prompt) must not send a resident
load of the same tiles back to the Triton kernel, and the reverse."""

from __future__ import annotations

import os

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_IDX = 6
_KEY = (3072, 3072, torch.bfloat16, torch.bfloat16, False)


def _cut_dicts():
    return [v for k, v in vars(g8).items() if k.startswith("_CUT_") and isinstance(v, dict)]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for env in (defer.RENDER_CHECK_ENV, cut.STEP_CHECK_ENV):
        monkeypatch.delenv(env, raising = False)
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


def _load(placement = None):
    """A load serving the raced tile from the race cache; ``placement`` noted at its end, as diffusion.py does."""
    g8._step_reset(_IDX)
    g8._CUT_CKEY[_IDX] = "fake-card"
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}
    if placement is not None:
        return g8.note_placement(placement, None, indices = [_IDX])
    return None


def _veto_under(placement):
    _load(placement)
    g8._render_verdict(_IDX, None, False, 2.807, 2.885)
    assert g8._CUT_PLAN.get(_IDX, {}) == {}


def test_a_streamed_render_veto_does_not_reach_a_resident_load(disk):
    _veto_under("streaming")
    assert _load("none") == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}
    assert (
        g8._step_apply(_IDX, None) == 0
    )  # the deferred race's finalizer re-applies nothing either
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_a_resident_render_veto_does_not_reach_a_streamed_load(disk):
    _veto_under("none")
    assert _load("streaming") == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_the_same_placement_gets_its_render_veto_before_the_first_image(disk):
    _veto_under("streaming")
    assert _load("streaming") == 1
    assert g8._CUT_PLAN.get(_IDX, {}) == {}


def test_a_render_veto_waits_for_the_placement_at_install(disk):
    """At install the placement is not decided yet: a render veto is not applied until the load notes it."""
    _veto_under("streaming")
    _load()
    assert g8._step_apply(_IDX, None) == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}
    assert g8.note_placement("streaming", None, indices = [_IDX]) == 1
    assert g8._CUT_PLAN.get(_IDX, {}) == {}


def test_a_stored_render_check_lookup_follows_the_placement(disk):
    _veto_under("streaming")
    _load("none")
    sig = g8._step_sig(g8._step_mix(_IDX))
    assert g8._step_stored(_IDX, sig) is None
    _load("streaming")
    _load("streaming")  # the veto went back; serve the tile again to read the stored verdict
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    assert g8._step_stored(_IDX, sig) is not None


def test_a_sustained_whole_step_veto_still_applies_to_every_placement(disk):
    """The sustained step check times the GEMMs alone, not the render: its veto is placement free."""
    _load()
    mix = g8._step_mix(_IDX)
    g8._step_store(
        _IDX, mix, g8._step_sig(mix), {"keep": False, "ratio": 1.1, "us": [], "mhz": [], "w": []}
    )
    assert _load("none") == 1
    assert g8._CUT_PLAN.get(_IDX, {}) == {}


def test_a_new_load_forgets_the_previous_placement(disk):
    _load("streaming")
    g8._step_reset(_IDX)
    assert g8._CUT_PLACE.get(_IDX) is None


def test_the_render_check_switch_still_drops_render_vetoes(disk, monkeypatch):
    _veto_under("streaming")
    monkeypatch.setenv(defer.RENDER_CHECK_ENV, "0")
    assert _load("streaming") == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_note_placement_without_an_int8_plan_is_a_no_op(disk):
    assert g8.note_placement("none", None, indices = [_IDX]) == 0


def test_this_suite_imports_its_own_tree():
    here = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
    for module in (g8, cut, defer):
        assert os.path.realpath(module.__file__).startswith(here + os.sep), module.__file__
