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
    monkeypatch.setattr(g8, "_NOTED_PLACE", {})
    monkeypatch.setattr(g8, "_NOTED_OWNER", {})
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


def _deferred_load(placement):
    """A resident load whose INT8 swap waits for the first forward: ``install`` at the speed layer, the placement noted
    at the end of the load (no INT8 card known yet), then the swap's reset and the plan from the race cache."""
    g8.cancel_deferred_race()
    assert g8.install(None) == 0
    assert g8.note_placement(placement, None, indices = []) == 0
    g8._swap_reset(_IDX)
    g8._CUT_CKEY[_IDX] = "fake-card"
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}
    return g8._step_apply(_IDX, None)


def test_a_deferred_swap_keeps_the_placement_the_load_noted(disk):
    assert _deferred_load("group") == 0
    assert g8._CUT_PLACE[_IDX] == "group"
    g8._render_verdict(_IDX, None, False, 2.807, 2.885)
    sigs = g8._step_table(_IDX)["sigs"]
    assert [v.get("place") for v in sigs.values()] == ["group"]
    assert _deferred_load("group") == 1
    assert _deferred_load("none") == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_a_deferred_swap_never_inherits_a_previous_loads_placement(disk):
    _veto_under("streaming")
    g8.cancel_deferred_race()  # the unload before the next load notes its placement
    assert g8.install(None) == 0
    g8._swap_reset(_IDX)
    assert g8._CUT_PLACE.get(_IDX) is None


def test_note_placement_without_an_int8_plan_is_a_no_op(disk):
    assert g8.note_placement("none", None, indices = [_IDX]) == 0


def test_this_suite_imports_its_own_tree():
    here = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
    for module in (g8, cut, defer):
        assert os.path.realpath(module.__file__).startswith(here + os.sep), module.__file__


def test_a_sustained_verdict_of_another_placement_keeps_the_render_veto(disk):
    """A resident load re-runs the sustained check on the same signature; a streamed load still gets its render veto."""
    _veto_under("streaming")
    _load("none")
    mix = g8._step_mix(_IDX)
    sig = g8._step_sig(mix)
    assert g8._step_stored(_IDX, sig) is None
    g8._step_store(_IDX, mix, sig, {"keep": True, "ratio": 0.9, "us": [], "mhz": [], "w": []})
    assert _load("streaming") == 1
    assert g8._step_stored(_IDX, sig)["keep"] is False


def test_render_vetoes_of_two_placements_live_side_by_side(disk):
    _veto_under("streaming")
    _veto_under("group:streamed")
    assert _load("streaming") == 1
    assert _load("group:streamed") == 1
    assert _load("group:resident") == 0


def test_a_load_that_never_noted_its_placement_stores_no_render_veto(disk):
    _load()
    g8._render_verdict(_IDX, None, False, 2.807, 2.885)
    assert g8._CUT_PLAN.get(_IDX, {}) == {}  # this load still goes back to the Triton kernel
    assert disk == {} or not any(
        "render_s" in v for t in disk.values() for v in t.get("sigs", {}).values()
    )
    assert _load("streaming") == 0


def test_forgetting_a_card_drops_its_placement(disk):
    _load("streaming")
    g8._cut_forget_card(_IDX)
    assert g8._CUT_PLACE.get(_IDX) is None


@pytest.mark.parametrize(
    "policy, residency, expect",
    [
        ("none", None, "none"),
        ("streaming", None, "streaming"),
        ("group", "streamed", "group:streamed"),
        ("group", "resident", "group:resident"),
        (None, None, None),
    ],
)
def test_the_noted_placement_splits_group_offload_by_denoiser_residency(
    disk, monkeypatch, policy, residency, expect
):
    from core.inference import diffusion as dif

    monkeypatch.setattr(dif, "denoiser_offload", lambda pipe, p: residency)
    dif.note_int8_placement(object(), policy)
    assert g8._NOTED_PLACE == {"place": expect}


def _next_load_first_swap():
    """An unload, then the next load's first INT8 swap on the card."""
    g8.cancel_deferred_race()
    g8._swap_reset(_IDX)


def test_the_next_load_plans_vetoed_shapes_from_the_race_cache_again(disk):
    """A veto sends tiles back for its load only. The next load drops the vetoed shapes from the plan it reuses in
    process, so ``_cutlass_plan`` reads them back from the race cache (lost buckets, unseen 16384-row points,
    inherited buckets and live / huge verdicts included), as a new process would."""
    g8._CUT_PLAN[_IDX] = {_KEY: {512: 3, 4096: 5, 4224: 5, 16384: None}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._CUT_INHERITED[_IDX] = {(_KEY, 4096): {4224}}
    g8._step_back(_IDX, [(_KEY, 4096), (_KEY, 8192)])
    assert g8._CUT_PLAN[_IDX][_KEY][4224] is None
    _next_load_first_swap()
    assert _KEY not in g8._CUT_PLAN[_IDX] and _KEY not in g8._CUT_DONE[_IDX]


def test_a_pruned_vetoed_shape_is_planned_again(disk):
    g8._CUT_PLAN[_IDX] = {_KEY: {512: None, 4096: 5, 16384: None}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._step_back(_IDX, [(_KEY, 4096)])
    assert g8._CUT_PLAN[_IDX] == {}
    _next_load_first_swap()
    assert _KEY not in g8._CUT_DONE[_IDX]


def test_a_second_denoiser_on_the_card_keeps_this_loads_vetoes(disk):
    """MoE experts / an unconditional DiT on one card: the second swap must not undo the first's vetoes."""
    with defer.allow():  # one load: one defer owner
        g8._swap_reset(_IDX)
        g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
        g8._CUT_DONE[_IDX] = {_KEY}
        g8._step_back(_IDX, [(_KEY, 4096)])
        g8._swap_reset(_IDX)  # the second denoiser
    assert g8._CUT_PLAN[_IDX] == {} and _KEY in g8._CUT_DONE[_IDX]


def _swap_with_session():
    g8._swap_reset(_IDX)
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    g8._CUT_DONE[_IDX] = {_KEY}
    g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}


def test_note_placement_reaches_only_this_loads_image_cards(disk):
    _veto_under("streaming")
    with defer.allow():  # an earlier load ran a step session on the card
        _swap_with_session()
        g8._CUT_STEP_SESSION[_IDX] = True
    with defer.allow():  # the next load: a card no swap of it touched is left alone
        assert g8.note_placement("streaming") == 0
        assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}
        _swap_with_session()
        assert g8.note_placement("streaming") == 0  # swapped, but no image step session on it
        g8._CUT_STEP_SESSION[_IDX] = True
        g8._swap_reset(_IDX)  # a second denoiser's swap keeps the card's step session
        g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}
        assert g8.note_placement("streaming") == 1
    assert g8._CUT_PLAN.get(_IDX, {}) == {}


def test_a_failed_loads_card_is_a_new_load_for_the_next_swap(disk):
    """A failed or cancelled load cleans up under its own owner (no unload): the next load, image or video, still
    re-plans the shapes it vetoed and never re-checks its card."""
    with defer.allow():
        _swap_with_session()
        g8._CUT_STEP_SESSION[_IDX] = True
        g8._step_back(_IDX, [(_KEY, 4096)])
        g8.cancel_deferred_race(owner = defer.current_owner())
    assert g8.note_placement("streaming") == 0  # unarmed: no card
    g8._swap_reset(_IDX)  # a video load: no defer owner
    assert _KEY not in g8._CUT_DONE[_IDX] and _IDX not in g8._CUT_STEP_SESSION


def test_an_unload_forgets_the_noted_placement(disk):
    g8.note_placement("streaming", None, indices = [])
    g8.cancel_deferred_race()
    assert g8._NOTED_PLACE == {}


def test_forgetting_a_card_drops_its_load_markers(disk):
    with defer.allow():
        g8._swap_reset(_IDX)
        g8._CUT_STEP_SESSION[_IDX] = True
    g8._cut_forget_card(_IDX)
    assert _IDX not in g8._CUT_LOAD_OWNER and _IDX not in g8._CUT_STEP_SESSION


def test_an_empty_placement_is_no_placement(disk):
    g8.note_placement("  ", None, indices = [])
    assert g8._NOTED_PLACE == {"place": None}


def test_a_policy_less_load_never_names_a_residency(disk):
    from core.inference import diffusion as dif
    dif.note_int8_placement(object(), None, residency = "stream")
    assert g8._NOTED_PLACE == {"place": None}


@pytest.mark.parametrize(
    "policy, residency, expect",
    [
        ("streaming", "dit_resident", "streaming:dit_resident"),
        ("streaming", "stream", "streaming:stream"),
        ("none", None, "none"),
    ],
)
def test_a_loader_with_its_own_streamer_names_its_residency(disk, policy, residency, expect):
    from core.inference import diffusion as dif
    dif.note_int8_placement(object(), policy, residency = residency)
    assert g8._NOTED_PLACE == {"place": expect}


def test_streaming_reads_the_denoiser_residency_as_group_offload_does(disk, monkeypatch):
    from core.inference import diffusion as dif

    seen = []
    monkeypatch.setattr(dif, "denoiser_offload", lambda pipe, p: seen.append(p) or "resident")
    dif.note_int8_placement(object(), "streaming")
    assert g8._NOTED_PLACE == {"place": "streaming:resident"} and seen == [dif.OFFLOAD_GROUP]


def test_a_layer_split_load_is_its_own_placement(disk, monkeypatch):
    """A layer-split load runs per-block graphs and copies activations across cards every step, and its render check
    stores one verdict per card: that veto is no verdict on a later single-card resident load ("none") of the card."""
    from core.inference import diffusion as dif
    from core.inference import diffusion_layer_split as ls

    class _Pipe:
        transformer = object()

    pipe = _Pipe()
    monkeypatch.setattr(ls, "is_layer_split", lambda m: m is pipe.transformer)
    dif.note_int8_placement(pipe, "none")
    assert g8._NOTED_PLACE == {"place": "none:layer_split"}
    dif.note_int8_placement(object(), "none")
    assert g8._NOTED_PLACE == {"place": "none"}


def test_a_layer_split_veto_does_not_reach_a_single_card_resident_load(disk):
    _veto_under("none:layer_split")
    assert _load("none") == 0
    assert g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_a_cancelled_load_forgets_the_placement_it_noted(disk):
    """note_int8_placement runs before the load's cancel check: a cancelled or failed load cleans up under its own
    owner (no unload), so the placement it noted must not reach the next swap (a video load, unarmed)."""
    _veto_under("streaming")
    with defer.allow():
        g8.note_placement("streaming", None, indices = [])
        g8.cancel_deferred_race(owner = defer.current_owner())
    assert g8._NOTED_PLACE == {}
    _load()
    g8._swap_reset(_IDX)  # the next swap, no defer owner
    g8._CUT_PLAN[_IDX] = {_KEY: {4096: 5}}
    g8._CUT_MIX[_IDX] = {_KEY: [10, 4096]}
    assert g8._CUT_PLACE.get(_IDX) is None
    assert g8._step_apply(_IDX, None) == 0 and g8._CUT_PLAN[_IDX] == {_KEY: {4096: 5}}


def test_another_owners_cancel_keeps_the_noted_placement(disk):
    with defer.allow():
        g8.note_placement("streaming", None, indices = [])
        with defer.allow():  # a nested arm (another owner) failing
            g8.cancel_deferred_race(owner = defer.current_owner())
        assert g8._NOTED_PLACE == {"place": "streaming"}


def test_a_failed_h3_load_forgets_the_placement_it_noted(disk, monkeypatch):
    """The H3 image load returns before the generic load's rollback: a failure anywhere before it publishes (here
    while building the pipeline, after an earlier step of this load noted a placement) drops what this load noted."""
    from types import SimpleNamespace

    from core.inference import diffusion as dif
    from core.inference import diffusion_minimax_h3_image as h3i

    def _boom(*a, **k):
        raise RuntimeError("load failed")

    monkeypatch.setattr(h3i, "load_minimax_h3_image_pipeline", _boom)
    fake = SimpleNamespace(
        _h3_image_dit_source_hook = lambda token: None,
        _h3_image_te_source_hook = lambda token: None,
        _raise_if_load_cancelled = lambda token: None,
    )
    kwargs = dict(
        repo_id = "r",
        display_repo_id = None,
        base = "r",
        fetch_base = "r",
        fam = SimpleNamespace(name = "h3"),
        target = SimpleNamespace(dtype = None, device = "cpu"),
        hf_token = None,
        local_files_only = True,
        transformer_quant = None,
        text_encoder_quant = None,
        load_token = 1,
    )
    with defer.allow():
        g8.note_placement("streaming", None, indices = [])
        with pytest.raises(RuntimeError, match = "load failed"):
            dif.DiffusionBackend._load_h3_image_locked(fake, **kwargs)
        assert g8._NOTED_PLACE == {} and g8._NOTED_OWNER == {}
