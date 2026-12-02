# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The race's "exact" label (b_exact, which admits seeded joins) means every row of both batch orderings it renders
equals that request's ordinary solo render, by request identity. Row 0 alone, or a solo on the eager arm's own path,
lets a slot-dependent error or one shared by eager solo and eager batch through."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from core.inference import diffusion_batch_race as race

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_batch_infra import _Image  # noqa: E402


def _stub(
    *,
    bad_slot = None,
    eager_shift = 0,
    solo_drift = False,
):
    """A denoiser stub: each image derives from its (prompt, seed). ``bad_slot`` corrupts only that batch slot;
    ``eager_shift`` moves every eager render (solo and batch) by one level; ``solo_drift`` makes the ordinary solo
    nondeterministic. Batched calls cost less per row, so the batched arm wins the speed race."""
    from core.inference import diffusion_cuda_graph as cg

    clock = {"t": 0.0, "solo": 0}
    calls = []

    def generate(
        prompt = None,
        prompts = None,
        seeds = None,
        seed = None,
        batch_size = 1,
        **kw,
    ):
        rows = list(prompts) if prompts else [prompt]
        row_seeds = list(seeds) if seeds else [seed]
        calls.append(len(rows))
        clock["t"] += 1.0 + 0.4 * (len(rows) - 1)
        eager = cg.eager_forced()
        images = []
        for slot, (p, s) in enumerate(zip(rows, row_seeds)):
            value = hash((p, s)) % 200
            if len(rows) > 1 and slot == bad_slot:
                value += 1
            if eager:
                value += eager_shift
            if len(rows) == 1 and solo_drift:
                clock["solo"] += 1
                value += clock["solo"] % 3
            images.append(_Image(value))
        return {"images": images}

    return generate, clock, calls


def _race(
    generate,
    clock,
    *,
    handles = (),
    size = 4,
    repeats = 3,
):
    return race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = handles),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (size,),
        repeats = repeats,
        clock = lambda: clock["t"],
        persist = False,
    )["sizes"][str(size)]


def test_a_clean_batch_keeps_the_exact_label_with_no_extra_render():
    generate, clock, calls = _stub()
    verdict = _race(generate, clock)
    assert verdict["promoted"] is True and verdict["neighbour_exact"] is True
    assert verdict["b_exact"] is True and verdict["rows_exact"] is True
    assert verdict["rows_differ"] == [] and verdict["solo_stable"] is True
    assert race.seeded_join_ok(verdict) is True
    # Warm-ups (1 solo + 1 batch), 3 x (4 solos + 1 batch), then the neighbour check's 5 batches + 1 solo: unchanged.
    assert calls.count(1) == 1 + 3 * 4 + 1 and len(calls) - calls.count(1) == 1 + 3 + 5


@pytest.mark.parametrize("bad_slot", [1, 2, 3])
def test_a_denoiser_that_corrupts_one_slot_loses_the_exact_label(bad_slot):
    """Row 0 is clean in the original order, and in the rotated order the target sits last on both sides of the
    neighbour check: only a row-by-row comparison with the solo renders sees the slot."""
    generate, clock, _ = _stub(bad_slot = bad_slot)
    verdict = _race(generate, clock)
    assert verdict["promoted"] is True
    assert verdict["b_exact"] is False and verdict["rows_exact"] is False
    assert race.seeded_join_ok(verdict) is False
    differ = verdict["rows_differ"]
    assert {"order": "original", "slot": bad_slot, "request": bad_slot} in differ
    assert {"order": "rotated", "slot": bad_slot, "request": (bad_slot + 1) % 4} in differ
    assert len(differ) == 2


def test_an_eager_error_the_eager_solo_shares_loses_the_exact_label():
    """When the eager arm wins, the old replay check renders the solo eager too: an error on the eager path shows
    in both and cancels. The ordinary solo (what a user's single request renders) does not share it."""
    from core.inference import diffusion_cuda_graph as cg

    handle = types.SimpleNamespace(set_bypass = lambda on: None, drop_batched = lambda size: 0)
    generate, clock, _ = _stub(eager_shift = 1)

    def graphed_loses(**kw):
        if len(kw.get("prompts") or [None]) > 1 and not cg.eager_forced():
            clock["t"] += 2.0
        return generate(**kw)

    verdict = _race(graphed_loses, clock, handles = (handle,))
    assert verdict["arm"] == "batched_eager" and verdict["replay_exact"] is True
    assert verdict["b_exact"] is False and verdict["rows_exact"] is False
    assert len(verdict["rows_differ"]) == 8
    assert race.seeded_join_ok(verdict) is False


def test_an_unstable_solo_is_recorded_and_earns_no_exact_label():
    generate, clock, _ = _stub(solo_drift = True)
    verdict = _race(generate, clock)
    assert verdict["solo_stable"] is False and verdict["b_exact"] is False
    assert race.seeded_join_ok(verdict) is False


def test_a_verdict_from_before_the_every_row_check_is_not_exact():
    old = {"promoted": True, "neighbour_exact": True, "replay_exact": True, "b_exact": True}
    assert race.seeded_join_ok(old) is False
    assert race.seeded_join_ok(dict(old, rows_exact = True)) is True
    assert race.seeded_join_ok(dict(old, rows_exact = True, b_exact = False)) is False


def test_no_accuracy_check_hashes_nothing(monkeypatch):
    monkeypatch.setattr(
        race, "_digest", lambda image: pytest.fail("hashed with accuracy off"), raising = False
    )
    generate, clock, _ = _stub()
    verdict = race.run_race(
        generate,
        types.SimpleNamespace(cuda_graphs = ()),
        idle = lambda: True,
        width = 512,
        height = 512,
        sizes = (2,),
        repeats = 3,
        accuracy = False,
        clock = lambda: clock["t"],
        persist = False,
    )["sizes"]["2"]
    assert "rows_exact" not in verdict and not race.seeded_join_ok(verdict)
