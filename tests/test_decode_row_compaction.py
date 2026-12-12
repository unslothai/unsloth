# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Finished rows leave the graphed decode batch (UNSLOTH_DECODE_COMPACT_ROWS), checked on the host through
test_generic_decode_graphs' stand-in graphs: tokens equal eager and uncompacted decoding, greedy and sampled."""

import contextlib
import os
import sys

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._decode_row_compaction as R
import unsloth.models._generic_decode_graphs as GG
from unsloth.models import vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import _ids, host, llama  # noqa: E402,F401

ROWS = 32
NEW = 24


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(R.__file__).startswith(here)


def _fresh(model):
    model.__dict__.pop(GG._ATTR, None)


def _kwargs(ids, mask, eos, sample, **extra):
    return dict(
        input_ids = ids,
        attention_mask = mask,
        max_new_tokens = NEW,
        do_sample = sample,
        temperature = 1.5,
        top_k = 0,
        repetition_penalty = 1.3,
        cache_implementation = "static",
        pad_token_id = 0,
        eos_token_id = eos,
        disable_compile = True,
        **extra,
    )


def _run(model, kwargs, graphs, compact):
    """eager (no scope), graphs without compaction, or graphs with compaction."""
    if not graphs:
        scope = contextlib.nullcontext()
    else:
        scope = vision._GraphDecodeSteps(model, kwargs if compact else None)
    torch.manual_seed(7)
    with torch.inference_mode(), scope:
        out = model.generate(**kwargs)
    return out, getattr(scope, "rows", None)


def _spread_eos(model, ids, mask, sample):
    """EOS ids that stop the rows at many different steps."""
    _fresh(model)
    probe, _ = _run(model, _kwargs(ids, mask, None, sample), False, False)
    probe = probe[:, ids.shape[1] :]
    eos = sorted({int(probe[r, 2 + (r * 5) % (NEW - 4)]) for r in range(0, ROWS, 2)})
    hits = torch.isin(probe, torch.tensor(eos))
    first = torch.where(hits.any(1), hits.float().argmax(1), torch.full((ROWS,), NEW))
    return eos, first


@pytest.mark.parametrize("sample", [False, True])
def test_compacted_rollout_matches_eager_and_uncompacted(host, llama, sample, monkeypatch):
    monkeypatch.delenv("UNSLOTH_DECODE_COMPACT_ROWS", raising = False)
    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, first = _spread_eos(llama, ids, mask, sample)
    # The rows stop at many steps, and enough of them early that the batch drops a bucket or more.
    assert len(set(first.tolist())) > 2 and int((first < NEW - 4).sum()) >= 9, first
    kwargs = _kwargs(ids, mask, eos, sample)
    _fresh(llama)
    eager, _ = _run(llama, kwargs, False, False)
    _fresh(llama)
    plain, plain_rows = _run(llama, kwargs, True, False)
    _fresh(llama)
    before = R.STATS["compactions"]
    compact, rows = _run(llama, kwargs, True, True)
    assert plain_rows is None
    assert torch.equal(eager, plain)
    assert torch.equal(eager, compact)
    assert rows.refusal is None and rows.compactions >= 1
    assert R.STATS["compactions"] - before == rows.compactions
    # Each compact batch size is a graph of its own, and the graphs replay.
    stats = GG.stats(llama)
    assert stats["captures"] >= 1 + rows.compactions and stats["replays"] >= 1, stats
    assert stats["refusals"] == {} or set(stats["refusals"]) <= {"kv cache grows"}, stats
    # The call is over: the compactor holds none of its tensors (no cycle keeps the cache alive).
    assert rows.cache is None and rows.done is None


def test_finished_call_is_freed_without_a_gc_pass(host, llama):
    import gc
    import weakref

    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, _ = _spread_eos(llama, ids, mask, False)
    kwargs = _kwargs(ids, mask, eos, False)
    _fresh(llama)
    gc.disable()
    try:
        scope = vision._GraphDecodeSteps(llama, kwargs)
        torch.manual_seed(7)
        with torch.inference_mode(), scope:
            llama.generate(**kwargs)
        assert scope.rows.compactions >= 1
        ref = weakref.ref(scope.rows)
        del scope
        assert ref() is None
    finally:
        gc.enable()


def test_kill_switch_keeps_every_row(host, llama, monkeypatch):
    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, _ = _spread_eos(llama, ids, mask, False)
    kwargs = _kwargs(ids, mask, eos, False)
    _fresh(llama)
    on, rows_on = _run(llama, kwargs, True, True)
    monkeypatch.setenv("UNSLOTH_DECODE_COMPACT_ROWS", "0")
    _fresh(llama)
    off, rows_off = _run(llama, kwargs, True, True)
    assert torch.equal(on, off)
    assert rows_on.compactions >= 1
    assert rows_off.compactions == 0 and rows_off.refusal == "disabled"


@pytest.mark.parametrize(
    "extra, reason",
    [
        ({"output_scores": True, "return_dict_in_generate": True}, "output_scores"),
        ({"return_dict_in_generate": True}, "return_dict_in_generate"),
    ],
)
def test_calls_that_see_the_rows_are_refused(host, llama, extra, reason):
    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, _ = _spread_eos(llama, ids, mask, False)
    kwargs = _kwargs(ids, mask, eos, False, **extra)
    _fresh(llama)
    out, rows = _run(llama, kwargs, True, True)
    assert rows.compactions == 0 and rows.refusal == reason


def test_unpadded_finished_rows_are_refused(host, llama):
    """No EOS criterion: transformers keeps sampling finished rows, so they must stay in the batch."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOn(StoppingCriteria):
        def __init__(self, token):
            self.token = token

        def __call__(self, input_ids, scores, **kwargs):
            return input_ids[:, -1] == self.token

    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, _ = _spread_eos(llama, ids, mask, False)
    kwargs = _kwargs(
        ids, mask, None, False, stopping_criteria = StoppingCriteriaList([StopOn(eos[0])])
    )
    _fresh(llama)
    eager, _ = _run(llama, kwargs, False, False)
    _fresh(llama)
    out, rows = _run(llama, kwargs, True, True)
    assert rows.refusal == "finished rows not padded" and rows.compactions == 0
    assert torch.equal(eager, out)


def test_small_batch_is_left_alone(host, llama):
    ids, mask = _ids(llama, R.MIN_ROWS - 1, pad = 2)
    kwargs = _kwargs(ids, mask, [5, 6, 7], False)
    _fresh(llama)
    out, rows = _run(llama, kwargs, True, True)
    assert rows.compactions == 0


def test_second_call_replays_kept_graphs(host, llama):
    ids, mask = _ids(llama, ROWS, pad = 2)
    eos, _ = _spread_eos(llama, ids, mask, False)
    kwargs = _kwargs(ids, mask, eos, False)
    _fresh(llama)
    eager, _ = _run(llama, kwargs, False, False)
    _fresh(llama)
    captures, replays = [], []
    for _ in range(2):
        scope = vision._GraphDecodeSteps(llama, kwargs)
        torch.manual_seed(7)
        with torch.inference_mode(), scope:
            out = llama.generate(**kwargs)
            scope.keep = True
        assert torch.equal(eager, out)
        assert scope.rows.compactions >= 1
        # The cache was allocated in inference mode (views carry no base): its full rows still come back.
        assert scope.rows.restorable
        stats = GG.stats(llama)
        captures.append(stats["captures"])
        replays.append(stats["replays"])
        assert "cache moved" not in stats["refusals"], stats
    # The second call replays the kept graphs of every batch size, the compact ones included.
    assert captures[1] == captures[0], captures
    assert replays[1] > replays[0], replays
    assert GG.kept_cache(llama) is not None


def test_bucket_is_a_multiple_of_eight():
    assert [R.bucket(n) for n in (1, 8, 9, 16, 17, 63, 64)] == [8, 8, 16, 16, 24, 64, 64]
