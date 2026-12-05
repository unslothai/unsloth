# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The GRPO packed (no-grad) old / ref logprob forward packs a batch larger than one padded mini-batch's token
budget in several bins (the gradient pass's grpo_packing_bins), instead of falling back to the padded loop.
Runs the real block via test_grpo_packed_raw_logits_nograd."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_grpo_packed_raw_logits_nograd as harness  # noqa: E402


def _mirror_packing_bins(lengths, cap):
    # unsloth_zoo.rl_replacements.grpo_packing_bins (zoo #2880), for an environment without it.
    limit = int(cap)
    bins, lo, total = [], 0, 0
    for i, n in enumerate(lengths):
        n = int(n)
        if n > limit:
            return None
        if total + n > limit and i > lo:
            bins.append((lo, i))
            lo, total = i, 0
        total += n
    if lo < len(lengths):
        bins.append((lo, len(lengths)))
    return bins


def _mirror_multirow_counts(completion_counts, bins):
    if bins is None or len(bins) <= 1:
        return completion_counts
    counts = [0] * len(completion_counts)
    for lo, hi in bins:
        if hi - lo >= 2:
            counts[lo:hi] = completion_counts[lo:hi]
    return counts


@pytest.fixture(autouse = True)
def _packing_bins(monkeypatch):
    try:
        from unsloth_zoo.rl_replacements import (  # noqa: F401
            grpo_packing_bins,
            grpo_packing_multirow_counts,
        )
    except Exception:
        package = types.ModuleType("unsloth_zoo")
        module = types.ModuleType("unsloth_zoo.rl_replacements")
        module.grpo_packing_bins = _mirror_packing_bins
        module.grpo_packing_multirow_counts = _mirror_multirow_counts
        package.rl_replacements = module
        monkeypatch.setitem(sys.modules, "unsloth_zoo", package)
        monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", module)


def _three_rows():
    pad = harness.PAD_ID
    return torch.tensor(
        [
            [pad, pad, 3, 5, 7, 9, 11, 13],
            [pad, 2, 4, 6, 8, 10, 12, 14],
            [pad, pad, pad, 1, 15, 16, 3, 4],
        ]
    )


def _expected(model, input_ids, max_left_pad):
    mask = harness._completion_mask_of(
        input_ids[:, -(harness.KEEP + max_left_pad) :],
        harness._left_pad_of(input_ids, harness.KEEP, harness.PAD_ID),
        max_left_pad,
        harness.PAD_ID,
    ).float()
    return harness._reference_logprobs(model, input_ids, max_left_pad) * mask, mask


@pytest.mark.parametrize("hidden_states", [False, True])
def test_split_batch_packs_in_bins(hidden_states):
    # The autotuner split the 2-row batch into 1-row forwards: 13 real tokens > the 8-token budget. Packing is
    # already trusted (a one-row bin cannot verify cross-row isolation, as on the gradient side).
    model = harness._Model(hidden_states = hidden_states)
    model._unsloth_seq_packing_nograd_ok = True
    model._unsloth_seq_packing_nograd_verified_T = 64
    model._unsloth_seq_packing_nograd_verified_seg = 64
    ns, model, input_ids, max_left_pad = harness._run_packed_block(model = model, batch_size = 1)
    packed = [call for call in model.calls if call.packed]
    assert [call.shape for call in packed] == [(1, 6), (1, 7)]
    assert ns["_pk_bins"] == [(0, 1), (1, 2)]
    assert ns["_pk_T"] == 7  # the longest bin, not the whole batch
    assert ns["_pk_use"] is True
    expected, mask = _expected(model, input_ids, max_left_pad)
    assert torch.allclose(ns["_pk_result"].float() * mask, expected, atol = 1e-5)


def test_bins_keep_row_order_and_match_per_row(monkeypatch):
    monkeypatch.setattr(harness, "_batch", _three_rows)
    model = harness._Model(hidden_states = False)
    # 16-token budget: rows 0 + 1 (6 + 7) share a bin, row 2 (5) starts the next one.
    ns, model, input_ids, max_left_pad = harness._run_packed_block(
        model = model, batch_size = 2, total_rows = 3
    )
    assert ns["_pk_bins"] == [(0, 2), (2, 3)]
    assert [call.shape for call in model.calls if call.packed] == [(1, 13), (1, 5)]
    assert ns["_pk_use"] is True
    expected, mask = _expected(model, input_ids, max_left_pad)
    assert torch.allclose(ns["_pk_result"].float() * mask, expected, atol = 1e-5)


def test_one_bin_is_one_forward_as_before():
    model = harness._Model(hidden_states = False)
    ns, model, input_ids, max_left_pad = harness._run_packed_block(model = model)
    assert ns["_pk_bins"] == [(0, 2)]
    assert [call.shape for call in model.calls if call.packed] == [(1, 13)]
    expected, mask = _expected(model, input_ids, max_left_pad)
    assert torch.allclose(ns["_pk_result"].float() * mask, expected, atol = 1e-5)


def test_one_row_bins_do_not_verify_untrusted_packing():
    # Untrusted packing needs a bin with two scored rows to prove isolation; one-row bins keep the padded loop.
    model = harness._Model(hidden_states = False)
    ns, model, *_ = harness._run_packed_block(model = model, batch_size = 1)
    assert ns["_pk_bins"] == [(0, 1), (1, 2)]
    assert ns["_pk_use"] is False
    assert not any(call.packed for call in model.calls)


def test_row_longer_than_the_budget_uses_the_padded_loop():
    # One row alone (7 tokens) exceeds a 6-token budget: no bin plan, no packed forward.
    model = harness._Model(hidden_states = False)
    ns, model, *_ = harness._run_packed_block(model = model, batch_size = 1, seq_len = 6)
    assert ns["_pk_bins"] is None
    assert ns["_pk_use"] is False
    assert not any(call.packed for call in model.calls)


def test_without_the_zoo_planner_a_split_batch_stays_padded(monkeypatch):
    # An unsloth_zoo without grpo_packing_bins keeps the old single-bin rule.
    module = types.ModuleType("unsloth_zoo.rl_replacements")
    package = types.ModuleType("unsloth_zoo")
    package.rl_replacements = module
    monkeypatch.setitem(sys.modules, "unsloth_zoo", package)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", module)
    model = harness._Model(hidden_states = False)
    ns, model, *_ = harness._run_packed_block(model = model, batch_size = 1)
    assert ns["_pk_bins"] is None
    assert not any(call.packed for call in model.calls)
