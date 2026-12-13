# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_grpo_packed_nograd_multibin as multibin  # noqa: E402
import test_grpo_packed_raw_logits_nograd as harness  # noqa: E402


def _nonzero_static(mask, count):
    return torch.nonzero_static(mask, size = int(count))


def _nonzero_dynamic(mask, count):
    return mask.nonzero(as_tuple = False)


def _zoo(monkeypatch, nonzero):
    module = types.ModuleType("unsloth_zoo.rl_replacements")
    module.grpo_packing_bins = multibin._mirror_packing_bins
    module.grpo_packing_multirow_counts = multibin._mirror_multirow_counts
    if nonzero is not None:
        module.grpo_nonzero_static = nonzero
    package = types.ModuleType("unsloth_zoo")
    package.rl_replacements = module
    monkeypatch.setitem(sys.modules, "unsloth_zoo", package)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", module)


class _Census(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.bool_index = 0
        self.dynamic_nonzero = 0
        self.static_nonzero = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = kwargs or {}
        name = func.overloadpacket.__name__
        if name == "nonzero":
            self.dynamic_nonzero += 1
        elif name == "nonzero_static":
            self.static_nonzero += 1
        elif name in ("index", "masked_select") and any(
            isinstance(t, torch.Tensor) and t.dtype == torch.bool
            for a in args
            for t in (a if isinstance(a, (list, tuple)) else (a,))
        ):
            self.bool_index += 1
        return func(*args, **kwargs)


def _rows(kind):
    pad = harness.PAD_ID
    if kind == "two":
        return harness._batch()
    if kind == "three":
        return multibin._three_rows()
    # A prompt-only row and a row with one real token next to normal rows.
    return torch.tensor(
        [
            [pad, pad, 3, 5, 7, 9, 11, 13],
            [pad, pad, pad, pad, pad, pad, pad, 6],
            [pad, 2, 4, 6, 8, 10, 12, 14],
            [pad, pad, pad, 1, 15, 16, 3, 4],
        ]
    )


def _run(monkeypatch, nonzero, kind, batch_size, hidden_states, trusted):
    _zoo(monkeypatch, nonzero)
    rows = _rows(kind)
    monkeypatch.setattr(harness, "_batch", lambda: rows)
    model = harness._Model(hidden_states = hidden_states)
    if trusted:
        model._unsloth_seq_packing_nograd_ok = True
        model._unsloth_seq_packing_nograd_verified_T = 64
        model._unsloth_seq_packing_nograd_verified_seg = 64
    census = _Census()
    with census:
        ns, *_ = harness._run_packed_block(
            model = model, batch_size = batch_size, total_rows = rows.shape[0]
        )
    return ns, census


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_trusted_packed_scoring_uses_only_static_indices(monkeypatch, batch_size):
    ns, census = _run(monkeypatch, _nonzero_static, "edge", batch_size, False, True)
    assert ns["_pk_use"] is True
    assert ns["_pk_result"] is not None
    assert census.bool_index == 0
    assert census.dynamic_nonzero == 0
    # One (row, col) index plus one target index per scored bin.
    assert census.static_nonzero >= 2


@pytest.mark.parametrize("kind", ["two", "three", "edge"])
@pytest.mark.parametrize("batch_size", [1, 2, 4])
@pytest.mark.parametrize("hidden_states", [False, True])
@pytest.mark.parametrize("trusted", [False, True])
def test_static_indices_match_dynamic_nonzero(
    monkeypatch, kind, batch_size, hidden_states, trusted
):
    static, _ = _run(monkeypatch, _nonzero_static, kind, batch_size, hidden_states, trusted)
    dynamic, _ = _run(monkeypatch, _nonzero_dynamic, kind, batch_size, hidden_states, trusted)
    fallback, _ = _run(monkeypatch, None, kind, batch_size, hidden_states, trusted)
    for other in (dynamic, fallback):
        assert static["_pk_use"] == other["_pk_use"]
        if static["_pk_result"] is None:
            assert other["_pk_result"] is None
        else:
            assert torch.equal(static["_pk_result"], other["_pk_result"])
