# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CPU only: a packed first batch self-checks the op on the packed layout first (the Triton binaries
training launches), and defers the dense check to the first dense batch instead of skipping it."""

import sys
import types

import pytest
import torch

from unsloth.models import _block_compile, _gdn_op


@pytest.fixture
def checks(monkeypatch):
    chunk = types.ModuleType("fla.ops.gated_delta_rule.chunk")
    for name in (
        "chunk_gated_delta_rule_fwd",
        "chunk_gated_delta_rule_bwd",
        "l2norm_fwd",
        "l2norm_bwd",
    ):
        setattr(chunk, name, lambda *a, **k: None)
    for name in ("fla", "fla.ops", "fla.ops.gated_delta_rule"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule.chunk", chunk)
    monkeypatch.setattr(_gdn_op, "_FLA", None)
    monkeypatch.setattr(_gdn_op, "_VARLEN", [False])
    monkeypatch.setattr(_gdn_op, "_DENSE", [None])
    calls, result = [], {"dense": True, "packed": True}
    monkeypatch.setattr(_gdn_op, "_self_check", lambda *a: calls.append("dense") or result["dense"])
    monkeypatch.setattr(
        _gdn_op, "_self_check_varlen", lambda *a: calls.append("packed") or result["packed"]
    )
    return calls, result


make_inputs = lambda: [torch.zeros(1, 4, 2, 8)] * 5


def test_dense_first_batch_checks_both_layouts_as_before(checks):
    calls, _ = checks
    assert _gdn_op._fla_ops(make_inputs)
    assert calls == ["dense", "packed"]
    assert _gdn_op.varlen_ok() and _gdn_op.dense_ok() and not _gdn_op.dense_pending()


def test_packed_first_batch_defers_the_dense_check(checks):
    calls, _ = checks
    assert _gdn_op._fla_ops(make_inputs, packed = True)
    assert calls == ["packed"]
    assert _gdn_op.varlen_ok() and _gdn_op.dense_pending() and not _gdn_op.dense_ok()
    # The first dense batch runs the dense check before the op serves it.
    assert _gdn_op.dense_ok(make_inputs)
    assert calls == ["packed", "dense"] and not _gdn_op.dense_pending()
    assert _gdn_op.dense_ok(make_inputs) and calls == ["packed", "dense"]


def test_packed_check_failure_still_checks_dense(checks):
    calls, result = checks
    result["packed"] = False
    assert _gdn_op._fla_ops(make_inputs, packed = True)
    assert calls == ["packed", "dense"]
    assert not _gdn_op.varlen_ok() and _gdn_op.dense_ok()


def test_deferred_dense_failure_keeps_dense_off_the_op(checks):
    calls, result = checks
    result["dense"] = False
    assert _gdn_op._fla_ops(make_inputs, packed = True)
    assert not _gdn_op.dense_ok(make_inputs)
    assert not _gdn_op.dense_pending() and _gdn_op.varlen_ok()


def test_adapter_keeps_dense_calls_on_fla_until_dense_checked(monkeypatch):
    seen = []
    monkeypatch.setattr(_block_compile, "_GDN_OP", [True])
    monkeypatch.setattr(_block_compile, "_GDN_VARLEN", [True])
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "unsloth",
        types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = lambda *a: seen.append(len(a)) or ("out",)),
        raising = False,
    )
    adapter = _block_compile._gdn_chunk_adapter(
        lambda *a, **kw: seen.append("fla") or ("fla", None)
    )
    stock = dict(use_qk_l2norm_in_kernel = True, initial_state = None, output_final_state = False)
    t, g = torch.zeros(1, 4, 2, 8), torch.zeros(1, 4, 2)
    cu = torch.tensor([0, 3, 4], dtype = torch.int32)
    for dense in (False, True):
        monkeypatch.setattr(_block_compile, "_GDN_DENSE", [dense])
        adapter(t, t, t, g = g, beta = g, cu_seqlens = cu, **stock)
        adapter(t, t, t, g = g, beta = g, cu_seqlens = None, **stock)
    assert seen == [7, "fla", 7, 6]


def test_dense_pending_only_for_a_dense_batch(monkeypatch):
    layer = types.SimpleNamespace(linear_attn = object())
    monkeypatch.setattr(_block_compile, "_GDN_OP", [True])
    monkeypatch.setattr(_block_compile, "_GDN_DENSE", [False])
    monkeypatch.setattr(_gdn_op, "dense_pending", lambda: True)
    one, two = torch.zeros(1, 4, 8), torch.zeros(2, 4, 8)
    packed = {"cu_seqlens": torch.tensor([0, 4])}
    assert not _block_compile._gdn_dense_pending(layer, one, packed)
    assert _block_compile._gdn_dense_pending(layer, one, {})
    assert _block_compile._gdn_dense_pending(layer, two, packed)
    monkeypatch.setattr(_block_compile, "_GDN_DENSE", [True])
    assert not _block_compile._gdn_dense_pending(layer, one, {})
