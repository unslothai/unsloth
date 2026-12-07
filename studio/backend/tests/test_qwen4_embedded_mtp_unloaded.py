# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 embedded MTP heads are skipped without --spec-type draft-mtp, so an MTP-less load must not charge them."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_nemotron35_planner import _nextn_gguf  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402


def test_an_embedded_qwen4_head_leaves_the_fit_without_mtp(tmp_path):
    path = _nextn_gguf(tmp_path, "qwen4exp", 1)
    b = LlamaCppBackend(manages_processes = False)
    b._read_gguf_metadata(path)
    assert b._unloaded_nextn_bytes(path) == 4 * (1024 + 2048)


def test_a_qwen4_trunk_without_a_head_discounts_nothing(tmp_path):
    path = _nextn_gguf(tmp_path, "qwen4exp", 0)
    b = LlamaCppBackend(manages_processes = False)
    b._read_gguf_metadata(path)
    assert b._unloaded_nextn_bytes(path) == 0


def test_the_unloaded_head_experts_are_counted_alone(tmp_path):
    path = _nextn_gguf(tmp_path, "qwen4exp", 1)
    b = LlamaCppBackend(manages_processes = False)
    b._read_gguf_metadata(path)
    assert b._unloaded_nextn_bytes(path, experts_only = True) == 4 * 2048


def test_a_spilled_context_does_not_discount_the_head_experts_twice():
    """subset_bytes already lacks the unloaded head, experts included; the spillable experts must lack them too."""
    gib = 1024**3
    b = LlamaCppBackend(manages_processes = False)
    b._n_experts = 256
    trunk_experts, head_experts, dense = 20 * gib, 2 * gib, 20 * gib
    b._gguf_tensor_scan = lambda _p: ("qwen4exp", {}, trunk_experts + head_experts)
    kw = dict(
        subset_bytes = lambda _n, _s: dense + trunk_experts,
        budget_mib = lambda _s: 24 * 1024,
        kv_bytes = lambda c: c * 1024,
        mtp_bytes = lambda c: 0,
        cc_bytes = lambda c, n: 0,
    )
    ctx = b._spilled_moe_context(
        "m.gguf", 8192, 1 << 23, [(1, [(0, 0)])], unloaded_expert_bytes = head_experts, **kw
    )
    # The budget binds: the context takes what the real dense weights leave, not 2 GiB more.
    assert dense + ctx * 1024 <= 24 * gib < dense + (ctx + 256) * 1024
    doubled = b._spilled_moe_context("m.gguf", 8192, 1 << 23, [(1, [(0, 0)])], **kw)
    assert doubled > ctx
