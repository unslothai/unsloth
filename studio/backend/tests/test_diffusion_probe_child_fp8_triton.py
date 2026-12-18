# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The scheme probe child judges fp8 support without the fused Triton fp8 GEMM self-check (sm_12x cold start)."""

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_fp8_unit_scale as us
import core.inference.diffusion_transformer_quant as tq


@pytest.fixture(autouse = True)
def _restore_flag(monkeypatch):
    # raising=False: the base tree has no flag, so these tests fail there on behaviour, not on a missing name
    monkeypatch.setattr(us, "_PROBE_CHILD", False, raising = False)


def test_the_child_entry_marks_this_process_a_probe_child(monkeypatch):
    seen = []
    monkeypatch.setattr(
        tq,
        "_run_smoke_probe",
        lambda scheme, device: seen.append(getattr(us, "_PROBE_CHILD", False)) or True,
    )
    tq._child_probe_entry("cuda", tq.TQ_SCHEMES, types.SimpleNamespace(put = lambda table: None))
    assert seen and all(seen), seen


def test_a_probe_child_never_self_checks_the_fused_triton_gemm(monkeypatch):
    import core.inference.diffusion_fp8_triton_gemm as tg

    monkeypatch.setattr(tg, "enabled", lambda: True)
    monkeypatch.setattr(tg, "available", lambda: True)
    monkeypatch.setattr(
        tg, "verify", lambda *a, **k: pytest.fail("compiled the fused GEMM in a probe child")
    )
    monkeypatch.setattr(
        tg, "verify_accuracy", lambda *a, **k: pytest.fail("accuracy-checked in a probe child")
    )
    us._PROBE_CHILD = True
    eager, compiled, kinds, mod = us._triton_cards(frozenset({0}), {0: (12, 0)})
    assert (eager, compiled, kinds, mod) == (frozenset(), frozenset(), frozenset(), None)


def test_the_serving_process_still_self_checks_the_fused_triton_gemm(monkeypatch):
    import core.inference.diffusion_fp8_triton_gemm as tg

    calls = []
    monkeypatch.setattr(tg, "enabled", lambda: True)
    monkeypatch.setattr(tg, "available", lambda: True)
    monkeypatch.setattr(tg, "card_paths", lambda cap: (True, False))
    monkeypatch.setattr(tg, "verify", lambda index, dtype: calls.append(("verify", index)) or True)
    monkeypatch.setattr(
        tg, "verify_accuracy", lambda index: calls.append(("accuracy", index)) or True
    )
    monkeypatch.setattr(tg, "describe", lambda: {"failed": {}})
    us._PROBE_CHILD = False
    eager, _compiled, _kinds, mod = us._triton_cards(frozenset({0}), {0: (12, 0)})
    assert eager == frozenset({0}) and mod is tg
    assert ("verify", 0) in calls and ("accuracy", 0) in calls
