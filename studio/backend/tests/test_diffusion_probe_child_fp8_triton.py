"""The scheme probe child judges fp8 support without the fused Triton fp8 GEMM self-check.

The child is thrown away after one smoke GEMM per scheme. On a card without a row-wise fp8 _scaled_mm (sm_12x) the fp8
smoke probe used to install the unit-scale dispatcher, whose fused Triton GEMM compiles and bit-checks every config
(~10 s on Windows with a cold Triton cache) before the engine is even picked, for an int8 or bf16 load too. The fused
kernel only ever replaces the tensorwise fallback after its own self-check, so the verdict does not depend on it.
"""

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
