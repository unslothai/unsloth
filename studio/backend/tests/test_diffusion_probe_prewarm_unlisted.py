# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unlisted archs (sm86 RTX 30, sm90, sm121): the probe warm-up covers the rotq_h16 / SwiGLU / producer probes that
unlisted_device_ok and _arm_producer run on the load thread. CPU only (kernels faked)."""

from __future__ import annotations

import threading

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in (
        cq.PROBE_PREWARM_ENV,
        getattr(cq, "PROBE_PREWARM_UNLISTED_ENV", "UNSLOTH_DIFFUSION_PROBE_PREWARM_UNLISTED"),
        cq.INT8_ROTQUANT_ENV,
        cq.INT8_ROTQUANT_H16_ENV,
        cq.INT8_ROTQUANT_SWIGLU_ENV,
        cq.INT8_ROTQUANT_PRODUCER_ENV,
        cq.INT8_ROTQUANT_UNLISTED_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    for name in (
        "_ROTQ_DEVICE",
        "_ROTQ_DEVICE_K",
        "_H16_DEVICE",
        "_SWIGLU_DEVICE",
        "_PRODUCER_DEVICE",
    ):
        monkeypatch.setattr(cq, name, {})
    monkeypatch.setattr(cq, "PREWARM_COUNTS", {})
    monkeypatch.setattr(cq, "_verdict_load", lambda index: None)
    monkeypatch.setattr(cq, "_verdict_store", lambda index, update: None)


def _fake_card(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class _Ctx:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _Ctx)
    monkeypatch.setattr(cq, "_triton_ok", lambda: True)
    monkeypatch.setattr(cq, "_kernels", lambda: object())
    monkeypatch.setattr(cq, "_rotq_op", lambda: "rotq")
    monkeypatch.setattr(cq, "_swiglu_op", lambda: "swiglu")
    monkeypatch.setattr(cq, "_producer_op", lambda: "producer")
    monkeypatch.setattr(cq, "is_rocm_torch", lambda t: False)
    import core.inference.diffusion_cuda_graph as cg

    monkeypatch.setattr(cg, "synchronize_outside_capture", lambda dev = None: None)


def _record_launches(monkeypatch):
    seen = []
    lock = threading.Lock()

    def note(key):
        with lock:
            seen.append(key)

    monkeypatch.setattr(
        cq, "_warm_input", lambda m, k, dev, seed = 0: torch.zeros(m, k, dtype = torch.bfloat16)
    )
    monkeypatch.setattr(
        cq, "_rotq_launch", lambda x, group, kind, cfg: note(("rotq", tuple(x.shape), kind, cfg))
    )
    monkeypatch.setattr(
        cq,
        "_h16_launch",
        lambda x, kind, v = None, tf32x3 = None: note(
            ("swiglu" if v is not None else "h16", tuple(x.shape), kind, tf32x3)
        ),
    )
    monkeypatch.setattr(
        cq,
        "_producer_probe_inputs",
        lambda m, pre, f, g, dev: (pre, torch.zeros(m, f), torch.zeros(m, f)),
    )
    monkeypatch.setattr(
        cq,
        "_h16x_launch",
        lambda prefix, gate, value, kind, tf32x3 = None: note(
            ("producer", (gate.shape[0], prefix, gate.shape[1]), kind, tf32x3)
        ),
    )
    return seen


def _unlisted_expected(cap, producer):
    """What unlisted_device_ok (_h16_probe, _swiglu_probe) and _arm_producer (_producer_probe) launch: no dense rotq."""
    tf32x3 = tuple(cap) in cq._H16_TF32X3_ARCHS
    out = {("h16", s, kind, tf32x3) for s in cq._H16_PROBE_SHAPES for kind in ("v1", "v2")}
    out |= {("swiglu", s, kind, tf32x3) for s in cq._SWIGLU_PROBE_SHAPES for kind in ("v1", "v2")}
    if producer:
        out |= {
            ("producer", (m, pre, f), kind, tf32x3)
            for m, pre, f in cq._PRODUCER_PROBE_SHAPES
            for kind in ("v1", "v2")
        }
    return out


@pytest.mark.parametrize("cap", [(8, 6), (8, 7), (9, 0), (12, 1)])
@pytest.mark.parametrize("producer", [False, True])
def test_unlisted_warm_jobs_cover_the_unlisted_probes(monkeypatch, cap, producer):
    _fake_card(monkeypatch, cap)
    assert cq.rotquant_config(cap) is None and cq.unlisted_wanted(cap)
    seen = _record_launches(monkeypatch)
    ran = cq.prewarm_probe_kernels(0, rotq = True, producer = producer)
    assert set(seen) == _unlisted_expected(cap, producer)
    assert ran == len(seen) == cq.PREWARM_COUNTS[0]


@pytest.mark.parametrize("cap", [(8, 6), (12, 1)])
def test_unlisted_warm_uses_the_mode_the_probe_tries(monkeypatch, cap):
    # sm86 / sm121 are not tf32x3 archs: _h16_probe tries "ieee" only, so every warm launch is the ieee variant
    _fake_card(monkeypatch, cap)
    seen = _record_launches(monkeypatch)
    cq.prewarm_probe_kernels(0, rotq = True, producer = True)
    assert seen and {key[3] for key in seen} == {False}


@pytest.mark.parametrize(
    "env",
    [
        "UNSLOTH_DIFFUSION_PROBE_PREWARM_UNLISTED",
        "UNSLOTH_DIFFUSION_INT8_ROTQUANT_UNLISTED",
        "UNSLOTH_DIFFUSION_INT8_ROTQUANT_H16",
        "UNSLOTH_DIFFUSION_PROBE_PREWARM",
    ],
)
def test_switches_leave_unlisted_cards_unwarmed(monkeypatch, env):
    _fake_card(monkeypatch, (8, 6))
    seen = _record_launches(monkeypatch)
    monkeypatch.setenv(env, "0")
    assert cq.prewarm_probe_kernels(0, rotq = True, producer = True) == 0
    assert seen == []


@pytest.mark.parametrize("cap", [(10, 0), (10, 3), (7, 5)])
def test_sm100_and_turing_warm_nothing(monkeypatch, cap):
    # sm_100 / sm_103 take sm100_arm's kernels; Turing has no rotq_h16 at all
    _fake_card(monkeypatch, cap)
    seen = _record_launches(monkeypatch)
    assert cq.prewarm_probe_kernels(0, rotq = True, producer = True) == 0
    assert seen == []


def test_no_rotq_pending_warms_nothing(monkeypatch):
    _fake_card(monkeypatch, (8, 6))
    seen = _record_launches(monkeypatch)
    assert cq.prewarm_probe_kernels(0, rotq = False, producer = False) == 0
    assert seen == []


@pytest.mark.parametrize("cap", [(8, 9), (8, 0), (12, 0)])
def test_listed_archs_warm_the_same_jobs_as_before(monkeypatch, cap):
    _fake_card(monkeypatch, cap)
    seen = _record_launches(monkeypatch)
    cq.prewarm_probe_kernels(0, rotq = True, producer = True)
    want = cq.rotquant_config(cap)
    cfgs = []
    for cfg in (want, cq._ROTQ_FALLBACK, *(rule[2] for rule in cq.rotq_k_tiles(cap))):
        if cfg not in cfgs:
            cfgs.append(cfg)
    expected = set()
    for cfg in cfgs:
        for m, k in cq._ROTQ_PROBE_SHAPES:
            if cq._rotq_rows(k, 256, cfg) >= 1:
                expected |= {("rotq", (m, k), kind, cfg) for kind in ("v1", "v2")}
    expected |= _unlisted_expected(cap, True)
    assert set(seen) == expected
