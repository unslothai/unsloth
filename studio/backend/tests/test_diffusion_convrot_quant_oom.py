# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

from core.inference import diffusion_convrot_quant as cq  # noqa: E402


def _inputs():
    g = torch.randn(4, 256).to(torch.bfloat16)
    return g, g.clone()


@pytest.fixture()
def producer(monkeypatch):
    calls = {"launch": 0, "product": 0, "quant": 0}
    monkeypatch.setattr(cq, "_PRODUCER_DEVICE", {None: True, 0: True})
    monkeypatch.setattr(cq, "producer_layout_ok", lambda prefix, gate, value: True)

    def product(
        prefix,
        gate,
        value,
        act = 0,
    ):
        calls["product"] += 1
        return gate

    def quant(
        x,
        group,
        kind,
        v = None,
    ):
        calls["quant"] += 1
        return "stock"

    monkeypatch.setattr(cq, "producer_reference", product)
    monkeypatch.setattr(cq, "rotquant_reference", quant)
    return calls


def test_producer_launch_oom_propagates_and_keeps_the_verdict(monkeypatch, producer):
    def oom(
        prefix,
        gate,
        value,
        kind,
        act = 0,
    ):
        producer["launch"] += 1
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(cq, "_h16x_launch", oom)
    gate, value = _inputs()
    with pytest.raises(torch.OutOfMemoryError):
        cq._producer_run(None, gate, value, 256, True)  # noqa: SLF001
    assert producer == {"launch": 1, "product": 0, "quant": 0}
    assert cq._PRODUCER_DEVICE[gate.device.index] is True


def test_producer_launch_error_still_falls_back_and_is_remembered(monkeypatch, producer):
    def broken(
        prefix,
        gate,
        value,
        kind,
        act = 0,
    ):
        producer["launch"] += 1
        raise RuntimeError("triton compile failed")

    monkeypatch.setattr(cq, "_h16x_launch", broken)
    gate, value = _inputs()
    assert cq._producer_run(None, gate, value, 256, True) == "stock"  # noqa: SLF001
    assert producer == {"launch": 1, "product": 1, "quant": 1}
    assert cq._PRODUCER_DEVICE[gate.device.index] is False


def test_producer_launch_error_falls_back_to_the_armed_rotq_h16(monkeypatch, producer):
    """A compiled graph keeps calling the producer op after a failed launch: the body must take the rotation + quant
    an unfused layer runs (rotq_h16 where armed), not the dense reference."""

    def broken(
        prefix,
        gate,
        value,
        kind,
        act = 0,
    ):
        producer["launch"] += 1
        raise RuntimeError("triton launch failed")

    h16 = []
    monkeypatch.setattr(cq, "_h16x_launch", broken)
    monkeypatch.setattr(cq, "_h16_ok", lambda x2d, group, v2d = None: True)
    monkeypatch.setattr(cq, "_h16_launch", lambda x2d, kind, v2d = None: h16.append(kind) or "h16")
    gate, value = _inputs()
    assert cq._producer_run(None, gate, value, 256, True) == "h16"  # noqa: SLF001
    assert cq._producer_run(None, gate, value, 256, False) == "h16"  # noqa: SLF001
    assert producer == {"launch": 1, "product": 2, "quant": 0} and h16 == ["v2", "v1"]


@pytest.fixture()
def h16(monkeypatch):
    calls = {"launch": 0, "quant": 0}
    monkeypatch.setattr(cq, "_H16_DEVICE", {None: "ieee", 0: "ieee"})
    monkeypatch.setattr(cq, "_h16_ok", lambda x2d, group, v2d = None: True)

    def quant(
        x,
        group,
        kind,
        v = None,
    ):
        calls["quant"] += 1
        return "stock"

    monkeypatch.setattr(cq, "rotquant_reference", quant)
    return calls


def test_swiglu_h16_launch_oom_propagates_and_keeps_the_verdict(monkeypatch, h16):
    def oom(
        x2d,
        kind,
        v2d = None,
    ):
        h16["launch"] += 1
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(cq, "_h16_launch", oom)
    gate, value = _inputs()
    with pytest.raises(torch.OutOfMemoryError):
        cq._rotq_run(gate, 256, True, value)  # noqa: SLF001
    assert h16 == {"launch": 1, "quant": 0}
    assert cq._H16_DEVICE[gate.device.index] == "ieee"


def test_swiglu_h16_launch_error_still_falls_back(monkeypatch, h16):
    def broken(
        x2d,
        kind,
        v2d = None,
    ):
        h16["launch"] += 1
        raise RuntimeError("triton compile failed")

    monkeypatch.setattr(cq, "_h16_launch", broken)
    gate, value = _inputs()
    assert cq._rotq_run(gate, 256, True, value) == "stock"  # noqa: SLF001
    assert h16 == {"launch": 1, "quant": 1}
    assert cq._H16_DEVICE[gate.device.index] is False
