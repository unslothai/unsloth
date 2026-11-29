# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An OOM in the fused int8 GEMM launch must surface, not fall back to the eager path (~4x the output in memory)."""

import torch

from core.inference import diffusion_int8_gemm as G


def _operands():
    a = torch.zeros((64, 32), dtype = torch.int8)
    w = torch.zeros((48, 32), dtype = torch.int8)
    xs = torch.ones((64,), dtype = torch.float32)
    ws = torch.ones((48,), dtype = torch.bfloat16)
    return a, w, xs, ws


def _isolate(monkeypatch, cfg):
    idx = None  # CPU tensors: device.index is None
    monkeypatch.setitem(G._DEVICE_CFG, idx, cfg)
    monkeypatch.setitem(G._DEVICE_TILES, idx, ())
    monkeypatch.setitem(G._DEVICE_TMA, idx, None)
    monkeypatch.setattr(G, "_CUT_PLAN", {})
    monkeypatch.setattr(G, "_CUT_MIX", {})
    monkeypatch.setattr(G, "_CUT_DEFER_KEYS", {})
    calls = {"ref": 0}

    def ref(*_a, **_k):
        calls["ref"] += 1
        return torch.zeros((64, 48), dtype = torch.bfloat16)

    monkeypatch.setattr(G, "reference", ref)
    return idx, calls


def test_triton_oom_raises_and_keeps_tile(monkeypatch):
    cfg = (128, 128, 64, 8, 4, 4)
    idx, calls = _isolate(monkeypatch, cfg)

    def boom(*_a, **_k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.02 GiB.")

    monkeypatch.setattr(G, "_launch", boom)
    a, w, xs, ws = _operands()
    try:
        G._run(a, w, xs, ws, None)
    except torch.OutOfMemoryError:
        pass
    else:
        raise AssertionError("an OOM in the fused launch fell through to the eager epilogue")
    assert calls["ref"] == 0
    assert G._DEVICE_CFG[idx] == cfg


def test_triton_non_oom_failure_still_falls_back(monkeypatch):
    cfg = (128, 128, 64, 8, 4, 4)
    idx, calls = _isolate(monkeypatch, cfg)

    def bad(*_a, **_k):
        raise RuntimeError("triton compile error")

    monkeypatch.setattr(G, "_launch", bad)
    a, w, xs, ws = _operands()
    G._run(a, w, xs, ws, None)
    assert calls["ref"] == 1
    assert G._DEVICE_CFG[idx] is None
