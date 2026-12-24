# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""AUTO on a Low VRAM load this process cannot compile: native int8 W8A8 (streamed, eager fused kernels) only where the
card runs both kernels, else bf16 as before; the pick feeds the native offload build exactly as an explicit int8 does."""

from __future__ import annotations

import importlib.util
import inspect
import types

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason = "needs torch")


@pytest.fixture
def d(monkeypatch):
    import torch

    from core.inference import diffusion as mod
    from core.inference import diffusion_native_w8a8_cuda as cr

    state = {"compile": False, "native": "int8", "route": True}
    monkeypatch.setattr(mod, "compile_eligible", lambda *a, **k: state["compile"])
    monkeypatch.setattr(mod, "native_quant_scheme", lambda *a, **k: state["native"])
    monkeypatch.setattr(cr, "eager_route_ready", lambda ordinal = None: state["route"])
    monkeypatch.setattr(mod, "_auto_bf16_capability", lambda target: state.get("cap", (8, 9)))
    target = types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.bfloat16, ordinal = 0)
    return mod, state, target


def test_low_vram_without_compile_picks_int8_where_the_route_serves(d, monkeypatch):
    mod, state, target = d
    fam = types.SimpleNamespace(name = "flux.3-klein")
    pick = mod._auto_streamed_eager_int8_reason
    assert pick(target, fam, "low_vram", "default") is not None
    assert pick(target, fam, "low_vram", None) is not None
    assert pick(target, fam, "low_vram", "max") is not None
    assert pick(target, fam, None, "default") is None  # resident / planner-placed loads: unchanged
    assert pick(target, fam, "balanced", "default") is None
    assert pick(target, fam, "low_vram", "off") is None
    assert pick(target, fam, "low_vram", "eager") is None
    state["compile"] = True
    assert pick(target, fam, "low_vram", "default") is None
    state["compile"] = False
    state["route"] = False
    assert pick(target, fam, "low_vram", "default") is None
    state["route"] = True
    state["native"] = None
    assert pick(target, fam, "low_vram", "default") is None
    state["native"] = "int8"
    for env in ("UNSLOTH_NATIVE_INT8_ACT", "UNSLOTH_NATIVE_INT8_ROT"):
        monkeypatch.setenv(env, "0")
        assert pick(target, fam, "low_vram", "default") is None
        monkeypatch.delenv(env)
    assert pick(target, fam, "low_vram", "default") is not None
    assert (
        pick(target, types.SimpleNamespace(name = "qwen-image-2.1"), "low_vram", "default")
        is not None
    )
    assert (
        pick(target, types.SimpleNamespace(name = "flux.2-klein-4b"), "low_vram", "default") is None
    )
    for cap in ((8, 0), (8, 6), (9, 0), (12, 0), None):
        state["cap"] = cap
        assert pick(target, fam, "low_vram", "default") is None
    state["cap"] = (8, 9)
    import torch

    for other in (
        types.SimpleNamespace(device = "cuda", backend = "rocm", dtype = torch.bfloat16, ordinal = 0),
        types.SimpleNamespace(device = "cuda", backend = "cuda", dtype = torch.float16, ordinal = 0),
        types.SimpleNamespace(device = "mps", backend = "mps", dtype = torch.bfloat16, ordinal = None),
    ):
        assert pick(other, fam, "low_vram", "default") is None


def test_the_pick_feeds_the_native_offload_build():
    from core.inference import diffusion as mod

    src = inspect.getsource(mod)
    assert "auto_stream_int8 = (" in src
    assert "TQ_INT8 if auto_stream_int8 is not None else transformer_quant_pinned" in src
    i = src.index("auto_stream_int8 = (")
    assert src.index("transformer_quant = TQ_INT8", i) < src.index("native_offload_scheme = (", i)
