# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""fp16 loads (T4, sm75) keep the H3-Image strided attention processors, the fused q/k norm + RoPE and an explicit
INT8 attention On. CPU only: the card capability is faked, the model is the tiny H3-Image DiT."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
if str(_TESTS) not in sys.path:
    sys.path.insert(0, str(_TESTS))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

import test_h3_image_blackwell_strided as base  # noqa: E402
from core.inference import diffusion_int8_attention as I8  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_speed as S  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402

T4 = (7, 5)
FP16_STRIDED_ENV = "UNSLOTH_H3_IMAGE_FP16_STRIDED"


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    for env in (FP16_STRIDED_ENV, A.SHARED_QKV_ENV, I8.INT8_ATTENTION_ENV):
        monkeypatch.delenv(env, raising = False)


@pytest.fixture(autouse = True)
def _restore_backend():
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    active = _AttentionBackendRegistry._active_backend
    yield
    _AttentionBackendRegistry.set_active_backend(active)


def _fp16_model():
    model = base._model().to(torch.float16)
    model.__dict__[h3i.FP16_CONTRACT_ATTR] = True
    return model


def _fp16_inputs(model):
    inputs = base._inputs(model)
    for key in ("hidden_states", "encoder_hidden_states"):
        inputs[key] = inputs[key].to(torch.float16)
    return inputs


def _install(
    attention_backend = None,
    int8_policy = None,
    placement = "stream",
    logger = None,
):
    pipe = type("P", (), {})()
    pipe.transformer = _fp16_model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": placement})()
    levers = S._install(
        pipe, plan, "cuda", logger, int8_policy, attention_backend = attention_backend
    )
    return pipe, levers


def _procs(model):
    return [m.processor for m in A._h3_attention_modules(model)]


@pytest.mark.parametrize("placement", ["stream", "dit_resident"])
def test_fp16_auto_takes_the_strided_layout_and_fused_qk_rope(monkeypatch, placement):
    base._fake_card(monkeypatch, T4)
    pipe, levers = _install(placement = placement)
    model = pipe.transformer
    assert not any(lv.startswith("attention=") for lv in levers)
    assert "h3_strided_attn" in levers and "h3_qk_rope" in levers
    # the fp16 load keeps its int8 Linears' own forwards: no shared quant, no fused QKV / int8 GEMM
    assert not {
        "h3_shared_qkv_quant",
        "h3_fused_qkv",
        "h3_int8_gemm",
        "h3_int8_gemm_streamed",
    } & set(levers)
    procs = _procs(model)
    assert len(procs) == 4
    assert all(p._unsloth_native_default and p._unsloth_qk_rope for p in procs)
    assert not any(p._unsloth_shared_qkv or p._unsloth_native_kernel for p in procs)

    stock = _fp16_model()
    inputs = _fp16_inputs(model)
    out, census = base._census(monkeypatch, model, inputs)
    assert census == {"strided_sdpa": 4, "unwrapped": 4, "stock_norm": 4, "qk_rope_op": 4}
    with torch.no_grad():
        want = stock(**inputs)[0]
    assert torch.equal(out, want)


def test_fp16_shared_qkv_env_on_still_keeps_each_projection(monkeypatch):
    base._fake_card(monkeypatch, T4)
    monkeypatch.setenv(A.SHARED_QKV_ENV, "1")
    pipe, levers = _install()
    assert "h3_strided_attn" in levers and "h3_shared_qkv_quant" not in levers
    assert not any(p._unsloth_shared_qkv for p in _procs(pipe.transformer))


def test_fp16_kill_switch_keeps_the_stock_processors(monkeypatch):
    base._fake_card(monkeypatch, T4)
    monkeypatch.setenv(FP16_STRIDED_ENV, "0")
    pipe, levers = _install()
    assert "h3_strided_attn" not in levers and "h3_qk_rope" not in levers
    assert A.strided_attention_count(pipe.transformer) == 0
    _out, census = base._census(monkeypatch, pipe.transformer, _fp16_inputs(pipe.transformer))
    assert census["strided_sdpa"] == 0 and census["qk_rope_op"] == 0 and census["stock_norm"] == 8


@pytest.mark.parametrize("request_name", ["native", "sdpa"])
def test_fp16_explicit_native_pick_keeps_the_stock_processors(monkeypatch, request_name):
    base._fake_card(monkeypatch, T4)
    pipe, levers = _install(attention_backend = request_name)
    assert "h3_strided_attn" not in levers and A.strided_attention_count(pipe.transformer) == 0


def test_fp16_explicit_kernel_that_cannot_run_keeps_the_automatic_strided_layout(monkeypatch):
    base._fake_card(monkeypatch, T4)
    pipe, levers = _install(attention_backend = "cudnn")
    assert "h3_strided_attn" in levers and "h3_qk_rope" in levers


def test_bf16_card_without_a_kernel_keeps_the_stock_processors(monkeypatch):
    """Only the fp16 contract takes the unpinned strided layout; a bf16 load without a pick is unchanged."""
    base._fake_card(monkeypatch, T4)
    pipe = type("P", (), {})()
    pipe.transformer = base._model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": "stream"})()
    levers = S._install(pipe, plan, "cuda", None)
    assert "h3_strided_attn" not in levers


def _fake_int8(monkeypatch):
    calls = []

    def install(
        transformer,
        *,
        device,
        dtype,
        force = False,
        logger = None,
        policy = None,
        **kw,
    ):
        mods = I8.int8_processors(transformer)
        calls.append({"dtype": dtype, "force": force, "modules": len(mods)})
        for m in mods:
            m.processor._unsloth_int8 = True
        return len(mods)

    monkeypatch.setattr(I8, "install_int8_attention", install)
    return calls


def test_fp16_int8_attention_on_engages(monkeypatch):
    base._fake_card(monkeypatch, T4)
    calls = _fake_int8(monkeypatch)
    pipe, levers = _install(int8_policy = "on")
    assert "h3_int8_attention" in levers and "h3_strided_attn" in levers
    # apply_attention_backend's own forced install runs first, before any strided processor exists
    assert calls[-1] == {"dtype": torch.float16, "force": True, "modules": 4}


def test_fp16_int8_attention_auto_stays_off(monkeypatch):
    base._fake_card(monkeypatch, T4)
    calls = _fake_int8(monkeypatch)
    pipe, levers = _install(int8_policy = "auto")
    assert "h3_int8_attention" not in levers and calls == []


def test_fp16_int8_attention_on_under_the_kill_switch_says_why(monkeypatch, caplog):
    base._fake_card(monkeypatch, T4)
    monkeypatch.setenv(FP16_STRIDED_ENV, "0")
    calls = _fake_int8(monkeypatch)
    log = logging.getLogger("test_h3_image_fp16_strided")
    with caplog.at_level(logging.INFO, logger = log.name):
        _pipe, levers = _install(int8_policy = "on", logger = log)
    assert "h3_int8_attention" not in levers and not any(c["modules"] for c in calls)
    assert any(
        "INT8 attention is On but kept off" in r.getMessage() and FP16_STRIDED_ENV in r.getMessage()
        for r in caplog.records
    )
