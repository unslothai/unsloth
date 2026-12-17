# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 per-row fp8 Q / K / V through the merged act quant + GEMM (#20848's helper): fused on Blackwell
only, bit-identical to the three projections, untouched on other cards, under int8 rules, and with either switch off."""

from __future__ import annotations

import copy

import pytest
import torch

pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
pytest.importorskip("torchao")

from core.inference import diffusion_merged_quant_linear as mql  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402


def _sibling(name: str):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        f"_h3fp8_{name}", Path(__file__).with_name(f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cpu_rowwise_scaled_mm = _sibling("test_diffusion_merged_quant_linear")._cpu_rowwise_scaled_mm
_h3 = _sibling("test_video_minimax_h3_attn")
_quantize, _run, _tiny_model = _h3._quantize, _h3._run, _h3._tiny_model


def _fp8(model: torch.nn.Module) -> torch.nn.Module:
    from core.inference.diffusion_comfy_quant import _fp8_tensor
    for name, m in model.named_modules():
        if type(m) is torch.nn.Linear and name.startswith(
            ("transformer_blocks.", "token_refiner.")
        ):
            w = m.weight.detach().float()
            scale = w.abs().amax(1, keepdim = True).clamp(min = 1e-12) / 448.0
            codes = (w / scale).to(torch.float8_e4m3fn)
            t = _fp8_tensor(f"{name}.weight", codes, scale.squeeze(1), torch.float32)
            m.weight = torch.nn.Parameter(t, requires_grad = False)
    return model


@pytest.fixture()
def card(monkeypatch):
    """A stub CUDA card of the given capability; the tiny model's fp8 weights stay on the CPU."""
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV, raising = False)
    monkeypatch.delenv(A.FUSED_QKV_ENV, raising = False)
    _cpu_rowwise_scaled_mm(torch, monkeypatch)
    monkeypatch.setattr(A, "_cuda_index", lambda device: 0)
    caps = {"cap": (10, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: caps["cap"])

    def set_cap(cap):
        caps["cap"] = cap

    return set_cap


@pytest.fixture()
def fp8_model():
    return _fp8(_tiny_model())


def _fp8_weight(lin) -> bool:
    return type(lin.weight).__name__ == "Float8Tensor"


@pytest.mark.parametrize("cap", [(10, 0), (12, 0)], ids = ["sm100", "sm120"])
def test_fp8_qkv_fuses_on_blackwell_bit_for_bit(card, fp8_model, cap):
    card(cap)
    stock = copy.deepcopy(fp8_model)
    before = dict(A.FUSED_QKV_STATS)
    assert A.fuse_h3_qkv_(fp8_model) == 3
    assert A.fused_qkv_count(fp8_model) == 3
    assert A.FUSED_QKV_STATS["fp8"] - before["fp8"] == 3
    assert A.FUSED_QKV_STATS["int8"] == before["int8"]
    attn = fp8_model.transformer_blocks[0].attn
    assert attn.fused_projections and _fp8_weight(attn.to_qkv)
    assert tuple(attn.to_qkv.weight.shape) == (3 * 64, 64)
    assert all(not hasattr(attn, n) for n in ("to_q", "to_k", "to_v"))
    got, ref = _run(fp8_model), _run(stock)
    assert all(torch.equal(x, y) for x, y in zip(got, ref))


@pytest.mark.parametrize("cap", [(8, 9), (9, 0)], ids = ["sm89", "sm90"])
def test_fp8_qkv_left_alone_before_blackwell(card, fp8_model, cap):
    card(cap)
    before = dict(A.FUSED_QKV_STATS)
    assert A.fuse_h3_qkv_(fp8_model) == 0
    assert A.fused_qkv_count(fp8_model) == 0
    assert A.FUSED_QKV_STATS == before
    assert _fp8_weight(fp8_model.transformer_blocks[0].attn.to_q)


def test_fp8_qkv_left_alone_on_rocm(card, fp8_model, monkeypatch):
    from core.inference import rocm_bf16
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: True)
    assert A.fuse_h3_qkv_(fp8_model) == 0


def test_fp8_on_a_cpu_tensor_without_the_stub_is_not_fused(fp8_model, monkeypatch):
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV, raising = False)
    assert A._cuda_index(torch.device("cpu")) is None
    assert A.fuse_h3_qkv_(fp8_model) == 0


@pytest.mark.parametrize(
    "env,value", [(A.FUSED_QKV_ENV, "0"), (mql.MERGED_QUANT_LINEARS_ENV, "0")], ids = ["h3", "merged"]
)
def test_fp8_qkv_kill_switches(card, fp8_model, monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    assert A.fuse_h3_qkv_(fp8_model) == 0
    assert hasattr(fp8_model.transformer_blocks[0].attn, "to_q")


def test_merged_force_fuses_on_ada(card, fp8_model, monkeypatch):
    card((8, 9))
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "1")
    assert A.fuse_h3_qkv_(fp8_model) == 3


def test_fp8_qkv_with_a_hook_or_bias_is_not_fused(card, fp8_model):
    attn0 = fp8_model.transformer_blocks[0].attn
    attn1 = fp8_model.transformer_blocks[1].attn
    attn0.to_k.register_forward_pre_hook(lambda m, a: None)
    attn1.to_v.bias = torch.nn.Parameter(torch.zeros(64))
    assert A.fuse_h3_qkv_(fp8_model) == 1
    assert not attn0.fused_projections and not attn1.fused_projections


def test_fp8_self_check_mismatch_is_counted_and_left_unfused(card, fp8_model, monkeypatch):
    monkeypatch.setattr(A, "_self_check", lambda parts, fused: False)
    before = dict(A.FUSED_QKV_STATS)
    stock = copy.deepcopy(fp8_model)
    assert A.fuse_h3_qkv_(fp8_model) == 0
    assert A.FUSED_QKV_STATS["refused"] - before["refused"] == 3
    assert all(torch.equal(x, y) for x, y in zip(_run(fp8_model), _run(stock)))


@pytest.mark.parametrize("cap", [(10, 0), (8, 9)], ids = ["sm100", "sm89"])
def test_int8_fusion_is_unchanged_on_every_card(card, cap):
    card(cap)
    model = _quantize(_tiny_model(), version = 2)
    before = dict(A.FUSED_QKV_STATS)
    assert A.fuse_h3_qkv_(model) == 3
    assert A.FUSED_QKV_STATS["int8"] - before["int8"] == 3
    assert A.FUSED_QKV_STATS["fp8"] == before["fp8"]
