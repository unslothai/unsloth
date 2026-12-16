# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""H3 video VAE int8 blocks: SwiGLU fused into the ConvRot act quant producer (CPU, hermetic)."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from core.inference import video_minimax_h3_vae as H


class _FakeAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 4,
    ):
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads
        self.to_q = nn.Linear(dim, dim, bias = True)
        self.to_k = nn.Linear(dim, dim, bias = True)
        self.to_v = nn.Linear(dim, dim, bias = True)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias = True)])
        self.norm_q = types.SimpleNamespace(eps = 1e-5)
        self.norm_k = types.SimpleNamespace(eps = 1e-5)


class _FakeSwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 2,
    ):
        super().__init__()
        self.proj = nn.Linear(dim, dim * mult * 2, bias = True)


class _FakeFF(nn.Module):
    def __init__(
        self,
        dim: int,
        mult: int = 2,
    ):
        super().__init__()
        self.net = nn.ModuleList(
            [_FakeSwiGLU(dim, mult), nn.Identity(), nn.Linear(dim * mult, dim, bias = True)]
        )


class _FakeBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 4,
        mult: int = 2,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps = 1e-5)
        self.attn = _FakeAttn(dim, heads)
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.RMSNorm(dim, eps = 1e-5)
        self.ff = _FakeFF(dim, mult)
        self.scale2 = nn.Parameter(torch.ones(dim))


def _make_two_block_vae(
    dim: int = 256,
    heads: int = 4,
    mult: int = 2,
):
    torch.manual_seed(7)
    blocks = nn.ModuleList([_FakeBlock(dim, heads, mult).to(torch.bfloat16) for _ in range(2)])
    decoder = types.SimpleNamespace(transformer_blocks = blocks)
    vae = types.SimpleNamespace(decoder = decoder)
    H._install_int8_decoder(vae, keep_blocks = (0,))
    return vae


def _ref_int8_gemm(xq: torch.Tensor, wq: torch.Tensor, xs: torch.Tensor, ws: torch.Tensor, bias):
    acc = torch.matmul(xq.float(), wq.float().t()) * xs[:, None].float() * ws[None, :].float()
    if bias is not None:
        acc = acc + bias.float()
    return acc.to(torch.bfloat16)


def _ref_rotquant_v2(x2d: torch.Tensor, group: int = 256):
    from core.inference.diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation

    h = build_convrot_hadamard(group, device = x2d.device, dtype = x2d.dtype)
    xr = rotate_convrot_activation(x2d, h, group).float()
    xs = xr.abs().amax(dim = 1).clamp(min = 1e-12) / 127.0
    xq = (xr / xs[:, None]).round().clamp(-127, 127).to(torch.int8)
    return xq, xs


def test_fused_swiglu_int8_linear_wires_producer_and_matches_reference(monkeypatch):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_gemm as gemm

    vae = _make_two_block_vae(dim = 256, heads = 4, mult = 2)
    down = vae.decoder.transformer_blocks[1].ff.net[2]
    assert hasattr(down, "_unsloth_int8") and hasattr(down, "_unsloth_rot")

    seen = {}

    def fake_producer(prefix, gate, value, group, v2):
        seen["call"] = (
            prefix,
            tuple(gate.shape),
            tuple(value.shape),
            gate.stride(),
            value.stride(),
            group,
            v2,
        )
        prod = (
            value.float() * torch.nn.functional.silu(gate.float()).to(torch.bfloat16).float()
        ).to(torch.bfloat16)
        return _ref_rotquant_v2(prod, group)

    monkeypatch.setattr(cq, "convrot_producer_act_quant", fake_producer)
    monkeypatch.setattr(gemm, "_op", lambda: _ref_int8_gemm)
    monkeypatch.setitem(H._FUSED_DEVICES, None, True)

    proj = torch.randn(
        2, 12, 1024, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(11)
    )
    out = H._fused_swiglu_int8_linear(down, proj, torch.bfloat16)
    assert out is not None and out.shape == (2, 12, 256) and out.dtype == torch.bfloat16
    assert seen["call"][0] is None
    assert seen["call"][1] == (24, 512)
    assert seen["call"][2] == (24, 512)
    # Reads strided halves directly from proj without contiguous copy
    assert seen["call"][3] == (1024, 1) and seen["call"][4] == (1024, 1)
    assert seen["call"][5] == 256 and seen["call"][6] is True

    # Verify exact match with separate _swiglu -> rotquant -> int8 gemm
    activated = H._swiglu(proj)
    xq, xs = _ref_rotquant_v2(activated.reshape(-1, 512), 256)
    wq, ws = down._unsloth_int8
    ref = _ref_int8_gemm(xq, wq, xs, ws, down.bias).view(2, 12, 256)
    assert torch.equal(out, ref)


def test_fast_block_stack_skips_swiglu_on_int8_block(monkeypatch):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_gemm as gemm

    vae = _make_two_block_vae(dim = 256, heads = 4, mult = 2)
    decoder = vae.decoder
    batch, seq, dim = 2, 12, 256
    g = torch.Generator().manual_seed(19)
    hidden = torch.randn(batch, seq, dim, dtype = torch.bfloat16, generator = g)
    cos = torch.ones(batch, seq, 48, dtype = torch.bfloat16)
    sin = torch.zeros(batch, seq, 48, dtype = torch.bfloat16)

    # First run with kill switch OFF (baseline: _swiglu runs for both block 0 and block 1)
    monkeypatch.setenv(H.H3_VAE_INT8_SWIGLU_ENV, "0")
    monkeypatch.setitem(H._FUSED_DEVICES, None, True)
    monkeypatch.setattr(cq, "convrot_act_quant", lambda x2, group, v2: _ref_rotquant_v2(x2, group))
    monkeypatch.setattr(gemm, "_op", lambda: _ref_int8_gemm)

    swiglu_calls_off = [0]
    orig_swiglu = H._swiglu

    def counted_swiglu(x):
        swiglu_calls_off[0] += 1
        return orig_swiglu(x)

    monkeypatch.setattr(H, "_swiglu", counted_swiglu)
    with torch.no_grad():
        ref_out = H._fast_block_stack(decoder, hidden.clone(), cos, sin, torch.bfloat16)
    assert swiglu_calls_off[0] == 2

    # Now enable fused SwiGLU producer (and simulate CUDA gate true so _fast_block_stack invokes it)
    monkeypatch.delenv(H.H3_VAE_INT8_SWIGLU_ENV)
    producer_calls = [0]

    def fake_producer(prefix, gate, value, group, v2):
        producer_calls[0] += 1
        prod = (
            value.float() * torch.nn.functional.silu(gate.float()).to(torch.bfloat16).float()
        ).to(torch.bfloat16)
        return _ref_rotquant_v2(prod, group)

    monkeypatch.setattr(cq, "convrot_producer_act_quant", fake_producer)
    # Test the exact real call site in _fast_block_stack (the device gate is faked so CPU tensors engage)
    swiglu_calls_on = [0]

    def counted_swiglu_on(x):
        swiglu_calls_on[0] += 1
        return orig_swiglu(x)

    monkeypatch.setattr(H, "_swiglu", counted_swiglu_on)
    monkeypatch.setattr(H, "_fused_swiglu_device_ok", lambda proj: True)
    with torch.no_grad():
        fused_out = H._fast_block_stack(decoder, hidden.clone(), cos, sin, torch.bfloat16)

    assert swiglu_calls_on[0] == 1, "float block 0 still runs _swiglu; int8 block 1 skips it"
    assert producer_calls[0] == 1, "int8 block 1 must run fused SwiGLU -> ConvRot producer"
    assert torch.allclose(fused_out.float(), ref_out.float(), atol = 1e-2, rtol = 1e-2)


@pytest.mark.parametrize(
    "case",
    [
        "kill_swiglu",
        "kill_fused",
        "fp16_out",
        "fp16_in",
        "not_probed",
        "fp32_bias",
        "ragged_half",
        "small_rows",
        "float_linear",
        "producer_none",
    ],
)
def test_fused_swiglu_declines_ineligible_cases(monkeypatch, case):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_gemm as gemm

    vae = _make_two_block_vae(dim = 256, heads = 4, mult = 2)
    down = vae.decoder.transformer_blocks[0 if case == "float_linear" else 1].ff.net[2]
    proj = torch.randn(2, 12, 1024, dtype = torch.bfloat16)
    out_dtype = torch.bfloat16
    monkeypatch.setitem(H._FUSED_DEVICES, None, case != "not_probed")
    monkeypatch.setattr(gemm, "_op", lambda: _ref_int8_gemm)
    monkeypatch.setattr(
        cq,
        "convrot_producer_act_quant",
        (lambda *a, **k: None)
        if case == "producer_none"
        else (lambda p, g, v, grp, v2: _ref_rotquant_v2(v, grp)),
    )
    if case == "kill_swiglu":
        monkeypatch.setenv(H.H3_VAE_INT8_SWIGLU_ENV, "0")
    elif case == "kill_fused":
        monkeypatch.setenv(H.H3_VAE_INT8_FUSED_ENV, "0")
    elif case == "fp16_out":
        out_dtype = torch.float16
    elif case == "fp16_in":
        proj = proj.half()
    elif case == "fp32_bias":
        down.bias = nn.Parameter(down.bias.float())
    elif case == "ragged_half":
        proj = proj[..., :960]
    elif case == "small_rows":
        proj = proj[:, :4, :]
    assert H._fused_swiglu_int8_linear(down, proj, out_dtype) is None


def test_fused_int8_ready_arms_producer(monkeypatch):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_gemm as gemm

    armed = []
    monkeypatch.setattr(gemm, "int8_gemm_mode", lambda: "auto")
    monkeypatch.setattr(gemm, "_op", lambda: object())
    monkeypatch.setattr(gemm, "device_config", lambda idx: (64, 64))
    monkeypatch.setattr(cq, "rotquant_device_config", lambda idx: (64, 64))
    monkeypatch.setattr(cq, "_arm_producer", lambda idx: armed.append(idx) or True)
    monkeypatch.delitem(H._FUSED_DEVICES, 9, raising = False)

    assert H._fused_int8_ready(9) is True
    assert armed == [9]

    # Kill switch skips arming producer while keeping _fused_int8_ready True
    armed.clear()
    monkeypatch.setenv(H.H3_VAE_INT8_SWIGLU_ENV, "0")
