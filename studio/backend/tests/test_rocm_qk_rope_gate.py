# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest
import torch

from core.inference import video_minimax_h3_qknorm as H3

ltx2 = pytest.importorskip("diffusers.models.transformers.transformer_ltx2")
from core.inference import video_ltx25_qk_rope as L  # noqa: E402


def _rocm(monkeypatch, on: bool):
    import core.inference.rocm_bf16 as rb
    monkeypatch.setattr(rb, "is_rocm_torch", lambda t = None: on)
    for mod in (H3, L):
        if hasattr(mod, "is_rocm_torch"):
            monkeypatch.setattr(mod, "is_rocm_torch", lambda t = None: on)


def _fake_x():
    return types.SimpleNamespace(
        is_cuda = True,
        dtype = torch.bfloat16,
        shape = (1, 64, 8, 128),
        dim = lambda: 4,
        stride = lambda i: 1,
    )


@pytest.mark.parametrize("env, want", [(None, True), ("0", False)])
def test_h3_triton_on_rocm_follows_its_switch(monkeypatch, env, want):
    pytest.importorskip("triton")
    if env is None:
        monkeypatch.delenv(H3.QK_ROPE_ROCM_ENV, raising = False)
    else:
        monkeypatch.setenv(H3.QK_ROPE_ROCM_ENV, env)
    _rocm(monkeypatch, True)
    assert H3._triton_ok(_fake_x()) is want
    _rocm(monkeypatch, False)
    assert H3._triton_ok(_fake_x()) is True


def test_rocm_eligibility_follows_the_kernel_source():
    import inspect

    h3 = inspect.getsource(H3._kernels)
    ltx = inspect.getsource(L._kernel)
    # H3: the inline PTX / libdevice *_rn only behind the NVIDIA build (RN, exact_rounding_ptx)
    assert "inline_asm_elementwise" in h3 and "if RN:" in h3 and "if exact_rounding_ptx():" in h3
    assert "inline_asm" not in ltx and "libdevice" not in ltx and "_rn(" not in ltx


class LTX2VideoTransformer3DModel(torch.nn.Module):  # name-matched stand-in for the DiT
    def __init__(self, *mods):
        super().__init__()
        self.mods = torch.nn.ModuleList(mods)


def _ltx_attn():
    torch.manual_seed(0)
    return ltx2.LTX2Attention(
        query_dim = 64,
        heads = 4,
        kv_heads = 4,
        dim_head = 16,
        rope_type = "split",
        processor = ltx2.LTX2AudioVideoAttnProcessor(),
    )


@pytest.mark.parametrize("env, want", [(None, 1), ("0", 0)])
def test_ltx_install_on_rocm(monkeypatch, env, want):
    _rocm(monkeypatch, True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(L, "_triton_available", lambda: True)
    if env is None:
        monkeypatch.delenv("UNSLOTH_LTX25_QK_ROPE_ROCM", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_LTX25_QK_ROPE_ROCM", env)
    pipe = types.SimpleNamespace(transformer = LTX2VideoTransformer3DModel(_ltx_attn()))
    assert L.install_ltx2_fused_qk_rope(pipe, require_cuda = True) == want


def test_ltx_impl_launches_on_rocm_after_the_probe(monkeypatch):
    _rocm(monkeypatch, True)
    monkeypatch.delenv("UNSLOTH_LTX25_QK_ROPE_ROCM", raising = False)
    sentinel = (torch.zeros(1), torch.zeros(1))
    probed = []

    class _Dev:
        def __init__(self, d):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    q = torch.zeros(1, 4, 8)
    monkeypatch.setattr(type(q), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "device", _Dev)
    monkeypatch.setattr(L, "_triton_available", lambda: True)
    monkeypatch.setattr(L, "verdict", lambda *a, **k: probed.append(a) or True)
    monkeypatch.setattr(L, "_launch", lambda *a, **k: sentinel)
    out = L.qk_norm_rope_impl(q, q, None, None, None, None, None, None, 2, 1e-6)
    assert out is sentinel and len(probed) == 1


def test_ltx_impl_failed_probe_keeps_stock_on_rocm(monkeypatch):
    _rocm(monkeypatch, True)
    monkeypatch.delenv("UNSLOTH_LTX25_QK_ROPE_ROCM", raising = False)
    q = torch.zeros(1, 4, 8)
    monkeypatch.setattr(type(q), "is_cuda", property(lambda self: True))
    monkeypatch.setattr(L, "_triton_available", lambda: True)
    monkeypatch.setattr(L, "verdict", lambda *a, **k: False)
    monkeypatch.setattr(L, "_launch", lambda *a, **k: pytest.fail("launched after a failed probe"))
    monkeypatch.setattr(L, "reference_qk_norm_rope", lambda *a, **k: (torch.ones(2), torch.ones(2)))
    rq, rk = L.qk_norm_rope_impl(q, q, None, None, None, None, None, None, 2, 1e-6)
    assert torch.equal(rq, torch.ones(2))


def test_triton_stub_counts_as_no_triton(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    assert L._triton_available() is False
