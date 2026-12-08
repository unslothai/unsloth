# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm H3-Image with native RDNA W8A8 Q / K / V: the strided attention processors install over a backend with no
SDPA kernel to pin (ROCm flash_attn, native), call the stock processor's own attention dispatch, keep the stock q/k
norm + RoPE, and share one rotation + act quant across Q / K / V (``_rdna_shared``), bit-identical to the stock
processors. NVIDIA and a ROCm load without native Q / K / V are unchanged. CPU only: the ROCm build and the RDNA
kernels are faked (their eager references), the DiT is the tiny H3-Image one."""

from __future__ import annotations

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
from core.inference import diffusion_int8_gemm as G  # noqa: E402
from core.inference import diffusion_minimax_h3_image_speed as S  # noqa: E402
from core.inference import diffusion_native_w8a8_rdna as rdna  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402

T4 = (7, 5)  # a bf16 load on it picks no attention kernel, as gfx1151 without a pinned SDPA kernel
GROUP = 16
QKV = ("to_q", "to_k", "to_v")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")
    for env in (S.RDNA_SHARED_QKV_ENV, A.SHARED_QKV_ENV, A.STRIDED_ATTN_ENV):
        monkeypatch.delenv(env, raising = False)


@pytest.fixture(autouse = True)
def _restore_backend():
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    active = _AttentionBackendRegistry._active_backend
    yield
    _AttentionBackendRegistry.set_active_backend(active)


def _native_model(native = True):
    """The tiny bf16 DiT with every block Linear a native W8A8 ConvRot Linear on the (faked) RDNA kernels."""
    from core.inference.diffusion_native_quant import native_linear_class

    model = base._model()
    if not native:
        return model
    cls = native_linear_class()
    for block in model.transformer_blocks:
        for name, lin in list(block.named_modules()):
            if not isinstance(lin, torch.nn.Linear) or "adaln_proj" in name:
                continue
            parent_name, _, leaf = name.rpartition(".")
            parent = block.get_submodule(parent_name) if parent_name else block
            m = cls(lin, "int8", act_int8 = True, rot_group = GROUP)
            m._rdna = True
            setattr(parent, leaf, m)
    return model


def _fake_rocm_kernels(monkeypatch, rocm = True):
    """ROCm with the RDNA kernels served by their eager references; the H3 group is 256, the tiny one 16."""
    from core.inference.diffusion_native_quant import native_linear_class

    cls = native_linear_class()
    monkeypatch.setattr(S, "_on_rocm", lambda device: rocm)
    # the RDNA route with the stock q/k norm + RoPE, on any host (a real ROCm build would admit the fused op;
    # test_h3_qk_rope_rocm.py covers that route)
    from core.inference import video_minimax_h3_qknorm as Q

    monkeypatch.setattr(Q, "rocm_qk_rope_enabled", lambda: False)
    monkeypatch.setitem(rdna._STATE, "rotq", rdna.reference_rotq)
    monkeypatch.setitem(rdna._STATE, "mm", rdna.reference_mm)
    monkeypatch.setattr(cls, "_rdna_on", lambda self, x: x.dtype in (torch.bfloat16, torch.float16))

    def rotated(module):
        return (
            type(module).__name__ == "NativeWeightOnlyLinear"
            and bool(getattr(module, "act_int8", False))
            and bool(getattr(module, "_rdna", False))
            and getattr(module, "rot_group", 0) == GROUP
        )

    monkeypatch.setattr(G, "rdna_native_rotated", rotated)
    calls = {"shared": 0}
    real = G._rdna_shared

    def counted(x, linears):
        out = real(x, linears)
        if out is not None:
            calls["shared"] += 1
        return out

    monkeypatch.setattr(G, "_rdna_shared", counted)
    return calls


def _install(
    model,
    placement = "dit_resident",
    attention_backend = None,
):
    pipe = type("P", (), {})()
    pipe.transformer = model
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": placement})()
    return S._install(pipe, plan, "cuda", None, attention_backend = attention_backend)


def _procs(model):
    return [m.processor for m in A._h3_attention_modules(model)]


def _block_procs(model):
    return [b.attn.processor for b in model.transformer_blocks]


def test_rocm_native_qkv_takes_the_strided_dispatch_with_one_shared_quant(monkeypatch):
    base._fake_card(monkeypatch, T4)
    calls = _fake_rocm_kernels(monkeypatch)
    model = _native_model()
    stock = _native_model()
    levers = _install(model)
    assert not any(lv.startswith("attention=") for lv in levers)
    assert "h3_strided_attn" in levers and "h3_shared_qkv_quant" in levers
    # exact: the stock q/k norm + RoPE, the stock dispatch
    assert "h3_qk_rope" not in levers
    procs = _block_procs(model)
    assert procs and all(
        p._unsloth_stock_dispatch and p._unsloth_shared_qkv and not p._unsloth_qk_rope
        for p in procs
    )
    assert not any(p._unsloth_native_default or p._unsloth_native_kernel for p in procs)
    assert A.shared_qkv_count(model) == len(model.transformer_blocks)

    inputs = base._inputs(model)
    out, census = base._census(monkeypatch, model, inputs)
    # no unwrapped strided SDPA: attention went through the stock dispatch
    assert census["strided_sdpa"] == 0 and census["qk_rope_op"] == 0
    assert calls["shared"] == len(model.transformer_blocks)
    with torch.no_grad():
        want = stock(**inputs)[0]
    assert torch.equal(out, want)


def test_the_shared_quant_is_each_projections_own_kernel_bit_for_bit(monkeypatch):
    _fake_rocm_kernels(monkeypatch)
    attn = _native_model().transformer_blocks[0].attn
    x = torch.randn(1, 37, attn.to_q.in_features, generator = torch.Generator().manual_seed(5))
    x = x.to(torch.bfloat16)
    shared = G.shared_rotq_linears(x, tuple(getattr(attn, n) for n in QKV))
    assert shared is not None
    for got, name in zip(shared, QKV):
        assert torch.equal(got, getattr(attn, name)(x))


@pytest.mark.parametrize("env", [S.RDNA_SHARED_QKV_ENV, A.STRIDED_ATTN_ENV])
def test_the_kill_switches_keep_the_stock_processors(monkeypatch, env):
    base._fake_card(monkeypatch, T4)
    _fake_rocm_kernels(monkeypatch)
    monkeypatch.setenv(env, "0")
    model = _native_model()
    levers = _install(model)
    assert "h3_strided_attn" not in levers and A.strided_attention_count(model) == 0


def test_rocm_without_native_qkv_is_unchanged(monkeypatch):
    base._fake_card(monkeypatch, T4)
    _fake_rocm_kernels(monkeypatch)
    model = _native_model(native = False)
    levers = _install(model)
    assert "h3_strided_attn" not in levers and A.strided_attention_count(model) == 0


def test_nvidia_with_native_qkv_is_unchanged(monkeypatch):
    base._fake_card(monkeypatch, T4)
    _fake_rocm_kernels(monkeypatch, rocm = False)
    model = _native_model()
    levers = _install(model)
    assert "h3_strided_attn" not in levers and A.strided_attention_count(model) == 0


def test_a_backend_with_a_pinned_kernel_keeps_its_own_path(monkeypatch):
    """A fused pick (cuDNN on Blackwell) already takes the strided processors with its own pinned kernel."""
    base._fake_card(monkeypatch, (12, 0))
    _fake_rocm_kernels(monkeypatch)
    model = _native_model()
    levers = _install(model)
    assert "h3_strided_attn" in levers
    assert not any(p._unsloth_stock_dispatch for p in _procs(model))


def test_the_stock_dispatch_flag_alone_routes_through_dispatch(monkeypatch):
    """A processor without the flag and without a kernel falls back to the stock processor, as before."""
    base._fake_card(monkeypatch, T4)
    model = base._model()
    assert A.install_strided_attention(model, qk_rope = False) == 4
    inputs = base._inputs(model)
    stock = base._model()
    out, census = base._census(monkeypatch, model, inputs)
    assert census["strided_sdpa"] == 0 and census["stock_norm"] == 8
    with torch.no_grad():
        assert torch.equal(out, stock(**inputs)[0])
    model2 = base._model()
    assert A.install_strided_attention(model2, qk_rope = False, stock_dispatch = True) == 4
    assert all(p._unsloth_stock_dispatch for p in _procs(model2))
    out2, census2 = base._census(monkeypatch, model2, inputs)
    assert census2["strided_sdpa"] == 0 and census2["stock_norm"] == 8
    assert torch.equal(out2, out)
