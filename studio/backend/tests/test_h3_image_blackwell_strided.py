# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Blackwell ``auto`` names cuDNN for the H3-Image strided processors. CPU only: capability and SDPA probes faked."""

from __future__ import annotations

import copy
import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

import core.inference.diffusion_attention as att  # noqa: E402
from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_speed as S  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402
from core.inference import video_minimax_h3_qknorm as Q  # noqa: E402

CUDNN = int(torch.nn.attention.SDPBackend.CUDNN_ATTENTION)
FLASH = int(torch.nn.attention.SDPBackend.FLASH_ATTENTION)


@pytest.fixture(autouse = True)
def _picture_one_at_its_own_size(monkeypatch):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_SOURCE_RESIZE", "0")


@pytest.fixture(autouse = True)
def _restore_backend():
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    active = _AttentionBackendRegistry._active_backend
    yield
    _AttentionBackendRegistry.set_active_backend(active)


def _fake_card(monkeypatch, cap):
    att._NATIVE_DISPATCH_CACHE.clear()
    att._NATIVE_FLASH_CACHE.clear()
    for env in (
        att.BLACKWELL_NATIVE_ATTN_ENV,
        att.NATIVE_FLASH_ATTN_ENV,
        A.STRIDED_ATTN_ENV,
        S.QK_ROPE_ENV,
        Q.QK_ROPE_ENV,
        S.STREAMED_GEMM_ENV,
    ):
        monkeypatch.delenv(env, raising = False)
    monkeypatch.setenv(att.CUDNN_HEAD_DIM_PROBE_ENV, "0")
    monkeypatch.setattr(att, "_is_cuda_nvidia", lambda target: True)
    monkeypatch.setattr(att, "_cuda_capability", lambda: cap)
    monkeypatch.setattr(att, "_indexed_cuda_device", lambda device: "cuda:0")
    monkeypatch.setattr(att, "_device_capability", lambda device: cap)
    monkeypatch.setattr(att, "guard_rocm_fused_sdpa", lambda target, logger = None: None)
    monkeypatch.setattr(att, "install_rocm_contiguous_kv", lambda target: False)
    monkeypatch.setattr(
        att,
        "_native_sdp_choice",
        lambda device, dtype, dim, masked = False: CUDNN if dim <= 128 else FLASH,
    )
    monkeypatch.setattr(A, "_capability", lambda device = None: cap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


class _Dit:
    def __init__(self, head_dim = 128):
        self.config = {"attention_head_dim": head_dim}
        self.set_to = None

    def set_attention_backend(self, name):
        self.set_to = name


def _target():
    return types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)


def _model():
    import _minimax_h3_image_tiny as tiny

    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(0)
    model = h3i.transformer_class()(**cfg).eval()
    tiny.randomize(model, 0)
    return model.to(torch.bfloat16)


def _inputs(
    model,
    n_text = 5,
    lh = 8,
    lw = 8,
):
    g = torch.Generator().manual_seed(1)
    patch = tuple(model.config.patch_size)
    tags = torch.full((n_text,), h3i.H3_IMAGE_TEXT_TAG, dtype = torch.long)
    pos, tags, image_idx, text_idx, _n_ref = h3i.build_packed_layout(tags, [], lh, lw, patch)
    seq = int(image_idx.numel() + text_idx.numel())
    unique, index = h3i.row_timestep_plan(torch.tensor([0.75]), seq, image_idx[:0])[0]
    noise = torch.randn((1, 24, 1, lh, lw), generator = g)
    text_dim = int(model.context_embedder.in_features)
    return dict(
        hidden_states = h3i.patchify(noise, patch)[None].to(torch.bfloat16),
        encoder_hidden_states = torch.randn(1, n_text, text_dim, generator = g).to(torch.bfloat16),
        timestep = unique,
        timestep_indices = index,
        token_tags = tags,
        position_ids = pos,
        image_indices = image_idx,
        text_indices = text_idx,
        pdd_step_index = 0,
        return_dict = False,
    )


def _install(attention_backend = None):
    pipe = type("P", (), {})()
    pipe.transformer = _model()
    pipe._unsloth_h3_streamers = []
    plan = type("Plan", (), {"placement": "dit_resident"})()
    levers = S._install(pipe, plan, "cuda", None, attention_backend = attention_backend)
    return pipe, levers


def _census(monkeypatch, model, inputs):
    sdpa_calls = []
    real_sdpa = torch.nn.functional.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        caller = sys._getframe(1).f_locals.get("self")
        if type(caller).__name__ == "UnslothH3StridedAttnProcessor":
            # a cuDNN pin turns the flash and math flags off, so both on means unwrapped
            sdpa_calls.append(
                torch.backends.cuda.flash_sdp_enabled() and torch.backends.cuda.math_sdp_enabled()
            )
        return real_sdpa(*args, **kwargs)

    norm_calls = []
    hooks = [
        m.register_forward_hook(lambda *a: norm_calls.append(1))
        for name, m in model.named_modules()
        if name.endswith((".norm_q", ".norm_k"))
    ]
    before = sum(Q.STATS.values())
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", counting_sdpa)
    try:
        with torch.no_grad():
            out = model(**inputs)[0]
    finally:
        monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", real_sdpa)
        for h in hooks:
            h.remove()
    return out, {
        "strided_sdpa": len(sdpa_calls),
        "unwrapped": sum(sdpa_calls),
        "stock_norm": len(norm_calls),
        "qk_rope_op": sum(Q.STATS.values()) - before,
    }


@pytest.mark.parametrize("cap", [(10, 0), (12, 0)])
def test_auto_names_cudnn_for_strided_processors_on_blackwell(monkeypatch, cap):
    _fake_card(monkeypatch, cap)
    dit = _Dit(128)
    pick = att.select_attention_backend(_target(), "auto", speed_active = True)
    engaged = att.apply_attention_backend(
        types.SimpleNamespace(transformer = dit), pick, target = _target(), strided_processors = True
    )
    assert engaged == "_native_cudnn" and type(engaged) is str
    assert dit.set_to == "_native_cudnn"
    assert getattr(dit, att.NATIVE_KERNEL_ATTR) is True
    assert getattr(dit, att.ATTENTION_BACKEND_ATTR) == "_native_cudnn"
    assert att.attention_status_reason(None, engaged) == "cuDNN fused attention upgrade"


@pytest.mark.parametrize("cap", [(10, 0), (12, 0)])
def test_other_callers_still_leave_native_on_blackwell(monkeypatch, cap):
    _fake_card(monkeypatch, cap)
    dit = _Dit(128)
    pick = att.select_attention_backend(_target(), "auto", speed_active = True)
    engaged = att.apply_attention_backend(
        types.SimpleNamespace(transformer = dit), pick, target = _target()
    )
    assert engaged is None and dit.set_to in (None, "native")
    assert getattr(dit, att.NATIVE_KERNEL_ATTR) is False


@pytest.mark.parametrize(
    "case", ["explicit_cudnn", "blackwell_kill_switch", "hopper", "head_dim_256"]
)
def test_a_real_pin_is_never_marked_native(monkeypatch, case):
    _fake_card(monkeypatch, (9, 0) if case == "hopper" else (10, 0))
    if case == "blackwell_kill_switch":
        monkeypatch.setenv(att.BLACKWELL_NATIVE_ATTN_ENV, "0")
    dit = _Dit(256 if case == "head_dim_256" else 128)
    pick = att.select_attention_backend(
        _target(), "cudnn" if case == "explicit_cudnn" else "auto", speed_active = True
    )
    engaged = att.apply_attention_backend(
        types.SimpleNamespace(transformer = dit), pick, target = _target(), strided_processors = True
    )
    assert engaged == "_native_cudnn" and dit.set_to == "_native_cudnn"
    assert getattr(dit, att.NATIVE_KERNEL_ATTR) is False


def test_auto_names_flash_where_native_flash_is_measured_faster(monkeypatch):
    _fake_card(monkeypatch, (8, 0))
    monkeypatch.setattr(att, "_native_flash_measured_faster", lambda pipe, target: True)
    dit = _Dit(128)
    pick = att.select_attention_backend(_target(), "auto", speed_active = True)
    pipe = types.SimpleNamespace(transformer = dit)
    assert att.apply_attention_backend(pipe, pick, target = _target()) is None
    engaged = att.apply_attention_backend(pipe, pick, target = _target(), strided_processors = True)
    assert engaged == "_native_flash" and dit.set_to == "_native_flash"
    assert getattr(dit, att.NATIVE_KERNEL_ATTR) is True


@pytest.mark.parametrize("cap", [(10, 0), (12, 0)])
def test_blackwell_installs_strided_attention_and_fused_qk_rope(monkeypatch, cap):
    _fake_card(monkeypatch, cap)
    pipe, levers = _install()
    model = pipe.transformer
    assert "attention=_native_cudnn" in levers
    assert "h3_strided_attn" in levers and "h3_qk_rope" in levers
    assert A.strided_attention_count(model) == 4
    procs = [m.processor for m in A._h3_attention_modules(model)]
    assert all(p._unsloth_qk_rope and p._unsloth_native_kernel for p in procs)
    assert all(A._backend_value(p._attention_backend) == "_native_cudnn" for p in procs)

    stock = _model()
    inputs = _inputs(model)
    out, census = _census(monkeypatch, model, inputs)
    assert census == {"strided_sdpa": 4, "unwrapped": 4, "stock_norm": 4, "qk_rope_op": 4}
    with torch.no_grad():
        want = stock(**inputs)[0]
    assert torch.equal(out, want)


@pytest.mark.parametrize("cap", [(10, 0), (12, 0)])
def test_strided_kill_switch_leaves_native_on_blackwell(monkeypatch, cap):
    _fake_card(monkeypatch, cap)
    monkeypatch.setenv(A.STRIDED_ATTN_ENV, "0")
    pipe, levers = _install()
    assert not any(lv.startswith("attention=") for lv in levers)
    assert "h3_strided_attn" not in levers and "h3_qk_rope" not in levers
    assert A.strided_attention_count(pipe.transformer) == 0
    _out, census = _census(monkeypatch, pipe.transformer, _inputs(pipe.transformer))
    assert census["strided_sdpa"] == 0 and census["qk_rope_op"] == 0 and census["stock_norm"] == 8


def test_qk_rope_kill_switch_keeps_the_strided_layout(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    monkeypatch.setenv(S.QK_ROPE_ENV, "0")
    pipe, levers = _install()
    assert "h3_strided_attn" in levers and "h3_qk_rope" not in levers
    _out, census = _census(monkeypatch, pipe.transformer, _inputs(pipe.transformer))
    assert census["strided_sdpa"] == 4 and census["qk_rope_op"] == 0 and census["stock_norm"] == 8


@pytest.mark.parametrize("request_name", ["native", "sdpa"])
def test_an_explicit_native_pick_still_wins_on_blackwell(monkeypatch, request_name):
    _fake_card(monkeypatch, (10, 0))
    pipe, levers = _install(attention_backend = request_name)
    assert "h3_strided_attn" not in levers and A.strided_attention_count(pipe.transformer) == 0


def test_an_explicit_cudnn_pick_keeps_its_pinned_kernel_on_blackwell(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    pipe, levers = _install(attention_backend = "cudnn")
    assert "attention=_native_cudnn" in levers and "h3_qk_rope" in levers
    procs = [m.processor for m in A._h3_attention_modules(pipe.transformer)]
    assert len(procs) == 4 and not any(p._unsloth_native_kernel for p in procs)


def test_an_explicit_cudnn_repick_on_a_loaded_model_pins_the_existing_processors(monkeypatch):
    # auto installs the processors unwrapped; a later explicit cuDNN pick reuses them and must pin cuDNN on each call
    _fake_card(monkeypatch, (10, 0))
    pipe, levers = _install()
    model = pipe.transformer
    procs = [m.processor for m in A._h3_attention_modules(model)]
    assert "h3_strided_attn" in levers and len(procs) == 4
    assert all(p._unsloth_native_kernel for p in procs)
    engaged = att.apply_attention_backend(pipe, "_native_cudnn", target = _target())
    assert engaged == "_native_cudnn" and getattr(model, att.NATIVE_KERNEL_ATTR) is False
    assert A.install_strided_attention(model) == 0
    assert [m.processor for m in A._h3_attention_modules(model)] == procs
    assert not any(p._unsloth_native_kernel for p in procs)

    pinned = []

    def recording_sdpa(q, k, v, *args, **kwargs):
        # CPU has no cuDNN kernel: record the pin, then compute with the math reference
        pinned.append(
            not torch.backends.cuda.flash_sdp_enabled()
            and not torch.backends.cuda.math_sdp_enabled()
        )
        return torch.ops.aten._scaled_dot_product_attention_math(q, k, v)[0]

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
    with torch.no_grad():
        model(**_inputs(model))
    assert pinned == [True] * 4


def test_a_gradient_forward_through_the_strided_processors_keeps_a_backward(monkeypatch):
    # the fused q/k norm + rope op has no autograd formula: gradient calls take the stock norm + rope
    _fake_card(monkeypatch, (10, 0))
    pipe, levers = _install()
    model = pipe.transformer
    assert "h3_qk_rope" in levers
    stock = _model()
    inputs = _inputs(model)
    before = sum(Q.STATS.values())
    out = model(**inputs)[0]
    assert sum(Q.STATS.values()) == before
    out.float().square().mean().backward()
    stock(**inputs)[0].float().square().mean().backward()
    for (name, p), q in zip(model.named_parameters(), stock.parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.equal(p.grad, q.grad), name
