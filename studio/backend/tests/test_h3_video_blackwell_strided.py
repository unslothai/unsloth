# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video: Blackwell ``auto`` names cuDNN for the strided processors, so they and Auto INT8 attention over
them install where native SDPA already dispatches cuDNN (sm100). CPU only: capability and SDPA probes faked; the
attention block of ``_load_h3_modular_pipeline`` runs as written in video.py on a tiny real H3 transformer."""

from __future__ import annotations

import logging
import sys
import textwrap
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
pytest.importorskip("accelerate")

import core.inference.diffusion_attention as att  # noqa: E402
from core.inference import diffusion_int8_attention as int8_attention  # noqa: E402
from core.inference import video as V  # noqa: E402
from core.inference import video_minimax_h3_attn as A  # noqa: E402
from core.inference import video_minimax_h3_qknorm as Q  # noqa: E402

CUDNN = int(torch.nn.attention.SDPBackend.CUDNN_ATTENTION)
FLASH = int(torch.nn.attention.SDPBackend.FLASH_ATTENTION)
_START = "attention_engaged = apply_attention_backend("
_END = "if not h3_int8_modules:"


@pytest.fixture(autouse = True)
def _restore_backend():
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry

    active = _AttentionBackendRegistry._active_backend
    yield
    _AttentionBackendRegistry.set_active_backend(active)


def _fake_card(
    monkeypatch,
    cap,
    native_cudnn = True,
):
    att._NATIVE_DISPATCH_CACHE.clear()
    att._NATIVE_FLASH_CACHE.clear()
    for env in (
        att.BLACKWELL_NATIVE_ATTN_ENV,
        att.NATIVE_FLASH_ATTN_ENV,
        A.STRIDED_ATTN_ENV,
        A.ATTN_ARCH_ENV,
        Q.QK_ROPE_ENV,
        int8_attention.INT8_ATTENTION_ENV,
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
        lambda device, dtype, dim, masked = False: CUDNN if native_cudnn and dim <= 128 else FLASH,
    )
    monkeypatch.setattr(A, "_capability", lambda device = None: cap)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    model = h3.MiniMaxH3Transformer3DModel(
        num_attention_heads = 2,
        attention_head_dim = 32,
        hidden_size = 64,
        num_layers = 2,
        num_refiner_layers = 1,
        ffn_dim = 128,
        in_channels = 4,
        audio_in_channels = 4,
        patch_size = (1, 2, 2),
        text_dim = 32,
        freq_dim = 32,
        time_embed_hidden_dim = 64,
        time_embed_dim = 32,
        rope_freq_dim = 4,
    )
    return model.eval().to(torch.bfloat16)


def _inputs(
    n_text = 5,
    n_video = 8,
    n_audio = 3,
) -> dict:
    g = torch.Generator().manual_seed(1)
    seq = n_text + n_video + n_audio
    text_idx = torch.arange(0, n_text)
    video_idx = torch.arange(n_text, n_text + n_video)
    audio_idx = torch.arange(n_text + n_video, seq)
    tags = torch.zeros(seq, dtype = torch.long)
    tags[text_idx] = 1
    tags[audio_idx] = 2
    return dict(
        hidden_states = torch.randn(1, n_video, 16, generator = g).to(torch.bfloat16),
        audio_hidden_states = torch.randn(1, n_audio, 4, generator = g).to(torch.bfloat16),
        encoder_hidden_states = torch.randn(1, n_text, 32, generator = g).to(torch.bfloat16),
        timestep = torch.tensor([0.7, 0.2]),
        timestep_indices = torch.randint(0, 2, (seq,), generator = g),
        token_tags = tags,
        position_ids = torch.randint(0, 6, (seq, 3), generator = g),
        video_indices = video_idx,
        audio_indices = audio_idx,
        text_indices = text_idx,
        return_dict = False,
    )


def _block_source() -> str:
    src = (_BACKEND / "core" / "inference" / "video.py").read_text(encoding = "utf-8")
    h3_src = src[src.index("def _load_h3_modular_pipeline(") :]
    start = h3_src.index(_START)
    end = h3_src.index(_END, start)
    line_start = h3_src.rindex("\n", 0, start) + 1
    return textwrap.dedent(h3_src[line_start:end])


def _run_block(
    monkeypatch,
    *,
    attention_backend = None,
    speed = None,
    hosted_int8 = True,
    cap = (10, 0),
):
    """Run video.py's H3 attention block (apply backend, strided install, INT8 install) as written."""
    auto_calls = []
    monkeypatch.setattr(
        int8_attention,
        "install_family_auto",
        lambda transformer, **kw: auto_calls.append(transformer) or 7,
    )
    monkeypatch.setattr(
        int8_attention,
        "install_int8_attention",
        lambda transformer, **kw: pytest.fail("forced INT8 was not requested"),
    )
    pipe = types.SimpleNamespace(transformer = _tiny_model())
    target = types.SimpleNamespace(device = "cuda", dtype = torch.bfloat16)
    speed = V.SPEED_DEFAULT if speed is None else speed
    backend = att.select_attention_backend(
        target, attention_backend, speed_active = speed != V.SPEED_OFF
    )
    backend = A.h3_attention_backend(backend, requested = attention_backend, target = target)
    policy = int8_attention.resolve_policy(None)
    gate = A.h3_int8_load_gate(
        mode = policy.mode,
        attention_backend = attention_backend,
        auto_attention = att._auto_request(attention_backend),
        speed_on = speed != V.SPEED_OFF,
        hosted_int8 = hosted_int8,
        comfy_checkpoint = False,
        adapters = False,
        capability = cap,
    )
    ns = dict(
        # the block imports siblings relatively
        __name__ = V.__name__,
        __package__ = V.__package__,
        types = types,
        apply_attention_backend = att.apply_attention_backend,
        speed_view = V._denoiser_view(pipe, "transformer"),
        h3_attn_backend = backend,
        logger = logging.getLogger("test_h3_video_blackwell_strided"),
        h3_probe_target = target,
        int8_attention = int8_attention,
        h3_policy = policy,
        h3_fallback = None,
        pipe = pipe,
        denoiser_component = "transformer",
        effective_speed = speed,
        SPEED_OFF = V.SPEED_OFF,
        STRIDED_ATTN_ENV = A.STRIDED_ATTN_ENV,
        _enabled = A._enabled,
        strided_install_backend = A.strided_install_backend,
        install_strided_attention = A.install_strided_attention,
        strided_attention_count = A.strided_attention_count,
        h3_attn_levers = (),
        int8_forced = gate.forced,
        int8_auto = gate.auto,
        h3_torch_device = "cuda:0",
        dtype = torch.bfloat16,
        device = "cuda",
    )
    exec(compile(_block_source(), "video.py:h3_attention_block", "exec"), ns)
    ns["auto_calls"] = auto_calls
    return ns


def _census(model):
    """One forward: SDPA calls from the strided processor (True = unwrapped) and fused q/k norm + RoPE op calls."""
    sdpa_calls = []
    real_sdpa = torch.nn.functional.scaled_dot_product_attention

    def counting_sdpa(*args, **kwargs):
        caller = sys._getframe(1).f_locals.get("self")
        if type(caller).__name__ == "UnslothH3StridedAttnProcessor":
            sdpa_calls.append(
                torch.backends.cuda.flash_sdp_enabled() and torch.backends.cuda.math_sdp_enabled()
            )
        return real_sdpa(*args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = counting_sdpa
    try:
        with torch.no_grad():
            out = model(**_inputs())
    finally:
        torch.nn.functional.scaled_dot_product_attention = real_sdpa
    return sdpa_calls, out


def test_block_source_is_found():
    src = _block_source()
    assert "install_strided_attention(" in src and "install_family_auto(" in src


def test_sm100_auto_names_cudnn_and_installs_strided_then_auto_int8(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    ns = _run_block(monkeypatch)
    model = ns["pipe"].transformer
    assert ns["attention_engaged"] == "_native_cudnn"
    assert getattr(model, att.NATIVE_KERNEL_ATTR) is True
    assert ns["strided_installed"] is True
    assert A.strided_attention_count(model) == len(A._h3_attention_modules(model)) > 0
    assert "h3_strided_attn" in ns["h3_attn_levers"]
    # Auto INT8 attention is gated on the strided processors: it now reaches its race
    assert ns["auto_calls"] == [model]
    assert ns["h3_int8_modules"] == 7


def test_sm100_strided_processors_call_sdpa_unwrapped(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    model = _run_block(monkeypatch, hosted_int8 = False)["pipe"].transformer
    calls, _ = _census(model)
    n = len(A._h3_attention_modules(model))
    assert len(calls) == n > 0
    assert all(
        calls
    )  # the native-kernel tag: no sdpa_kernel wrapper, native SDPA picks cuDNN itself


def test_sm100_bf16_without_hosted_int8_installs_strided_only(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    ns = _run_block(monkeypatch, hosted_int8 = False)
    assert ns["attention_engaged"] == "_native_cudnn"
    assert ns["strided_installed"] is True
    assert ns["auto_calls"] == []
    assert ns["h3_int8_modules"] == 0


def test_strided_kill_switch_keeps_native_and_stock_processors(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    monkeypatch.setenv(A.STRIDED_ATTN_ENV, "0")
    ns = _run_block(monkeypatch)
    assert ns["attention_engaged"] is None
    assert ns["strided_installed"] is False
    assert ns["auto_calls"] == []


def test_speed_off_keeps_native_and_stock_processors(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    ns = _run_block(monkeypatch, speed = V.SPEED_OFF)
    assert ns["attention_engaged"] is None
    assert ns["strided_installed"] is False
    assert ns["auto_calls"] == []


def test_blackwell_native_env_off_keeps_the_real_pin(monkeypatch):
    _fake_card(monkeypatch, (10, 0))
    monkeypatch.setenv(att.BLACKWELL_NATIVE_ATTN_ENV, "0")
    ns = _run_block(monkeypatch)
    model = ns["pipe"].transformer
    assert ns["attention_engaged"] == "_native_cudnn"
    assert getattr(model, att.NATIVE_KERNEL_ATTR) is False
    assert ns["strided_installed"] is True
    assert ns["auto_calls"] == [model]


@pytest.mark.parametrize("requested", ["native", "sdpa"])
def test_explicit_native_pick_keeps_native(monkeypatch, requested):
    _fake_card(monkeypatch, (10, 0))
    ns = _run_block(monkeypatch, attention_backend = requested)
    assert ns["attention_engaged"] is None
    assert ns["strided_installed"] is False
    assert ns["auto_calls"] == []


def test_card_where_native_does_not_run_cudnn_is_unchanged(monkeypatch):
    # e.g. sm120: torch's own dispatch is flash, so auto pins cuDNN through sdpa_kernel as before
    _fake_card(monkeypatch, (12, 0), native_cudnn = False)
    ns = _run_block(monkeypatch)
    model = ns["pipe"].transformer
    assert ns["attention_engaged"] == "_native_cudnn"
    assert getattr(model, att.NATIVE_KERNEL_ATTR) is False
    assert ns["strided_installed"] is True
