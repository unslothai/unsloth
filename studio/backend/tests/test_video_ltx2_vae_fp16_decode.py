# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.x on a card without bf16 (T4, RTX 20) decodes its video in fp16, not in the fp32 the denoiser is widened to
(CPU, tiny real VAE)."""

from __future__ import annotations

import sys
import threading
import types

import pytest
import torch

diffusers = pytest.importorskip("diffusers")  # Backend CI has no diffusers
from .test_vae_fused_storage_cast import _tiny_ltx2
from .test_video_backend import VideoBackend, _FakeTransformer, fake_runtime  # noqa: F401

from core.inference import diffusion_flux3_half_attn as cards
from core.inference import (
    diffusion_memory,
    diffusion_speed,
    diffusion_vae_oom,
    video_ltx2_vae_tiles,
    video_vae_untiled,
)
from core.inference import video_ltx25_lowram as lowram
from core.inference.video_families import _FAMILIES

LTX25 = next(f for f in _FAMILIES if f.name == "ltx-2.5")
LTX2 = next(f for f in _FAMILIES if f.name == "ltx-2")
F16, F32, BF16 = torch.float16, torch.float32, torch.bfloat16


@pytest.fixture(autouse = True)
def turing(monkeypatch):
    # a video load sets this flag for the whole process
    monkeypatch.setattr(diffusion_memory, "_WSL2_VIDEO_LOAD", threading.Event())
    monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.setattr(diffusion_speed, "_fp16_compile_capable", lambda target: True)
    monkeypatch.setattr(diffusion_speed, "_enable_cudnn_benchmark", lambda *a, **k: False)
    monkeypatch.setattr(diffusion_speed, "_enable_fp16_accumulation", lambda *a, **k: False)


def _target():
    return types.SimpleNamespace(
        device = "cuda", backend = "cuda", torch_device = "cuda:0", dtype = F32, ordinal = None,
        supports_default_torch_compile = False,
    )  # fmt: skip


def _pipe(route = "dense"):
    """``dense``: the fp32 load. ``lowram``: bf16 storage with a cast to fp32 per layer. ``bf16``: a newer card."""
    vae = _tiny_ltx2().to(BF16)
    pipe = types.SimpleNamespace(vae = vae, transformer = types.SimpleNamespace())
    if route == "dense":
        vae.to(F32)
    elif route == "lowram":
        lowram.upcast_compute_(pipe, F32)
    return pipe


def _speed(
    pipe,
    family = LTX25,
    mode = "default",
):
    return diffusion_speed.apply_speed_optims(
        pipe, _target(), is_gguf = True, family = family, speed_mode = mode
    )["vae_fp16_decode"]


def _decode(pipe):
    """Through the decode layers a video load installs."""
    # not kept in the module: test_video_ltx2_lean_connectors counts live tensors of this very size
    latent = torch.randn(1, 16, 3, 4, 6, generator = torch.Generator().manual_seed(1))
    vae = pipe.vae
    vae.enable_tiling()
    video_ltx2_vae_tiles.install(vae)
    video_vae_untiled.install_untiled_decode(pipe, "ltx-2.5")
    with torch.inference_mode():
        return vae.decode(latent.to(vae.dtype), None, return_dict = False)[0]


@pytest.mark.parametrize("family", [LTX25, LTX2], ids = lambda f: f.name)
@pytest.mark.parametrize("route", ["dense", "lowram"])
def test_the_decoder_runs_in_fp16(route, family):
    want = _decode(_pipe())
    pipe = _pipe(route)
    assert _speed(pipe, family) is True
    vae = pipe.vae
    assert {p.dtype for p in vae.decoder.parameters()} == {F16}
    assert vae.dtype is F32  # the encoder, which start frames go through
    assert video_vae_untiled._decoder_itemsize(vae) == 2  # the decode is priced at what it runs
    got = _decode(pipe)
    assert want.dtype is F32 and got.dtype is F16

    def error(video):
        return float((video.float() - want).pow(2).mean().sqrt() / want.std())

    assert error(got) < 2e-3 < error(_decode(_pipe("bf16")))
    with torch.inference_mode():
        assert vae.encode(torch.zeros(1, 3, 1, 64, 64))[0].mode().dtype is F32


def test_the_norm_squares_large_values_in_fp32():
    pipe = _pipe()
    _speed(pipe)
    norm = pipe.vae.decoder.norm_out
    x = torch.randn(1, 8, 2, 3, 3) * 600  # real clips reach about 1,700
    got = type(norm).forward(norm, x.to(F16))
    assert got.dtype is F16
    torch.testing.assert_close(got.float(), norm(x), rtol = 2e-3, atol = 1e-3)
    assert norm(x.to(BF16)).dtype is BF16


def test_only_this_decoder_gets_the_norm():
    from diffusers.models.autoencoders import autoencoder_kl_ltx2 as stock

    other, before = _pipe(), stock.PerChannelRMSNorm.forward
    pipe = _pipe()
    _speed(pipe)
    assert _speed(pipe) is True  # again on the same decoder: nothing is stacked
    assert stock.PerChannelRMSNorm.forward is before
    kinds = {type(m) for m in pipe.vae.decoder.modules() if type(m).__name__ == "PerChannelRMSNorm"}
    assert len(kinds) == 1 and kinds != {stock.PerChannelRMSNorm}
    assert next(iter(kinds)).__mro__[1] is stock.PerChannelRMSNorm
    for part in (pipe.vae.encoder, other.vae):
        assert {type(m) for m in part.modules() if type(m).__name__ == "PerChannelRMSNorm"} == {
            stock.PerChannelRMSNorm
        }


@pytest.mark.parametrize("why", ["bf16 card", "no tensor cores", "switch", "speed off", "bf16 vae"])
def test_everything_else_keeps_its_decoder(monkeypatch, why):
    if why == "bf16 card":
        monkeypatch.setattr(cards, "fp16_only_tensor_core_gpu", lambda device = "cuda": False)
    elif why == "no tensor cores":
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "NVIDIA GeForce GTX 1660 Ti")
    elif why == "switch":
        monkeypatch.setenv("UNSLOTH_VIDEO_VAE_HALF", "0")
    pipe = _pipe("bf16" if why == "bf16 vae" else "lowram")
    assert _speed(pipe, mode = "off" if why == "speed off" else "default") is False
    assert {p.dtype for p in pipe.vae.decoder.parameters()} == {BF16}
    assert _decode(pipe).dtype is (BF16 if why == "bf16 vae" else F32)


@pytest.mark.parametrize("route", ["dense", "lowram"])
def test_a_non_finite_decode_is_done_again_in_fp32(route):
    want = _decode(_pipe())
    pipe = _pipe(route)
    _speed(pipe)
    conv = pipe.vae.decoder.conv_in
    conv.register_forward_hook(lambda m, a, out: out * float("inf") if out.dtype is F16 else out)
    for _ in range(2):
        got = _decode(pipe)
        assert got.dtype is F32
        torch.testing.assert_close(got, want, rtol = 0, atol = 1e-4)


def test_the_fp32_repeat_survives_running_out_of_memory_while_widening(monkeypatch):
    want = _decode(_pipe())
    pipe = _pipe()
    _speed(pipe)
    decoder = pipe.vae.decoder
    decoder.conv_in.register_forward_hook(
        lambda m, a, out: out * float("inf") if out.dtype is F16 else out
    )
    diffusion_vae_oom.install(pipe.vae, None, pipe = pipe)
    apply, refused = torch.nn.Module._apply, []

    def full_once(self, *args, **kwargs):
        if self is decoder.conv_out.conv and not refused:
            refused.append(True)
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return apply(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "_apply", full_once)
    got = _decode(pipe)
    assert refused and got.dtype is F32
    torch.testing.assert_close(got, want, rtol = 0, atol = 1e-4)


@pytest.fixture
def real():
    return _pipe("lowram")  # built before ``fake_runtime`` swaps torch and diffusers


@pytest.mark.parametrize("speed_mode, on", [(None, True), ("off", False)])
def test_a_gguf_load_reaches_it(real, fake_runtime, monkeypatch, tmp_path, speed_mode, on):  # noqa: F811
    from core.inference import video, video_ltx25, video_ltx25_qk_rope, video_ltx25_stg_gates

    # Both cache processor classes bound to the torch they first see, here the fake one.
    monkeypatch.setattr(video_ltx25_qk_rope, "install_ltx2_fused_qk_rope", lambda *a, **k: 0)
    monkeypatch.setattr(video_ltx25_stg_gates, "install_ltx2_stg_gates", lambda *a, **k: 0)
    monkeypatch.setattr(video, "apply_memory_plan", lambda *a, **k: ("none", False))
    monkeypatch.setattr(video_ltx25, "load_ltx25_transformer", lambda *a, **k: _FakeTransformer())
    monkeypatch.setattr(video_ltx25, "load_latent_upsampler", lambda *a, **k: None)
    seen = []

    def on_a_t4(_fake_pipe, _cpu_target, **kwargs):
        # the load's own family, format and speed on a real VAE and the real torch
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "torch", torch)
            patch.setitem(sys.modules, "diffusers", diffusers)
            applied = diffusion_speed.apply_speed_optims(real, _target(), **kwargs)
        seen.append({p.dtype for p in real.vae.decoder.parameters()})
        return applied

    monkeypatch.setattr(video, "apply_speed_optims", on_a_t4)
    (tmp_path / "ltx-2.5-22b-distilled-Q4_K_M.gguf").write_bytes(b"weights")
    status = VideoBackend().load_pipeline(
        str(tmp_path),
        gguf_filename = "ltx-2.5-22b-distilled-Q4_K_M.gguf",
        base_repo = "Lightricks/LTX-2.5-Diffusers",
        family_override = "ltx-2.5",
        speed_mode = speed_mode,
    )
    assert status["loaded"] is True
    assert ("vae_fp16_decode" in status["speed_optims"]) is on
    assert seen == [{F16 if on else BF16}]
