# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm: the MiniMax-H3 encoder reads a reference video through Conv2d, never through a Conv3d over several frames.
CPU only; ROCm is mocked."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from core.inference import video_minimax_h3_ref_encode as ref_encode
from core.inference import video_minimax_h3_vae as H

H3 = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_minimax_h3")
CausalConv = H3.MiniMaxH3VideoCausalConv3d
STACKED = "rocm_stacked_encoder"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _vae():
    torch.manual_seed(0)
    vae = H3.AutoencoderKLMiniMaxH3(
        block_out_channels = (16, 32),
        layers_per_block = 2,
        spatial_downsample_factors = (2, 2),
        temporal_downsample_factors = (2, 1),
        norm_num_groups = 8,
        latent_channels = 8,
        decoder_num_layers = 1,
        decoder_num_attention_heads = 2,
        decoder_attention_head_dim = 16,
        decoder_num_register_tokens = 2,
        decoder_ffn_mult = 2,
        decoder_rope_dim_ratio = 0.75,
        clip_length = 9,
        token_drop = 1,
        latents_mean = (0.0,) * 8,
        latents_std = (1.0,) * 8,
    ).eval()
    vae.requires_grad_(False)
    vae.tile_sample_min_height = vae.tile_sample_min_width = 16
    vae.tile_sample_min_overlap_height = vae.tile_sample_min_overlap_width = 4
    return vae


@pytest.fixture
def rocm(monkeypatch):
    for name in (H.H3_VAE_FAST_ENV, H.H3_ROCM_SINGLE_FRAME_ENV, "UNSLOTH_H3_ROCM_STACKED_ENCODER"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: True)


@pytest.fixture
def conv3d_frames(monkeypatch):
    """Frames each Conv3d call reads; the 1x1x1 quant_conv behind the encoder needs no work buffer."""
    seen, real = [], F.conv3d

    def spy(x, weight, *args, **kwargs):
        if weight.shape[2] > 1:
            seen.append(x.shape[2])
        return real(x, weight, *args, **kwargs)

    monkeypatch.setattr(F, "conv3d", spy)
    return seen


def _apply(vae, **kwargs):
    kwargs = {"speed_mode": "default", "workflow": "ref2va", "consumer_gpu": True, **kwargs}
    return H.apply_h3_vae_speedups(vae, **kwargs)


def test_a_reference_video_never_reaches_conv3d(rocm, conv3d_frames):
    from diffusers.modular_pipelines.minimax_h3 import encoders

    vae, stock = _vae(), _vae()
    engaged = _apply(vae)
    ref_encode.install_h3_chunked_reference_encode()
    pixels = torch.randint(0, 256, (1, 3, 22, 24, 40), dtype = torch.uint8)
    got = encoders.encode_vae_condition(vae, pixels, MEAN, STD)
    assert [t for t in conv3d_frames if t > 1] == []
    assert STACKED in engaged
    assert H.h3_vae_lever_calls(vae)[STACKED] > 0
    want = encoders.encode_vae_condition(stock, pixels, MEAN, STD)
    assert conv3d_frames
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("stack_bytes", [1, 2**20, 2**40])
@pytest.mark.parametrize(
    "args, frames",
    [
        ((4, 6, 3, 1, 1, 2), 7),
        ((4, 6, 3, (2, 2, 2), 0, 2), 9),
        ((4, 6, 3, (2, 2, 2), 0, 2), 2),
        ((4, 6, 3, (1, 2, 2), 0, 2), 5),
        ((4, 6, (2, 1, 1), (2, 1, 1), 0, 1), 4),
        ((4, 6, 1), 5),
    ],
)
def test_equals_the_conv3d_in_float64(args, frames, stack_bytes):
    torch.manual_seed(1)
    conv = CausalConv(*args).double().requires_grad_(False)
    x = torch.randn(2, 4, frames, 11, 14, dtype = torch.float64)
    got = H._stacked_conv3d(conv, x, stack_bytes)
    torch.testing.assert_close(got, conv(x), rtol = 1e-12, atol = 1e-12)


def test_the_stack_stays_below_its_limit(monkeypatch):
    conv = CausalConv(8, 8, 3, 1, 1, 2).requires_grad_(False)
    sizes, real = [], F.conv2d
    monkeypatch.setattr(
        F,
        "conv2d",
        lambda x, *a, **k: sizes.append(x.numel() * x.element_size()) or real(x, *a, **k),
    )
    limit = 3 * 8 * 18 * 18 * 4 * 4
    H._stacked_conv3d(conv, torch.randn(1, 8, 17, 16, 16), limit)
    assert len(sizes) == 5 and max(sizes) == limit


def test_pictures_and_weights_are_untouched(rocm):
    vae, stock = _vae(), _vae()
    _apply(vae)
    assert {p.dtype for p in vae.encoder.parameters()} == {torch.float32}
    single = copy.deepcopy(stock)
    H._install_rocm_single_frame_encoder(single)
    picture = torch.randn(1, 3, 1, 24, 40)
    assert torch.equal(
        vae.encode(picture).latent_dist.mean, single.encode(picture).latent_dist.mean
    )
    assert H.h3_vae_lever_calls(vae)[STACKED] == 0


@pytest.mark.parametrize("speed_mode", ["default", "eager", "max"])
def test_every_speed_mode_keeps_the_latents(rocm, speed_mode):
    vae, stock = _vae(), _vae()
    engaged = _apply(vae, speed_mode = speed_mode)
    assert STACKED in engaged
    video = torch.randn(1, 3, 9, 24, 40)
    got, want = (v.encode(video).latent_dist.mean for v in (vae, stock))
    torch.testing.assert_close(got, want, rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("case", ["switch", "off", "t2va", "nvidia", "mps", "cpu"])
def test_every_other_load_keeps_its_path(rocm, monkeypatch, conv3d_frames, case):
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_H3_ROCM_STACKED_ENCODER", "0")
    if case in ("nvidia", "mps", "cpu"):
        monkeypatch.setattr(H, "is_rocm_torch", lambda _torch: False)
        monkeypatch.setattr(H, "cuda_fast_path_available", lambda vae = None: False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: case == "nvidia")
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: case == "mps")
    vae, stock = _vae(), _vae()
    engaged = _apply(
        vae,
        speed_mode = "off" if case == "off" else "default",
        workflow = "t2va" if case == "t2va" else "ref2va",
    )
    assert STACKED not in engaged
    video = torch.randn(1, 3, 9, 24, 40)
    got = vae.encoder(video)
    assert max(conv3d_frames) > 1
    assert torch.equal(got, stock.encoder(video))
