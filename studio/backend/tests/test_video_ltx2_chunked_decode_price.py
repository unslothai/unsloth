# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Admission must cover the measured peak: the chunk workspace raises 768x512x49 from 974 to at least 1125 MiB."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "AutoencoderKLLTX2Video"):
    pytest.skip(
        reason = "installed diffusers predates AutoencoderKLLTX2Video (LTX-2 VAE)",
        allow_module_level = True,
    )

from core.inference import diffusion_vae_fused as F  # noqa: E402
from core.inference import video_ltx2_vae_tiles as vt  # noqa: E402
from core.inference import video_vae_untiled as U  # noqa: E402

_LTX25_VAE = dict(
    in_channels = 3, out_channels = 3, latent_channels = 128, block_out_channels = (256, 512, 1024, 1024),
    decoder_block_out_channels = (256, 512, 512, 1024), layers_per_block = (4, 6, 4, 2, 2),
    decoder_layers_per_block = (4, 6, 4, 2, 2), spatio_temporal_scaling = (True,) * 4,
    decoder_spatio_temporal_scaling = (True,) * 4, decoder_inject_noise = (False,) * 5,
    downsample_type = ("spatial", "temporal", "spatiotemporal", "spatiotemporal"),
    upsample_type = ("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
    upsample_residual = (False,) * 4, upsample_factor = (2, 2, 1, 2), timestep_conditioning = False,
    patch_size = 4, patch_size_t = 1, resnet_norm_eps = 1e-6, encoder_causal = True, decoder_causal = False,
    encoder_spatial_padding_mode = "zeros", decoder_spatial_padding_mode = "zeros",
    spatial_compression_ratio = 32, temporal_compression_ratio = 8,
)  # fmt: skip

# Peak MiB over pre-decode memory (B200, fused, frame-chunked, untiled); key: (dtype, width, height, frames, budget).
MEASURED_CHUNKED_MIB = {
    ("bf16", 512, 320, 25, "min"): 183.8,
    ("bf16", 768, 512, 49, "default"): 1125.0,
    ("bf16", 768, 512, 49, "min"): 801.0,
    ("bf16", 1280, 704, 49, "default"): 2083.1,
    ("bf16", 1280, 704, 49, "min"): 1835.6,
    ("bf16", 1280, 704, 121, "default"): 4558.1,
    ("bf16", 1280, 704, 121, "min"): 4310.6,
    ("fp32", 512, 320, 25, "min"): 382.5,
    ("fp32", 768, 512, 49, "default"): 1872.3,
    ("fp32", 768, 512, 49, "min"): 1619.5,
    ("fp32", 1280, 704, 49, "default"): 3771.3,
    ("fp32", 1280, 704, 49, "min"): 3689.0,
    ("fp32", 1280, 704, 121, "default"): 8721.3,
    ("fp32", 1280, 704, 121, "min"): 8639.0,
}
MEASURED_ONE_PASS_MIB = {"bf16": 286.2, "fp32": 586.5}
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _mark_fused(fn):
    fn._unsloth_vae_fused = True
    return fn


@pytest.fixture(scope = "module")
def vaes():
    out = {}
    for name, dtype in _DTYPES.items():
        with torch.device("meta"):
            vae = diffusers.AutoencoderKLLTX2Video(**_LTX25_VAE).to(dtype)
        vae.enable_tiling()
        assert vt.install(vae)
        for m in vae.decoder.modules():
            if type(m).__name__ == "LTX2VideoUpsampler3d":
                m.forward = _mark_fused(lambda x, causal = True: x)
        vae._unsloth_vae_fused_installed = 1
        out[name] = vae
    return out


@pytest.fixture(autouse = True)
def _envs(monkeypatch):
    for env in (vt.WIDE_TILES_ENV, U.UNTILED_ENV, F.LTX2_FRAME_CHUNK_ENV, F.LTX2_CHUNK_MIB_ENV):
        monkeypatch.delenv(env, raising = False)


def _price(vae, width, height, frames):
    return vt.admission_decode_mib(vae, width = width, height = height, frames = frames, free_mib = 60000)


@pytest.mark.parametrize("key", sorted(MEASURED_CHUNKED_MIB))
def test_chunked_price_covers_the_measured_peak_with_a_small_margin(vaes, monkeypatch, key):
    dtype, width, height, frames, budget = key
    if budget == "min":
        monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
    vae = vaes[dtype]
    lat_f = (frames - 1) // 8 + 1
    assert vt.frame_chunked(vae, 1, vt.output_frames(vae, lat_f), height // 32, width // 32)
    measured = MEASURED_CHUNKED_MIB[key]
    price = _price(vae, width, height, frames)
    assert measured <= price <= measured * 1.3, (key, price)


@pytest.mark.parametrize("dtype", sorted(_DTYPES))
def test_short_clip_at_the_default_budget_keeps_the_one_pass_price(vaes, dtype):
    vae = vaes[dtype]
    assert not vt.frame_chunked(vae, 1, 25, 10, 16)
    rate = vt.DECODE_MIB_PER_FRAME_LATENT_FUSED * vt._itemsize(vae) / 2
    assert _price(vae, 512, 320, 25) == int(-(-(rate * 25 * 10 * 16 * vt.ADMISSION_HEADROOM) // 1))
    assert _price(vae, 512, 320, 25) >= MEASURED_ONE_PASS_MIB[dtype]


def test_chunk_workspace_follows_the_budget_and_never_drops_below_the_kernel_frames(
    vaes, monkeypatch
):
    vae = vaes["bf16"]
    assert vt.chunk_workspace_mib(vae, 1, 49, 16, 24) == vt.chunk_workspace_mib(vae, 1, 121, 22, 40)
    assert vt.chunk_workspace_mib(vae, 1, 49, 16, 24) == pytest.approx(3.15 * 128)
    monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
    assert vt.chunk_workspace_mib(vae, 1, 121, 22, 40) == pytest.approx(12 * 13.75)
    assert vt.chunk_workspace_mib(vae, 2, 121, 22, 40) == pytest.approx(2 * 12 * 13.75)
    assert vt.chunk_workspace_mib(vaes["fp32"], 1, 121, 22, 40) == pytest.approx(12 * 27.5)
    assert vt.chunk_workspace_mib(vae, 1, 9, 22, 40) == pytest.approx(9 * 13.75)


def test_the_chunked_price_still_undercuts_one_pass_on_long_clips(vaes, monkeypatch):
    vae = vaes["bf16"]
    chunked = _price(vae, 1280, 704, 121)
    monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
    assert chunked < _price(vae, 1280, 704, 121)
