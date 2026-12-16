# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""HunyuanVideo-1.5 seam-free tiles: a floor tile that cannot fit goes to the stock tiles without a doomed attempt."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import video_vae_seamfree_tiles as W  # noqa: E402


def _hv15():
    cls = getattr(diffusers, "AutoencoderKLHunyuanVideo15", None)
    if cls is None:
        pytest.skip(reason = "this diffusers has no AutoencoderKLHunyuanVideo15")
    torch.manual_seed(0)
    return cls(
        in_channels = 3, out_channels = 3, latent_channels = 8, block_out_channels = (32,) * 5, layers_per_block = 1,
        spatial_compression_ratio = 16, temporal_compression_ratio = 4,
    ).eval()  # fmt: skip


def _wan21():
    torch.manual_seed(0)
    return diffusers.AutoencoderKLWan(
        base_dim = 8, z_dim = 4, dim_mult = [1, 2, 4, 4], num_res_blocks = 1, attn_scales = [],
        temperal_downsample = [False, True, True],
    ).eval()  # fmt: skip


def _latent(
    vae,
    h,
    w,
    frames = 2,
):
    c = int(getattr(vae.config, "z_dim", None) or vae.config.latent_channels)
    return torch.randn(1, c, frames, h, w, generator = torch.Generator().manual_seed(1))


def _decode(vae, z):
    with torch.no_grad():
        return vae.decode(z, return_dict = False)[0]


def _tile_sides(vae):
    """Latent (h, w) of every decoder call."""
    seen = []
    vae.decoder.register_forward_pre_hook(lambda m, a: seen.append(tuple(a[0].shape[-2:])))
    return seen


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(W.SEAMFREE_ENV, raising = False)
    monkeypatch.delenv("UNSLOTH_VIDEO_VAE_SEAMFREE_PRICE", raising = False)


def test_hv15_floor_tile_that_cannot_fit_decodes_in_the_stock_tiles_without_trying_it(monkeypatch):
    vae = _hv15()
    vae.enable_tiling()
    z = _latent(vae, 36, 40)
    stock = _decode(vae, z)
    assert W.install(vae)
    monkeypatch.setattr(W, "_device_free_bytes", lambda device: 1 << 20, raising = False)
    sides = _tile_sides(vae)
    out = _decode(vae, z)
    assert torch.equal(out, stock)  # the frames main decodes after the floor tile's OOM
    assert (
        sides and max(h * w for h, w in sides) <= 16 * 16
    ), sides  # never the 32-latent floor tile
    stats = vae.__dict__[W.STATS_ATTR]
    assert stats.get("priced_stock") == 1 and stats["seamfree"] == 0 and stats["oom_fallback"] == 0


def test_hv15_floor_tile_that_fits_keeps_the_seam_free_decode(monkeypatch):
    vae = _hv15()
    vae.enable_tiling()
    z = _latent(vae, 36, 40)
    assert W.install(vae)
    monkeypatch.setattr(W, "_device_free_bytes", lambda device: 1 << 50, raising = False)
    sides = _tile_sides(vae)
    _decode(vae, z)
    assert vae._unsloth_last_decode_tile == (32, 32) and (32, 32) in sides
    assert vae.__dict__[W.STATS_ATTR]["seamfree"] == 1


def test_unknown_free_memory_and_the_kill_switch_keep_the_floor_tile(monkeypatch):
    vae = _hv15()
    vae.enable_tiling()
    z = _latent(vae, 36, 40)
    assert W.install(vae)
    monkeypatch.setattr(W, "_device_free_bytes", lambda device: None, raising = False)
    _decode(vae, z)
    monkeypatch.setattr(W, "_device_free_bytes", lambda device: 1 << 20, raising = False)
    monkeypatch.setenv("UNSLOTH_VIDEO_VAE_SEAMFREE_PRICE", "0")
    _decode(vae, z)
    assert vae.__dict__[W.STATS_ATTR]["seamfree"] == 2


def test_frame_chunked_wan_is_never_priced(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae, 40, 56)
    assert W.install(vae)
    monkeypatch.setattr(W, "_device_free_bytes", lambda device: 1 << 20, raising = False)
    _decode(vae, z)
    assert vae.__dict__[W.STATS_ATTR]["seamfree"] == 1


def test_default_848x480x121_bound_on_the_real_config():
    cls = getattr(diffusers, "AutoencoderKLHunyuanVideo15", None)
    if cls is None:
        pytest.skip(reason = "this diffusers has no AutoencoderKLHunyuanVideo15")
    with torch.device("meta"):
        vae = cls(
            in_channels = 3, out_channels = 3, latent_channels = 32, block_out_channels = (128, 256, 512, 1024, 1024),
            layers_per_block = 2, spatial_compression_ratio = 16, temporal_compression_ratio = 4,
        ).to(torch.bfloat16)  # fmt: skip
        z = torch.empty(1, 32, 31, 30, 53)
    vae.enable_tiling()
    th, tw, _, _ = W.tiles(vae, 30, 53)
    assert (th, tw) == (30, 32)
    floor = W.hv15_tile_bytes(vae, z, th, tw)
    stock = W.hv15_tile_bytes(vae, z, 16, 16)
    assert floor == 3 * 128 * 121 * 480 * 512 * 2  # 21.3 GiB
    assert 21 * 2**30 < floor < 22 * 2**30 and 5.6 * 2**30 < stock < 5.8 * 2**30
