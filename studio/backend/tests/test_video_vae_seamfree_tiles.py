# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")

from core.inference import video_vae_seamfree_tiles as W  # noqa: E402

BACKEND = Path(__file__).resolve().parents[1]


def _local(vae):
    """Attention cut to its residual (finite receptive field): tiles can match the whole map off their edges."""
    with torch.no_grad():
        for m in vae.modules():
            name = type(m).__name__
            if "Attention" in name or "AttnBlock" in name:
                out = getattr(m, "proj", None) or getattr(m, "proj_out", None)
                if out is None and getattr(m, "to_out", None) is not None:
                    out = m.to_out[0]
                if out is not None:
                    out.weight.zero_()
                    if out.bias is not None:
                        out.bias.zero_()
    return vae


def _wan21():
    torch.manual_seed(0)
    return _local(
        diffusers.AutoencoderKLWan(
            base_dim = 8, z_dim = 4, dim_mult = [1, 2, 4, 4], num_res_blocks = 1, attn_scales = [],
            temperal_downsample = [False, True, True],
        ).eval()
    )  # fmt: skip


def _wan22_5b():
    torch.manual_seed(0)
    try:
        vae = diffusers.AutoencoderKLWan(
            base_dim = 8, decoder_base_dim = 16, z_dim = 8, dim_mult = [1, 2, 4, 4], num_res_blocks = 1,
            attn_scales = [], temperal_downsample = [False, True, True], is_residual = True, patch_size = 2,
            scale_factor_spatial = 16, in_channels = 12, out_channels = 12,
        ).eval()  # fmt: skip
    except TypeError:
        pytest.skip(reason = "this diffusers has no patchified (Wan2.2-TI2V-5B) AutoencoderKLWan")
    return _local(vae)


def _hv15():
    cls = getattr(diffusers, "AutoencoderKLHunyuanVideo15", None)
    if cls is None:
        pytest.skip(reason = "this diffusers has no AutoencoderKLHunyuanVideo15")
    torch.manual_seed(0)
    vae = cls(
        in_channels = 3, out_channels = 3, latent_channels = 8, block_out_channels = (32,) * 5, layers_per_block = 1,
        spatial_compression_ratio = 16, temporal_compression_ratio = 4,
    ).eval()  # fmt: skip
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for m in vae.modules():
            if isinstance(m, torch.nn.GroupNorm):
                m.weight.copy_(torch.rand(m.weight.shape, generator = g) + 0.5)
                m.bias.copy_(torch.rand(m.bias.shape, generator = g) - 0.5)
    return _local(vae)


def _latent(
    vae,
    frames = 2,
    h = 40,
    w = 56,
):
    c = int(getattr(vae.config, "z_dim", None) or vae.config.latent_channels)
    ramp = (torch.linspace(-1.5, 1.5, h).view(h, 1) + torch.linspace(-1, 1, w).view(1, w)).view(
        1, 1, 1, h, w
    )
    return torch.randn(1, c, frames, h, w, generator = torch.Generator().manual_seed(1)) + ramp


def _decode(vae, z, tiled):
    vae.use_tiling = tiled
    with torch.no_grad():
        return vae.decode(z, return_dict = False)[0].float()


def _line_error(x, ref):
    d = (x - ref).abs().reshape(-1, x.shape[-2], x.shape[-1]).mean(0)
    return max(float(d.mean(1).max()), float(d.mean(0).max()))


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    monkeypatch.delenv(W.SEAMFREE_ENV, raising = False)


@pytest.mark.parametrize("build,abs_bound", [(_wan21, 0.004), (_wan22_5b, 0.004), (_hv15, None)])
def test_tiled_video_decode_has_no_seam_lines(build, abs_bound):
    vae = build()
    z = _latent(vae, h = 36, w = 40) if build is _hv15 else _latent(vae)
    untiled = _decode(vae, z, tiled = False)
    vae.enable_tiling()
    stock = _decode(vae, z, tiled = True)
    assert W.install(vae)
    wide = _decode(vae, z, tiled = True)
    scale = float(untiled.abs().max())
    stock_err, wide_err = _line_error(stock, untiled), _line_error(wide, untiled)
    assert wide.shape == untiled.shape and bool(torch.isfinite(wide).all())
    assert stock_err > 0.02 * scale
    assert wide_err < stock_err / 2, (stock_err, wide_err)
    if (
        abs_bound is not None
    ):  # GroupNorm decoders (HV1.5) normalise each tile over itself: relative bound only
        assert wide_err < abs_bound * scale, (wide_err, scale)
    assert vae._unsloth_last_decode_tile == (32, 32)
    assert vae.__dict__[W.STATS_ATTR]["seamfree"] == 1


@pytest.mark.parametrize("build,tile", [(_wan21, 32), (_wan22_5b, 16), (_hv15, 16)])
def test_sequential_offload_keeps_the_stock_256px_tile_and_stays_below_the_stock_seams(build, tile):
    """Low-VRAM loads never decode a larger tile than diffusers' 256 px one (the decode peak a 16x VAE paid)."""
    vae = build()
    z = _latent(vae, h = 36, w = 40) if build is _hv15 else _latent(vae)
    untiled = _decode(vae, z, tiled = False)
    vae.enable_tiling()
    stock = _decode(vae, z, tiled = True)
    assert W.install(vae, low_memory = True)
    low = _decode(vae, z, tiled = True)
    assert vae._unsloth_last_decode_tile == (tile, tile)
    assert _line_error(low, untiled) < _line_error(stock, untiled) / 2


def test_kill_switch_install_scope_and_uninstall(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    stock = _decode(vae, z, tiled = True)
    assert W.install(vae) and W.install(vae)  # idempotent
    monkeypatch.setenv(W.SEAMFREE_ENV, "0")
    assert torch.equal(_decode(vae, z, tiled = True), stock)
    monkeypatch.delenv(W.SEAMFREE_ENV)
    W.uninstall(vae)
    assert "tiled_decode" not in vae.__dict__ and torch.equal(_decode(vae, z, tiled = True), stock)
    assert not W.install(torch.nn.Linear(2, 2)) and not W.install(None)
    monkeypatch.setenv(W.SEAMFREE_ENV, "0")
    assert not W.install(_wan21())


def test_an_oom_in_the_wide_tiles_decodes_in_the_stock_tiles(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    stock = _decode(vae, z, tiled = True)
    assert W.install(vae)

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(W, "tiled_decode", oom)
    assert torch.equal(_decode(vae, z, tiled = True), stock)
    assert vae.__dict__[W.STATS_ATTR]["oom_fallback"] == 1


def test_a_wider_caller_tile_is_kept():
    vae = _wan21()
    vae.enable_tiling(tile_sample_min_height = 384, tile_sample_min_width = 384)
    th, tw, hs, ws = W.tiles(vae, 40, 56)
    assert (th, tw) == (40, 48) and hs == [0] and ws == [0, 8]


def test_every_tiling_video_load_installs_the_seam_free_tiles():
    tree = ast.parse((BACKEND / "core" / "inference" / "video.py").read_text(encoding = "utf-8"))
    names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "video_vae_seamfree_tiles"
        for alias in node.names
    }
    assert "install" in names
    assert "low_memory = offload_policy == OFFLOAD_SEQUENTIAL" in (
        BACKEND / "core" / "inference" / "video.py"
    ).read_text(encoding = "utf-8")


def _on_mps(monkeypatch, free_bytes):
    monkeypatch.setattr(W, "_device_type", lambda z: "mps")
    monkeypatch.setattr(W, "_mps_free_bytes", lambda: free_bytes)


@pytest.mark.parametrize("build", [_wan21, _wan22_5b])
def test_mps_decodes_a_wan_vae_untiled_when_it_fits(monkeypatch, build):
    vae = build()
    vae.enable_tiling()
    z = _latent(vae)
    untiled = _decode(vae, z, tiled = False)
    assert W.install(vae)
    _on_mps(monkeypatch, 1 << 40)
    assert torch.equal(_decode(vae, z, tiled = True), untiled)
    assert vae.__dict__[W.STATS_ATTR]["mps_untiled"] == 1


def test_mps_gives_cached_blocks_back_before_it_settles_for_tiles(monkeypatch):
    from core.inference import diffusion_vae_oom

    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    untiled = _decode(vae, z, tiled = False)
    assert W.install(vae)
    _on_mps(monkeypatch, 0)
    monkeypatch.setattr(
        diffusion_vae_oom,
        "_empty_cache",
        lambda device: monkeypatch.setattr(W, "_mps_free_bytes", lambda: 1 << 40),
    )
    assert torch.equal(_decode(vae, z, tiled = True), untiled)
    assert vae.__dict__[W.STATS_ATTR]["mps_untiled"] == 1


def test_mps_keeps_the_seam_free_tiles_when_untiled_does_not_fit_or_ooms(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    assert W.install(vae)
    tiled = _decode(vae, z, tiled = True)  # CPU: the seam-free tiles
    untiled = _decode(vae, z, tiled = False)
    assert not torch.equal(tiled, untiled)
    _on_mps(monkeypatch, 0)
    assert torch.equal(_decode(vae, z, tiled = True), tiled)
    _on_mps(monkeypatch, 1 << 40)
    real = W._untiled

    def oom_once(v, zz):
        if v.__dict__[W.STATS_ATTR].get("mps_untiled_oom", 0) == 0 and tuple(zz.shape) == tuple(
            z.shape
        ):
            raise RuntimeError(
                "MPS backend out of memory (MPS allocated: 4.05 GiB). Tried to allocate 96.00 MiB"
            )
        return real(v, zz)

    monkeypatch.setattr(W, "_untiled", oom_once)
    assert torch.equal(_decode(vae, z, tiled = True), tiled)
    assert vae.__dict__[W.STATS_ATTR]["mps_untiled_oom"] == 1
    # The size that ran out of memory is not retried untiled; a smaller one still is.
    assert torch.equal(_decode(vae, z, tiled = True), tiled)
    assert "mps_untiled" not in vae.__dict__[W.STATS_ATTR]
    assert not W._mps_untiled_fits(vae, z)
    assert W._mps_untiled_fits(vae, z[..., :-1, :])


def test_mps_untiled_skips_low_memory_hv15_and_the_kill_switch(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    assert W.install(vae, low_memory = True)
    _on_mps(monkeypatch, 1 << 40)
    assert not W._mps_untiled_fits(vae, z)
    assert W.install(vae, low_memory = False) and W._mps_untiled_fits(vae, z)
    monkeypatch.setenv(W.MPS_UNTILED_ENV, "0")
    assert not W._mps_untiled_fits(vae, z)
    monkeypatch.delenv(W.MPS_UNTILED_ENV)
    hv = _hv15()
    assert not W._mps_untiled_fits(hv, _latent(hv))


def test_mps_untiled_headroom_follows_the_torch_version(monkeypatch):
    vae = _wan21()
    vae.enable_tiling()
    z = _latent(vae)
    assert W.install(vae)
    batch, _, frames, h, w = z.shape
    output = batch * 3 * ((frames - 1) * 4 + 1) * h * 8 * w * 8 * 4
    need = W._MPS_UNTILED_BYTES_PER_LATENT_PIXEL[8] * batch * h * w + output
    _on_mps(monkeypatch, int(need * 2 + W._MPS_MARGIN_BYTES))
    monkeypatch.setattr(torch, "__version__", "2.15.0")
    assert W._mps_untiled_fits(vae, z)
    monkeypatch.setattr(torch, "__version__", "2.14.1")
    assert not W._mps_untiled_fits(vae, z)
