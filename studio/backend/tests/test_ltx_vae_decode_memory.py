# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2 / 2.5 decode memory: shorter tensor lifetimes with the same bytes out (each lever's "0" restores the old path)."""

from __future__ import annotations

import weakref

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "AutoencoderKLLTX2Video"):
    pytest.skip(
        reason = "installed diffusers predates AutoencoderKLLTX2Video", allow_module_level = True
    )
mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_ltx2")

from core.inference import diffusion_vae_fused as F  # noqa: E402
from core.inference import video_ltx2_vae_tiles as vt  # noqa: E402
from core.inference import video_ltx25 as v25  # noqa: E402

CL = torch.channels_last_3d


def _ltx_vae(dtype = torch.bfloat16):
    torch.manual_seed(0)
    vae = diffusers.AutoencoderKLLTX2Video(
        in_channels = 3,
        out_channels = 3,
        latent_channels = 8,
        block_out_channels = (8, 8, 8, 8),
        decoder_block_out_channels = (8, 16, 32),
        layers_per_block = (1, 1, 1, 1, 1),
        decoder_layers_per_block = (1, 1, 1, 1),
        spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
    ).eval()
    return vae.to(dtype)


def _zeros_spy(monkeypatch):
    shapes = []
    real = torch.zeros

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        shapes.append((tuple(out.shape), out.dtype))
        return out

    real_new = torch.Tensor.new_zeros

    def new_spy(self, *args, **kwargs):
        out = real_new(self, *args, **kwargs)
        shapes.append((tuple(out.shape), out.dtype))
        return out

    monkeypatch.setattr(torch, "zeros", spy)
    monkeypatch.setattr(torch.Tensor, "new_zeros", new_spy)
    return shapes


def _tiles(vae, z, fp32_accum):
    with torch.no_grad():
        return vt._decode_tiles(vae, z, None, None, 16, 16, fp32_accum)


def test_device_strips_no_full_clip_fp32_accumulator_and_same_bytes(monkeypatch):
    """Budgeted multi-row tiles without host staging: only the open tile rows stay fp32, done rows drop to the tile
    dtype. No full-clip fp32 accumulator; the output is byte-identical."""
    vae = _ltx_vae()
    z = torch.randn(1, 8, 2, 40, 22, generator = torch.Generator().manual_seed(1)).to(torch.bfloat16)
    full_rows = 40 * 32
    monkeypatch.setattr(vt, "_host_band_output", lambda *a: False)
    monkeypatch.setenv("UNSLOTH_LTX_VAE_DEVICE_STRIPS", "0")
    ref = _tiles(vae, z, True)
    monkeypatch.delenv("UNSLOTH_LTX_VAE_DEVICE_STRIPS")
    shapes = _zeros_spy(monkeypatch)
    out = _tiles(vae, z, True)
    assert out.dtype == ref.dtype == torch.bfloat16 and out.shape == ref.shape
    assert torch.equal(out, ref)
    accum = [s for s in shapes if len(s[0]) == 5 and s[0][1] == 3]
    assert len(accum) > 1, shapes
    assert all(s[0][-2] < full_rows and s[1] == torch.float32 for s in accum), accum


def test_device_strips_keep_the_full_accumulator_for_float32_tiles(monkeypatch):
    vae = _ltx_vae(torch.float32)
    z = torch.randn(1, 8, 1, 40, 22, generator = torch.Generator().manual_seed(2))
    monkeypatch.setattr(vt, "_host_band_output", lambda *a: False)
    shapes = _zeros_spy(monkeypatch)
    _tiles(vae, z, True)
    accum = [s for s in shapes if len(s[0]) == 5 and s[0][1] == 3]
    assert [s[0][-2] for s in accum] == [40 * 32], accum


def _x(
    c,
    t,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, c, t, 5, 6, generator = g).contiguous(memory_format = CL)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("frames", [9, 11])
def test_resnet_residual_chunk_released_before_the_next_conv(monkeypatch, causal, frames):
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
    torch.manual_seed(0)
    block = mod.LTX2VideoResnetBlock3d(8, 8).eval()
    fast = F._fast_ltx_resnet(block)
    x = _x(8, frames, seed = 1)
    residuals, live_at_conv = [], []
    real_res, real_conv = F.add_bias_residual, torch.nn.functional.conv3d

    def res(*a, **k):
        out = real_res(*a, **k)
        residuals.append(weakref.ref(out))
        return out

    def conv(*a, **k):
        live_at_conv.append(sum(r() is not None for r in residuals))
        return real_conv(*a, **k)

    monkeypatch.setattr(F, "add_bias_residual", res)
    monkeypatch.setattr(torch.nn.functional, "conv3d", conv)
    monkeypatch.setenv("UNSLOTH_VAE_FUSED_LTX2_EARLY_WRITEBACK", "0")
    with torch.inference_mode():
        old = fast(x, causal = causal)
    # the old order keeps the previous chunk's residual alive through the next conv
    assert max(live_at_conv) == 1
    residuals.clear(), live_at_conv.clear()
    monkeypatch.delenv("UNSLOTH_VAE_FUSED_LTX2_EARLY_WRITEBACK")
    F.ENGAGED.clear()
    with torch.inference_mode():
        new = fast(x, causal = causal)
    assert len(residuals) > 1 and max(live_at_conv) == 0
    assert F.ENGAGED.get("ltx2_early_writeback", 0) == len(residuals) - 1
    assert torch.equal(new, old)


@pytest.mark.parametrize("enabled", [True, False])
def test_failed_fused_scratch_is_freed_before_the_stock_retry(monkeypatch, enabled):
    if enabled:
        monkeypatch.delenv("UNSLOTH_VAE_FUSED_CLEAR_FAILED_FRAMES", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_VAE_FUSED_CLEAR_FAILED_FRAMES", "0")
    block = torch.nn.Conv3d(2, 2, 1)
    seen = {}

    def inner(x):
        scratch = torch.ones(1024)
        seen["ref"] = weakref.ref(scratch)
        raise RuntimeError("fused kernel failed")

    def fast(x):
        return inner(x)

    def stock(x):
        seen["alive_at_stock"] = seen["ref"]() is not None
        return x + 1

    F._guard(block, fast, stock, "conv", None)
    out = block(torch.zeros(3))
    assert torch.equal(out, torch.ones(3)) and block._unsloth_vae_fused_failed
    assert seen["alive_at_stock"] is (not enabled)


def test_compact_rows_expand_by_row_index(monkeypatch):
    g = torch.Generator().manual_seed(0)
    mask = torch.zeros(2, 12, dtype = torch.long)
    mask[0, 3:] = 1
    mask[1, [0, 4, 5, 11]] = 1
    rows = torch.randn(int(mask.sum()), 7, generator = g)
    monkeypatch.setenv("UNSLOTH_LTX25_INDEX_ROWS", "0")
    ref = v25.expand_valid_rows(rows, mask, device = "cpu", dtype = torch.bfloat16)
    monkeypatch.delenv("UNSLOTH_LTX25_INDEX_ROWS")

    def no_scatter(self, *a, **k):
        raise AssertionError("dense masked_scatter_")

    monkeypatch.setattr(torch.Tensor, "masked_scatter_", no_scatter)
    out = v25.expand_valid_rows(rows, mask, device = "cpu", dtype = torch.bfloat16)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ref)
    assert out.data_ptr() != rows.data_ptr()
