# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Frame-chunked LTX-2 decoder convs (diffusion_vae_fused) match one pass on CPU.

CPU silu / norm kernels round a buffer's vector tail differently, so a chunk boundary moves the last bit there:
``_same`` allows 1e-6 (a wrong halo frame is off by ~0.1). Paths with no pointwise pass stay bit-exact."""

import pytest

torch = pytest.importorskip("torch")
mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_ltx2")

from core.inference import diffusion_vae_fused as F  # noqa: E402

CL = torch.channels_last_3d


@pytest.fixture
def tiny_chunks(monkeypatch):
    """Smallest chunks the lever allows (kt frames), so every clip below splits."""
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
    F.ENGAGED.clear()
    return monkeypatch


def _x(
    c,
    t,
    h = 5,
    w = 6,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, c, t, h, w, generator = g).contiguous(memory_format = CL)


def _same(
    a,
    b,
    tol = 1e-6,
):
    assert a.shape == b.shape
    assert (a - b).abs().max().item() <= tol, (a - b).abs().max().item()


def _one_pass(monkeypatch, fn):
    monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
    try:
        with torch.inference_mode():
            return fn()
    finally:
        monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)


def test_chunk_frames_budget_and_kill_switch(monkeypatch):
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    monkeypatch.delenv(F.LTX2_CHUNK_MIB_ENV, raising = False)
    # bf16 128 x 176 x 320 per frame = 13.75 MiB: 9 frames per 128 MiB chunk
    x = torch.empty(1, 128, 121, 176, 320, dtype = torch.bfloat16, device = "meta")
    with torch.inference_mode():
        assert F.ltx_chunk_frames(x, 3) == 9
        assert F.ltx_chunk_frames(x, 1) == 121  # no temporal halo: nothing to chunk
        small = torch.empty(1, 1024, 16, 22, 40, dtype = torch.bfloat16, device = "meta")
        assert F.ltx_chunk_frames(small, 3) >= 16
        monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
        assert F.ltx_chunk_frames(x, 3) == 3  # never below kt (the in-place resnet's halo rule)
        monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
        assert F.ltx_chunk_frames(x, 3) == 121
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    assert F.ltx_chunk_frames(x, 3) == 121  # autograd on: one pass


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("padding_mode", ["zeros", "reflect"])
@pytest.mark.parametrize("frames", [1, 3, 7, 10])
def test_ltx_conv_chunks_match_one_pass(causal, padding_mode, frames, tiny_chunks):
    torch.manual_seed(0)
    conv = mod.LTX2VideoCausalConv3d(8, 12, 3, spatial_padding_mode = padding_mode).eval()
    norm = mod.PerChannelRMSNorm(channel_dim = 1, eps = 1e-8)
    x = _x(8, frames)
    bias = torch.randn(8)

    def run():
        return F.ltx_conv(conv, x, causal, norm = norm, act = True, in_bias = bias)

    with torch.inference_mode():
        out = run()
        ref = conv(torch.nn.functional.silu(norm(x + bias.view(1, -1, 1, 1, 1))), causal = causal)
    one = _one_pass(tiny_chunks, run)
    _same(out, one)
    assert torch.allclose(out, ref, atol = 1e-5)
    assert F.ENGAGED.get("ltx2_frame_chunk", 0) == (1 if frames > 3 else 0)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("frames", [4, 9, 11])
def test_ltx_resnet_in_place_matches_one_pass(causal, frames, tiny_chunks):
    torch.manual_seed(0)
    block = mod.LTX2VideoResnetBlock3d(8, 8).eval()
    assert F._ltx_resnet_ok(block)
    fast = F._fast_ltx_resnet(block)
    x = _x(8, frames, seed = 1)
    before = x.clone()
    with torch.inference_mode():
        out = fast(x, causal = causal)
        ref = block(x, causal = causal)
    assert torch.equal(x, before), "the block input was written to"
    assert F.ENGAGED.get("ltx2_resnet_in_place", 0) == 1
    one = _one_pass(tiny_chunks, lambda: fast(x, causal = causal))
    _same(out, one)
    assert torch.allclose(out, ref, atol = 1e-5)


@pytest.mark.parametrize("stride", [(2, 2, 2), (2, 1, 1), (1, 2, 2)])
@pytest.mark.parametrize("causal", [True, False])
def test_ltx_upsampler_chunks_match_stock(stride, causal, tiny_chunks):
    torch.manual_seed(0)
    up = mod.LTX2VideoUpsampler3d(8, stride = stride, upscale_factor = 2).eval()
    assert F._ltx_upsampler_ok(up)
    fast = F._fast_ltx_upsampler(up)
    x = _x(8, 7, seed = 2)
    with torch.inference_mode():
        out = fast(x, causal = causal)
        ref = up(x, causal = causal)
    assert F.ENGAGED.get("ltx2_upsample_chunk", 0) == 1
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


def _tiny_decoder(causal):
    torch.manual_seed(0)
    dec = mod.LTX2VideoDecoder3d(
        in_channels = 8, block_out_channels = (16, 32, 32, 64), spatio_temporal_scaling = (True, True, True, True),
        layers_per_block = (1, 2, 1, 1, 1), upsample_type = ("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        upsample_residual = (False, False, False, False), upsample_factor = (2, 2, 1, 2), patch_size = 2,
        inject_noise = (False,) * 5,
        is_causal = causal, spatial_padding_mode = "zeros",
    ).double().eval()  # fmt: skip
    # the patches install_ltx2_vae makes (it needs CUDA + Triton; the fused helpers fall back on CPU)
    for m in dec.modules():
        if type(m).__name__ == "LTX2VideoResnetBlock3d" and F._ltx_resnet_ok(m):
            F._guard(m, F._fast_ltx_resnet(m), F._stock_forward(m), "resnet", None)
        elif F._ltx_upsampler_ok(m):
            F._guard(m, F._fast_ltx_upsampler(m), F._stock_forward(m), "upsampler", None)
    for m in dec.modules():
        if type(m).__name__ == "LTX2VideoCausalConv3d" and "forward" not in m.__dict__:
            F._guard(m, F._fast_ltx_conv(m), F._stock_forward(m), "causal conv", None)
    return dec


@pytest.mark.parametrize("causal", [True, False])
def test_tiny_ltx2_decoder_chunked_equals_one_pass(causal, tiny_chunks):
    dec = _tiny_decoder(causal)
    z = torch.randn(1, 8, 4, 3, 4, generator = torch.Generator().manual_seed(3), dtype = torch.float64)
    with torch.inference_mode():
        out = dec(z, causal = causal)
    for name in ("ltx2_frame_chunk", "ltx2_resnet_in_place", "ltx2_upsample_chunk"):
        assert F.ENGAGED.get(name, 0) > 0, name
    assert not any(getattr(m, "_unsloth_vae_fused_failed", False) for m in dec.modules())
    one = _one_pass(tiny_chunks, lambda: dec(z, causal = causal))
    assert out.shape == one.shape == (1, 3, 25, 48, 64)
    _same(out, one, 1e-9)  # float64: a deep stack amplifies the CPU tail rounding


@pytest.mark.parametrize("causal", [True, False])
def test_plain_ltx_conv_chunks_are_bit_exact(causal, tiny_chunks):
    torch.manual_seed(0)
    conv = mod.LTX2VideoCausalConv3d(8, 12, 3).eval()
    x = _x(8, 10, seed = 4)
    with torch.inference_mode():
        out = F.ltx_conv(conv, x, causal)
        ref = conv(x, causal = causal)
    assert torch.equal(out, _one_pass(tiny_chunks, lambda: F.ltx_conv(conv, x, causal)))
    assert torch.allclose(out, ref, atol = 1e-5)


def test_tile_planner_prices_the_chunked_decoder(monkeypatch):
    from core.inference import video_ltx2_vae_tiles as vt

    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    dec = _tiny_decoder(False)
    vae = type("V", (), {})()
    vae.decoder = dec
    assert vt.frame_chunked(vae) is True
    full = vt.tile_bytes(121, 22, 40, fused = True)
    assert vt.tile_bytes(121, 22, 40, fused = True, chunked = True) < full
    assert vt.tile_bytes(121, 22, 40, fused = False, chunked = True) > full  # stock ignores the lever
    monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
    assert vt.frame_chunked(vae) is False
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    up = next(m for m in dec.modules() if type(m).__name__ == "LTX2VideoUpsampler3d")
    del (
        up.forward
    )  # a residual (LTX-2.0) or stock upsampler keeps the full-size conv output: fused pricing
    assert vt.frame_chunked(vae) is False


def _cuda_triton() -> bool:
    return torch.cuda.is_available() and not getattr(torch.version, "hip", None) and F.runtime_ok()


@pytest.mark.skipif(not _cuda_triton(), reason = "needs NVIDIA CUDA + Triton")
def test_cuda_ltx2_vae_chunked_decode_matches_one_pass(monkeypatch):
    from diffusers import AutoencoderKLLTX2Video

    from core.inference.video_ltx2 import _VIDEO_VAE_CONFIG

    torch.manual_seed(0)
    cfg = dict(_VIDEO_VAE_CONFIG)
    cfg.update(
        latent_channels = 16, block_out_channels = (32, 64, 128, 128), decoder_block_out_channels = (32, 64, 64, 128),
        layers_per_block = (1, 1, 1, 1, 1), decoder_layers_per_block = (1, 2, 1, 2, 1),
    )  # fmt: skip
    vae = AutoencoderKLLTX2Video(**cfg).cuda().bfloat16().eval()
    assert F.install(vae) > 0
    z = torch.randn(1, 16, 5, 4, 6, device = "cuda", dtype = torch.bfloat16)
    monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
    F.ENGAGED.clear()
    with torch.inference_mode():
        out = vae.decode(z, return_dict = False)[0].float()
        torch.cuda.synchronize()
        for name in ("ltx2_frame_chunk", "ltx2_resnet_in_place", "ltx2_upsample_chunk"):
            assert F.ENGAGED.get(name, 0) > 0, name
        monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
        one = vae.decode(z, return_dict = False)[0].float()
    assert not any(getattr(m, "_unsloth_vae_fused_failed", False) for m in vae.modules())
    mse = (out - one).pow(2).mean().item()
    psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(4.0 / mse)).item()
    assert torch.equal(out, one) or psnr > 60, psnr
