# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

torch = pytest.importorskip("torch")
mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_ltx2")

from core.inference import diffusion_vae_fused as F  # noqa: E402

CL = torch.channels_last_3d


@pytest.fixture
def tiny_chunks(monkeypatch):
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
    x = torch.empty(1, 128, 121, 176, 320, dtype = torch.bfloat16, device = "meta")
    with torch.inference_mode():
        assert F.ltx_chunk_frames(x, 3) == 9
        assert F.ltx_chunk_frames(x, 1) == 121
        small = torch.empty(1, 1024, 16, 22, 40, dtype = torch.bfloat16, device = "meta")
        assert F.ltx_chunk_frames(small, 3) >= 16
        monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, "1e-9")
        assert F.ltx_chunk_frames(x, 3) == 3
        monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
        assert F.ltx_chunk_frames(x, 3) == 121
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    assert F.ltx_chunk_frames(x, 3) == 121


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


@pytest.mark.parametrize("child", ["conv", "conv.conv"])
@pytest.mark.parametrize("kind", ["forward", "pre"])
def test_ltx_upsampler_keeps_a_hooked_child_conv(child, kind, tiny_chunks):
    torch.manual_seed(0)
    up = mod.LTX2VideoUpsampler3d(8, stride = (2, 2, 2), upscale_factor = 2).eval()
    target = up.get_submodule(child)
    calls = []
    if kind == "forward":
        handle = target.register_forward_hook(lambda m, a, o: calls.append(1) or o + 1)
    else:
        handle = target.register_forward_pre_hook(
            lambda m, a: calls.append(1) or (a[0] * 2, *a[1:])
        )
    x = _x(8, 7, seed = 2)
    with torch.inference_mode():
        ref = up(x, causal = True)
        calls.clear()
        out = F._fast_ltx_upsampler(up)(x, causal = True)
    assert calls, "the fused path skipped the child's hook"
    assert F.ENGAGED.get("ltx2_upsample_chunk", 0) == 0
    assert torch.equal(out, ref)
    handle.remove()
    with torch.inference_mode():
        out = F._fast_ltx_upsampler(up)(x, causal = True)
        ref = up(x, causal = True)
    assert F.ENGAGED.get("ltx2_upsample_chunk", 0) == 1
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
    _same(out, one, 1e-9)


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
    assert vt.tile_bytes(121, 22, 40, fused = False, chunked = True) > full
    monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
    assert vt.frame_chunked(vae) is False
    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    up = next(m for m in dec.modules() if type(m).__name__ == "LTX2VideoUpsampler3d")
    del up.forward
    assert vt.frame_chunked(vae) is False


def _fused_ltx_vae():
    from core.inference import video_ltx2_vae_tiles as vt

    torch.manual_seed(0)
    # the LTX-2.5 VAE's decoder layout (Lightricks/LTX-2.5-Diffusers vae/config.json), narrow
    vae = mod.AutoencoderKLLTX2Video(
        in_channels = 3, out_channels = 3, latent_channels = 8, block_out_channels = (8, 8, 8, 8),
        decoder_block_out_channels = (8, 16, 16, 32), layers_per_block = (1, 1, 1, 1, 1),
        decoder_layers_per_block = (1, 1, 1, 1, 1), decoder_spatio_temporal_scaling = (True,) * 4,
        decoder_inject_noise = (False,) * 5, upsample_type = ("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        upsample_residual = (False,) * 4, upsample_factor = (2, 2, 1, 2), decoder_causal = False,
        decoder_spatial_padding_mode = "zeros", patch_size = 4, spatial_compression_ratio = 32,
        temporal_compression_ratio = 8,
    ).eval()  # fmt: skip
    vae.enable_tiling()
    assert vt.install(vae)
    for m in vae.decoder.modules():
        if type(m).__name__ == "LTX2VideoResnetBlock3d" and F._ltx_resnet_ok(m):
            F._guard(m, F._fast_ltx_resnet(m), F._stock_forward(m), "resnet", None)
        elif F._ltx_upsampler_ok(m):
            F._guard(m, F._fast_ltx_upsampler(m), F._stock_forward(m), "upsampler", None)
    for m in vae.decoder.modules():
        if type(m).__name__ == "LTX2VideoCausalConv3d" and "forward" not in m.__dict__:
            F._guard(m, F._fast_ltx_conv(m), F._stock_forward(m), "causal conv", None)
    vae._unsloth_vae_fused_installed = 1
    assert vt.frame_chunked(vae) is True
    return vae


@pytest.mark.parametrize("budget", [None, "4096", "1e-9"])
def test_admission_prices_the_pass_the_decode_actually_runs(monkeypatch, budget):
    from core.inference import video_ltx2_vae_tiles as vt

    monkeypatch.delenv(F.LTX2_FRAME_CHUNK_ENV, raising = False)
    if budget is None:
        monkeypatch.delenv(F.LTX2_CHUNK_MIB_ENV, raising = False)
    else:
        monkeypatch.setenv(F.LTX2_CHUNK_MIB_ENV, budget)
    vae = _fused_ltx_vae()
    z = torch.randn(1, 8, 4, 3, 4, generator = torch.Generator().manual_seed(5))
    F.ENGAGED.clear()
    with torch.inference_mode():
        out = vae.decoder(z)
    assert out.shape[2:] == (25, 96, 128)
    split = F.ENGAGED.get("ltx2_frame_chunk", 0) + F.ENGAGED.get("ltx2_upsample_chunk", 0) > 0
    assert split is (budget == "1e-9")

    def price():
        return vt.admission_decode_mib(vae, width = 128, height = 96, frames = 25, free_mib = 1 << 20)

    chunked = price()
    monkeypatch.setenv(F.LTX2_FRAME_CHUNK_ENV, "0")
    one_pass = price()
    assert vt._plan_shape(vae, 1, 4, 3, 4, 1 << 40) == ((3, 4), True)
    if split:
        assert chunked < one_pass
    else:
        assert chunked == one_pass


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


@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_up_stage_releases_previous_activation(monkeypatch, causal):
    from torch.multiprocessing.reductions import StorageWeakRef

    vae = _fused_ltx_vae()
    decoder = vae.decoder
    x = torch.randn(1, 8, 3, 2, 3)
    with monkeypatch.context() as patch:
        patch.setattr(F, "runtime_ok", lambda: True)
        patch.setattr(
            F, "_is_pixel_norm", lambda _norm: False
        )  # keep the CPU output norm unwrapped
        F.install_ltx2_vae(vae)
    last = decoder.up_blocks[-1]
    inputs, expired = [], []

    def remember(_m, args):
        inputs.append(StorageWeakRef(args[0].untyped_storage()))

    def observe(_m, args):
        expired.append(inputs[-1].expired())

    tail, freed = [], []
    decoder.norm_out.register_forward_pre_hook(
        lambda _m, args: tail.append(StorageWeakRef(args[0].untyped_storage()))
    )
    decoder.conv_out.register_forward_pre_hook(lambda *_: freed.append(tail[-1].expired()))
    last.upsamplers[0].register_forward_pre_hook(remember)
    last.resnets[0].register_forward_pre_hook(observe)
    expected = type(decoder).forward(decoder, x, causal = causal)
    assert torch.equal(decoder(x, causal = causal), expected)
    seen = []
    last.register_forward_pre_hook(lambda *_: seen.append(True))
    assert torch.equal(decoder(x, causal = causal), expected)
    assert seen == [True] and expired == [False, True, False]
    assert freed == [True, True, True]
