# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed minimum spatial tile can still shrink its temporal convolution workspace."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from core.inference import diffusion_vae_fused as fused
from core.inference import video_ltx2_vae_tiles as tiles


@pytest.mark.parametrize("wide, fp32", [(False, True), (False, False), (True, True)])
def test_floor_minimum_chunks_retry(monkeypatch, wide, fp32):
    import weakref

    monkeypatch.setenv(fused.LTX2_FRAME_CHUNK_ENV, "1")
    monkeypatch.setenv(fused.LTX2_CHUNK_MIB_ENV, "1")
    vae = SimpleNamespace(_unsloth_vae_fused_installed = 1)
    z = torch.empty(1, 1, 7, 16, 24)
    plan = (16, 24) if wide else (16, 16)
    monkeypatch.setattr(tiles, "_plan", lambda *_: (plan, fp32))
    monkeypatch.setattr(tiles, "oom_free_first", lambda *_: False)
    monkeypatch.setattr(tiles, "frame_chunked", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    attempts, refs, resets = [], [], []
    monkeypatch.setattr(tiles, "clear_partial_decode", lambda *_: resets.append(True))

    def decode(vae, z, temb, causal, h, w, mode):
        assert all(ref() is None for ref in refs)
        step = fused.ltx_chunk_frames(z, 3)
        attempts.append((h, w, mode, min(step, 7)))
        if step > 3:
            scratch = torch.empty(64)
            refs.append(weakref.ref(scratch))
            raise torch.OutOfMemoryError("chunk")
        return z

    monkeypatch.setattr(tiles, "_decode_tiles", decode)
    with torch.inference_mode():
        assert tiles.tiled_decode(vae, z, return_dict = False)[0] is z
        assert fused.ltx_chunk_frames(z, 3) > 3
    prefix = [(16, 24, True, 7)] if wide else []
    mode = False if wide else fp32
    assert attempts == prefix + [(16, 16, mode, 7), (16, 16, mode, 3)]
    assert len(resets) == len(attempts) - 1


@pytest.mark.parametrize("oom, count", [(False, 1), (True, 2)])
def test_floor_failure_propagates(monkeypatch, oom, count):
    monkeypatch.setenv(fused.LTX2_CHUNK_MIB_ENV, "1")
    monkeypatch.setenv(fused.LTX2_FRAME_CHUNK_ENV, "1")
    vae = SimpleNamespace(_unsloth_vae_fused_installed = 1)
    z = torch.empty(1, 1, 7, 16, 16)
    monkeypatch.setattr(tiles, "_plan", lambda *_: ((16, 16), False))
    monkeypatch.setattr(tiles, "frame_chunked", lambda *_: True)
    monkeypatch.setattr(tiles, "clear_partial_decode", lambda *_: None)
    calls = []

    def fail(*args):
        calls.append(True)
        raise (torch.OutOfMemoryError if oom else ValueError)("decoder")

    monkeypatch.setattr(tiles, "_decode_tiles", fail)
    with torch.inference_mode():
        with pytest.raises(torch.OutOfMemoryError if oom else ValueError, match = "decoder"):
            tiles.tiled_decode(vae, z)
        assert fused.ltx_chunk_frames(z, 3) > 3
    assert len(calls) == count


def _real_floor_vae():
    """The real Diffusers LTX-2 decoder at fixture size, with the fused modules installed as on a card."""
    mod = pytest.importorskip("diffusers.models.autoencoders.autoencoder_kl_ltx2")
    torch.manual_seed(0)
    dec = mod.LTX2VideoDecoder3d(
        in_channels = 8, block_out_channels = (16, 32, 32, 64), spatio_temporal_scaling = (True, True, True, True),
        layers_per_block = (1, 2, 1, 1, 1), upsample_type = ("spatiotemporal", "spatiotemporal", "temporal", "spatial"),
        upsample_residual = (False, False, False, False), upsample_factor = (2, 2, 1, 2), patch_size = 2,
        inject_noise = (False,) * 5, is_causal = False, spatial_padding_mode = "zeros",
    ).eval()  # fmt: skip
    for m in dec.modules():
        if type(m).__name__ == "LTX2VideoResnetBlock3d" and fused._ltx_resnet_ok(m):
            fused._guard(m, fused._fast_ltx_resnet(m), fused._stock_forward(m), "resnet", None)
        elif fused._ltx_upsampler_ok(m):
            fused._guard(
                m, fused._fast_ltx_upsampler(m), fused._stock_forward(m), "upsampler", None
            )
    for m in dec.modules():
        if type(m).__name__ == "LTX2VideoCausalConv3d" and "forward" not in m.__dict__:
            fused._guard(m, fused._fast_ltx_conv(m), fused._stock_forward(m), "causal conv", None)
    return SimpleNamespace(
        decoder = dec, spatial_compression_ratio = 16, _unsloth_vae_fused_installed = 1
    )


def _wide_conv_oom(monkeypatch):
    """Simulate an allocator refusal for any kT=3 conv over more than one minimum chunk (3 frames + 2 halo)."""
    real = torch.nn.functional.conv3d
    seen = []

    def conv3d(x, weight, *args, **kwargs):
        if weight.shape[2] == 3 and x.shape[2] > 5:
            seen.append(int(x.shape[2]))
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(x, weight, *args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "conv3d", conv3d)
    return seen


def test_real_decoder_floor_oom_recovers_with_minimum_chunks(monkeypatch):
    monkeypatch.delenv(fused.LTX2_FRAME_CHUNK_ENV, raising = False)
    monkeypatch.delenv(fused.LTX2_CHUNK_MIB_ENV, raising = False)
    vae = _real_floor_vae()
    z = torch.randn(1, 8, 6, 6, 8, generator = torch.Generator().manual_seed(5))
    assert tiles.frame_chunked(vae)
    monkeypatch.setattr(tiles, "_plan", lambda *_: ((6, 8), False))
    fused.ENGAGED.pop("ltx2_floor_min_chunks", None)
    with torch.inference_mode():
        ref = vae.decoder(z, None, causal = False)
        ok = tiles.tiled_decode(vae, z, causal = False, return_dict = False)[0]
        # success path: one attempt, same result as before, no retry
        assert torch.equal(ok, ref)
        assert fused.ENGAGED.get("ltx2_floor_min_chunks", 0) == 0
        seen = _wide_conv_oom(monkeypatch)
        out = tiles.tiled_decode(vae, z, causal = False, return_dict = False)[0]
        assert seen, "the injected refusal never fired"
        assert fused.ENGAGED.get("ltx2_floor_min_chunks", 0) == 1
        assert fused.ltx_chunk_frames(z, 3) > 3  # the minimum stays scoped to the retry
    assert out.shape == ref.shape == (1, 3, 41, 96, 128)
    assert (out - ref).abs().max().item() <= 1e-5
    assert not any(getattr(m, "_unsloth_vae_fused_failed", False) for m in vae.decoder.modules())


def test_real_decoder_second_floor_oom_propagates(monkeypatch):
    monkeypatch.delenv(fused.LTX2_FRAME_CHUNK_ENV, raising = False)
    vae = _real_floor_vae()
    z = torch.randn(1, 8, 6, 6, 8)
    monkeypatch.setattr(tiles, "_plan", lambda *_: ((6, 8), False))
    real = torch.nn.functional.conv3d

    def conv3d(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch.nn.functional, "conv3d", conv3d)
    with torch.inference_mode(), pytest.raises(torch.OutOfMemoryError):
        tiles.tiled_decode(vae, z, causal = False)
    monkeypatch.setattr(torch.nn.functional, "conv3d", real)
