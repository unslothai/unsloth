# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Single-frame Qwen-Image / Qwen-Image-2.1 / Wan VAE encode and decode skip the temporal feature cache: bitwise the
stock latents and pixels (untiled and tiled, alone and under Studio's other VAE patches), no cached frame alive when the
call ends, multi-frame calls keep the cache, kill switch, installed by the image loader."""

from __future__ import annotations

import copy
import inspect
from pathlib import Path

import pytest
import torch

diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_vae_frame_cache as frame_cache

BACKEND = Path(__file__).resolve().parents[1]


def _kwargs(cls, **values):
    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in values.items() if k in params}


def _tiny_qwen21():
    cls = getattr(diffusers, "AutoencoderKLQwenImage21", None)
    if cls is None:
        pytest.skip(reason = "diffusers older than the 0.42.1 pin has no AutoencoderKLQwenImage21")
    torch.manual_seed(0)
    return cls(
        **_kwargs(
            cls,
            base_dim = 16,
            decoder_base_dim = 16,
            z_dim = 4,
            dim_mult = [1, 2, 2],
            num_res_blocks = 1,
            temperal_downsample = [False, True],
            latents_mean = [0.0] * 4,
            latents_std = [1.0] * 4,
        )
    ).eval()


def _tiny_qwen():
    torch.manual_seed(0)
    return diffusers.AutoencoderKLQwenImage(
        base_dim = 16,
        z_dim = 4,
        dim_mult = [1, 2, 2],
        num_res_blocks = 1,
        temperal_downsample = [False, True],
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    ).eval()


def _tiny_wan22():
    torch.manual_seed(0)
    return diffusers.AutoencoderKLWan(
        base_dim = 16,
        decoder_base_dim = 16,
        z_dim = 4,
        dim_mult = [1, 2, 2],
        num_res_blocks = 1,
        temperal_downsample = [False, True],
        is_residual = True,
        in_channels = 12,
        out_channels = 12,
        patch_size = 2,
        scale_factor_spatial = 8,
        scale_factor_temporal = 2,
        latents_mean = [0.0] * 4,
        latents_std = [1.0] * 4,
    ).eval()


VAES = {"qwen21": _tiny_qwen21, "qwen": _tiny_qwen, "wan22": _tiny_wan22}


def _pixels(
    vae,
    frames,
    size = 64,
):
    patch = vae.config.get("patch_size") or 1
    channels = (vae.config.get("in_channels") or vae.config.get("input_channels") or 3) // (
        patch * patch
    )
    torch.manual_seed(1)
    return torch.randn(1, channels, frames, size, size)


def _watch_cache(vae):
    """Tensors left in the feature maps each time ``clear_cache`` drops them (the end-of-call cache)."""
    seen = []
    stock = vae.clear_cache

    def clear_cache():
        for attr in ("_feat_map", "_enc_feat_map"):
            seen.extend(t for t in getattr(vae, attr, None) or () if isinstance(t, torch.Tensor))
        stock()

    vae.clear_cache = clear_cache
    return seen


def _run(vae, x):
    with torch.no_grad():
        latent = vae.encode(x).latent_dist.mode()
        out = vae.decode(latent).sample
    return latent, out


def _tile(vae):
    vae.enable_tiling(
        tile_sample_min_height = 32,
        tile_sample_min_width = 32,
        tile_sample_stride_height = 24,
        tile_sample_stride_width = 24,
    )


@pytest.mark.parametrize("tiled", [False, True], ids = ["untiled", "tiled"])
@pytest.mark.parametrize("name", list(VAES))
def test_single_frame_bitwise_and_no_cached_frame(name, tiled):
    stock = VAES[name]()
    if tiled:
        _tile(stock)
    patched = copy.deepcopy(stock)
    assert frame_cache.install(patched) is True
    assert frame_cache.install(patched) is True  # idempotent
    x = _pixels(stock, 1)
    stock_cache = _watch_cache(stock)
    patched_cache = _watch_cache(patched)
    frame_cache.ENGAGED.clear()
    s_latent, s_out = _run(stock, x)
    p_latent, p_out = _run(patched, x)
    assert torch.equal(s_latent, p_latent)
    assert torch.equal(s_out, p_out)
    assert len(stock_cache) > 10  # the dead per-conv frame copies the stock call keeps
    assert patched_cache == []
    assert frame_cache.ENGAGED.get("encoder", 0) > 0 and frame_cache.ENGAGED.get("decoder", 0) > 0


def test_cached_bytes_drop_to_zero_at_full_resolution():
    # Peak proxy: bytes the stock decode holds in its cache when it returns (36 maps on the real Qwen-Image-2.1).
    stock = _tiny_qwen21()
    patched = copy.deepcopy(stock)
    frame_cache.install(patched)
    z = torch.randn(1, 4, 1, 16, 16)
    s_cache, p_cache = _watch_cache(stock), _watch_cache(patched)
    with torch.no_grad():
        s = stock.decode(z).sample
        p = patched.decode(z).sample
    assert torch.equal(s, p)
    assert sum(t.numel() * t.element_size() for t in s_cache) > s.numel() * s.element_size()
    assert p_cache == []


@pytest.mark.parametrize("name", ["wan22", "qwen"])
def test_multi_frame_keeps_the_cache(name):
    stock = VAES[name]()
    patched = copy.deepcopy(stock)
    frame_cache.install(patched)
    x = _pixels(stock, 5, size = 32)
    stock_cache, patched_cache = _watch_cache(stock), _watch_cache(patched)
    s_latent, s_out = _run(stock, x)
    p_latent, p_out = _run(patched, x)
    assert torch.equal(s_latent, p_latent)
    assert torch.equal(s_out, p_out)
    assert len(patched_cache) == len(stock_cache) > 0


def test_studio_vae_stack_stays_bitwise():
    # Against main's stack (noclone + the speed layer's single-frame 2D decode), not raw stock: that 2D path has its own
    # rounding on Qwen-Image; this layer must add none.
    from core.inference import diffusion_vae_noclone, diffusion_vae_single_frame
    for name in VAES:
        main = VAES[name]()
        diffusion_vae_noclone.install(main)
        head = copy.deepcopy(main)
        frame_cache.install(head)
        for vae in (main, head):
            diffusion_vae_single_frame.install(
                vae
            )  # the speed layer wraps _decode after the loader
        x = _pixels(main, 1)
        cache = _watch_cache(head)
        m_latent, m_out = _run(main, x)
        h_latent, h_out = _run(head, x)
        assert torch.equal(m_latent, h_latent), name
        assert torch.equal(m_out, h_out), name
        assert cache == [], name


def test_kill_switch(monkeypatch):
    monkeypatch.setenv(frame_cache.FRAME_CACHE_ENV, "0")
    vae = _tiny_qwen21()
    assert frame_cache.install(vae) is False
    assert "forward" not in vae.decoder.__dict__ and "_decode" not in vae.__dict__
    # Also read per call: an armed VAE goes back to the cached path.
    monkeypatch.delenv(frame_cache.FRAME_CACHE_ENV)
    assert frame_cache.install(vae) is True
    monkeypatch.setenv(frame_cache.FRAME_CACHE_ENV, "0")
    cache = _watch_cache(vae)
    _run(vae, _pixels(vae, 1))
    assert len(cache) > 10


def test_other_vae_untouched():
    vae = diffusers.AutoencoderKL(block_out_channels = (8,), norm_num_groups = 4, latent_channels = 4)
    assert frame_cache.install(vae) is False


def test_image_loader_installs_it():
    src = (BACKEND / "core" / "inference" / "diffusion.py").read_text(encoding = "utf-8")
    noclone = src.index("install_vae_noclone(pipe, logger)")
    assert "install_vae_frame_cache(pipe, logger)" in src[noclone : noclone + 400]


@pytest.mark.parametrize("name", list(VAES))
def test_decoder_signature_kept_for_fused_tiles(name):
    from core.inference.diffusion_vae_fused import _accepts_first_chunk

    vae = VAES[name]()
    stock = inspect.signature(vae.decoder.forward)
    accepts = _accepts_first_chunk(vae.decoder)
    frame_cache.install(vae)
    assert inspect.signature(vae.decoder.forward) == stock
    assert _accepts_first_chunk(vae.decoder) == accepts == (name != "qwen")


@pytest.mark.parametrize("name", list(VAES))
def test_compiled_calls_do_not_recompile(name):
    graphs = {"stock": 0, "patched": 0}
    for arm in graphs:
        vae = VAES[name]()
        if arm == "patched":
            frame_cache.install(vae)
        torch._dynamo.reset()

        def backend(
            gm,
            example_inputs,
            arm = arm,
        ):
            graphs[arm] += 1
            return gm.forward

        x = _pixels(vae, 1)
        with torch.no_grad():
            latent = vae.encode(x).latent_dist.mode()
            encode = torch.compile(vae.encode, backend = backend)
            decode = torch.compile(vae.decode, backend = backend)
            for _ in range(3):
                encode(x)
                decode(latent)
    torch._dynamo.reset()
    assert graphs["patched"] == graphs["stock"]
