# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Wan decode that raises part way (any error, not only an OOM) must not leave the causal feature cache
(``vae._feat_map``) filled: the VAE stays resident between requests, so a filled cache pins activation memory
until the next decode starts, after that request's denoise has already run."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import AutoencoderKLWan

from core.inference import diffusion_vae_fused as F
from core.inference import diffusion_vae_oom as O
from core.inference import video_vae_multigpu as vm

# Not an allocator failure: neither OOM classifier may take it as one.
_ERROR = "cuDNN error: CUDNN_STATUS_EXECUTION_FAILED"


def _tiny_wan(kind: str = "wan2.1", tiles: bool = False) -> AutoencoderKLWan:
    torch.manual_seed(0)
    if kind == "wan2.1":
        vae = AutoencoderKLWan(
            base_dim = 8, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1,
            latents_mean = [0.0] * 4, latents_std = [1.0] * 4,
        )  # fmt: skip
    else:  # Wan 2.2 TI2V 5B layout
        vae = AutoencoderKLWan(
            base_dim = 8, decoder_base_dim = 16, z_dim = 4, dim_mult = [1, 2, 2, 2], num_res_blocks = 1,
            is_residual = True, in_channels = 12, out_channels = 12, patch_size = 2, scale_factor_temporal = 4,
            scale_factor_spatial = 16, latents_mean = [0.0] * 4, latents_std = [1.0] * 4,
        )  # fmt: skip
    with torch.no_grad():
        for p in vae.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    if tiles:
        vae.enable_tiling(
            tile_sample_min_height = 32,
            tile_sample_min_width = 32,
            tile_sample_stride_height = 24,
            tile_sample_stride_width = 24,
        )
    return vae.eval()


def _fail_on_call(module: AutoencoderKLWan, n: int) -> list:
    """Make ``module.decoder`` raise a non-OOM error on its n-th call (1-based), after earlier calls filled the cache."""
    calls = [0]
    seen = []
    forward = module.decoder.forward

    def flaky(*args, **kwargs):
        calls[0] += 1
        cache = kwargs.get("feat_cache")
        if calls[0] >= n:
            seen.append(cache is not None and any(c is not None for c in cache))
            raise RuntimeError(_ERROR)
        return forward(*args, **kwargs)

    module.decoder.forward = flaky
    return seen


def _cache_live(vae: AutoencoderKLWan) -> bool:
    return any(c is not None for c in (getattr(vae, "_feat_map", None) or ()))


def test_the_injected_error_is_not_an_oom():
    exc = RuntimeError(_ERROR)
    assert not O.is_oom(exc) and not F._is_oom(exc) and not vm._is_oom(exc)


@pytest.mark.parametrize("kind", ["wan2.1", "wan2.2-5b"])
def test_paired_decode_releases_the_cache_on_error(kind):
    vae = _tiny_wan(kind)
    assert F.wan_pair_decode_ok(vae)
    z = torch.randn(1, 4, 4, 4, 6)
    seen = _fail_on_call(vae, 2)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "CUDNN_STATUS"):
        F.wan_paired_decode(vae, z)
    assert seen == [True]  # the cache was filled when the error hit
    assert not _cache_live(vae)


def test_batched_tiled_decode_releases_the_cache_on_error():
    vae = _tiny_wan(tiles = True)
    z = torch.randn(1, 4, 3, 5, 6)
    seen = _fail_on_call(vae, 2)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "CUDNN_STATUS"):
        F._wan_batched_tiled_decode(vae, z, return_dict = False, clamp = True)
    assert seen == [True]
    assert not _cache_live(vae)


@pytest.mark.parametrize("tiled", [False, True])
def test_the_installed_decode_releases_the_cache_on_a_non_oom_error(tiled):
    # Stock AutoencoderKLWan._decode / tiled_decode under Studio's OOM scope: the error propagates, the cache does not.
    vae = _tiny_wan(tiles = tiled)
    assert O.install(vae)
    z = torch.randn(1, 4, 3, 5, 6)
    seen = _fail_on_call(vae, 2)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "CUDNN_STATUS"):
        vae.decode(z)
    assert seen == [True]
    assert not _cache_live(vae)
    stats = vae._unsloth_vae_oom_stats
    assert stats["oom"] == 0 and stats["failed"] == 0  # not treated as an OOM: no retry ran


def test_the_oom_retry_still_recovers_and_ends_clean():
    vae = _tiny_wan(tiles = True)
    vae.disable_tiling()
    assert O.install(vae)
    z = torch.randn(1, 4, 3, 5, 6)
    with torch.no_grad():
        ref = vae.decode(z).sample
    calls = [0]
    forward = vae.decoder.forward

    def oom_once(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return forward(*args, **kwargs)

    vae.decoder.forward = oom_once
    with torch.no_grad():
        got = vae.decode(z).sample
    assert vae._unsloth_vae_oom_stats["recovered"] >= 1
    assert got.shape == ref.shape
    assert not _cache_live(vae)


def test_a_successful_decode_is_unchanged_and_ends_clean():
    vae = _tiny_wan("wan2.2-5b")
    z = torch.randn(1, 4, 4, 4, 6)
    with torch.no_grad():
        ref = vae._decode(z).sample
        got = F.wan_paired_decode(vae, z).sample
    assert torch.equal(got, F.wan_paired_decode(vae, z).sample)
    assert (got - ref).abs().max().item() <= 1e-5
    assert not _cache_live(vae)


@pytest.mark.parametrize("failing", ["source", "partner"])
def test_split_tiles_release_both_caches_on_error(failing):
    # The partner copy can be a kept replica: its cache must not outlive a failed split decode either.
    vae = _tiny_wan(tiles = True)
    replica = _tiny_wan(tiles = True)
    z = torch.randn(1, 4, 3, 9, 11)
    _fail_on_call(vae if failing == "source" else replica, 2)
    with torch.no_grad(), pytest.raises(RuntimeError, match = "CUDNN_STATUS"):
        vm.split_tiled_decode(vae, z, torch.device("cpu"), replica = replica)
    assert not _cache_live(vae)
    assert not _cache_live(replica)
