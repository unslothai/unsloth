# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MPS whole-map VAE decode (CPU, an MPS fake): the decode prices and chunks its mid-block attention at the MPS score
budget the attention patch uses, and the retry path's cache flush reaches the MPS allocator (after a queue drain)."""

import types

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
if not hasattr(diffusers, "AutoencoderKLFlux2"):
    pytest.skip("diffusers without AutoencoderKLFlux2", allow_module_level = True)

from core.inference import diffusion_device as D  # noqa: E402
from core.inference import diffusion_vae_attn_chunked as C  # noqa: E402
from core.inference import diffusion_vae_oom as O  # noqa: E402
from core.inference import diffusion_vae_strips as S  # noqa: E402


def _vae():
    torch.manual_seed(0)
    return diffusers.AutoencoderKLFlux2(
        latent_channels = 8, norm_num_groups = 16, block_out_channels = (32, 64, 128, 128)
    ).eval()


def _latent(device_type: str):
    # full_map_decode_mib reads only the device, is_cuda and the shape
    return types.SimpleNamespace(
        device = torch.device(device_type), is_cuda = False, shape = (1, 8, 128, 128)
    )


@pytest.fixture(autouse = True)
def _no_env(monkeypatch):
    monkeypatch.delenv(C.VAE_ATTN_CHUNK_MB_ENV, raising = False)
    monkeypatch.delenv(C.VAE_ATTN_CHUNK_ENV, raising = False)


def test_mps_decode_priced_at_mps_score_budget():
    vae = _vae()
    cpu = S.full_map_decode_mib(vae, _latent("cpu"))
    mps = S.full_map_decode_mib(vae, _latent("mps"))
    assert cpu - mps == pytest.approx(C.DEFAULT_SCORE_BUDGET_MB - C.MPS_SCORE_BUDGET_MB)


def test_mps_attention_bound_chunks_at_mps_budget():
    assert S._attention_bound(torch.device("mps")).budget == C.MPS_SCORE_BUDGET_MB * 2**20
    assert S._attention_bound(torch.device("cpu")).budget == C.DEFAULT_SCORE_BUDGET_MB * 2**20
    assert S._attention_bound().budget == C.DEFAULT_SCORE_BUDGET_MB * 2**20


def test_mps_budget_env_override_wins(monkeypatch):
    monkeypatch.setenv(C.VAE_ATTN_CHUNK_MB_ENV, "64")
    assert S._attention_bound(torch.device("mps")).budget == 64 * 2**20


def test_retry_flush_drains_and_empties_mps(monkeypatch):
    calls = []
    monkeypatch.setattr(D, "mps_synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("empty"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    O.clear_partial_decode(
        types.SimpleNamespace(), types.SimpleNamespace(device = torch.device("mps"))
    )
    assert calls == ["sync", "empty"]
    calls.clear()
    O._empty_cache(torch.device("cpu"))
    assert calls == []
