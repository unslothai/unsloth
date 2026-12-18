# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from core.inference import diffusion_vae_tiling as vt

torch = pytest.importorskip("torch")
from torch.torch_version import TorchVersion  # noqa: E402

# Studio reads ROCm from +rocm (AMD wheels leave torch.version.hip unset); fakes clear both.
_CUDA_TORCH_VERSION = TorchVersion(str(torch.__version__).split("+")[0] + "+cu130")


@pytest.fixture
def decoder(monkeypatch):
    monkeypatch.delenv(vt.MAX_TILE_ENV, raising = False)
    monkeypatch.setattr(torch.version, "hip", "7.14")
    vae = type("AutoencoderKLQwenImage21", (), {})()
    vae._unsloth_wide_geometry = (16, 32, 16)
    vae._unsloth_wide_stock_tile = 16
    z = SimpleNamespace(device = SimpleNamespace(type = "cuda"), shape = (1, 64, 1, 96, 96))
    monkeypatch.setattr(vt, "_free_mib", lambda *a, **kw: (12000, 1))
    return vae, z


@pytest.mark.parametrize("side", [64, 96, 128])
def test_rocm_keeps_qwen_tiles_at_the_measured_floor(decoder, side):
    vae, z = decoder
    for _ in range(2):
        budget = vt.decode_tile_budget(vae, z)
        assert vt.choose_tiles(side, side, budget) == (32, 32)


@pytest.mark.parametrize("other_path", ["cuda", "cpu", "other_vae"])
def test_other_decoders_retain_their_adaptive_budget(monkeypatch, decoder, other_path):
    vae, z = decoder
    if other_path == "cuda":
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch, "__version__", _CUDA_TORCH_VERSION, raising = False)
    elif other_path == "cpu":
        z.device.type = "cpu"
    else:
        other = type("AutoencoderKLQwenImage", (), {})()
        other.__dict__.update(vae.__dict__)
        vae = other
    assert vt.decode_tile_budget(vae, z) > 32**2


def test_explicit_tile_override_still_wins(monkeypatch, decoder):
    vae, z = decoder
    monkeypatch.setenv(vt.MAX_TILE_ENV, "64")
    assert vt.decode_tile_budget(vae, z) == 64**2


def test_floor_memory_refusal_is_preserved(monkeypatch, decoder):
    vae, z = decoder
    monkeypatch.setattr(vt, "_free_mib", lambda *a, **kw: (512, 1))
    assert vt.floor_shortfall(vae, z) is not None
    assert vt.decode_tile_budget(vae, z) == 32**2


@pytest.fixture
def discrete16(monkeypatch, decoder):
    """RX 9060 XT: a discrete 16 GB ROCm card (15.9 GiB reported), 4.5 GiB free at the decode."""
    from core.inference import host_pinning

    state = {"integrated": False, "total": 16304.0}
    monkeypatch.setattr(
        host_pinning, "device_integrated_status", lambda device = None: state["integrated"]
    )
    monkeypatch.setattr(vt, "_card_total_mib", lambda device: state["total"], raising = False)
    monkeypatch.setattr(vt, "_free_mib", lambda *a, **kw: (4600, 1))
    monkeypatch.delenv("UNSLOTH_DIFFUSION_VAE_ROCM_WIDE_TILE", raising = False)
    return decoder, state


def test_discrete_16gb_rocm_card_decodes_qwen_in_40_latent_tiles(discrete16):
    (vae, z), _state = discrete16
    budget = vt.decode_tile_budget(vae, z)
    # 1024^2 (64x64 latents): 4 tiles of 40x40 instead of 9 of 32x32
    assert vt.choose_tiles(64, 64, budget) == (40, 40)
    assert len(vt.tile_starts(64, 40, vt.OVERLAP_LATENTS)) == 2


@pytest.mark.parametrize("case", ["integrated", "unknown", "12gb", "short_free", "kill_switch"])
def test_wide_tile_falls_back_to_the_32_latent_floor(monkeypatch, discrete16, case):
    (vae, z), state = discrete16
    if case == "integrated":
        state["integrated"] = True
    elif case == "unknown":
        state["integrated"] = None
    elif case == "12gb":
        state["total"] = 12272.0
    elif case == "short_free":
        # 40x40 needs about 2960 MiB at the measured 1.85 MiB per latent: 0.75 x 3500 MiB free is short
        monkeypatch.setattr(vt, "_free_mib", lambda *a, **kw: (3500, 1))
    else:
        monkeypatch.setenv("UNSLOTH_DIFFUSION_VAE_ROCM_WIDE_TILE", "0")
    assert vt.choose_tiles(64, 64, vt.decode_tile_budget(vae, z)) == (32, 32)
