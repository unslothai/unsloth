# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An offload load on Apple Metal runs the text encoder on the GPU for the families measured faster there, when host
RAM still has room after the VAE decode buffer; otherwise it keeps --clip-on-cpu."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import diffusion_small_host
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as backend_mod
from core.inference.diffusion_memory import OFFLOAD_GROUP, OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL
from core.inference.sd_cpp_args import GPU_TE_ENV, GPU_VAE_ENV

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse

VAE_MIB = 320
RESERVE_MIB = 4096


def _files(tmp_path) -> SimpleNamespace:
    path = tmp_path / "vae.safetensors"
    with open(path, "wb") as f:
        extend_sparse(f, VAE_MIB << 20)
    return SimpleNamespace(diffusion_model = None, vae = str(path))


@pytest.fixture
def mac(monkeypatch):
    """Pixel-unit build; returns a setter for (on Apple Metal, available host RAM MiB)."""
    monkeypatch.delenv(GPU_VAE_ENV, raising = False)
    monkeypatch.delenv(GPU_TE_ENV, raising = False)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda b: True)
    monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
    monkeypatch.setattr(diffusion_small_host, "host_reserve_mib", lambda total: RESERVE_MIB)

    def card_read(*a, **k):
        raise AssertionError("a Metal load must not read a discrete card")

    monkeypatch.setattr(backend_mod, "_unmeasured_card_free_mib", card_read)

    def set_host(on_metal: bool, available_mib: int = 64 * 1024):
        monkeypatch.setattr(args_mod, "_runs_on_apple_metal", lambda *a, **k: on_metal)
        monkeypatch.setattr(
            diffusion_small_host, "host_ram_mib", lambda: (128 * 1024, available_mib)
        )

    return set_host


def _flags(
    tmp_path,
    family,
    policy = OFFLOAD_SEQUENTIAL,
    klass = "cpu",
):
    return backend_mod._offload_vae_flags(
        policy, _files(tmp_path), "/bin/sd-server", klass, None, family = family
    )


@pytest.mark.parametrize("policy", [OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL])
@pytest.mark.parametrize("klass", ["cpu", "metal"])
@pytest.mark.parametrize("family", sorted(args_mod.METAL_OFFLOAD_TE_FAMILIES))
def test_measured_families_encode_on_metal(mac, tmp_path, policy, klass, family):
    mac(True)
    flags = _flags(tmp_path, family, policy, klass)
    assert "--clip-on-cpu" not in flags
    assert "--vae-on-cpu" not in flags
    assert "--offload-to-cpu" in flags and "--vae-tiling" in flags


def test_measured_families_are_klein_and_qwen_image():
    assert args_mod.METAL_OFFLOAD_TE_FAMILIES == frozenset({"flux.2-klein", "qwen-image-2.1"})


@pytest.mark.parametrize("family", ["z-image", "flux.1", None])
def test_other_families_keep_the_cpu_text_encoder(mac, tmp_path, family):
    mac(True)
    flags = _flags(tmp_path, family)
    assert "--clip-on-cpu" in flags
    assert "--vae-on-cpu" not in flags


def test_metal_text_encoder_needs_room_after_the_vae_decode(mac, tmp_path):
    # Spare 7000 MiB: the 1024 px tile (2 x 320 VAE + 5632 decode) fits, leaving 728 MiB, short of the allowance.
    spare = 7000
    mac(True, available_mib = spare + VAE_MIB + RESERVE_MIB)
    flags = _flags(tmp_path, "flux.2-klein")
    assert "--clip-on-cpu" in flags
    assert flags[-2:] == ["--vae-tile-size", "1024"]


def test_metal_text_encoder_with_just_enough_room(mac, tmp_path):
    # The VAE takes the 1536 px whole decode first; the text encoder needs METAL_TE_SPARE_MIB beside it.
    whole = dict(args_mod.whole_vae_tiles("flux.2-klein", "metal", "/bin/sd-server"))
    decode = int(whole[1536] * args_mod.GPU_WHOLE_VAE_MARGIN)
    spare = 2 * VAE_MIB + decode + args_mod.METAL_TE_SPARE_MIB
    mac(True, available_mib = spare + VAE_MIB + RESERVE_MIB)
    flags = _flags(tmp_path, "flux.2-klein")
    assert "--clip-on-cpu" not in flags
    assert flags[-2:] == ["--vae-tile-size", "1536"]
    mac(True, available_mib = spare + VAE_MIB + RESERVE_MIB - 1)
    assert "--clip-on-cpu" in _flags(tmp_path, "flux.2-klein")


@pytest.mark.parametrize("value", ["0", "off"])
def test_te_kill_switch_keeps_the_cpu_text_encoder_on_metal(mac, tmp_path, monkeypatch, value):
    mac(True)
    monkeypatch.setenv(GPU_TE_ENV, value)
    flags = _flags(tmp_path, "flux.2-klein")
    assert "--clip-on-cpu" in flags
    assert "--vae-on-cpu" not in flags


def test_cpu_vae_on_metal_keeps_the_cpu_text_encoder(mac, tmp_path, monkeypatch):
    mac(True)
    monkeypatch.setenv(GPU_VAE_ENV, "0")
    flags = _flags(tmp_path, "flux.2-klein")
    assert "--clip-on-cpu" in flags and "--vae-on-cpu" in flags


def test_cpu_host_is_unchanged(mac, tmp_path):
    mac(False)
    flags = _flags(tmp_path, "flux.2-klein")
    assert "--clip-on-cpu" in flags and "--vae-on-cpu" in flags


def test_group_offload_is_unchanged(mac, tmp_path):
    mac(True)
    assert _flags(tmp_path, "flux.2-klein", OFFLOAD_GROUP) == backend_mod.offload_flags(
        OFFLOAD_GROUP
    )
