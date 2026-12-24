# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An offload load on Apple Metal (unified memory) decodes the VAE on the GPU when host RAM holds the decode buffer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.inference import diffusion_small_host
from core.inference import sd_cpp_args as args_mod
from core.inference import sd_cpp_backend as backend_mod
from core.inference.diffusion_memory import OFFLOAD_GROUP, OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL
from core.inference.sd_cpp_args import GPU_VAE_ENV

# A sibling test may put this directory on sys.path and import this file top-level.
try:
    from ._sparse_file import extend_sparse
except ImportError:
    from _sparse_file import extend_sparse

VAE_MIB = 320


def _files(tmp_path) -> SimpleNamespace:
    path = tmp_path / "vae.safetensors"
    with open(path, "wb") as f:
        extend_sparse(f, VAE_MIB << 20)
    return SimpleNamespace(diffusion_model = None, vae = str(path))


@pytest.fixture
def mac(monkeypatch):
    """Pixel-unit build; returns a setter for (on Apple Metal, available host RAM MiB)."""
    monkeypatch.delenv(GPU_VAE_ENV, raising = False)
    monkeypatch.setattr(args_mod, "sd_cpp_vae_tile_size_in_pixels", lambda b: True)
    monkeypatch.setattr(diffusion_small_host, "host_commit_mib", lambda: None)
    monkeypatch.setattr(diffusion_small_host, "host_reserve_mib", lambda total: 4096)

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
    policy = OFFLOAD_SEQUENTIAL,
    klass = "cpu",
    family = None,
):
    return backend_mod._offload_vae_flags(
        policy, _files(tmp_path), "/bin/sd-server", klass, None, family = family
    )


@pytest.mark.parametrize("policy", [OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL])
@pytest.mark.parametrize("klass", ["cpu", "metal"])
def test_metal_offload_decodes_on_the_gpu(mac, tmp_path, policy, klass):
    mac(True)
    flags = _flags(tmp_path, policy, klass)
    assert "--vae-on-cpu" not in flags
    assert "--offload-to-cpu" in flags and "--vae-tiling" in flags
    # The text encoder keeps the CPU placement the offload policy gave it.
    assert "--clip-on-cpu" in flags
    assert flags[-2:] == ["--vae-tile-size", "1024"]


def test_metal_tile_follows_host_ram(mac, tmp_path):
    # 4096 reserve + 2 x 320 VAE + 1408 MiB for a 512 px tile, short of 768 px (3168 MiB).
    mac(True, available_mib = 4096 + 2 * VAE_MIB + VAE_MIB + 1408 + 100)
    flags = _flags(tmp_path)
    assert "--vae-on-cpu" not in flags
    assert flags[-2:] == ["--vae-tile-size", "512"]


def test_metal_without_room_keeps_the_cpu_vae(mac, tmp_path):
    mac(True, available_mib = 4096)
    assert "--vae-on-cpu" in _flags(tmp_path)


@pytest.mark.parametrize("value", ["0", "off"])
def test_kill_switch_keeps_the_cpu_vae_on_metal(mac, tmp_path, monkeypatch, value):
    mac(True)
    monkeypatch.setenv(GPU_VAE_ENV, value)
    assert "--vae-on-cpu" in _flags(tmp_path)


def test_cpu_host_is_unchanged(mac, tmp_path):
    mac(False)
    assert "--vae-on-cpu" in _flags(tmp_path)


def test_group_offload_is_unchanged(mac, tmp_path):
    mac(True)
    assert _flags(tmp_path, OFFLOAD_GROUP) == backend_mod.offload_flags(OFFLOAD_GROUP)


def test_other_accelerators_never_take_the_metal_path(mac, tmp_path):
    mac(True)
    for klass in ("rocm", "sycl", "opencl"):
        assert "--vae-on-cpu" in _flags(tmp_path, klass = klass)
