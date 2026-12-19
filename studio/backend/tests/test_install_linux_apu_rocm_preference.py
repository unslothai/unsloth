# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux gfx1151 (Strix Halo) keeps the ROCm llama.cpp prebuilt when /dev/kfd is usable."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

_studio = Path(__file__).resolve().parent.parent.parent
if str(_studio) not in sys.path:
    sys.path.insert(0, str(_studio))

ilp = importlib.import_module("install_llama_prebuilt")

FORK = ilp.DEFAULT_PUBLISHED_REPO


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "GGML_VK_VISIBLE_DEVICES",
        "HSA_OVERRIDE_GFX_VERSION",
        "UNSLOTH_LLAMA_CPP_BACKEND",
        "UNSLOTH_FORCE_VULKAN",
        "UNSLOTH_RDNA4_VULKAN",
        "UNSLOTH_LINUX_APU_ROCM",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(ilp, "_amd_vulkan_icd_present", lambda: True)
    monkeypatch.setattr(ilp, "_kfd_usable", lambda: True)


def _host(
    *,
    windows = False,
    gfx = "gfx1151",
    targets = None,
    **overrides,
):
    base = dict(
        system = "Windows" if windows else "Linux",
        machine = "amd64" if windows else "x86_64",
        is_windows = windows,
        is_linux = not windows,
        is_macos = False,
        is_x86_64 = True,
        is_arm64 = False,
        nvidia_smi = None,
        driver_cuda_version = None,
        compute_caps = [],
        visible_cuda_devices = None,
        has_physical_nvidia = False,
        has_usable_nvidia = False,
        has_rocm = True,
        rocm_gfx_target = gfx,
        rocm_gfx_targets = list(targets if targets is not None else [gfx]),
    )
    base.update(overrides)
    return ilp.HostInfo(**base)


def _routes_to_vulkan(host, **kw):
    routed, repo, tag, persist = ilp._route_to_vulkan_prebuilt(
        host, FORK, "pin", force_cpu = False, **kw
    )
    assert (repo, tag) == (FORK, "pin")
    if routed is host:
        assert persist is None
        return False
    assert routed.has_rocm is False
    assert persist == "auto"
    return True


def test_linux_strix_halo_keeps_rocm():
    host = _host()
    assert ilp._should_prefer_vulkan_for_amd_igpu(host) is False
    assert _routes_to_vulkan(host) is False


def test_windows_strix_halo_still_takes_vulkan():
    assert _routes_to_vulkan(_host(windows = True)) is True


@pytest.mark.parametrize("gfx", ["gfx1150", "gfx1152", "gfx1153"])
def test_unmeasured_linux_apus_still_take_vulkan(gfx):
    assert _routes_to_vulkan(_host(gfx = gfx)) is True


def test_without_kfd_access_linux_strix_halo_takes_vulkan(monkeypatch):
    # Not in the render group, or no amdkfd: the HIP bundle cannot start, Vulkan can.
    monkeypatch.setattr(ilp, "_kfd_usable", lambda: False)
    assert _routes_to_vulkan(_host()) is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", " OFF "])
def test_kill_switch_restores_vulkan(value, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LINUX_APU_ROCM", value)
    assert _routes_to_vulkan(_host()) is True


@pytest.mark.parametrize("value", ["", "1", "on"])
def test_other_values_keep_rocm(value, monkeypatch):
    monkeypatch.setenv("UNSLOTH_LINUX_APU_ROCM", value)
    assert _routes_to_vulkan(_host()) is False


def test_explicit_vulkan_still_wins():
    host = _host()
    routed, _repo, _tag, persist = ilp._route_to_vulkan_prebuilt(
        host, FORK, "pin", force_cpu = False, llama_backend = "vulkan"
    )
    assert routed.has_rocm is False
    assert persist == "vulkan"


def test_kfd_probe_reads_the_device(monkeypatch, tmp_path):
    monkeypatch.undo()
    dev = tmp_path / "kfd"
    monkeypatch.setattr(ilp, "_KFD_DEVICE", str(dev))
    assert ilp._kfd_usable() is False
    dev.write_text("")
    assert ilp._kfd_usable() is True
