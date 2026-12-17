# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Windows hipinfo is a HIP application, so HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES have
already filtered and renumbered what it lists. Indexing that list with the mask again picked
the wrong card: three AMD GPUs with HIP_VISIBLE_DEVICES=1,2 list two devices, and index 1
named physical GPU 2 instead of GPU 1."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = PACKAGE_ROOT / "studio" / "install_llama_prebuilt.py"
MODULE_NAME = "studio_install_llama_prebuilt"
if MODULE_NAME in sys.modules:
    m = sys.modules[MODULE_NAME]
else:
    SPEC = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
    assert SPEC is not None and SPEC.loader is not None
    m = importlib.util.module_from_spec(SPEC)
    sys.modules[MODULE_NAME] = m
    SPEC.loader.exec_module(m)

PHYSICAL = ["gfx1036", "gfx1201", "gfx1100"]


def hipinfo_listing(archs):
    return "".join(
        f"device#                           {i}\nName: AMD GPU\ngcnArchName: {arch}\n"
        for i, arch in enumerate(archs)
    )


def amd_smi_listing(archs):
    return "".join(
        f"GPU: {i}\n    TARGET_GRAPHICS_VERSION: {arch}\n" for i, arch in enumerate(archs)
    )


def detect(
    monkeypatch,
    probe,
    stdout,
    env,
    returncode = 0,
):
    monkeypatch.setattr(m.platform, "system", lambda: "Windows")
    monkeypatch.setattr(m.platform, "machine", lambda: "AMD64")
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_PATH",
        "ROCM_PATH",
        "UNSLOTH_ENABLE_AMD_SMI",
        "UNSLOTH_ROCM_GFX_ARCH",
    ):
        monkeypatch.delenv(var, raising = False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    if probe == "amd-smi":
        monkeypatch.setenv("UNSLOTH_ENABLE_AMD_SMI", "1")
    sdk_bin = os.path.join(os.path.abspath(os.sep), "hip-sdk-stub", "bin")
    monkeypatch.setattr(
        m.shutil,
        "which",
        lambda name, path = None: os.path.join(sdk_bin, name) if name == probe else None,
    )
    monkeypatch.setattr(m, "nvidia_library_inventory", lambda *a, **k: None)

    def fake_run_capture(command, **kwargs):
        if os.path.basename(command[0]) == probe:
            return SimpleNamespace(returncode = returncode, stdout = stdout, stderr = "")
        return SimpleNamespace(returncode = 1, stdout = "", stderr = "")

    monkeypatch.setattr(m, "run_capture", fake_run_capture)
    return m.detect_host()


@pytest.mark.parametrize(
    "env",
    [{"HIP_VISIBLE_DEVICES": "1,2"}, {"CUDA_VISIBLE_DEVICES": "1,2"}],
)
def test_hipinfo_under_a_mask_picks_the_first_listed_device(monkeypatch, env):
    host = detect(monkeypatch, "hipinfo", hipinfo_listing(PHYSICAL[1:]), env)
    assert host.has_rocm
    assert host.rocm_gfx_targets == ["gfx1201", "gfx1100"]
    assert host.rocm_gfx_target == "gfx1201"
    # setup.ps1 forwards the same card, so the probe and the forward now agree.
    routed = m._apply_host_overrides(host, override_rocm_gfx = "gfx1201")
    assert m._active_rocm_gfx_target(routed) == "gfx1201"
    assert m._should_auto_vulkan_for_amd_windows(routed) is False
    # Windows never runs amd-smi (UAC/DiskPart prompt), even when it is on PATH and opted in.
    assert detect(monkeypatch, "amd-smi", amd_smi_listing(PHYSICAL), env).has_rocm is False


@pytest.mark.parametrize(
    "stdout, has_rocm",
    [(hipinfo_listing(["gfx1200"]), True), ("Segmentation fault\n", False)],
    ids = ["arch-printed", "no-arch"],
)
def test_a_crashed_hipinfo_counts_only_when_it_named_an_arch(monkeypatch, stdout, has_rocm):
    # 0xC0000005 after gcnArchName (#6043); amd-smi used to cover this and Windows no longer runs it.
    host = detect(monkeypatch, "hipinfo", stdout, {}, returncode = 0xC0000005)
    assert host.has_rocm is has_rocm
    assert host.rocm_gfx_target == ("gfx1200" if has_rocm else None)


def test_hipinfo_keeps_indexing_a_rocr_mask(monkeypatch):
    # Windows HIP ignores ROCR_VISIBLE_DEVICES, so hipinfo lists every card and the index applies.
    host = detect(monkeypatch, "hipinfo", hipinfo_listing(PHYSICAL), {"ROCR_VISIBLE_DEVICES": "1"})
    assert host.rocm_gfx_target == "gfx1201"


def test_hipinfo_under_cuda_and_rocr_masks_takes_the_cuda_survivor(monkeypatch):
    # hipinfo ignores ROCR but CUDA_VISIBLE_DEVICES=2,0 lists physical [2, 0]: survivor 0 is GPU 2.
    env = {"CUDA_VISIBLE_DEVICES": "2,0", "ROCR_VISIBLE_DEVICES": "1"}
    host = detect(monkeypatch, "hipinfo", hipinfo_listing([PHYSICAL[2], PHYSICAL[0]]), env)
    assert host.rocm_gfx_target == "gfx1100"


@pytest.mark.parametrize(
    "env,expected",
    [
        # An all-hiding ROCR mask still means no GPU, as before survivor indexing.
        ({"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "-1"}, None),
        ({"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": ""}, None),
        ({"ROCR_VISIBLE_DEVICES": "-1"}, None),
        # Otherwise the CUDA mask's survivor 0, as in the mixed-mask test above.
        ({"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "1"}, "gfx1151"),
        # HIP_VISIBLE_DEVICES still wins over both.
        ({"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "-1"}, "gfx1151"),
    ],
)
def test_hipinfo_honours_an_all_hiding_rocr_mask(env, expected, monkeypatch):
    for var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising = False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    out = hipinfo_listing(["gfx1151"])
    assert m._pick_rocm_gfx_target(out, hip_filtered = True) == expected


def detect_driver_only(
    monkeypatch,
    adapters,
    env = None,
    which = None,
):
    monkeypatch.setattr(m.platform, "system", lambda: "Windows")
    monkeypatch.setattr(m.platform, "machine", lambda: "AMD64")
    for var in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_PATH",
        "ROCM_PATH",
        "UNSLOTH_ENABLE_AMD_SMI",
        "UNSLOTH_ROCM_GFX_ARCH",
        "GPU_DEVICE_ORDINAL",
    ):
        monkeypatch.delenv(var, raising = False)
    for var, value in (env or {}).items():
        monkeypatch.setenv(var, value)
    which = which or {"powershell": "powershell"}
    monkeypatch.setattr(m.shutil, "which", lambda name, path = None: which.get(name))
    monkeypatch.setattr(m, "nvidia_library_inventory", lambda *a, **k: None)
    monkeypatch.setattr(m, "windows_amd_gpu_in_registry", lambda: True)
    monkeypatch.setattr(m, "windows_intel_gpu_in_registry", lambda: False)
    calls = []

    def fake_run_capture(command, **kwargs):
        calls.append(command)
        if command[0] == "powershell" and "Win32_VideoController" in command[-1]:
            out = "".join(f"{name}|{code}\n" for name, code in adapters)
            return SimpleNamespace(returncode = 0, stdout = out, stderr = "")
        return SimpleNamespace(returncode = 1, stdout = "", stderr = "")

    monkeypatch.setattr(m, "run_capture", fake_run_capture)
    return m.detect_host(), calls


def test_driver_only_host_selects_rocm_from_the_gpu_name(monkeypatch):
    host, _ = detect_driver_only(
        monkeypatch, [("AMD Radeon RX 6500 XT", 0), ("AMD Radeon RX 5700", 0)]
    )
    assert (host.has_rocm, host.rocm_gfx_target) == (True, "gfx1034")
    assert host.rocm_gfx_targets == ["gfx1034", "gfx1010"]
    route = m.route_backend_request(
        backend = "auto",
        published_repo = "unslothai/llama.cpp",
        published_release_tag = "",
        host = host,
    )
    assert (route.persist_rocm_gfx, route.host.vulkan_routed) == ("gfx1034", False)


def test_driver_only_host_prefers_the_discrete_card_over_the_igpu(monkeypatch):
    host, _ = detect_driver_only(
        monkeypatch, [("AMD Radeon 780M Graphics", 0), ("AMD Radeon RX 7900 XTX", 0)]
    )
    assert host.rocm_gfx_target == "gfx1100"


def test_driver_only_host_skips_a_disabled_adapter(monkeypatch):
    host, _ = detect_driver_only(
        monkeypatch, [("AMD Radeon RX 7900 XTX", 0), ("AMD Radeon RX 6500 XT", 45)]
    )
    assert host.rocm_gfx_targets == ["gfx1100"]


def test_driver_only_host_with_only_a_disabled_adapter_stays_off_rocm(monkeypatch):
    host, _ = detect_driver_only(monkeypatch, [("AMD Radeon RX 7900 XTX", 22)])
    assert (host.has_rocm, host.rocm_gfx_target) == (False, None)


def test_driver_only_host_skips_an_unmapped_igpu_name(monkeypatch):
    host, _ = detect_driver_only(
        monkeypatch,
        [
            ("AMD Radeon(TM) Graphics", 0),
            ("AMD Radeon AI PRO R9700", 0),
            ("AMD Radeon AI PRO R9700", 0),
        ],
    )
    assert (host.rocm_gfx_target, host.rocm_gfx_targets) == ("gfx1201", ["gfx1201", "gfx1201"])


def test_driver_only_host_with_no_known_name_stays_on_vulkan(monkeypatch):
    host, _ = detect_driver_only(monkeypatch, [("AMD Radeon(TM) Graphics", 0)])
    assert (host.has_rocm, host.has_amd_gpu_without_rocm) == (False, True)


def test_driver_only_host_under_a_mask_does_not_guess_from_names(monkeypatch):
    host, calls = detect_driver_only(
        monkeypatch, [("AMD Radeon RX 7900 XTX", 0)], {"HIP_VISIBLE_DEVICES": "0"}
    )
    assert host.has_rocm is False
    assert not any("AMD|Radeon" in c[-1] for c in calls)


def test_driver_only_host_never_runs_the_venv_hipinfo(monkeypatch, tmp_path):
    scripts = tmp_path / "venv" / "Scripts"
    scripts.mkdir(parents = True)
    venv_hipinfo = str(scripts / "hipInfo.exe")
    monkeypatch.setattr(m.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setattr(m.sys, "executable", str(scripts / "python.exe"))
    which = {"powershell": "powershell", "hipinfo": venv_hipinfo}
    monkeypatch.setattr(m.shutil, "which", lambda name, path = None: which.get(name))
    host, calls = detect_driver_only(monkeypatch, [("AMD Radeon RX 6500 XT", 0)], which = which)
    assert venv_hipinfo not in [c[0] for c in calls]
    assert (host.has_rocm, host.rocm_gfx_target) == (True, "gfx1034")


def test_sdk_hipinfo_without_an_arch_still_maps_the_gpu_name(monkeypatch):
    which = {
        "powershell": "powershell",
        "hipinfo": os.path.join(os.path.abspath(os.sep), "HIP", "bin", "hipinfo.exe"),
    }
    host, calls = detect_driver_only(monkeypatch, [("AMD Radeon RX 9070 XT", 0)], which = which)
    assert which["hipinfo"] in [c[0] for c in calls]
    assert (host.has_rocm, host.rocm_gfx_target) == (True, "gfx1201")


def test_driver_only_host_under_gpu_device_ordinal_does_not_guess_from_names(monkeypatch):
    host, calls = detect_driver_only(
        monkeypatch,
        [("AMD Radeon RX 6500 XT", 0), ("AMD Radeon RX 7900 XTX", 0)],
        env = {"GPU_DEVICE_ORDINAL": "1"},
    )
    assert (host.has_rocm, host.rocm_gfx_target) == (False, None)
    # Vulkan ignores the ordinal, so the hidden card must not be auto-routed there either.
    assert host.has_amd_gpu_without_rocm is False
