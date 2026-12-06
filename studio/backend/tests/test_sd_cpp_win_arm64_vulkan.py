# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows arm64 has no CUDA sd.cpp build, so the native win-vulkan-arm64 bundle is its GPU route (RTX Spark):
taken only when the pinned release ships it and a GPU Vulkan can drive is detected, with the CPU build kept
everywhere else."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend

_STUDIO = Path(__file__).resolve().parents[2]
if str(_STUDIO) not in sys.path:
    sys.path.insert(0, str(_STUDIO))

import install_sd_cpp_prebuilt as inst  # noqa: E402

_ENVS = (
    "UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK",
    "UNSLOTH_DIFFUSION_SD_CPP_DEVICE",
    "UNSLOTH_SD_CPP_TAG",
    "UNSLOTH_SD_CPP_REPO",
    "UNSLOTH_LLAMA_CPP_BACKEND",
    "UNSLOTH_FORCE_VULKAN",
    "CUDA_VISIBLE_DEVICES",
    "GGML_VK_VISIBLE_DEVICES",
    "ZE_AFFINITY_MASK",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)

_TAG = "master-999-abcdef0-u1234567"
_RELEASE = [
    f"sd-{_TAG}-bin-Darwin-macOS-arm64.zip",
    f"sd-{_TAG}-bin-Linux-Ubuntu-22.04-x86_64.zip",
    f"sd-{_TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip",
    f"sd-{_TAG}-bin-Linux-Ubuntu-24.04-aarch64.zip",
    f"sd-{_TAG}-bin-win-cpu-x64.zip",
    f"sd-{_TAG}-bin-win-vulkan-x64.zip",
    f"sd-{_TAG}-bin-win-cuda12-x64.zip",
    f"sd-{_TAG}-bin-win-cpu-arm64.zip",
    f"sd-{_TAG}-bin-win-vulkan-arm64.zip",
    "sd-prebuilt-manifest.json",
]
_RELEASE_WITHOUT_ARM64_VULKAN = [a for a in _RELEASE if "vulkan-arm64" not in a]

_SPARK = {"vendor": "nvidia", "index": 0, "name": "NVIDIA RTX Spark N1X"}
_VEGA = {"vendor": "amd", "index": 0, "name": "AMD Radeon RX 7900 XTX"}


# -- installer: asset resolution ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "machine,accelerator,expected",
    [
        # The new asset, only for an explicit Vulkan request on arm64.
        ("ARM64", "vulkan", "win-vulkan-arm64"),
        # The CPU fallback is unchanged: auto / cpu never take a Vulkan bundle.
        ("ARM64", "auto", "win-cpu-arm64"),
        ("ARM64", "cpu", "win-cpu-arm64"),
        # No CUDA build for arm64, and never an x64 one.
        ("ARM64", "cuda", None),
        # x64 is untouched by the arm64 asset.
        ("AMD64", "vulkan", "win-vulkan-x64"),
        ("AMD64", "auto", "win-cpu-x64"),
    ],
)
def test_windows_asset_resolution_with_the_arm64_vulkan_bundle(machine, accelerator, expected):
    got = inst.resolve_release_asset(
        _RELEASE, system = "Windows", machine = machine, accelerator = accelerator
    )
    if expected is None:
        assert got is None
    else:
        assert got == f"sd-{_TAG}-bin-{expected}.zip"


def test_a_release_without_the_arm64_vulkan_bundle_refuses_vulkan_and_keeps_cpu():
    names = _RELEASE_WITHOUT_ARM64_VULKAN
    assert (
        inst.resolve_release_asset(names, system = "Windows", machine = "ARM64", accelerator = "vulkan")
        is None
    )
    assert (
        inst.resolve_release_asset(names, system = "Windows", machine = "ARM64", accelerator = "auto")
        == f"sd-{_TAG}-bin-win-cpu-arm64.zip"
    )


def _pin(monkeypatch, names):
    monkeypatch.setattr(inst, "DEFAULT_TAG", _TAG)
    monkeypatch.setattr(inst, "PINNED_RELEASE_ASSETS", {_TAG: {n: "0" * 64 for n in names}})
    for e in ("UNSLOTH_SD_CPP_TAG", "UNSLOTH_SD_CPP_REPO"):
        monkeypatch.delenv(e, raising = False)


def test_pinned_release_ships_reads_the_shipped_asset_list(monkeypatch):
    _pin(monkeypatch, _RELEASE)
    assert (
        inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "vulkan") is True
    )
    _pin(monkeypatch, _RELEASE_WITHOUT_ARM64_VULKAN)
    assert (
        inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "vulkan") is False
    )
    assert inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "cpu") is True


def test_the_current_pin_ships_the_arm64_vulkan_bundle():
    names = list(inst.PINNED_RELEASE_ASSETS[inst.DEFAULT_TAG])
    assert f"sd-{inst.DEFAULT_TAG}-bin-win-vulkan-arm64.zip" in names
    assert (
        inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "vulkan") is True
    )
    assert inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "cpu") is True


@pytest.mark.parametrize(
    "env,value",
    [("UNSLOTH_SD_CPP_TAG", "master-1-aaaaaaa-ubbbbbbb"), ("UNSLOTH_SD_CPP_REPO", "someone/fork")],
)
def test_an_overridden_release_is_unknown(monkeypatch, env, value):
    _pin(monkeypatch, _RELEASE)
    monkeypatch.setenv(env, value)
    assert (
        inst.pinned_release_ships(system = "Windows", machine = "ARM64", accelerator = "vulkan") is None
    )


# -- router: which build the image engine asks for ------------------------------------------------------------------


def _host(
    *devices,
    unanswered = (),
    unknown = False,
):
    return {"unknown": unknown, "unanswered": list(unanswered), "devices": list(devices)}


def _platform(monkeypatch, system, machine):
    monkeypatch.setattr(r, "sys", SimpleNamespace(platform = system, modules = sys.modules))
    monkeypatch.setattr(r, "platform", SimpleNamespace(machine = lambda: machine))


@pytest.fixture
def spark(monkeypatch):
    """A Windows arm64 host with an NVIDIA GPU, a working Vulkan loader, and a pin that ships the bundle."""
    for e in _ENVS:
        monkeypatch.delenv(e, raising = False)
    _platform(monkeypatch, "win32", "ARM64")
    _pin(monkeypatch, _RELEASE)
    monkeypatch.setattr(sd_cpp_backend, "_installer_module", lambda: inst)
    monkeypatch.setattr(r, "_physical_inventory", lambda: _host(_SPARK))
    monkeypatch.setattr(r, "_vulkan_loader_loads", lambda: True)
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: True)
    monkeypatch.setattr(r, "_nvidia_adapter_present", lambda: True)
    from core.inference import sd_cpp_engine

    monkeypatch.setattr(sd_cpp_engine, "_llama_server_binary", lambda: None)
    return monkeypatch


def test_spark_with_cpu_torch_takes_the_arm64_vulkan_build(spark):
    assert r.image_install_accelerator("cpu") == "vulkan"


def test_spark_with_cuda_torch_takes_vulkan_for_native_loads(spark):
    # No CUDA sd.cpp build exists for Windows arm64; asking for one installs nothing.
    assert r.image_install_accelerator("cuda") == "vulkan"


def test_a_pin_without_the_bundle_keeps_cpu(spark):
    _pin(spark, _RELEASE_WITHOUT_ARM64_VULKAN)
    assert r.image_install_accelerator("cpu") == "auto"
    # Unchanged from before: the CUDA request stays as it was.
    assert r.image_install_accelerator("cuda") == "cuda"


def test_an_overridden_release_keeps_cpu(spark):
    spark.setenv("UNSLOTH_SD_CPP_TAG", "master-1-aaaaaaa-ubbbbbbb")
    assert r.image_install_accelerator("cpu") == "auto"


@pytest.mark.parametrize(
    "inventory",
    [_host(), _host(unknown = True), _host(unanswered = ["nvidia"])],
)
def test_no_detected_gpu_keeps_cpu(spark, inventory):
    spark.setattr(r, "_physical_inventory", lambda: inventory)
    assert r.image_install_accelerator("cpu") == "auto"


def test_no_vulkan_loader_keeps_cpu(spark):
    spark.setattr(r, "_vulkan_loader_loads", lambda: False)
    assert r.image_install_accelerator("cpu") == "auto"


def test_no_vulkan_driver_for_the_card_keeps_cpu(spark):
    spark.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    assert r.image_install_accelerator("cpu") == "auto"


def test_the_fallback_switch_keeps_cpu(spark):
    spark.setenv("UNSLOTH_DIFFUSION_SD_CPP_VULKAN_FALLBACK", "0")
    assert r.image_install_accelerator("cpu") == "auto"


def test_a_mask_vulkan_does_not_read_keeps_cpu(spark):
    # Vulkan ignores CUDA_VISIBLE_DEVICES, so a card the user hid would be used anyway.
    spark.setenv("CUDA_VISIBLE_DEVICES", "")
    assert r.image_install_accelerator("cpu") == "auto"


def test_a_malformed_ggml_vulkan_mask_keeps_cpu(spark):
    spark.setenv("GGML_VK_VISIBLE_DEVICES", "gpu0")
    assert r.image_install_accelerator("cpu") == "auto"


def test_an_integrated_gpu_needs_an_explicit_vulkan_request(spark):
    # No NVIDIA card (a Snapdragon's Adreno is not in the inventory): like a non-Arc iGPU on x64, only an explicit
    # Vulkan request takes the GPU build.
    spark.setattr(r, "_physical_inventory", lambda: _host())
    spark.setattr(r, "_nvidia_adapter_present", lambda: False)
    assert r.image_install_accelerator("cpu") == "auto"
    spark.setenv("UNSLOTH_LLAMA_CPP_BACKEND", "vulkan")
    assert r.image_install_accelerator("cpu") == "vulkan"


@pytest.mark.parametrize(
    "system,machine", [("win32", "AMD64"), ("linux", "aarch64"), ("darwin", "arm64")]
)
def test_other_hosts_are_unchanged(spark, system, machine):
    # x64 keeps its own rules: an NVIDIA card there is the CUDA route's (#16803), never Vulkan's.
    _platform(spark, system, machine)
    assert r.image_install_accelerator("cpu") == "auto"
    assert r.image_install_accelerator("cuda") == "cuda"


def test_a_failed_vulkan_build_steps_down_to_cpu(spark):
    # The ladder below Vulkan is unchanged: once the arm64 Vulkan build is shown unrunnable, CPU torch gets CPU.
    spark.setattr(sd_cpp_backend, "_vulkan_cpu_rung_applies", lambda: True)
    spark.setattr(
        sd_cpp_backend, "accelerator_runtime_failed", lambda klass, card = None: klass == "vulkan"
    )
    assert sd_cpp_backend.preferred_accelerator(r.image_install_accelerator("cpu")) == "cpu"
