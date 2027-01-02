# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GTX 10 or older gets the native engine's Vulkan build: the released CUDA build has no code for it."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend as bk
from core.inference import sd_cpp_engine
from core.inference import video, video_sd_cpp
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import find_sd_cpp_binary
from models.inference import DiffusionStatusResponse, VideoStatusResponse
from utils import llama_cpp_freshness

from .test_sd_cpp_refused_build import _refused_binary, host, sdmod  # noqa: F401

GTX = {"vendor": "nvidia", "index": 0, "name": "NVIDIA GeForce GTX 1080 Ti"}
PLATFORMS = [("linux", "x86_64"), ("win32", "AMD64")]
_cuda_gpu_for_cpu_torch = r._cuda_gpu_for_cpu_torch


@pytest.fixture(params = PLATFORMS, ids = ["linux", "windows"])
def old_card(host, monkeypatch, request):  # noqa: F811
    system, machine = request.param
    monkeypatch.setattr(sdmod, "DEFAULT_TAG", "build-1")
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "61")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    monkeypatch.setattr(r, "sys", SimpleNamespace(platform = system, modules = sys.modules))
    monkeypatch.setattr(r, "platform", SimpleNamespace(machine = lambda: machine))
    monkeypatch.setattr(r, "_physical_inventory", lambda: {"devices": [GTX]})
    monkeypatch.setattr(r, "_vulkan_loader_loads", lambda: True)
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: vendors == {"nvidia"})
    # The `host` fixture has no card: here the real check reads the one above.
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", _cuda_gpu_for_cpu_torch)
    return host


def _torch(
    host,
    monkeypatch,
    backend,
    llama = "vulkan",
):  # noqa: F811
    host.torch(backend)
    monkeypatch.setattr(sd_cpp_engine, "_llama_server_binary", lambda: "/opt/llama/llama-server")
    monkeypatch.setattr(
        llama_cpp_freshness, "read_install_marker", lambda _b: {"runtime_line": llama}
    )


def _installed():
    return bk._installed_accelerator_of(find_sd_cpp_binary())


@pytest.mark.parametrize("backend", ["cuda", "cpu"])
@pytest.mark.parametrize("sm", ["52", "61"])
def test_an_old_card_gets_the_vulkan_build(old_card, monkeypatch, backend, sm):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", sm)
    _torch(old_card, monkeypatch, backend)
    assert old_card.image() == "sd_cpp"
    assert old_card.downloads == ["vulkan"]


def test_a_cuda_build_installed_before_is_replaced(old_card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "86")
    old_card.image()
    assert _installed() == "cuda"
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "61")
    old_card.restart()
    old_card.image()
    assert _installed() == "vulkan"


def test_video_takes_the_same_build(old_card):
    old_card.video()
    old_card.image()
    assert old_card.downloads == ["vulkan"]


@pytest.mark.parametrize("sm, device", [("61", "vulkan"), ("86", "cpu")])
def test_h3_clips_without_a_cuda_torch_use_the_old_card(old_card, monkeypatch, sm, device):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", sm)
    _torch(old_card, monkeypatch, "cpu")
    old_card.image()
    assert video.h3_gguf_engine("a/b", "h3-Q4_K_M.gguf")[0] == device
    build = video_sd_cpp.engine_build(find_sd_cpp_binary())
    assert (build or {}).get("name") == ("Vulkan" if device == "vulkan" else None)


@pytest.mark.parametrize("sm, build", [("61", "vulkan"), ("86", "cuda")])
def test_a_picked_nvidia_card_still_draws(old_card, monkeypatch, sm, build):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", sm)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_SD_CPP_DEVICE", "nvidia")
    _torch(old_card, monkeypatch, "cpu")
    assert old_card.image() == "sd_cpp"
    assert old_card.downloads == [build]


@pytest.mark.parametrize("backend", ["cuda", "cpu"])
def test_without_a_vulkan_driver_the_processor_draws_and_the_page_says_why(
    old_card, monkeypatch, backend
):
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    _torch(old_card, monkeypatch, backend)
    old_card.image()
    assert old_card.downloads == ["cpu"]
    notice = bk.processor_notice("cuda", find_sd_cpp_binary())
    assert "has no code for this graphics card" in notice and "driver" in notice


def test_a_vulkan_build_that_cannot_start_steps_down_to_the_processor(old_card, monkeypatch):
    _torch(old_card, monkeypatch, "cpu")
    old_card.payload["vulkan"] = _refused_binary()
    assert old_card.image() == "sd_cpp"
    assert old_card.downloads == ["vulkan", "cpu"]


@pytest.mark.parametrize("sms", ["70", "75", "86", "120", "61,86"])
def test_other_cards_keep_the_cuda_build(old_card, monkeypatch, sms):
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: "12")
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", sms)
    assert bk.preferred_accelerator("cuda") == "cuda"


def test_the_cuda13_build_starts_one_generation_later(old_card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "70")
    assert not sdmod.pinned_cuda_lacks_host("12")
    assert sdmod.pinned_cuda_lacks_host("13")


def test_an_unread_card_or_another_release_keeps_the_cuda_build(old_card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "their-own-build")
    assert bk.preferred_accelerator("cuda") == "cuda"
    monkeypatch.setenv("UNSLOTH_SD_CPP_TAG", "build-1")
    monkeypatch.delenv("UNSLOTH_SD_CPP_CUDA_SMS")
    monkeypatch.setattr(sdmod, "host_cuda_sms", lambda: ([], []))
    assert bk.preferred_accelerator("cuda") == "cuda"


@pytest.mark.parametrize("cards, build", [(1, "vulkan"), (2, "cpu")])
def test_a_card_hidden_from_cuda_is_never_drawn_on(old_card, monkeypatch, cards, build):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    devices = [{**GTX, "index": i} for i in range(cards)]
    monkeypatch.setattr(r, "_physical_inventory", lambda: {"devices": devices})
    assert bk.preferred_accelerator("cuda") == build


@pytest.mark.parametrize("sm, name", [("61", "Vulkan"), ("86", None)])
def test_the_status_names_the_build(old_card, monkeypatch, sm, name):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", sm)
    old_card.image()
    binary = find_sd_cpp_binary()
    sd = SimpleNamespace(binary = binary, version = lambda **_: "x")
    backend = bk.SdCppDiffusionBackend(engine = sd)
    for attribute, answer in (
        ("_resolve_engine", sd),
        ("_asset_specs", []),
        ("_set_expected_bytes", None),
        ("_fetch_assets", {"diffusion_model": "/m/z.gguf"}),
    ):
        monkeypatch.setattr(backend, attribute, lambda *_a, _answer = answer, **_k: _answer)
    fam = detect_family("z-image")
    backend._load_token = 1
    backend._run_load(
        repo_id = "unsloth/Z-Image-Turbo-GGUF",
        gguf_filename = "z-image-turbo-Q4_K_S.gguf",
        base = fam.base_repo,
        fam = fam,
        hf_token = None,
        _load_token = 1,
    )
    build = DiffusionStatusResponse(**backend.status()).engine_build
    assert (build or {}).get("name") == name
    assert VideoStatusResponse(loaded = True, engine_build = build).engine_build == build


def test_the_pinned_floors_match_the_release():
    """Checked with the pin: every bundle's oldest compute capability in the release manifest."""
    assert sdmod.PINNED_CUDA_MIN_SM == {"12": 70, "13": 75}
    assert {
        line
        for name in sdmod.PINNED_RELEASE_ASSETS[sdmod.DEFAULT_TAG]
        for line in ("12", "13")
        if f"cuda{line}" in name
    } == set(sdmod.PINNED_CUDA_MIN_SM)


@pytest.fixture
def old_driver(old_card, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "86")
    monkeypatch.setattr(sdmod, "_HOST_CACHE", [])
    pc = SimpleNamespace(driver_cuda_version = (12, 2))
    monkeypatch.setattr(sdmod, "_llama_installer", lambda: SimpleNamespace(detect_host = lambda: pc))
    return SimpleNamespace(host = old_card, pc = pc)


@pytest.mark.parametrize("backend", ["cuda", "cpu"])
def test_an_older_driver_gets_the_vulkan_build(old_driver, monkeypatch, backend):
    _torch(old_driver.host, monkeypatch, backend)
    assert old_driver.host.image() == "sd_cpp"
    assert old_driver.host.downloads == ["vulkan"]
    reason = bk.engine_build_info("cuda", find_sd_cpp_binary())["reason"]
    assert "needs NVIDIA driver 550 or newer" in reason


def test_the_processor_build_of_before_is_replaced(old_driver, monkeypatch):
    _torch(old_driver.host, monkeypatch, "cpu")
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", lambda: False)
    old_driver.host.image()
    assert _installed() == "cpu"
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", _cuda_gpu_for_cpu_torch)
    old_driver.host.restart()
    old_driver.host.image()
    assert _installed() == "vulkan"
    assert r.native_engine_on_gpu_beside_cpu_torch(settled = True)


def test_without_vulkan_the_processor_build_of_before_is_kept(old_driver, monkeypatch):
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    _torch(old_driver.host, monkeypatch, "cpu")
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", lambda: False)
    old_driver.host.image()
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", _cuda_gpu_for_cpu_torch)
    old_driver.host.restart()
    old_driver.host.image()
    assert old_driver.host.downloads == ["cpu"]


def test_offline_the_processor_build_of_before_goes_on_and_the_page_says_why(
    old_driver, monkeypatch
):
    _torch(old_driver.host, monkeypatch, "cpu")
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", lambda: False)
    old_driver.host.image()
    monkeypatch.setattr(r, "_cuda_gpu_for_cpu_torch", _cuda_gpu_for_cpu_torch)
    old_driver.host.restart()
    asked = []

    def _offline(url, dest, **_k):
        asked.append(url)
        raise OSError("no network")

    monkeypatch.setattr(sdmod, "_download", _offline)
    assert [old_driver.host.image() for _ in range(3)] == ["sd_cpp"] * 3
    assert _installed() == "cpu" and len(asked) == 1
    assert not r.native_engine_on_gpu_beside_cpu_torch(settled = True)
    notice = bk.processor_notice("cuda", find_sd_cpp_binary())
    assert "Vulkan build of the engine is not installed" in notice
    assert "Connect this PC to the internet" in notice


@pytest.mark.parametrize("mask", ["", "-1", "none"])
def test_cards_hidden_from_vulkan_keep_the_processor(old_driver, monkeypatch, mask):
    monkeypatch.setenv("GGML_VK_VISIBLE_DEVICES", mask)
    _torch(old_driver.host, monkeypatch, "cpu")
    assert old_driver.host.image() == "sd_cpp"
    assert old_driver.host.downloads == ["cpu"]


@pytest.mark.parametrize(
    "mask, build", [("", "cpu"), ("-1", "cpu"), ("0", "vulkan"), ("GPU-1a2b", "vulkan")]
)
def test_a_cuda_mask_on_a_pc_with_one_card(old_driver, monkeypatch, mask, build):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    _torch(old_driver.host, monkeypatch, "cpu")
    old_driver.host.image()
    assert old_driver.host.downloads == [build]


def test_native_video_takes_the_older_driver_card(old_driver, monkeypatch):
    _torch(old_driver.host, monkeypatch, "cpu")
    assert video_sd_cpp._native_accelerator() == "vulkan"
    old_driver.host.image()
    build = video_sd_cpp.engine_build(find_sd_cpp_binary())
    assert "needs NVIDIA driver 550 or newer" in build["reason"]


@pytest.mark.parametrize("driver", [None, (12, 4), (13, 0)])
@pytest.mark.parametrize("llama, build", [("vulkan", "auto"), ("cpu", "auto"), ("cuda12", "cuda")])
def test_a_newer_driver_follows_llama_cpp_as_before(old_driver, monkeypatch, driver, llama, build):
    old_driver.pc.driver_cuda_version = driver
    _torch(old_driver.host, monkeypatch, "cpu", llama = llama)
    assert r.image_install_accelerator("cpu") == build


@pytest.mark.parametrize("devices", [[], [{"vendor": "amd", "index": 0}]])
def test_without_an_nvidia_card_no_driver_is_read(old_driver, monkeypatch, devices):
    _torch(old_driver.host, monkeypatch, "cpu")
    monkeypatch.setattr(r, "_physical_inventory", lambda: {"devices": devices})
    monkeypatch.setattr(sdmod, "_llama_installer", lambda: pytest.fail("read the driver"))
    assert r.image_install_accelerator("cpu") == "auto"


def test_after_the_driver_update_the_cuda_build_comes(old_driver, monkeypatch):
    old_driver.host.image()
    assert _installed() == "vulkan"
    monkeypatch.setattr(sdmod, "_HOST_CACHE", [])
    old_driver.pc.driver_cuda_version = (12, 4)
    old_driver.host.restart()
    old_driver.host.image()
    assert _installed() == "cuda"


def test_an_older_driver_without_vulkan_is_named(old_driver, monkeypatch):
    monkeypatch.setattr(r, "_hardware_vulkan_driver", lambda vendors: False)
    _torch(old_driver.host, monkeypatch, "cpu")
    old_driver.host.image()
    assert old_driver.host.downloads == ["cpu"]
    notice = bk.processor_notice("cuda", find_sd_cpp_binary())
    assert "needs NVIDIA driver 550 or newer" in notice and "Update the graphics card" in notice


@pytest.mark.parametrize("driver", [None, (12, 4), (12, 8), (13, 0)])
def test_other_drivers_keep_the_cuda_build(old_driver, driver):
    old_driver.pc.driver_cuda_version = driver
    assert bk.preferred_accelerator("cuda") == "cuda"


def test_an_old_card_with_an_old_driver_is_not_sent_for_a_driver(old_driver, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_CUDA_SMS", "61")
    assert bk._cuda_build_gap() == "has no code for this graphics card"


def test_card_and_driver_are_read_in_one_detection(old_driver, monkeypatch):
    monkeypatch.delenv("UNSLOTH_SD_CPP_CUDA_SMS")
    pc = SimpleNamespace(
        driver_cuda_version = (13, 0), compute_caps = ["86"], physical_compute_caps = ["86"]
    )
    calls = []
    monkeypatch.setattr(
        sdmod,
        "_llama_installer",
        lambda: SimpleNamespace(detect_host = lambda: calls.append(1) or pc),
    )
    assert [bk.preferred_accelerator("cuda") for _ in range(3)] == ["cuda"] * 3
    assert calls == [1]


def test_a_failed_detection_keeps_the_cuda_build_and_is_not_repeated(old_driver, monkeypatch):
    monkeypatch.delenv("UNSLOTH_SD_CPP_CUDA_SMS")
    calls = []

    def _fails():
        calls.append(1)
        raise OSError("no nvidia-smi")

    monkeypatch.setattr(sdmod, "_llama_installer", lambda: SimpleNamespace(detect_host = _fails))
    assert [bk.preferred_accelerator("cuda") for _ in range(3)] == ["cuda"] * 3
    assert calls == [1]


def test_the_error_of_an_unread_older_driver_is_final_until_the_driver_changes(
    old_driver, monkeypatch
):
    old_driver.pc.driver_cuda_version = None
    _torch(old_driver.host, monkeypatch, "cpu", llama = "cuda12")
    old_driver.host.image()
    binary = find_sd_cpp_binary()
    assert _installed() == "cuda"
    bk.note_accelerator_failure_from_output(binary, "CUDA error: device kernel image is invalid")
    assert bk.preferred_accelerator("cuda") == "cpu"
    old_driver.host.restart()
    assert bk.preferred_accelerator("cuda") == "cpu"
    old_driver.host.libraries = "after the driver update"
    assert bk.preferred_accelerator("cuda") == "cuda"
