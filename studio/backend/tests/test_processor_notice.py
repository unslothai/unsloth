# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import types

import pytest

pytest.importorskip("av")

from core.inference import diffusion_engine_router as r, sd_cpp_backend as bk
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import find_sd_cpp_binary
from models.inference import DiffusionStatusResponse, VideoStatusResponse

from .test_sd_cpp_refused_build import _dies, _starting, host  # noqa: F401
from .test_video_sd_cpp_native import (  # noqa: F401
    NVIDIA,
    RADEON,
    WAN5B,
    _no_torch,
    engine,
    h3_on,
    served,
)

CARDS = {"cuda": "_cuda_gpu_for_cpu_torch", "vulkan": "_vulkan_gpu_for_cpu_torch"}
NAMES = {"cuda": "CUDA", "vulkan": "Vulkan"}


@pytest.fixture
def pc(host, monkeypatch):  # noqa: F811
    host.torch("cpu")

    def made_up(klass, *, dead):
        monkeypatch.setattr(r, CARDS[klass], lambda: True)
        host.payload[klass] = _dies() if dead else _starting()
        return host

    def status():
        host.image()
        binary = find_sd_cpp_binary()
        sd = types.SimpleNamespace(binary = binary, version = lambda **_: "x")
        backend = bk.SdCppDiffusionBackend(engine = sd)
        for name, answer in (
            ("_resolve_engine", sd),
            ("_asset_specs", []),
            ("_set_expected_bytes", None),
            ("_fetch_assets", {"diffusion_model": "/m/z.gguf"}),
        ):
            monkeypatch.setattr(backend, name, lambda *_a, _answer = answer, **_k: _answer)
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
        return DiffusionStatusResponse(**backend.status())

    made_up.status = status
    return made_up


def _no_card_listed(monkeypatch):
    monkeypatch.setattr(bk, "sd_cpp_accelerator_device_verdict", lambda _b: False)
    monkeypatch.setattr(bk, "_cached_device_listing", lambda _b, **_k: "CPU\tprocessor\n")


@pytest.mark.parametrize("klass", CARDS)
def test_a_build_that_cannot_start_is_named_until_a_driver_update(pc, klass):
    host = pc(klass, dead = True)  # noqa: F811
    for _ in range(2):
        host.image()
    slow = pc.status()
    assert slow.device == "cpu"
    assert (
        f"The {NAMES[klass]} build of the engine does not run on this PC" in slow.processor_notice
    )
    assert "Update the graphics card's driver" in slow.processor_notice
    host.payload[klass] = _starting()
    host.libraries = "libs-2"
    fast = pc.status()
    assert fast.device == klass and fast.processor_notice is None


def test_the_native_engine_says_nothing_of_a_missing_triton(pc, monkeypatch):
    from core import _triton_guard

    monkeypatch.setattr(_triton_guard, "_NOTICE", "Install it: pip install triton")
    pc("cuda", dead = False).image()
    status = pc.status()
    assert status.loaded and status.slower_notice is None and status.slower_command is None


def test_a_build_that_starts_without_finding_the_card_is_named(pc, monkeypatch):
    pc("vulkan", dead = False)
    _no_card_listed(monkeypatch)
    assert "does not find the graphics card" in pc.status().processor_notice


@pytest.mark.parametrize("backend", ["cpu", "cuda", "rocm", "xpu"])
def test_the_message_never_starts_the_engine(pc, host, monkeypatch, backend):  # noqa: F811
    klass = {"cpu": "cuda", "xpu": "vulkan"}.get(backend, backend)
    if backend == "cpu":
        pc(klass, dead = False)
    host.torch(backend)
    host.image()
    binary = find_sd_cpp_binary()
    assert bk._installed_accelerator_of(binary) == klass
    monkeypatch.setattr(bk, "_LAST_DEVICE_LISTING", {})
    monkeypatch.setattr(bk, "_sd_cpp_probe_output", lambda *_a: pytest.fail("started the engine"))
    assert bk.processor_notice(klass, binary) is None


def test_the_build_studio_chose_is_the_one_named(pc, host, monkeypatch):  # noqa: F811
    host.torch("cpu")
    host.image()
    binary = find_sd_cpp_binary()
    monkeypatch.setattr(bk, "preferred_accelerator", lambda *_a: "vulkan")
    monkeypatch.setattr(bk, "native_package_missing", lambda _a: False)
    assert bk.processor_notice("rocm", binary).startswith("The Vulkan build")


def test_a_crash_while_drawing_promises_no_driver_update(pc):
    host = pc("cuda", dead = False)  # noqa: F811
    host.image()
    bk.note_accelerator_runtime_failure("cuda", proven = True)
    notice = pc.status().processor_notice
    assert "does not run on this PC" in notice and "driver" not in notice


def test_a_pc_whose_card_build_could_not_be_downloaded_is_told(pc, monkeypatch):
    host = pc("cuda", dead = False)  # noqa: F811
    monkeypatch.setattr(r, CARDS["cuda"], lambda: False)
    host.image()
    monkeypatch.setattr(r, CARDS["cuda"], lambda: True)

    def offline(*_a, **_k):
        raise OSError("no internet")

    download = bk._installer_module()._download
    monkeypatch.setattr(bk._installer_module(), "_download", offline)
    notice = pc.status().processor_notice
    assert "is not installed" in notice and "restart Studio" in notice
    monkeypatch.setattr(bk._installer_module(), "_download", download)
    host.restart()
    online = pc.status()
    assert online.device == "cuda" and online.processor_notice is None


def test_an_engine_the_user_installed_hears_nothing(pc, tmp_path):
    host = pc("cuda", dead = True)  # noqa: F811
    host.image()
    assert bk.preferred_accelerator("cuda") == "cpu"
    own = tmp_path / "sd-cli"
    own.write_bytes(_starting())
    assert bk.processor_notice("cuda", str(own)) is None


def test_a_pc_without_a_card_hears_nothing(pc, host):  # noqa: F811
    status = pc.status()
    assert status.device == "cpu" and status.processor_notice is None


def _video_notice(status):
    return VideoStatusResponse(**status).processor_notice


@pytest.mark.parametrize("card, klass", [(NVIDIA, "cuda"), (RADEON, "vulkan")])
def test_a_minimax_h3_clip_on_the_processor_is_explained(
    h3_on,  # noqa: F811
    served,  # noqa: F811
    monkeypatch,
    card,
    klass,
):
    assert h3_on("linux", card)[0] == klass and _video_notice(served.backend.status()) is None
    _no_card_listed(monkeypatch)
    assert h3_on("linux", card)[0] == "cpu"
    assert (
        f"The {NAMES[klass]} build of the engine does not find the graphics card, so clips are made"
        in _video_notice(served.backend.status())
    )


@pytest.mark.parametrize("card", [NVIDIA, RADEON])
def test_a_clip_after_the_build_failed_for_pictures_is_explained(
    h3_on,  # noqa: F811
    served,  # noqa: F811
    monkeypatch,
    card,
):
    monkeypatch.setattr(bk, "accelerator_runtime_failed", lambda a, *_c: a in NAMES)
    monkeypatch.setattr(bk, "fallback_accelerator_for", bk._ACCELERATOR_FALLBACK.get)
    assert h3_on("linux", card)[0] == "cpu"
    assert "does not run on this PC, so clips" in _video_notice(served.backend.status())
    assert "does not run on this PC, so clips" in _video_notice(served.load(WAN5B))


def test_a_clip_on_a_card_the_kept_cuda_build_does_not_know_is_explained(
    h3_on,  # noqa: F811
    served,  # noqa: F811
    monkeypatch,
):
    gap = "has no code for this graphics card"
    monkeypatch.setattr(bk, "_cuda_build_gap", lambda _card = None: gap)
    monkeypatch.setattr(bk, "_build_for_old_nvidia_card", lambda _card = None: "cuda")
    assert h3_on("linux", NVIDIA)[0] == "cuda"
    for status in (served.backend.status(), served.load(WAN5B)):
        notice = _video_notice(status)
        assert gap in notice and "clips cannot be made. Connect this PC to the internet" in notice
