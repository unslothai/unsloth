# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF that needs sd.cpp is refused before the download where no release has a build for the PC (#27117)."""

from __future__ import annotations

import asyncio
import platform
import types

import pytest
from fastapi import HTTPException

from core.inference import diffusion_engine_router as r
from core.inference import sd_cpp_backend, sd_cpp_engine
from core.inference.diffusion_families import detect_family
from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS, ENGINE_SD_CPP

from .test_diffusion_engine_router import (  # noqa: F401 -- the autouse fixture resets router state
    _clean_env_and_state,
    _set_binary,
    _set_device,
    _set_runnable,
)

H3_IMAGE = "unsloth/MiniMax-H3-Image-GGUF"
H3_IMAGE_GGUF = "minimax_h3_image_pruned-UD-Q4_K_XL.gguf"
MOSS = "unsloth/MOSS-Image-SFT-GGUF"
SPARK = ("Linux", "aarch64")
WINDOWS_ARM = ("Windows", "ARM64")
LINUX = ("Linux", "x86_64")


def _installer():
    return sd_cpp_backend._installer_module()


def _arm_pc(
    monkeypatch,
    *,
    cuda = "13",
    old_glibc = None,
):
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: cuda)
    monkeypatch.setattr(
        _installer()._llama_installer(), "_glibc_below_arm64_cuda", lambda: old_glibc
    )


@pytest.fixture
def host(monkeypatch):
    def _set(
        system,
        machine,
        backend = "cuda",
        *,
        vulkan_card = False,
    ):
        monkeypatch.setattr(platform, "system", lambda: system)
        monkeypatch.setattr(platform, "machine", lambda: machine)
        monkeypatch.setattr(r, "_windows_arm64_vulkan_gpu", lambda: vulkan_card)
        monkeypatch.setattr(r, "family_pipeline_available", lambda fam: fam is not None)
        monkeypatch.setattr(r, "ensure_sd_server_binary", lambda **_: None)
        _set_device(monkeypatch, backend)
        _set_binary(monkeypatch, None)
        _set_runnable(monkeypatch)
        _arm_pc(monkeypatch)

    monkeypatch.setenv("UNSLOTH_DIFFUSION_SD_CPP_INSTALL", "auto")
    return _set


@pytest.mark.parametrize(
    "system, machine, accelerator, expected",
    [
        ("Linux", "aarch64", "cuda", True),
        ("Linux", "aarch64", "vulkan", False),
        ("Linux", "aarch64", "rocm", False),
        ("Linux", "aarch64", "auto", True),
        ("Windows", "ARM64", "cuda", False),
        ("Windows", "ARM64", "rocm", False),
        ("Windows", "ARM64", "vulkan", True),
        ("Linux", "x86_64", "cuda", True),
        ("Windows", "AMD64", "cuda", True),
        ("Linux", "x86_64", "rocm", True),
        ("Windows", "AMD64", "rocm", True),
        ("Darwin", "arm64", "auto", True),
        ("Darwin", "x86_64", "auto", True),
    ],
)
def test_the_hosts_with_a_package(monkeypatch, system, machine, accelerator, expected):
    _arm_pc(monkeypatch)
    kwargs = dict(system = system, machine = machine, accelerator = accelerator)
    assert _installer().host_has_package(**kwargs) is expected


def test_a_release_of_the_users_own_is_never_judged(monkeypatch):
    monkeypatch.setenv("UNSLOTH_SD_CPP_REPO", "someone/stable-diffusion.cpp")
    assert (
        _installer().host_has_package(system = "Linux", machine = "aarch64", accelerator = "cuda") is None
    )


@pytest.mark.parametrize("repo", [H3_IMAGE, MOSS])
@pytest.mark.parametrize("pc", [WINDOWS_ARM])
def test_a_gguf_only_sd_cpp_runs_is_refused_and_names_what_works(host, repo, pc):
    host(*pc)
    fam = detect_family(repo)
    with pytest.raises(r.NativePackageMissing) as refusal:
        r.predict_engine(fam, model_kind = "gguf")
    text = str(refusal.value)
    assert f"no package for {pc[0]} {pc[1]} with CUDA" in text
    assert f"Pick {fam.base_repo} instead" in text and "FP8" in text
    assert not r.family_buildable_here(fam, model_kind = "gguf")
    assert r.predict_engine(fam, model_kind = "pipeline") == ENGINE_DIFFUSERS


@pytest.mark.parametrize("repo", [H3_IMAGE, MOSS])
def test_a_pc_with_a_package_still_takes_it(host, repo):
    fam = detect_family(repo)
    for pc in (LINUX, SPARK):
        host(*pc)
        assert r.predict_engine(fam, model_kind = "gguf") == ENGINE_SD_CPP
    host(*WINDOWS_ARM, vulkan_card = True)
    assert r.predict_engine(fam, model_kind = "gguf") == ENGINE_SD_CPP


# The Arm CUDA bundle links libcudart.so.13 and glibc 2.38.
_TOO_OLD = [
    (dict(cuda = "12"), "CUDA 13 (NVIDIA driver 580 or newer)"),
    (dict(old_glibc = "2.35"), "Ubuntu 24.04 or newer"),
]


@pytest.mark.parametrize("old, needs", _TOO_OLD)
def test_an_arm_pc_too_old_for_the_cuda_package_is_told_before_the_download(
    host, monkeypatch, old, needs
):
    host(*SPARK)
    _arm_pc(monkeypatch, **old)
    refused = _download(H3_IMAGE, monkeypatch, gguf_variant = "UD-Q4_K_XL")
    assert refused.status_code == 409
    assert f"no package for Linux aarch64 with CUDA here (it needs {needs})" in refused.detail
    assert sd_cpp_backend.h3_gpu_build_expected(None, "cuda") is False


@pytest.mark.parametrize("old, needs", [*_TOO_OLD, ({}, None)])
def test_the_installer_never_swaps_a_working_build_for_an_arm_package_that_cannot_start(
    host, monkeypatch, capsys, old, needs
):
    host(*SPARK)
    _arm_pc(monkeypatch, **old)
    inst = _installer()
    release = inst._pinned_release_offline(inst.DEFAULT_REPO, inst.DEFAULT_TAG)
    monkeypatch.setattr(
        inst,
        "_fetch_release",
        lambda *_a, repo = None, **_k: release if repo == inst.DEFAULT_REPO else None,
    )
    monkeypatch.setattr(inst, "_fetch_manifest", lambda *_a, **_k: None)
    kwargs = sd_cpp_backend._install_kwargs("cuda")
    _repo, _release, chosen = inst._resolve_with_fallback("cuda", None, kwargs.get("cuda_major"))
    if needs:
        assert chosen is None and f"it needs {needs}" in capsys.readouterr().err
    else:
        assert chosen.endswith("-bin-Linux-Ubuntu-24.04-aarch64-cuda13.zip")
    assert inst._resolve_with_fallback("cpu", None)[2].endswith("-24.04-aarch64.zip")


def test_an_installed_build_of_the_users_own_is_used(host, monkeypatch):
    host(*WINDOWS_ARM)
    _set_binary(monkeypatch, "/opt/sd-cli")
    monkeypatch.setattr(r, "sd_cpp_binary_runs_family", lambda *_: True)
    monkeypatch.setattr(r, "usable_or_recorded_failure", lambda binary, *_: binary)
    fam = detect_family(H3_IMAGE)
    assert r.native_package_refusal(fam) is None
    assert r.predict_engine(fam, model_kind = "gguf") == ENGINE_SD_CPP


def test_a_gguf_that_diffusers_reads_is_not_touched(host):
    host(*WINDOWS_ARM)
    klein = detect_family("unsloth/FLUX.2-klein-4B-GGUF")
    assert r.predict_engine(klein, model_kind = "gguf") == ENGINE_DIFFUSERS
    with pytest.raises(r.NativePackageMissing, match = "Set the engine to Auto"):
        r.predict_engine(klein, model_kind = "gguf", engine = "sd_cpp")


def test_no_other_way_is_said_plainly(host, monkeypatch):
    host(*WINDOWS_ARM)
    monkeypatch.setattr(r, "family_pipeline_available", lambda fam: False)
    assert r.native_package_refusal(detect_family(H3_IMAGE)).endswith(
        "has no other way to run here."
    )


@pytest.mark.parametrize("repo", [H3_IMAGE, "unsloth/FLUX.2-klein-4B-GGUF"])
def test_an_install_without_pytorch_is_not_sent_to_diffusers(host, monkeypatch, repo):
    host(*WINDOWS_ARM)
    monkeypatch.setattr("core.inference.torch_free.torch_absent", lambda: True)
    fam = detect_family(repo)
    with pytest.raises(r.NativePackageMissing) as refusal:
        r.refuse_diffusers_without_torch(fam, "gguf", r.predict_engine(fam, model_kind = "gguf"))
    text = str(refusal.value)
    assert "no package for Windows ARM64" in text and "upgrade to the full install" in text
    assert "needs PyTorch, which this install does not have" in text
    assert "Diffusers" not in text


def _download(
    repo,
    monkeypatch,
    detected = True,
    **body,
):
    from hub.schemas.downloads import DownloadModelRequest
    from hub.services.models import downloads
    from utils.hardware import hardware as hw

    class Started(Exception):
        pass

    def _claim(*_a, **_k):
        raise Started

    async def _same(repo_id, variant, *_a, **_k):
        return repo_id, variant

    monkeypatch.setattr(downloads, "_audio_cpp_target", _same)
    monkeypatch.setattr(downloads, "resolve_cached_repo_id_case", lambda repo_id, **_: repo_id)
    monkeypatch.setattr(downloads, "_reject_if_load_owned", _claim)
    monkeypatch.setattr(hw, "DETECTION_COMPLETE", types.SimpleNamespace(is_set = lambda: detected))
    try:
        asyncio.run(downloads.download_model_response(DownloadModelRequest(repo_id = repo, **body)))
    except Started:
        return None
    except HTTPException as exc:
        return exc
    raise AssertionError("the download neither started nor was refused")


def test_the_download_api_refuses_before_it_starts(host, monkeypatch):
    host(*WINDOWS_ARM)
    refused = _download(H3_IMAGE, monkeypatch, gguf_variant = "UD-Q4_K_XL")
    assert refused.status_code == 409 and "no package for Windows ARM64" in refused.detail
    scoped = dict(scope_id = "diffusion", files = [H3_IMAGE_GGUF])
    assert _download(H3_IMAGE, monkeypatch, **scoped).status_code == 409
    assert _download("unsloth/FLUX.2-klein-4B-GGUF", monkeypatch, gguf_variant = "Q4_K_M") is None
    assert _download("unsloth/Qwen3-4B-GGUF", monkeypatch, gguf_variant = "Q4_K_M") is None
    assert _download(H3_IMAGE, monkeypatch, detected = False, gguf_variant = "UD-Q4_K_XL") is None
    host(*LINUX)
    assert _download(H3_IMAGE, monkeypatch, gguf_variant = "UD-Q4_K_XL") is None


def _plan(monkeypatch):
    from core.inference import diffusion, diffusion_hub_evidence
    from models.inference import DiffusionLoadRequest
    from routes import inference

    monkeypatch.setattr(diffusion_hub_evidence, "prefetch_for_pick", lambda *_a, **_k: None)
    monkeypatch.setattr(
        diffusion,
        "resolve_diffusion_device_target",
        lambda *_a, **_k: types.SimpleNamespace(device = "cuda", backend = "cuda"),
    )
    request = DiffusionLoadRequest(
        model_path = H3_IMAGE, gguf_filename = H3_IMAGE_GGUF, model_kind = "gguf"
    )
    return asyncio.run(inference.diffusion_download_plan(request, current_subject = "t"))


def test_the_images_page_and_the_hub_get_the_reason_in_the_plan(host, monkeypatch):
    host(*WINDOWS_ARM)
    plan = _plan(monkeypatch)
    assert plan.entries == [] and plan.total_bytes == 0
    assert plan.incompatible_code == r.NO_ENGINE_PACKAGE_CODE
    assert "Pick MiniMaxAI/MiniMax-H3-Image instead" in plan.incompatible_reason


@pytest.mark.parametrize(
    "pc, cuda, said",
    [
        (SPARK, "13", False),
        (SPARK, "12", True),
        (WINDOWS_ARM, "13", True),
        (LINUX, "13", False),
        (LINUX, "12", False),
    ],
)
def test_the_h3_video_gguf_says_that_it_renders_on_the_processor(host, monkeypatch, pc, cuda, said):
    from core.inference import video as v
    from core.inference.video_families import detect_video_family

    host(*pc)
    _arm_pc(monkeypatch, cuda = cuda)
    monkeypatch.setattr(
        v,
        "resolve_diffusion_device_target",
        lambda *_a, **_k: types.SimpleNamespace(device = "cuda", backend = "cuda"),
    )
    monkeypatch.setattr(sd_cpp_engine, "find_sd_cpp_binary", lambda: None)
    fam = detect_video_family("unsloth/MiniMax-H3-GGUF")
    notice = v._h3_no_gpu_package_notice(fam)
    assert bool(notice) is said
    if said:
        assert "processor" in notice and fam.base_repo in notice
