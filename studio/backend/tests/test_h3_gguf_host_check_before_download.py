# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 GGUF on a host short of RAM: the download plan and the load say so before anything is evicted, installed
or fetched, and every load the loader itself could accept still goes on."""

import platform as host_platform
import types

import psutil
import pytest

import core.inference.video as v
import utils.hardware as hardware
from core.inference import gpu_arbiter, gpu_residency, sd_cpp_backend, sd_cpp_engine
from core.inference import video_minimax_h3 as h3
from core.inference.sd_cpp_args import SD_CPP_MMAP_ENV
from .test_video_backend import _plan_api, _PlanSibling
from .test_video_routes import (  # noqa: F401 -- fixtures
    _healthy_diffusers,
    _pin_video_fetch_to_the_named_repo,
    client,
)
from utils import host_memory

GIB = 1024**3
REPO = "unsloth/MiniMax-H3-GGUF"
Q3 = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
Q2 = "minimax_h3_fl2va_pruned-Q2_K.gguf"
# Published sizes.
FILES = {
    Q3: 9_558_675_552,
    Q2: 6_724_190_304,
    h3.H3_QWEN_Q4: 18_217_408_864,
    h3.H3_QWEN_Q2: 13_102_161_024,
    h3.H3_VIDEO_VAE: 5_350_000_000,
    h3.H3_AUDIO_VAE: 463_719_464,
}


@pytest.fixture
def host(monkeypatch):
    """An 8 GB NVIDIA card in a 32 GB PC with nothing loaded; keyword arguments change it."""
    monkeypatch.delenv(h3.H3_NATIVE_FIT_ENV, raising = False)
    # The rule of a build that cannot leave weights on disk; the last test has one that can.
    monkeypatch.setenv(SD_CPP_MMAP_ENV, "0")
    _plan_api(monkeypatch, {REPO: [_PlanSibling(n, s) for n, s in FILES.items()]})
    monkeypatch.setattr(gpu_residency, "_cached_pick", lambda repo, name: None)
    monkeypatch.setattr(sd_cpp_backend, "preferred_accelerator", lambda a, card = None: a)
    monkeypatch.setattr(sd_cpp_backend, "selected_card_identity", lambda ordinal: None)
    monkeypatch.setattr(h3, "h3_process_held_host_bytes", lambda: GIB)
    monkeypatch.setattr(psutil.Process, "children", lambda self, recursive = False: [])

    def _set(
        *,
        backend = "cuda",
        total = 31.2,
        available = 27.0,
        swap = 0.0,
        cards = (8,),
        loaded = False,
        binary = None,
        managed = False,
        listing = None,
        platform = ("Linux", "x86_64"),
    ):
        target = types.SimpleNamespace(
            backend = backend, device = {"rocm": "cuda"}.get(backend, backend), dtype = None
        )
        monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: target)
        monkeypatch.setattr(host_memory, "host_ram_capacity_mib", lambda: int(total * 1024))
        monkeypatch.setattr(
            psutil, "swap_memory", lambda: types.SimpleNamespace(total = int(swap * GIB))
        )
        monkeypatch.setattr(
            h3, "h3_native_host_budgets", lambda: (int(available * GIB), int(swap * GIB))
        )
        monkeypatch.setattr(
            hardware,
            "get_visible_gpu_utilization",
            lambda **k: {"devices": [{"vram_total_gb": c} for c in cards]},
        )
        monkeypatch.setattr(gpu_arbiter, "residents", dict)
        monkeypatch.setattr(gpu_arbiter, "_chat_occupied", lambda: loaded)
        monkeypatch.setattr(gpu_arbiter, "_media_occupied", lambda owner: False)
        monkeypatch.setattr(sd_cpp_engine, "find_sd_cpp_binary", lambda: binary)
        monkeypatch.setattr(sd_cpp_engine, "is_managed_binary", lambda b: managed)
        monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_probe_output", lambda *a: listing)
        monkeypatch.setattr(host_platform, "system", lambda: platform[0])
        monkeypatch.setattr(host_platform, "machine", lambda: platform[1])

    _set()
    return _set


def _plan(name = Q3, **kwargs):
    return v.VideoBackend().download_plan(
        REPO, gguf_filename = name, family_override = "minimax-h3", model_kind = "gguf", **kwargs
    )


def test_the_plan_names_the_quant_that_fits_and_keeps_its_sizes(host):
    plan = _plan()
    reason = plan["incompatible_reason"]
    assert "34.3 GiB" in reason and "Q2_K" in reason and "26.9 GiB" in reason
    assert plan["total_bytes"] == sum(
        FILES[n] for n in (Q3, h3.H3_QWEN_Q4, h3.H3_VIDEO_VAE, h3.H3_AUDIO_VAE)
    )
    assert "incompatible_reason" not in _plan(Q2)


def test_auto_switch_and_training_plans_are_not_judged(host):
    assert "incompatible_reason" not in _plan(memory_verdict = False)
    assert "incompatible_reason" not in _plan(allow_device_probe = False)


@pytest.mark.parametrize(
    "setup, memory_mode",
    [
        (dict(cards = (48,)), None),  # Auto renders resident: nothing is held in system RAM
        (dict(cards = (16, 16)), None),  # the text encoder may sit on the second card
        (dict(cards = ()), None),  # unreadable card
        (dict(cards = (None,)), None),
        (dict(), "fast"),  # no offload, no host rule
        (dict(swap = 8.0), None),
        (dict(total = 47.0, available = 40.0), None),
        (dict(total = 47.0, available = 10.0, loaded = True), None),  # comes back with the eviction
        (dict(binary = "/opt/mine/sd-cli"), None),  # SD_CLI_PATH may be a CPU build
        # Installed, but it finds no GPU (or cannot say): the loader renders on the CPU.
        (dict(binary = "/m/sd-cli", managed = True, listing = "CPU\tRyzen\n"), None),
        (dict(binary = "/m/sd-cli", managed = True), None),
        # No CUDA build exists for arm64.
        (dict(platform = ("Linux", "aarch64")), None),
        (dict(platform = ("Windows", "ARM64")), None),
        (dict(backend = "cpu"), None),
        (dict(backend = "xpu"), None),
        # Locked pages exceed RAM, but these builds may keep them pageable.
        (dict(backend = "rocm", total = 15.5, available = 13.0, swap = 24.0), None),
        (
            dict(
                backend = "mps", platform = ("Darwin", "arm64"), total = 16.0, available = 12.0, swap = 24.0
            ),
            None,
        ),
    ],
)
def test_a_load_that_can_work_goes_on(host, setup, memory_mode):
    host(**setup)
    assert v.h3_gguf_host_shortfall(REPO, Q3, memory_mode = memory_mode) is None


@pytest.mark.parametrize(
    "setup, memory_mode",
    [
        (dict(), None),
        (dict(binary = "/m/sd-cli", managed = True, listing = "CUDA0\tRTX 4070\n"), None),
        (dict(platform = ("Windows", "AMD64")), None),
        (dict(cards = (48,)), "low_vram"),  # an explicit offload mode never goes resident
        (dict(swap = 4.0), None),
        (dict(loaded = True), None),
        (dict(total = 15.5, available = 13.0, swap = 24.0), None),  # locked pages cannot be swapped
        (dict(total = 15.5, available = 13.0, cards = (16, 16)), None),
        (dict(backend = "rocm"), None),
        (dict(backend = "mps", platform = ("Darwin", "arm64")), None),
    ],
)
def test_a_host_that_can_never_hold_it_is_refused(host, setup, memory_mode):
    host(**setup)
    assert v.h3_gguf_host_shortfall(REPO, Q3, memory_mode = memory_mode)


def test_the_kill_switch_and_a_failed_reading_let_the_load_go_on(host, monkeypatch):
    monkeypatch.setenv(h3.H3_NATIVE_FIT_ENV, "0")
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None
    monkeypatch.delenv(h3.H3_NATIVE_FIT_ENV)
    assert v.h3_gguf_host_shortfall(REPO, Q3)
    monkeypatch.setattr(host_memory, "host_ram_capacity_mib", lambda: 1 / 0)
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None


def test_the_hub_is_asked_once_and_never_for_cached_or_offline_files(host, monkeypatch, tmp_path):
    asked = []

    class _Api:
        def model_info(self, repo_id, **kwargs):
            asked.append(repo_id)
            return types.SimpleNamespace(siblings = [_PlanSibling(n, s) for n, s in FILES.items()])

    monkeypatch.setattr("huggingface_hub.HfApi", lambda *a, **k: _Api())
    assert v.h3_gguf_host_shortfall(REPO, Q3) and len(asked) == 1
    # Offline, or a load nobody asked for: an uncached file has no size, so nothing is refused.
    assert v.h3_gguf_host_shortfall(REPO, Q3, local_files_only = True) is None

    def cached(repo, name):
        path = tmp_path / name.replace("/", "_")
        with open(path, "wb") as f:
            f.truncate(FILES[name])  # sparse
        return str(path)

    monkeypatch.setattr(gpu_residency, "_cached_pick", cached)
    assert v.h3_gguf_host_shortfall(REPO, Q3) and v.h3_gguf_host_shortfall(REPO, Q2) is None
    assert len(asked) == 1


def test_the_load_route_refuses_before_the_eviction(host, client, monkeypatch):  # noqa: F811
    backend = v.get_video_backend()
    monkeypatch.setattr(
        backend, "validate_load_request", lambda *a, **k: v.detect_video_family(REPO)
    )
    monkeypatch.setattr(v, "assert_video_precision_available", lambda *a, **k: None)
    # Past the check the route takes the GPU (stubbed) and starts the load.
    taken = []

    def acquire(
        owner,
        register = None,
        **kwargs,
    ):
        taken.append(owner)
        return register()

    monkeypatch.setattr(gpu_arbiter, "acquire_for", acquire)
    monkeypatch.setattr(
        "core.inference.diffusion_compat.assert_pick_is_not_speech", lambda *a: None
    )
    body = {"model_path": REPO, "gguf_filename": Q3, "model_kind": "gguf"}
    refused = client.post("/api/inference/video/load", json = body)
    assert refused.status_code == 409 and "Q2_K" in refused.json()["detail"]
    assert not taken and not backend.last_load_kwargs
    accepted = client.post("/api/inference/video/load", json = {**body, "gguf_filename": Q2})
    assert accepted.status_code == 200, accepted.text
    assert backend.last_load_kwargs["gguf_filename"] == Q2


def test_a_build_that_maps_weights_from_disk_is_not_refused(host, monkeypatch):
    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr("sys.platform", "linux")
    host(total = 15.5, available = 11.0)
    plan = _plan()
    assert "incompatible_reason" not in plan and "12.0 GiB" in plan["memory_notice"]
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None
    # The weights stay in VRAM, or RAM holds them: nothing to say.
    for room in (dict(cards = (48,)), dict(total = 47.0, available = 40.0)):
        host(**{"total": 15.5, "available": 11.0, **room})
        assert "memory_notice" not in _plan()
    # Too little even for the frames, and a card whose build is not CUDA: refused as before.
    host(total = 15.5, available = 1.5)
    assert v.h3_gguf_host_shortfall(REPO, Q3)
    host(backend = "rocm", total = 15.5, available = 11.0)
    assert v.h3_gguf_host_shortfall(REPO, Q3)
