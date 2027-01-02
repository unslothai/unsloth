# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import contextlib
import platform as host_platform
import types

import psutil
import pytest

import core.inference.video as v
import utils.hardware as hardware
from core.inference import (
    diffusion_probe_cache,
    gpu_arbiter,
    gpu_residency,
    host_pinning,
    sd_cpp_args,
    sd_cpp_backend,
    sd_cpp_engine,
)
from core.inference import video_minimax_h3 as h3
from core.inference.sd_cpp_args import SD_CPP_MMAP_ENV
from .test_video_backend import _plan_api, _PlanSibling
from .test_video_routes import (  # noqa: F401 -- fixtures
    _healthy_diffusers,
    _pin_video_fetch_to_the_named_repo,
    client,
)
from utils import host_memory

from ._sparse_file import extend_sparse

with contextlib.suppress(ImportError):
    import torch  # noqa: F401 -- its first import must see the real platform

GIB = 1024**3
REPO = "unsloth/MiniMax-H3-GGUF"
Q3 = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"
Q2 = "minimax_h3_fl2va_pruned-Q2_K.gguf"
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
    monkeypatch.delenv(h3.H3_NATIVE_FIT_ENV, raising = False)
    monkeypatch.setenv(SD_CPP_MMAP_ENV, "0")
    _plan_api(monkeypatch, {REPO: [_PlanSibling(n, s) for n, s in FILES.items()]})
    monkeypatch.setattr(gpu_residency, "_cached_pick", lambda repo, name: None)
    monkeypatch.setattr(sd_cpp_backend, "preferred_accelerator", lambda a, card = None: a)
    monkeypatch.setattr(sd_cpp_backend, "selected_card_identity", lambda ordinal: None)
    monkeypatch.setattr(sd_cpp_engine, "host_cuda_runtime_major", lambda: "13")
    llama = sd_cpp_backend._installer_module()._llama_installer()
    monkeypatch.setattr(llama, "_glibc_below_arm64_cuda", lambda: None)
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
        monkeypatch.setattr(sd_cpp_backend, "_sd_cpp_host_system", lambda: platform[0])

    _set()
    return _set


def _plan(name = Q3, **kwargs):
    return v.VideoBackend().download_plan(
        REPO, gguf_filename = name, family_override = "minimax-h3", model_kind = "gguf", **kwargs
    )


def test_the_plan_names_the_quant_that_fits_and_keeps_its_sizes(host):
    plan = _plan()
    reason = plan["incompatible_reason"]
    assert "34.3 GiB" in reason and "UD-Q2_K_XL" in reason and "28.1 GiB" in reason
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
        # Installed but finds no GPU, or cannot say: the loader renders on the CPU.
        (dict(binary = "/m/sd-cli", managed = True, listing = "CPU\tRyzen\n"), None),
        (dict(binary = "/m/sd-cli", managed = True), None),
        # No CUDA build exists for Windows arm64.
        (dict(platform = ("Windows", "ARM64")), None),
        (dict(backend = "cpu"), None),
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
        (dict(platform = ("Linux", "aarch64")), None),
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


@pytest.fixture
def no_torch(host, monkeypatch):
    from core.inference import diffusion_device, video_cpu_host, video_sd_cpp
    from core.inference import diffusion_engine_router as router

    def _set(
        device,
        *cards,
        ram = 27.0,
    ):
        host(available = ram, cards = ())
        cpu = diffusion_device.DiffusionDeviceTarget("cpu", None, "cpu", None, False, False, False)
        monkeypatch.setattr(v, "resolve_diffusion_device_target", lambda *a, **k: cpu)
        monkeypatch.setattr(diffusion_device, "diffusion_target_is_cpu", lambda: True)
        monkeypatch.setattr(
            video_cpu_host, "cpu_video_host_capacity_mib", lambda _r = 0.0: int(ram * 1024)
        )
        monkeypatch.setattr(video_sd_cpp, "torch_absent", lambda: True)
        monkeypatch.setattr(video_sd_cpp, "host_device", lambda: device)
        rows = [{"vendor": "nvidia", "memory_total_gb": gb} for gb in cards]
        monkeypatch.setattr(router, "_physical_inventory", lambda: {"devices": rows})

    return _set


def _refused_for_the_processor():
    fam = v.detect_video_family(REPO, "minimax-h3")
    try:
        v.refuse_video_cpu_host_ram(
            fam, model_kind = "gguf", checkpoint_repo = REPO, checkpoint_filename = Q3
        )
    except RuntimeError as exc:
        return str(exc)


@pytest.mark.parametrize("device, cards", [("cuda", (8,)), ("mps", ())])
def test_a_card_without_pytorch_is_priced_as_a_card(no_torch, device, cards):
    no_torch(device, *cards, ram = 3.0)
    assert _refused_for_the_processor() is None
    said = v.h3_gguf_host_shortfall(REPO, Q3)
    assert "RAM" in said and "no GPU" not in said
    assert _plan()["incompatible_reason"] == said


def test_a_radeon_without_pytorch_is_not_refused_as_a_processor(no_torch, monkeypatch):
    no_torch("vulkan", ram = 3.0)
    takes = []
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *a, **_k: takes.append(a) or True)
    assert _refused_for_the_processor() is None and takes == [(REPO, Q3)]
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *_a, **_k: False)
    assert "renders on the processor" in _refused_for_the_processor()


def test_without_pytorch_a_card_that_holds_the_model_or_cannot_be_read_goes_on(no_torch):
    for cards in ((48,), (16, 16), (None,), ()):
        no_torch("cuda", *cards)
        assert v.h3_gguf_host_shortfall(REPO, Q3) is None
    no_torch("cuda", 8)
    assert v.h3_gguf_host_shortfall(REPO, Q3)


def test_a_pc_without_a_card_is_still_priced_for_the_processor(no_torch, monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    no_torch("cpu", ram = 3.0)
    said = _refused_for_the_processor()
    assert "renders on the processor" in said and "PyTorch" not in said
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None
    no_torch("cpu")
    assert _refused_for_the_processor() is None
    assert "renders on the processor" in _plan()["memory_notice"]
    monkeypatch.setattr("sys.platform", "darwin")
    assert v.h3_gguf_host_fit(REPO, Q3) is None


def _vulkan_card(monkeypatch, name, gb, shares_ram):
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.setattr(v, "_h3_vulkan_rows_read", None)
    row = dict(name = name, total_mib = gb * 1024, is_igpu = shares_ram, type_known = True)
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(lambda: [row]))
    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr("sys.platform", "linux")


CARD, CHIP, MEASURED = "AMD Radeon RX 7600", "AMD Radeon 780M Graphics", "AMD Radeon 8060S Graphics"
ARC = "Intel(R) Arc(TM) B580 Graphics"


@pytest.mark.parametrize(
    "setup, needs",
    [
        (dict(total = 16.0, available = 12.0, swap = 64.0), "17.3 GiB"),  # locked in RAM, never swapped
        (dict(total = 32.0, available = 28.0, swap = 2.0), "34.3 GiB"),
        (dict(total = 32.0, available = 28.0, swap = 12.0), None),
        (dict(total = 64.0, available = 60.0), None),
    ],
)
def test_an_arc_card_with_pytorch_is_told_before_the_download(host, monkeypatch, setup, needs):
    host(backend = "xpu", **setup)
    _vulkan_card(monkeypatch, ARC, 12, False)
    refused = v.h3_gguf_host_shortfall(REPO, Q3)
    assert refused == _plan().get("incompatible_reason")
    assert (needs in refused) if needs else refused is None


@pytest.mark.parametrize("names", [(), (CARD,)])
def test_an_arc_pc_whose_render_card_is_unknown_or_a_radeon_goes_on(host, monkeypatch, names):
    host(backend = "xpu")
    _vulkan_card(monkeypatch, ARC, 12, False)
    assert v.h3_gguf_host_shortfall(REPO, Q3)
    rows = [dict(name = n, total_mib = 8192, is_igpu = False, type_known = True) for n in names]
    monkeypatch.setattr(v, "_h3_vulkan_rows", lambda: rows)
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None


@pytest.mark.parametrize(
    "name, shares_ram, ram, mode, answer",
    [
        (CARD, False, 27.0, None, "from the disk"),
        (CARD, False, 4.0, None, "from the disk"),
        (CARD, False, 2.0, None, "refused"),
        (CARD, False, 11.0, "low_vram", "processor, Auto"),
        (CARD, False, 4.0, "low_vram", "refused, Auto"),
        (MEASURED, True, 11.0, None, "from the disk"),
        (MEASURED, True, 7.0, None, None),  # memory set aside for the chip may hold its copy
        (MEASURED, True, 2.0, None, "refused"),
        (CHIP, True, 27.0, None, "processor"),  # no clip was measured on it
        (CHIP, True, 4.0, None, "refused"),
        (ARC, False, 27.0, None, "processor"),
        (ARC, False, 4.0, None, "refused"),
    ],
)
def test_a_vulkan_card_is_told_what_its_load_does(
    no_torch, monkeypatch, name, shares_ram, ram, mode, answer
):
    no_torch("vulkan", ram = ram)
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *_a, **_k: True)
    _vulkan_card(monkeypatch, name, 8, shares_ram)
    plan = _plan(memory_mode = mode)
    refused, notice = plan.get("incompatible_reason", ""), plan.get("memory_notice", "")
    assert v.h3_gguf_host_shortfall(REPO, Q3, memory_mode = mode) == (refused or None)
    if answer is None:
        assert not refused and not notice
        return
    said = refused if answer.startswith("refused") else notice
    assert ("from the disk" if answer == "from the disk" else "on the processor") in said
    assert ("Memory mode to Auto" in said) == answer.endswith("Auto") and not (refused and notice)


def test_a_vulkan_card_that_cannot_be_read_or_holds_the_model_is_told_nothing(
    no_torch, host, monkeypatch
):
    from core.inference.llama_cpp import LlamaCppBackend

    no_torch("vulkan")
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *_a, **_k: True)
    monkeypatch.setattr(v, "_h3_vulkan_rows_read", None)
    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(list))
    assert v.h3_gguf_host_fit(REPO, Q3) is None
    _vulkan_card(monkeypatch, CARD, 8, False)
    monkeypatch.setattr(host_memory, "host_ram_capacity_mib", lambda: 64 * 1024)
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (60 * GIB, 0))
    assert v.h3_gguf_host_fit(REPO, Q3) is None


def test_the_card_is_probed_once_and_a_failed_probe_is_asked_again(host, monkeypatch):
    from core.inference.llama_cpp import LlamaCppBackend

    _vulkan_card(monkeypatch, CARD, 8, False)
    row, answers, asked = LlamaCppBackend._run_vulkan_probe(), [[]], []

    def probe():
        asked.append(1)
        return answers.pop() if answers else row

    monkeypatch.setattr(LlamaCppBackend, "_run_vulkan_probe", staticmethod(probe))
    assert v._h3_vulkan_rows() == [] and v._h3_vulkan_rows() == row == v._h3_vulkan_rows()
    assert len(asked) == 2


@pytest.mark.parametrize(
    "name, gb, shares_ram, ram, larger",
    [
        ("AMD Radeon RX 7800 XT", 16, False, 47, True),
        ("AMD Radeon RX 7800 XT", 16, False, 31, True),  # its files stay on the disk
        ("AMD Radeon RX 7800 XT", 16, False, 15, False),
        (CARD, 8, False, 63, False),
        (MEASURED, 8, True, 62, True),
        (MEASURED, 8, True, 47, False),
        (CHIP, 4, True, 62, False),
        (ARC, 12, False, 62, False),
    ],
)
def test_a_radeon_without_pytorch_starts_from_the_same_file_as_with_it(
    no_torch, monkeypatch, name, gb, shares_ram, ram, larger
):
    from core.inference import diffusion_device
    from core.inference import video_gguf_default as gd

    no_torch("vulkan")
    cpu = v.resolve_diffusion_device_target()
    monkeypatch.setattr(diffusion_device, "resolve_diffusion_device_target", lambda *a, **k: cpu)
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *_a, **_k: True)
    monkeypatch.setattr(host_memory, "host_ram_capacity_mib", lambda: ram * 1024)
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: [])
    _vulkan_card(monkeypatch, name, gb, shares_ram)
    q4 = "minimax_h3_fl2va_pruned-Q4_K.gguf"
    assert gd.pick_default_denoiser(REPO, [Q3, q4]) == (q4 if larger else Q3)
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *_a, **_k: False)
    assert gd.pick_default_denoiser(REPO, [Q3, q4]) == Q3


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
    # Offline or unasked loads: an uncached file has no size, so nothing is refused.
    assert v.h3_gguf_host_shortfall(REPO, Q3, local_files_only = True) is None

    def cached(repo, name):
        path = tmp_path / name.replace("/", "_")
        with open(path, "wb") as f:
            extend_sparse(f, FILES[name])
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
    for room in (dict(cards = (48,)), dict(total = 47.0, available = 40.0)):
        host(**{"total": 15.5, "available": 11.0, **room})
        assert "memory_notice" not in _plan()
    host(total = 15.5, available = 1.5)
    assert v.h3_gguf_host_shortfall(REPO, Q3)


RADEONS = [
    (False, "gfx1201", True),
    (True, "gfx1151", True),
    (True, "gfx1103", False),
    (True, "gfx1150", False),
    (None, "gfx1151", False),
]


def _radeon(monkeypatch, shares_ram, arch):
    import torch

    monkeypatch.setattr(host_pinning, "device_integrated_status", lambda device = None: shares_ram)
    props = types.SimpleNamespace(name = "AMD Radeon Graphics", gcnArchName = arch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)


@pytest.mark.parametrize("shares_ram, arch, maps", RADEONS)
def test_a_radeon_that_reads_from_the_disk_is_not_refused(
    host, monkeypatch, shares_ram, arch, maps
):
    refused = not maps
    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr("sys.platform", "linux")
    _radeon(monkeypatch, shares_ram, arch)
    host(backend = "rocm", total = 31.2, available = 27.0)
    plan = _plan()
    assert ("incompatible_reason" in plan) == refused
    assert ("from the disk" in plan.get("memory_notice", "")) != refused
    assert bool(v.h3_gguf_host_shortfall(REPO, Q3)) == refused
    # The load needs 9 GiB free and does not count the GiB that Studio itself holds.
    for available in (9.0, 8.5):
        host(backend = "rocm", total = 31.2, available = available)
        short = refused or (shares_ram is True and available < 9)
        assert bool(v.h3_gguf_host_shortfall(REPO, Q3)) == short
    # Only the Vulkan engine leaves them on the disk.
    monkeypatch.setattr(sd_cpp_backend, "preferred_accelerator", lambda a, card = None: "rocm")
    monkeypatch.setattr(sd_cpp_backend, "h3_gpu_build_expected", lambda *a: True)
    assert v.h3_gguf_host_shortfall(REPO, Q3)


@pytest.mark.parametrize(
    "available, maps, told", [(27, True, "from the disk"), (8, True, ""), (27, False, "processor")]
)
def test_a_radeon_under_a_processor_only_torch_is_told_and_not_refused(
    host, monkeypatch, available, maps, told
):
    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr(v, "h3_gguf_takes_vulkan_card", lambda *a, **k: True)
    card = v._H3VulkanCard(True, True, True, maps, 0)
    monkeypatch.setattr(v, "_h3_vulkan_card", lambda: card)
    monkeypatch.setattr(v, "_h3_processor_refusal", lambda *a, **k: None)  # reads the real RAM
    host(backend = "cpu", total = 31.2, available = available)
    plan = _plan()
    said = plan.get("memory_notice", "")
    assert told in said if told else not said
    assert "incompatible_reason" not in plan and v.h3_gguf_host_shortfall(REPO, Q3) is None
    host(backend = "cpu", total = 63.0, available = 60.0)
    assert "memory_notice" not in _plan()


@pytest.mark.parametrize(
    "visible_gib, driver_gib, shares_ram, answer",
    [
        ((16,), 16, True, "from disk"),
        ((16,), 48, True, None),  # the chip's GPU may also use RAM: Auto renders resident
        ((16,), 16, False, "from disk"),
        ((48,), 48, False, None),  # Auto renders resident
        ((16, 16), 16, False, None),
        ((), 0, False, None),
    ],
)
def test_a_radeon_only_torch_can_read_is_judged_too(
    host, monkeypatch, visible_gib, driver_gib, shares_ram, answer
):
    """Windows, or a visibility mask on Linux: no reading without torch."""
    import torch
    from utils.hardware import hardware as hw

    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(host_pinning, "device_integrated_status", lambda device = None: shares_ram)
    monkeypatch.setattr(hw, "IS_ROCM", True)
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (torch.cuda, "cuda"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (0, driver_gib * GIB))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(visible_gib))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: types.SimpleNamespace(
            name = "Radeon",
            total_memory = visible_gib[0 if i == "cuda" else i] * GIB,
            gcnArchName = "gfx1151" if shares_ram else "gfx1200",
        ),
    )
    host(backend = "rocm", total = 31.2, available = 27.0, cards = ())
    fit = v.h3_gguf_host_fit(REPO, Q3)
    got = fit and ("refused" if fit.refusal else "from disk" if "--mmap" in fit.flags else "other")
    assert got == answer
    # Room for every file: torch is not asked.
    monkeypatch.setattr(host_pinning, "device_integrated_status", lambda device = None: 1 / 0)
    host(backend = "rocm", total = 47.0, available = 40.0, cards = ())
    assert v.h3_gguf_host_fit(REPO, Q3) is None


@pytest.mark.parametrize("shares_ram, arch, maps", RADEONS)
def test_the_advice_names_the_gguf_on_a_radeon_that_reads_from_the_disk(
    monkeypatch, shares_ram, arch, maps
):
    import torch

    monkeypatch.delenv(SD_CPP_MMAP_ENV, raising = False)
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sd_cpp_engine, "find_sd_cpp_binary", lambda: None)
    monkeypatch.setattr(sd_cpp_args, "_runs_on_apple_metal", lambda *a, **k: False)
    _radeon(monkeypatch, shares_ram, arch)
    assert h3._h3_gguf_maps_from_disk(12 * GIB) is maps
    assert h3._h3_gguf_maps_from_disk(8 * GIB) is (shares_ram is False)
    # Swap does not count: the load would refuse 8 GiB of RAM.
    monkeypatch.setattr(h3, "_h3_gguf_fits_a_gpu", lambda: False)
    monkeypatch.setattr(h3, "h3_native_host_budgets", lambda: (8 * GIB, 8 * GIB))
    assert ("from disk" in h3.h3_gguf_host_advice(16 * GIB)) is (shares_ram is False)


def _mac(host, total, available, **room):
    host(backend = "mps", platform = ("Darwin", "arm64"), total = total, available = available, **room)


@pytest.fixture
def mac(host, monkeypatch):
    monkeypatch.delenv(SD_CPP_MMAP_ENV)
    monkeypatch.setattr(sd_cpp_args, "_runs_on_apple_metal", lambda *a, **k: True)

    def _chip(name):
        monkeypatch.setattr(diffusion_probe_cache, "_mac_read", lambda argv, timeout = 5.0: name)

    _chip("Apple M5 Max")
    return _chip


@pytest.mark.parametrize("total, available", [(16, 10.5), (24, 17), (32, 25), (36, 29)])
def test_a_mac_short_of_ram_reads_the_weights_from_disk(host, mac, total, available):
    _mac(host, total, available)
    for mode in (None, "balanced"):
        plan = _plan(memory_mode = mode)
        assert "incompatible_reason" not in plan
        assert f"{available:.1f} GiB of RAM is available" in plan["memory_notice"]
        assert v.h3_gguf_host_shortfall(REPO, Q3, memory_mode = mode) is None


@pytest.mark.parametrize("available", [8.5, 9.5])
def test_a_mac_below_the_floor_is_refused_before_the_download(host, mac, monkeypatch, available):
    # Studio's own 1 GiB does not come back: the load would refuse 9.5 too.
    _mac(host, 16, available)
    assert "needs about 10.0 GiB of free memory on a Mac" in _plan()["incompatible_reason"]
    assert v.h3_gguf_host_shortfall(REPO, Q3)
    monkeypatch.setenv(SD_CPP_MMAP_ENV, "0")
    _mac(host, 36, 29)
    assert "34.3 GiB" in _plan()["incompatible_reason"]


def test_a_mac_build_of_an_older_pin_counts_as_the_one_the_load_installs(host, mac, monkeypatch):
    _mac(host, 24, 17, binary = "/managed/sd-cli", managed = True)
    assert v.h3_gguf_host_shortfall(REPO, Q3)
    monkeypatch.setattr(sd_cpp_backend, "_pin_moved", lambda *a: True)
    assert v.h3_gguf_host_shortfall(REPO, Q3) is None


def test_a_slow_mac_is_told_before_the_download_how_long_a_clip_takes(host, mac, monkeypatch):
    _mac(host, 48, 42)
    for chip in ("Apple M5 Max", "Apple M4 Max", "Apple M3 Ultra", "Apple M5 Pro", "Apple M9", ""):
        mac(chip)
        assert "memory_notice" not in _plan()
    for chip in ("Apple M4", "Apple M4 Pro", "Apple M1 Max", "Apple M5"):
        mac(chip)
        assert "an hour or more" in _plan()["memory_notice"] and chip in _plan()["memory_notice"]
    _mac(host, 24, 17)
    mac("Apple M4")
    notice = _plan()["memory_notice"]
    assert "from the disk" in notice and "an hour or more" in notice
    _mac(host, 48, 42)
    monkeypatch.setattr(
        "core.inference.diffusion.DiffusionBackend._hub_file_is_loadable",
        staticmethod(lambda *a, **k: True),
    )
    assert "memory_notice" not in _plan()


@pytest.mark.parametrize(
    "place, held, want",
    [
        ("cache", ("Q8_0", "Q2_K"), "UD-Q3_K_XL"),
        ("folder", ("Q8_0", "Q2_K"), "Q8_0"),
        ("folder", ("Q2_K",), "Q2_K"),
        ("cache", ("Q8_0", "Q2_K", "UD-Q2_K_XL"), "UD-Q2_K_XL"),
        ("folder", ("Q8_0", "Q2_K", "UD-Q2_K_XL"), "UD-Q2_K_XL"),
        ("cache", ("UD-Q2_K_XL", "Q3_K"), "Q3_K"),
        ("cache", ("Q6_K", "Q5_0", "Q3_K"), "Q3_K"),
        ("folder", ("Q6_K", "Q5_0", "Q3_K"), "Q3_K"),
        ("cache", ("Q2_K", "Q4_K"), "Q4_K"),
        ("cache", ("Q2_K", "Q3_K"), "Q3_K"),
        ("cache", ("Q8_0",), "UD-Q3_K_XL"),
    ],
)
def test_the_default_is_a_file_on_disk_that_this_pc_can_load(
    host, monkeypatch, tmp_path, place, held, want
):
    from core.inference import video_gguf_default as gd

    gib = {
        "Q2_K": 6.3,
        "UD-Q2_K_XL": 7.5,
        "Q3_K": 8.2,
        "UD-Q3_K_XL": 8.9,
        "Q4_K": 10.6,
        "Q5_0": 13,
        "Q6_K": 15.5,
        "Q8_0": 20,
    }
    name = "minimax_h3_fl2va_pruned-{}.gguf".format
    sizes = {**FILES, **{name(quant): int(size * GIB) for quant, size in gib.items()}}
    on_disk = [name(quant) for quant in held]
    for file in (*on_disk, h3.H3_QWEN_Q4, h3.H3_QWEN_Q2, h3.H3_VIDEO_VAE, h3.H3_AUDIO_VAE):
        path = tmp_path / file
        path.parent.mkdir(parents = True, exist_ok = True)
        with open(path, "wb") as f:
            extend_sparse(f, sizes[file])

    def cached(_repo, file):
        return str(tmp_path / file) if (tmp_path / file).is_file() else None

    monkeypatch.setattr(gpu_residency, "_cached_pick", cached)
    monkeypatch.setattr(gd, "_cached_names", lambda _repo: on_disk)
    repo, offered = (
        (REPO, [name(quant) for quant in gib]) if place == "cache" else (str(tmp_path), on_disk)
    )
    for loaded in (True, False):
        host(total = 40.0, available = 36.0, loaded = loaded)
        assert gd.h3_default_file(offered, "fl2va", repo) == name(want)
    refusal = v.h3_gguf_host_shortfall(repo, name(want), local_files_only = True)
    if want == "Q8_0":
        assert "choose UD-Q2_K_XL" in refusal
    else:
        assert refusal is None
