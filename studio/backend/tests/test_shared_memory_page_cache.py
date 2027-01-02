# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import types
from pathlib import Path

import core.inference.diffusion_memory as dm
import pytest
import torch

from ._stub_unsloth import stubbed_unsloth

GIB = 1 << 30
TOTAL, DRIVER_FREE, AVAILABLE = 121 * GIB, 17 * GIB, 115 * GIB


def _card(
    monkeypatch,
    *,
    integrated,
    rocm = False,
    free = DRIVER_FREE,
):
    props = types.SimpleNamespace(
        name = "NVIDIA GB10", total_memory = TOTAL, is_integrated = int(integrated), gcnArchName = ""
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free, TOTAL))
    monkeypatch.setattr(dm, "_torch_is_rocm", lambda _torch: rocm)
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: AVAILABLE >> 20)
    monkeypatch.setattr(dm, "_cgroup_available_memory_mib", lambda: None)
    monkeypatch.setattr(dm, "_cgroup_memory_limit_mib", lambda: None)
    monkeypatch.setattr(dm.sys, "platform", "linux")


def test_shared_memory_counts_the_page_cache_as_free(monkeypatch):
    _card(monkeypatch, integrated = True)
    assert dm.cuda_mem_get_info() == (AVAILABLE, TOTAL)
    assert dm.cuda_mem_get_info(torch.device("cuda", 0)) == (AVAILABLE, TOTAL)


@pytest.mark.parametrize(
    "integrated, system, wsl, free",
    [
        (True, "linux", False, AVAILABLE),
        (False, "linux", False, DRIVER_FREE),
        (True, "win32", False, DRIVER_FREE),
        (True, "linux", True, DRIVER_FREE),
    ],
)
def test_intel_graphics_on_shared_ram_under_linux(monkeypatch, integrated, system, wsl, free):
    from core.inference import video
    from utils.hardware import hardware

    _card(monkeypatch, integrated = False)
    monkeypatch.setattr(torch.xpu, "mem_get_info", lambda *a: (DRIVER_FREE, TOTAL))
    ids = {0: 0x7D55 if integrated else 0xE20B, 1: 0xE20B}
    monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.xpu,
        "get_device_properties",
        lambda d = None: types.SimpleNamespace(
            device_id = ids[d if isinstance(d, int) else torch.device(d or "xpu").index or 0],
            total_memory = TOTAL,
            name = "Arc",
        ),
    )
    monkeypatch.setattr(dm.sys, "platform", system)
    monkeypatch.setattr(dm, "_is_wsl2", lambda: wsl)
    assert dm.xpu_mem_get_info() == (free, TOTAL)
    memory = dm.snapshot_device_memory(types.SimpleNamespace(device = "xpu", backend = "xpu"))
    assert (memory.free_mib, memory.total_mib) == (free >> 20, TOTAL >> 20)
    from core.inference import diffusion_gguf_dense_cache as dense_cache

    assert dense_cache.device_memory(torch.device("xpu")) == (free, TOTAL)
    assert dm.xpu_mem_get_info(torch.device("xpu:1")) == (DRIVER_FREE, TOTAL)  # a card beside it

    monkeypatch.setattr(video, "_user_reserve_bytes", lambda *_a: 0)
    assert video._request_available_bytes(torch.device("xpu"), torch.xpu) == free

    monkeypatch.setattr(torch.xpu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.xpu, "memory_allocated", lambda *_a: 0)
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(hardware, "get_device", lambda: hardware.DeviceType.XPU)
    monkeypatch.setattr(hardware, "_torch_get_device_module", lambda: (torch.xpu, "xpu"))
    assert hardware.get_gpu_memory_info()["free_gb"] == free / GIB
    rows = hardware._torch_get_per_device_info([0, 1])
    assert [row["used_gb"] for row in rows] == [(TOTAL - free) / GIB, (TOTAL - DRIVER_FREE) / GIB]


def test_the_helper_of_the_loaders_counts_it_too(monkeypatch):
    from core.inference import rocm_card_room
    _card(monkeypatch, integrated = True)
    assert rocm_card_room.mem_get_info(torch.device("cuda", 0)) == (AVAILABLE, TOTAL)


@pytest.mark.parametrize("case", [dict(integrated = False), dict(integrated = True, rocm = True)])
def test_other_devices_keep_the_driver_reading(monkeypatch, case):
    _card(monkeypatch, **case)
    assert dm.cuda_mem_get_info() == (DRIVER_FREE, TOTAL)


def test_wsl2_keeps_the_driver_reading(monkeypatch):
    _card(monkeypatch, integrated = True)
    monkeypatch.setattr(dm, "_is_wsl2", lambda: True)
    assert dm.cuda_mem_get_info() == (DRIVER_FREE, TOTAL)


def test_windows_keeps_the_driver_reading(monkeypatch):
    _card(monkeypatch, integrated = True)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm.cuda_mem_get_info() == (DRIVER_FREE, TOTAL)


def test_unreadable_properties_keep_the_driver_reading(monkeypatch):
    _card(monkeypatch, integrated = True)

    def broken(*_a):
        raise RuntimeError("no properties")

    monkeypatch.setattr(torch.cuda, "get_device_properties", broken)
    assert dm.cuda_mem_get_info() == (DRIVER_FREE, TOTAL)


def test_minimax_h3_image_stays_on_the_chip(monkeypatch):
    from core.inference import diffusion_minimax_h3_image as h3

    for name in (h3.VRAM_BUDGET_ENV, h3.HOST_BUDGET_ENV):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(h3, "_host_available_gb", lambda: AVAILABLE / 1e9)

    def placement():
        vram, host = h3.device_budgets("cuda")
        plan = h3.plan_placement(
            vram_gb = vram,
            host_gb = host,
            dit_gb = h3.dit_gb_for("fp8"),
            te_gb = h3.te_gb_for("int8"),
        )
        return plan.placement

    _card(monkeypatch, integrated = False)
    assert placement() == h3.PLACE_STREAM
    _card(monkeypatch, integrated = True)
    assert placement() == h3.PLACE_RESIDENT


def test_unpacked_gguf_weights_and_the_reload_check_count_the_page_cache(monkeypatch):
    from core.inference import diffusion_gguf_dense_cache as dense
    from core.inference import same_media_load

    _card(monkeypatch, integrated = True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    free, _total = dm.cuda_mem_get_info()
    assert free > DRIVER_FREE
    assert dense.device_memory("cuda") == (free, TOTAL)
    assert same_media_load._others_mib(0) == (TOTAL - free) >> 20


@pytest.mark.parametrize("integrated", [True, False])
def test_a_chat_model_that_fits_is_not_planned_off_the_chip(monkeypatch, integrated):
    with stubbed_unsloth():
        from core.inference import inference

    _card(monkeypatch, integrated = integrated)
    monkeypatch.setattr(inference, "_checkpoint_bytes", lambda *_a: 40 * GIB)
    monkeypatch.setattr(inference, "_loader_repo", lambda name, _four_bit: name)
    want = {} if integrated else {"offload_layers": "auto"}
    assert inference._offload_kwargs_for_fit("a/model", "sequential", False) == want


# Raw driver readings that never decide what fits on a shared-memory chip.
RAW_READINGS = {
    "diffusion_attention.py": 1,
    "diffusion_gc_budget.py": 1,
    "diffusion_int8_cutlass.py": 1,
    # These two do decide, but every stored kernel choice is keyed on their code (_RACE_SOURCES, _STEP_SOURCES).
    "diffusion_int8_gemm.py": 2,
    "diffusion_lora_fast.py": 1,
    "diffusion_memory.py": 1,  # xpu_mem_get_info itself
    "diffusion_rdna_int8_tile_race.py": 1,
    "diffusion_rocm_triton_conv3d.py": 2,
    "diffusion_small_host.py": 1,
    "diffusion_vae_tiling.py": 1,
    "rocm_card_room.py": 1,
    "video_stream_residency.py": 2,
    "video_vae_multigpu.py": 2,
    "video_vae_untiled.py": 1,
}


def test_no_loader_or_trainer_reads_the_driver_directly():
    folder = Path(dm.__file__).parent
    found = {}
    media = ("diffusion", "video", "rocm_card_room", "same_media")
    for path in sorted(
        [
            *(p for p in folder.glob("*.py") if p.name.startswith(media)),
            *(folder.parent / "training").glob("diffusion*.py"),
            *(folder.parent / "systemone").glob("*.py"),
        ]
    ):
        for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "mem_get_info"
            ):
                found[path.name] = found.get(path.name, 0) + 1
    assert found == RAW_READINGS
