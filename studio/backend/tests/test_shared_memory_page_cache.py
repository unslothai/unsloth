# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""On an NVIDIA chip that shares its memory with the CPU the page cache is room for a model, in every loader."""

from __future__ import annotations

import ast
import types
from pathlib import Path

import core.inference.diffusion_memory as dm
import pytest
import torch

GIB = 1 << 30
# A DGX Spark right after a 50 GB download: the driver sees 17 GiB free, 115 GiB can be allocated.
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


def test_the_helper_of_the_loaders_counts_it_too(monkeypatch):
    from core.inference import rocm_card_room
    _card(monkeypatch, integrated = True)
    assert rocm_card_room.mem_get_info(torch.device("cuda", 0)) == (AVAILABLE, TOTAL)


@pytest.mark.parametrize("case", [dict(integrated = False), dict(integrated = True, rocm = True)])
def test_other_devices_keep_the_driver_reading(monkeypatch, case):
    _card(monkeypatch, **case)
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


# Raw readings that do not decide what fits on a shared-memory chip: Radeon only, a second card, the size alone,
# or corrected right after.
RAW_READINGS = {
    "diffusion_attention.py": 1,  # _rocm_flash_probe_fits
    "diffusion_device.py": 1,  # picks among several cards
    "diffusion_int8_cutlass.py": 1,  # fallback when the trusted reading fails
    "diffusion_memory.py": 2,  # cuda_mem_get_info itself
    "diffusion_minimax_h3_image.py": 1,  # size
    "diffusion_rdna_int8_tile_race.py": 1,
    "diffusion_rocm_triton_conv3d.py": 2,
    "diffusion_small_host.py": 1,  # size
    "diffusion_vae_tiling.py": 1,  # size
    "rocm_card_room.py": 1,  # Radeon memory limit
    "video.py": 1,  # size
    "video_stream_residency.py": 2,  # credited after the check for spilled memory
    "video_vae_multigpu.py": 2,  # second card
    "video_vae_untiled.py": 1,  # size
}


def test_no_loader_reads_the_driver_directly():
    folder = Path(dm.__file__).parent
    found = {}
    for path in sorted(folder.glob("*.py")):
        if not path.name.startswith(("diffusion", "video", "rocm_card_room")):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "mem_get_info"
                and ast.unparse(node.func.value).endswith("torch.cuda")
            ):
                found[path.name] = found.get(path.name, 0) + 1
    assert found == RAW_READINGS
