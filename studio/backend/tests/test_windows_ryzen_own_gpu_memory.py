# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Ryzen AI Max PC with 128 GB whose firmware gives 96 GB to the GPU: Windows shows 31.8 GB of RAM, about 19 of them
free. Weights that go to the GPU take none of that RAM."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import utils.hardware as uh  # noqa: E402
from core.inference import video_minimax_h3 as h3  # noqa: E402
from utils.hardware import hardware as hw  # noqa: E402

from .test_windows_rocm_igpu_cold_load import device, ring, _upload  # noqa: E402, F401 - fixtures

GIB = 1 << 30


@pytest.fixture
def pc(device, ring, monkeypatch):  # noqa: F811 - the fixtures above
    def make(
        set_aside_gib,
        used_gib = 0.2,
        readable = True,
        commit_gib = 15,  # free now, with a page file of 2 GB that Windows can still enlarge
        growth_gib = 80,
    ):
        device("win32", integrated = True)
        monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
        monkeypatch.setattr(hw, "IS_ROCM", True)
        monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda _p: True)
        monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda *_a: [(7, 0)])
        record = {
            7: {
                "dedicated_memory_bytes": int(set_aside_gib * GIB),
                "shared_memory_bytes": int(15.9 * GIB),  # half of the RAM that Windows shows
            }
        }
        monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda **_k: record)
        used = int(used_gib * GIB) if readable else None
        monkeypatch.setattr("utils.host_memory.system_total_mib", lambda: int(31.8 * 1024))
        monkeypatch.setattr("utils.host_memory.system_available_mib", lambda: 19 * 1024)
        monkeypatch.setattr(
            "utils.host_memory.windows_commit_mib", lambda: (commit_gib * 1024, 34 * 1024)
        )
        pagefile = types.SimpleNamespace(growth_mib = growth_gib * 1024)
        monkeypatch.setattr("core.inference.llama_cpp._windows_pagefile_state", lambda: pagefile)
        monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", lambda _luid: used)
        monkeypatch.setattr(
            "core.inference.safetensors_pread.host_memory",
            lambda: (int(19 * GIB), int(31.8 * GIB)),
        )
        return ring

    return make


def _weights(monkeypatch, gib):
    from core.inference import safetensors_pread

    real = safetensors_pread.pressure_decision
    monkeypatch.setattr(safetensors_pread, "pressure_decision", lambda _n: real(int(gib * GIB)))
    from core.inference import diffusion_fast_load as fl

    room = fl._host_room_for
    monkeypatch.setattr(fl, "_host_room_for", lambda _n, *a: room(int(gib * GIB), *a))
    return torch.nn.Linear(8, 8)


@pytest.mark.parametrize(
    "set_aside, used, readable, fast",
    [
        (96, 0.2, True, True),
        (96, 90, True, False),  # another program's model is there: what is left goes to the RAM
        (0.5, 0.2, True, False),  # the usual setting: GPU memory is RAM
        (96, 0.2, False, False),
    ],
)
def test_weights_for_the_gpus_own_memory_upload_fast(
    pc, monkeypatch, set_aside, used, readable, fast
):
    calls = pc(set_aside, used, readable)
    _upload(_weights(monkeypatch, 13.3))
    assert bool(calls) is fast


@pytest.mark.parametrize(
    "commit, growth, fast",
    [(15, 80, True), (22, 0, True), (20, 0, False), (15, 5, False), (None, 80, False)],
)
def test_a_small_page_file_keeps_the_copy_that_needs_less_at_once(
    pc, monkeypatch, commit, growth, fast
):
    """Windows counts the GPU's own memory against RAM plus page file, beside the weights still held for the PC."""
    calls = pc(96, commit_gib = commit or 0, growth_gib = growth)
    if commit is None:
        monkeypatch.setattr("utils.host_memory.windows_commit_mib", lambda: None)
    _upload(_weights(monkeypatch, 13.3))
    assert bool(calls) is fast


@pytest.mark.parametrize("set_aside, asked", [(96, False), (0.5, True)])
def test_no_ram_is_cleared_for_a_model_that_takes_none(pc, monkeypatch, set_aside, asked):
    from core.inference import windows_free_pages as W

    pc(set_aside)
    calls = []
    monkeypatch.setattr(W, "make_room", lambda *a: calls.append(a))
    W.make_room_for_load(55_000, "cuda", ())
    assert bool(calls) is asked


@pytest.mark.parametrize(
    "set_aside, growth, early", [(96, 80, True), (96, 10, False), (0.5, 80, False)]
)
def test_that_memory_is_taken_while_the_pipeline_is_built(
    pc, monkeypatch, set_aside, growth, early
):
    from core.inference import card_room_ahead

    pc(set_aside, growth_gib = growth)
    monkeypatch.setattr(card_room_ahead, "weight_bytes", lambda _paths: 13 * GIB)
    monkeypatch.setattr(torch, "empty", lambda *_a, **_k: object())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    try:
        assert card_room_ahead.start([], "cuda") is early
    finally:
        card_room_ahead.hand_over()


def test_the_refused_int8_video_model_names_the_gguf_that_runs_there(monkeypatch):
    room = 20 * GIB
    cards = [{"vram_total_gb": 107.9}]
    monkeypatch.setattr(uh, "get_visible_gpu_utilization", lambda **_k: {"devices": cards})
    assert h3.h3_gguf_host_advice(room, False) == " Load the GGUF artifact instead."
    cards[0]["vram_total_gb"] = 16
    assert "does not fit" in h3.h3_gguf_host_advice(room, False)


def _renders(monkeypatch, policy):
    """The limit in GiB that PyTorch has during a picture, None without one."""
    from core.inference import diffusion_memory as dm
    from core.inference import rocm_card_room

    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: 19 * 1024)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *_a: 1000.0, raising = False
    )
    seen = []
    monkeypatch.setattr(
        torch.cuda, "set_per_process_memory_fraction", lambda f, *_a: seen.append(f)
    )
    with rocm_card_room.render_room(types.SimpleNamespace(offload_policy = policy, device = "cuda")):
        pass
    return seen[0] * torch.cuda.get_device_properties(0).total_memory / GIB if seen else None


@pytest.mark.parametrize(
    "set_aside, policy, limit_gib",
    [
        (96, "none", 95.8),  # more than the RAM: a picture stays inside the GPU's own memory
        (96, "group", 95.8),
        (16, "group", 26.0),  # less than the RAM: its own and 0.64 of the 15.9 that Windows shares
        (0.5, "group", 10.5),
        (16, "none", None),
    ],
)
def test_a_picture_stays_inside_the_gpus_own_memory(pc, monkeypatch, set_aside, policy, limit_gib):
    pc(set_aside)
    hip = (int(107.7 * GIB), int(107.9 * GIB))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: hip)
    assert _renders(monkeypatch, policy) == (limit_gib and pytest.approx(limit_gib, abs = 0.05))


@pytest.mark.parametrize(
    "set_aside, used, readable, free_gib, total_gib",
    [
        (96, 0.2, True, 95.8, 96),
        (96, 40, True, 56, 96),
        (24, 0.2, True, 107.7, 107.9),  # not more than the RAM: HIP's own reading, as before
        (0.5, 0.2, True, 107.7, 107.9),
        (96, 0.2, False, 107.7, 107.9),
    ],
)
def test_loads_and_clips_are_planned_inside_it(
    pc, monkeypatch, set_aside, used, readable, free_gib, total_gib
):
    from core.inference import diffusion_memory as dm
    from core.inference import rocm_card_room, video, video_vae_untiled

    pc(set_aside, used, readable)
    hip = (int(107.7 * GIB), int(107.9 * GIB))
    monkeypatch.setattr(uh, "trusted_mem_get_info", lambda *_a, **_k: hip)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: hip)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a: 0)
    for name in ("user_budget_reserve_bytes", "_user_budget_reserve_mib"):
        monkeypatch.setattr(dm, name, lambda *_a: 0)
    monkeypatch.setattr(video, "_user_reserve_bytes", lambda *_a: 0)
    target = types.SimpleNamespace(device = "cuda", backend = "rocm", ordinal = None)
    memory = dm.snapshot_device_memory(target)
    assert (memory.free_mib / 1024, memory.total_mib / 1024) == pytest.approx(
        (free_gib, total_gib), abs = 0.05
    )
    card = torch.device("cuda:0")
    for free in (
        video._request_available_bytes(card, torch.cuda),
        video._h3_signed_free_device_bytes("cuda"),
        video_vae_untiled._free_bytes(card),
        rocm_card_room.mem_get_info(card)[0],
    ):
        assert free / GIB == pytest.approx(free_gib, abs = 0.05)
