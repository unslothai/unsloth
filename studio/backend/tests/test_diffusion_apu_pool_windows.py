# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

import core.inference.diffusion_memory as dm
from core.inference.diffusion_memory import DeviceMemory, UnifiedMemoryShortfallError
from utils import rocm_pal_env
from utils.hardware import hardware as hw

from .test_diffusion_apu_pool_offload import GIB, _backend, _gguf_plan, _pc, fake_runtime  # noqa: F401 - fixture
from .test_diffusion_backend import _load_into

ROCM = lambda: "2.11.0+rocm7.14.0"  # noqa: E731
HIP_TOTAL, SHARE = 12416, 10494  # MiB, of a PC with 32 GB
CACHE = rocm_pal_env.GPU_RESOURCE_CACHE_ENV


def _windows_pc(
    monkeypatch,
    *,
    share = (SHARE - 180, SHARE),
    ram_free_gib = 27.5,
    total = HIP_TOTAL,
    server_mib = 0,
    commit_gib = 30,
):
    _pc(monkeypatch, platform = "win32", pool_gib = total / GIB, ram_free_gib = ram_free_gib)
    monkeypatch.setattr(dm, "windows_apu_share_mib", lambda ordinal = None: share)
    monkeypatch.setattr(dm, "_server_ram_mib", lambda: server_mib)
    commit = None if commit_gib is None else int(commit_gib * GIB)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: commit)


def _load(monkeypatch, tmp_path, denoiser, encoder):
    backend, plans = _backend(monkeypatch, tmp_path, denoiser_gib = denoiser, encoder_gib = encoder)
    return _load_into(backend, tmp_path, transformer_quant = "none"), plans


def test_a_refused_model_loads_from_ordinary_ram(fake_runtime, monkeypatch, tmp_path):
    _windows_pc(monkeypatch)
    status, plans = _load(monkeypatch, tmp_path, 5, 9)
    assert status["loaded"] is True and status["cpu_offload"] is True
    card = plans[-1].device_memory
    assert (card.memory_kind, card.free_mib, card.total_mib) == (
        "discrete_vram",
        SHARE - 180,
        SHARE,
    )


KLEIN = (7393 / GIB, 7820 / GIB)  # FLUX.2 klein 4B in 16-bit: transformer, the rest


@pytest.mark.parametrize("sizes, policy", [(KLEIN, "group"), ((2607 / GIB, 7820 / GIB), "model")])
def test_a_transformer_that_fills_the_share_streams(
    fake_runtime, monkeypatch, tmp_path, sizes, policy
):
    # With the whole transformer on the GPU, large images ran out of memory.
    _windows_pc(monkeypatch)
    _status, plans = _load(monkeypatch, tmp_path, *sizes)
    plan = plans[-1]
    assert plan.offload_policy == policy
    assert plan.stream_transformer and plan.stream_text_encoders is (policy == "group")


def test_a_streamed_transformer_is_not_put_back_in_one_piece(monkeypatch):
    # 26.5 GB of RAM free: enough to pin both parts, which would pick whole-module offload again
    _windows_pc(monkeypatch, ram_free_gib = 26563 / GIB)
    monkeypatch.setattr(dm, "_denoiser_is_dense_bf16", lambda pipe: True)
    monkeypatch.setattr(dm, "_offload_cost_measurements", lambda: None)
    pipe = types.SimpleNamespace(transformer = object())

    def plan():
        return dm.plan_diffusion_memory(
            target = types.SimpleNamespace(supports_model_cpu_offload = True),
            device_memory = DeviceMemory("rocm", "cuda", "discrete_vram", 10371, 10560),
            model_dense_mib = 15258,
            companion_dense_mib = 7820,
            text_encoder_dense_mib = 7629,
            runtime_headroom_mib = 8192,
        )

    token = dm._APU_POOL_CARD.set(True)
    try:
        streamed = plan()
        assert streamed.offload_policy == "group"
        assert dm.prefer_whole_module_offload(pipe, streamed, steps = 4) is streamed
    finally:
        dm._APU_POOL_CARD.reset(token)
    assert plan().offload_policy == "model"  # a graphics card of that size keeps its way

    def load():
        if not dm.apu_pool_is_card():
            raise dm.ApuPoolReplan
        return plan().offload_policy

    assert dm.replans_on_apu_pool(load)() == "group"
    assert dm.replans_on_apu_pool(load, "video")() == "model"


STILL_REFUSED = {
    "too little RAM": dict(ram_free_gib = 18),
    "limit not readable": dict(share = None),
    "page file too small": dict(commit_gib = 15),
    "commit not readable": dict(commit_gib = None),
}


@pytest.mark.parametrize("why", STILL_REFUSED)
def test_the_refusal_stands(fake_runtime, monkeypatch, tmp_path, why):
    _windows_pc(monkeypatch, **STILL_REFUSED[why])
    with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory"):
        _load(monkeypatch, tmp_path, 5, 9)


@pytest.mark.parametrize("denoiser", [1.5, 3])
def test_a_load_that_main_lets_through_is_unchanged(fake_runtime, monkeypatch, tmp_path, denoiser):
    _windows_pc(monkeypatch)
    status, plans = _load(monkeypatch, tmp_path, denoiser, 4)
    assert status["offload_policy"] == "none" and len(plans) == 1
    assert plans[0].device_memory == DeviceMemory(
        "cuda", "cuda", "unified_memory", HIP_TOTAL - 300, HIP_TOTAL
    )


@pytest.mark.parametrize("weights_gib, loads", [(20, True), (60, True), (84, True), (90, False)])
def test_128_gb_with_96_set_aside_for_the_gpu_decides_as_before(
    fake_runtime, monkeypatch, tmp_path, weights_gib, loads
):
    total, usable = 110505, 98304 + int(16268 * 0.64)
    _windows_pc(monkeypatch, share = (usable - 1000, usable), ram_free_gib = 19, total = total)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: int(31.8 * GIB))
    if loads:
        status, plans = _load(monkeypatch, tmp_path, weights_gib - 9, 9)
        assert status["offload_policy"] == "none" and len(plans) == 1
        assert plans[0].device_memory.memory_kind == "unified_memory"
        assert plans[0].device_memory.total_mib == total
    else:
        with pytest.raises(UnifiedMemoryShortfallError, match = "unified memory"):
            _load(monkeypatch, tmp_path, weights_gib - 9, 9)


@pytest.mark.parametrize(
    "commit, pagefile, room",
    [
        (18, ("custom", 0), False),
        (18, ("none", 0), False),
        (40, ("custom", 0), True),
        (18, ("custom", 0, True), True),  # a page file on a drive that was not read
        (18, None, True),
        (None, ("custom", 0), True),
    ],
)
def test_a_small_page_file_counts_however_much_ram_is_free(monkeypatch, commit, pagefile, room):
    from core.inference import diffusion_fast_load as fast_load
    from core.inference import llama_cpp, safetensors_pread

    state = pagefile and llama_cpp._WindowsPagefile(*pagefile)
    monkeypatch.setattr(llama_cpp, "_windows_pagefile_state", lambda: state)
    monkeypatch.setattr(hw, "rocm_windows_apu_own_free_bytes", lambda *_a: 47 << 30)
    monkeypatch.setattr("utils.hardware.rocm_windows_apu_own_free_bytes", lambda *_a: 47 << 30)
    monkeypatch.setattr(fast_load, "_commit_room_mib", lambda: commit and commit * GIB)
    monkeypatch.setattr(safetensors_pread, "pressure_decision", lambda _n: (False, "RAM is free"))
    assert fast_load._host_room_for(13 << 30)[0] is room


def test_a_video_load_is_not_touched(monkeypatch):
    _windows_pc(monkeypatch)
    plan = types.SimpleNamespace(
        device_memory = DeviceMemory("rocm", "cuda", "unified_memory", 12200, HIP_TOTAL),
        estimates = dict(model_dense_mib = 9000, base_overhead_mib = 2048, safe_device_budget_mib = 9717),
    )
    with pytest.raises(UnifiedMemoryShortfallError):
        dm.raise_on_unified_memory_shortfall(plan, family = "ltx-2")


def test_the_servers_own_ram_counts_once(monkeypatch):
    plan = types.SimpleNamespace(
        device_memory = DeviceMemory("rocm", "cuda", "unified_memory", 15521, SHARE),
        estimates = dict(model_dense_mib = 18128, base_overhead_mib = 2048),
    )
    _windows_pc(monkeypatch, ram_free_gib = 24568 / GIB)
    assert not dm.apu_pool_offload_fits(plan, "qwen-image-2.1")
    _windows_pc(monkeypatch, ram_free_gib = 24568 / GIB, server_mib = 2418)
    assert dm.apu_pool_offload_fits(plan, "qwen-image-2.1")


@pytest.mark.parametrize(
    "weights_mib, family, fits",
    [
        (14410, "qwen-image-2.1", True),
        (15224, "flux.2-klein", True),
        (19571, "z-image", False),
        (23131, "qwen-image-2.1", False),
    ],
)
@pytest.mark.parametrize("resident_mib", [0, 12000])
def test_the_check_before_the_download_agrees_with_the_load(
    monkeypatch, weights_mib, family, fits, resident_mib
):
    import psutil

    _windows_pc(monkeypatch, ram_free_gib = (28267 - resident_mib) / GIB, server_mib = 500)
    rss = (650 + resident_mib) << 20  # a model that is still loaded makes room first
    process = types.SimpleNamespace(memory_info = lambda: types.SimpleNamespace(rss = rss))
    monkeypatch.setattr(psutil, "Process", lambda *a: process)
    plan = types.SimpleNamespace(
        device_memory = DeviceMemory("rocm", "cuda", "unified_memory", None, HIP_TOTAL),
        estimates = dict(model_dense_mib = weights_mib, base_overhead_mib = 2048),
    )
    assert dm.apu_pool_offload_fits(plan, family) is fits


@pytest.mark.parametrize("on_disk", [True, False])
@pytest.mark.parametrize("ram_free_gib, loads", [(34, True), (31, False)])
def test_files_on_the_disk_need_no_room_for_a_download(monkeypatch, on_disk, ram_free_gib, loads):
    import psutil

    from core.inference.diffusion import DiffusionBackend

    _windows_pc(monkeypatch, ram_free_gib = ram_free_gib, server_mib = 1600, commit_gib = 60)
    process = types.SimpleNamespace(memory_info = lambda: types.SimpleNamespace(rss = 1600 << 20))
    monkeypatch.setattr(psutil, "Process", lambda *a: process)
    monkeypatch.setattr(
        DiffusionBackend,
        "_files_already_cached",
        staticmethod(lambda _repo, files, *_a: set(files) if on_disk else set()),
    )
    plan = _gguf_plan(monkeypatch, 4)
    assert bool(plan["entries"]) is not on_disk
    assert (plan["incompatible_reason"] is None) is (on_disk and loads)


def test_a_request_is_checked_against_the_share(monkeypatch):
    _windows_pc(monkeypatch, share = (3000, SHARE))
    monkeypatch.setattr(dm, "cuda_reclaimable_bytes", lambda: 5000 << 20)
    memory = DeviceMemory("rocm", "cuda", "unified_memory", 0, HIP_TOTAL)
    card = dm.request_device_memory(memory, "group")
    assert (card.memory_kind, card.free_mib, card.total_mib) == ("discrete_vram", 8000, SHARE)
    assert dm.request_device_memory(memory, "none") is memory


def test_a_limit_that_cannot_be_read_later_leaves_no_room(monkeypatch):
    # not the driver's number, which is larger than what Windows lets the GPU use
    _windows_pc(monkeypatch, share = None)
    monkeypatch.setattr(dm, "cuda_reclaimable_bytes", lambda: 500 << 20)
    memory = DeviceMemory("rocm", "cuda", "unified_memory", HIP_TOTAL - 300, HIP_TOTAL)
    assert dm.request_device_memory(memory, "group").free_mib == 500
    token = dm._APU_POOL_CARD.set(True)
    try:
        assert dm._cuda_memory_reading("rocm")[:3] == (0, HIP_TOTAL, "discrete_vram")
    finally:
        dm._APU_POOL_CARD.reset(token)


@pytest.mark.parametrize("share, limit", [((4 * GIB, SHARE), 6 / 16), (None, 2 / 16)])
def test_a_picture_stays_inside_the_share(monkeypatch, share, limit):
    import torch

    from core.inference import host_pinning, rocm_card_room

    _windows_pc(monkeypatch, share = share, total = 16 * GIB)
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 << 30)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: 1.0, raising = False
    )
    seen = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: seen.append(f))
    with rocm_card_room.shared_ram_room(
        types.SimpleNamespace(offload_policy = "group", device = "cuda")
    ):
        pass
    assert seen == [limit, 1.0]  # 2 held + 4 free, although 23 GB of RAM could go


@pytest.mark.parametrize(
    "server_mib, free_gib, limit, policy",
    [
        (
            1024,
            14,
            8 / 16,
            "group",
        ),  # 2 held + 14 free - 4 for the system - 4 of weights still to be read
        (9 * GIB, 14, 12 / 16, "group"),  # they are in RAM already
        (9 * GIB, 3, 2 / 16, "group"),
        (9 * GIB, 6, 4 / 16, "group"),
        (
            9 * GIB,
            6,
            5 / 16,
            "model",
        ),  # a part of 4 goes to the GPU whole: it gets 1 of the 4 for the system
        (9 * GIB, 5.5, 4.5 / 16, "model"),
    ],
)
def test_the_ram_of_weights_not_read_yet_is_not_free(
    monkeypatch, server_mib, free_gib, limit, policy
):
    import torch

    from core.inference import host_pinning, rocm_card_room

    _windows_pc(monkeypatch, total = 16 * GIB, ram_free_gib = free_gib, server_mib = server_mib)
    monkeypatch.setattr(host_pinning, "rocm_is_integrated", lambda device: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 2 << 30)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda *a: 1.0, raising = False
    )
    given_back, seen = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: given_back.append(1))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, *a: seen.append(f))
    weight = types.SimpleNamespace(
        numel = lambda: 2 << 30, element_size = lambda: 2, device = torch.device("cpu")
    )
    pipe = types.SimpleNamespace(text_encoder = types.SimpleNamespace(parameters = lambda: [weight]))
    state = types.SimpleNamespace(offload_policy = policy, device = "cuda", pipe = pipe)
    with rocm_card_room.shared_ram_room(state):
        pass
    assert seen == [limit, 1.0]
    assert bool(given_back) is (free_gib == 3)


def _reader(
    monkeypatch,
    *,
    used,
    unified = True,
    commit = 60000,
    ram = 27000,
    records = None,
):
    import torch

    from utils import host_memory

    props = types.SimpleNamespace(name = "AMD Radeon(TM) 8060S Graphics")
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "rocm_windows_free_is_untrusted", lambda: True)
    monkeypatch.setattr(hw, "_rocm_props_are_positively_unified", lambda p: unified)
    monkeypatch.setattr(hw, "_rocm_windows_hip_adapter_ids", lambda *a: [(7, 1)])
    monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", lambda luid: used)
    record = {"shared_memory_bytes": 15872 << 20, "dedicated_memory_bytes": 336 << 20}
    monkeypatch.setattr(
        hw, "_windows_amd_adapter_records_by_luid", lambda **k: records or {7: record}
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0, raising = False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props, raising = False)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda i: (HIP_TOTAL << 20, HIP_TOTAL << 20), raising = False
    )
    monkeypatch.setattr(host_memory, "system_available_mib", lambda: ram)
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: commit and (commit, 64000))
    got = hw.rocm_windows_apu_card_bytes(0.64)
    return None if got is None else (got[0] >> 20, got[1] >> 20)


def test_the_share_is_read_from_windows(monkeypatch):
    size = 336 + int(15872 * 0.64)
    assert _reader(monkeypatch, used = 2000 << 20) == (
        size - 2000,
        size,
    )  # every program's use counts
    assert _reader(monkeypatch, used = 2000 << 20, commit = 5000) == (5000, size)
    assert _reader(monkeypatch, used = None) is None
    assert _reader(monkeypatch, used = 0, commit = None) is None
    assert _reader(monkeypatch, used = 0, ram = None) is None
    assert _reader(monkeypatch, used = 0, unified = False) is None
    assert _reader(monkeypatch, used = 0, records = {9: {}}) is None


APU, CARD = {"gfx": "gfx1151"}, {"gfx": "gfx1201"}


@pytest.mark.parametrize(
    "platform, version, ram_gib, cards, value",
    [
        ("win32", ROCM, 31.2, {1: APU}, "64"),
        ("win32", ROCM, 15.7, {1: {**APU, "dedicated_memory_bytes": 16 << 30}}, "64"),
        ("win32", ROCM, 31.8, {1: {**APU, "dedicated_memory_bytes": 96 << 30}}, None),
        ("win32", ROCM, 63, {1: APU}, None),
        ("win32", ROCM, 31.2, {1: CARD}, None),
        ("win32", ROCM, 31.2, {1: APU, 2: CARD}, None),
        ("win32", ROCM, 31.2, {}, None),
        ("win32", lambda: "2.11.0+cu128", 31.2, {1: APU}, None),
        ("linux", ROCM, 31.2, {1: APU}, None),
    ],
)
def test_freed_memory_goes_back_only_on_small_apu_pcs(
    monkeypatch, platform, version, ram_gib, cards, value
):
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(total = int(ram_gib * 1024**3))
    )
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *a, **k: cards)
    env: dict = {}
    rocm_pal_env.apply_windows_rocm_small_ram_default(env, platform = platform, torch_version = version)
    assert env.get(CACHE) == value
    env = {CACHE: "512"}
    rocm_pal_env.apply_windows_rocm_small_ram_default(env, platform = platform, torch_version = version)
    assert env == {CACHE: "512"}


def test_llama_server_does_not_get_the_default():
    env = {CACHE: "64", rocm_pal_env.GPU_RESOURCE_CACHE_MARKER_ENV: "1"}
    rocm_pal_env.strip_copy_serialize_default(env)
    assert env == {}
    for own, marker in (("64", {}), ("512", {rocm_pal_env.GPU_RESOURCE_CACHE_MARKER_ENV: "1"})):
        env = {CACHE: own, **marker}
        rocm_pal_env.strip_copy_serialize_default(env)
        assert env == {CACHE: own}
