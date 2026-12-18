# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_dsv41_measured_auto_sizing as m  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

from . import _sidecar_fit_helpers as h  # noqa: E402

HEAP = 99_437
AVAIL = int(114.61 * 1024)
COMMIT_LIMIT = 152_197_956 // 1024
COMMITTED = int(16.46 * 1024)
COMMIT_HEADROOM = COMMIT_LIMIT - COMMITTED


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_UNIFIED_FIT_MARGIN_MIB", "UNSLOTH_UNIFIED_RAM_CAP"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    # A 128 GB host: the carve-out credit reads total RAM, which must not follow the test machine.
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 128 * 1024)
    )


def _plan(tmp_path, monkeypatch, box, host_mib):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_unified_host_available_mib",
        lambda self, rocm_apu = False: host_mib,
        raising = False,
    )
    cmd, _backend = m._auto(tmp_path, **box)
    targets = [float(cmd[i + 1]) for i, t in enumerate(cmd) if t == "--fit-target"]
    return cmd, max(targets) if targets else 0.0


def test_windows_reader_is_commit_aware():
    assert lc._unified_host_available_mib(60_000, 20_000, windows = True) == 20_000
    assert lc._unified_host_available_mib(60_000, 20_000, windows = False) == 60_000
    assert lc._unified_host_available_mib(None, None, windows = True) is None
    assert lc._unified_host_available_mib(AVAIL, COMMIT_HEADROOM, windows = True) == AVAIL


def test_a_measured_zero_stays_a_binding_cap():
    # Exhausted commit (or RAM) is a measurement: it must cap, unlike an unread value.
    assert lc._unified_host_available_mib(60_000, 0, windows = True) == 0
    assert lc._unified_host_available_mib(0, None, windows = False) == 0
    assert lc._unified_ram_cap_mib(True, 0, env = {}) == 1.0
    assert lc._unified_ram_cap_mib(True, None, env = {}) is None
    assert lc._unified_ram_cap_mib(True, 100, env = {}) == 1.0


def test_an_exhausted_host_leaves_the_heap_unclaimed(tmp_path, monkeypatch):
    box = dict(m.GFX1151, memory = [(0, HEAP, 0)], ram_gib = 128)
    _cmd, fit_target = _plan(tmp_path, monkeypatch, box, 0.0)
    assert fit_target >= HEAP


def test_windows_s05_d02_keeps_host_and_commit_headroom(tmp_path, monkeypatch):
    host = lc._unified_host_available_mib(AVAIL, COMMIT_HEADROOM, windows = True)
    box = dict(m.GFX1151, memory = [(0, HEAP, 0)], ram_gib = 128)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    used = HEAP - fit_target
    assert fit_target >= 2048
    assert AVAIL - used >= 2048
    assert COMMIT_HEADROOM - used >= 2048


def test_a_small_pagefile_binds_through_commit(tmp_path, monkeypatch):
    host = lc._unified_host_available_mib(60_000, 40_000, windows = True)
    box = dict(m.GFX1151, memory = [(0, 50_000, 0)], ram_gib = 64)
    _cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    assert host == 40_000
    assert 50_000 - fit_target <= 40_000 - 2048


@pytest.mark.parametrize(
    "name, memory, host, ram_gib",
    [
        ("spark-windows", [(0, 50_225, 65_536)], 40_000, 64),
        ("gb10-linux", [(0, 115_747, 131_072)], 100_000, 128),
    ],
)
def test_integrated_cuda_is_capped_by_the_host(tmp_path, monkeypatch, name, memory, host, ram_gib):
    box = dict(m.SPARK, memory = memory, ram_gib = ram_gib)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    free = memory[0][1]
    assert free - fit_target <= host - 2048, (name, fit_target)
    assert int(cmd[cmd.index("-c") + 1]) >= 32768


def test_integrated_cuda_with_room_keeps_the_plain_margin(tmp_path, monkeypatch):
    box = dict(m.SPARK, memory = [(0, 115_747, 131_072)], ram_gib = 128)
    _cmd, fit_target = _plan(tmp_path, monkeypatch, box, 125_000)
    assert fit_target == int(lc._unified_fit_margin_mib(131_072, env = {}))


ZERO_LAYER_LOG = [
    "I cmn  common_param: device_info:",
    "I cmn  common_param:   - CUDA0   : NVIDIA GeForce RTX 3090 (24145 MiB, 23881 MiB free)",
    "I cmn  common_param:   - CPU     : 11th Gen Intel(R) Core(TM) i5-11600K @ 3.90GHz (64125 MiB, 64125 MiB free)",
    "I common_params_fit_impl:   - CUDA0 (NVIDIA GeForce RTX 3090):  0 layers,  23093 MiB used,    788 MiB free",
    "I operator(): successfully fit params to free device memory",
    "I load_tensors: offloading 0 repeating layers to GPU",
    "I load_tensors: offloaded 0/41 layers to GPU",
    "I load_tensors:   CPU_Mapped model buffer size =  3703.08 MiB",
    "I llama_kv_cache:        CPU KV buffer size =  7623.75 MiB",
    "I sched_reserve:      CUDA0 compute buffer size = 15465.78 MiB",
    "I sched_reserve:  CUDA_Host compute buffer size =  1813.64 MiB",
    "I load_tensors: offloaded 4/4 layers to GPU",
    "I load_tensors:        CUDA0 model buffer size =  7602.36 MiB",
    "I llama_kv_cache:      CUDA0 KV buffer size =     4.50 MiB",
    "I sched_reserve:      CUDA0 compute buffer size = 15396.50 MiB",
]
CPU_ONLY_LOG = [
    "I load_tensors: offloaded 0/41 layers to GPU",
    "I load_tensors:   CPU_Mapped model buffer size =  3703.08 MiB",
    "I llama_kv_cache:        CPU KV buffer size =  7623.75 MiB",
    "I sched_reserve:        CPU compute buffer size = 15465.78 MiB",
]


def _load(tmp_path, monkeypatch, lines):
    seen = []
    real = lc.logger.warning

    def record(msg, *args, **kwargs):
        try:
            seen.append(str(msg) % args if args else str(msg))
        except TypeError:
            seen.append(str(msg))
        return real(msg, *args, **kwargs)

    monkeypatch.setattr(lc.logger, "warning", record)
    backend, gguf = h.cuda_backend(tmp_path, memory = [(0, 23_881, 24_145)])
    h.spawns(
        backend,
        gguf,
        healthy = lambda i, cmd: True,
        stdout = lambda i, cmd: list(lines),
        n_ctx = 0,
    )
    return seen, backend


def _load_warnings(tmp_path, monkeypatch, lines):
    return _load(tmp_path, monkeypatch, lines)[0]


def test_a_zero_layer_fit_is_not_called_cpu_only(tmp_path, monkeypatch):
    warnings = _load_warnings(tmp_path, monkeypatch, ZERO_LAYER_LOG)
    assert not any("entirely on CPU" in w for w in warnings), warnings
    assert any("0 model layers on the GPU" in w for w in warnings), warnings


def test_a_load_with_no_gpu_backend_still_warns(tmp_path, monkeypatch):
    warnings = _load_warnings(tmp_path, monkeypatch, CPU_ONLY_LOG)
    cpu_only = [w for w in warnings if "entirely on CPU" in w]
    assert cpu_only, warnings
    if sys.platform.startswith("linux"):
        assert "libcudart.so" in cpu_only[0] and "cudart64" not in cpu_only[0]


@pytest.mark.parametrize(
    "platform, want, not_want",
    [
        ("win32", "cudart64_X.dll", "libcudart.so"),
        ("linux", "libcudart.so", "cudart64"),
        ("darwin", "Metal", "cudart"),
    ],
)
def test_runtime_hint_names_the_os_libraries(platform, want, not_want):
    hint = lc.gpu_backend_runtime_hint(platform)
    assert want in hint and not_want not in hint


def test_device_buffers_are_read_from_the_log():
    assert lc.llama_device_buffer_mib(ZERO_LAYER_LOG) > 0
    assert lc.llama_device_buffer_mib(CPU_ONLY_LOG) == 0


def test_a_zero_layer_fit_still_holds_the_gpu_for_training(tmp_path, monkeypatch):
    from core.inference import model_slots

    _warnings, backend = _load(tmp_path, monkeypatch, ZERO_LAYER_LOG)
    assert backend._gpu_offload_active is True
    monkeypatch.setattr(type(backend), "is_active", property(lambda self: True), raising = False)
    assert model_slots.cpu_only(backend) is False


def test_a_cpu_only_load_still_frees_the_gpu_for_training(tmp_path, monkeypatch):
    from core.inference import model_slots

    _warnings, backend = _load(tmp_path, monkeypatch, CPU_ONLY_LOG)
    assert backend._gpu_offload_active is False
    monkeypatch.setattr(type(backend), "is_active", property(lambda self: True), raising = False)
    assert model_slots.cpu_only(backend) is True


def test_spark_windows_0356_plan_is_not_floored_at_8192(tmp_path, monkeypatch):
    box = dict(m.SPARK, memory = [(0, 71_321, 112_350)], ram_gib = 52)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, 52 * 1024)
    ctx = int(cmd[cmd.index("-c") + 1])
    assert ctx >= 32768, ctx
    assert 71_321 - fit_target <= 52 * 1024 - 2048


def test_spark_windows_fitter_reads_the_driver_free_and_keeps_host_headroom(tmp_path, monkeypatch):
    driver_free, commit_free, host = 112_148, 72_343, 58_950
    monkeypatch.setattr(
        LlamaCppBackend, "_WINDOWS_COMMIT_FIT_HEADROOM_MIB", {0: driver_free - commit_free}
    )
    monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_COMMIT_FREE_MIB", {0: commit_free})
    monkeypatch.setattr(
        LlamaCppBackend, "_live_commit_fit_headroom_mib", staticmethod(lambda gaps: dict(gaps))
    )
    box = dict(m.SPARK, memory = [(0, 71_321, 112_350)], ram_gib = host / 1024)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    used = driver_free - fit_target
    assert used <= host - 2048, (fit_target, used)
    assert int(cmd[cmd.index("-c") + 1]) >= 32768


STRIX_32_96 = dict(vulkan = False, memory = [(0, 95_000, 0)], ram_gib = 28, integrated_cuda = False)


def _strix_apu(monkeypatch, carve_out_mib):
    monkeypatch.setattr(LlamaCppBackend, "_rocm_unified_memory_gpu_ids", lambda *a, **k: {0})
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_apu_carve_out_free_mib", staticmethod(lambda: None)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_linux_apu_carve_out_free_mib", staticmethod(lambda *a: carve_out_mib)
    )


def test_a_rocm_apu_keeps_its_unused_carve_out(tmp_path, monkeypatch):
    # 32/96 Strix Halo: the device row credits the carve-out HIP allocates from first.
    _strix_apu(monkeypatch, 68 * 1024)
    cmd, _backend = m._auto(tmp_path, **STRIX_32_96)
    fit_target = float(m._flag(cmd, "--fit-target", "0"))
    assert fit_target <= lc._unified_fit_margin_mib(95_000, env = {}) + 1, fit_target


def test_a_rocm_apu_without_a_carve_out_reading_keeps_the_host_cap(tmp_path, monkeypatch):
    _strix_apu(monkeypatch, None)
    cmd, _backend = m._auto(tmp_path, **STRIX_32_96)
    assert float(m._flag(cmd, "--fit-target", "0")) >= 95_000 - 28 * 1024


def test_vulkan_shared_rows_never_take_the_carve_out(monkeypatch):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    _strix_apu(monkeypatch, 68 * 1024)
    backend._available_system_memory_mib = lambda: 28 * 1024
    monkeypatch.setattr(sys, "platform", "linux")
    assert backend._unified_host_available_mib() == 28 * 1024
    assert backend._unified_host_available_mib(rocm_apu = True) == 96 * 1024


# A 128 GB Strix Halo with 96 GB set aside for the GPU in the BIOS: the OS sees about 32 GB, and
# ggml-vulkan's free reading for an iGPU sums every heap, so it carries the carve-out too.
CARVE_OUT_POOL = 110_000
OS_RAM = 32 * 1024
OS_AVAIL = 22 * 1024


def test_the_unseen_pool_is_the_reading_above_total_ram(monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    assert LlamaCppBackend._igpu_unseen_pool_mib(CARVE_OUT_POOL, OS_RAM) == CARVE_OUT_POOL - OS_RAM
    assert LlamaCppBackend._igpu_unseen_pool_mib(HEAP, 128 * 1024) == 0
    monkeypatch.setattr(LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: None))
    assert LlamaCppBackend._igpu_unseen_pool_mib(CARVE_OUT_POOL) == 0
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert LlamaCppBackend._igpu_unseen_pool_mib(CARVE_OUT_POOL, OS_RAM) == 0


def test_the_ram_cap_adds_the_unseen_pool():
    unseen = CARVE_OUT_POOL - OS_RAM
    assert lc._unified_ram_cap_mib(True, OS_AVAIL, env = {}, unseen_mib = unseen) == (
        OS_AVAIL - 2560 + unseen
    )
    off = {"UNSLOTH_UNIFIED_RAM_CAP": "0"}
    assert lc._unified_ram_cap_mib(True, OS_AVAIL, env = off, unseen_mib = unseen) is None


def test_a_vulkan_bios_carve_out_is_not_capped_by_os_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: OS_RAM))
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)
    box = dict(m.GFX1151, memory = [(0, CARVE_OUT_POOL, 0)], ram_gib = OS_AVAIL / 1024)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, OS_AVAIL)
    margin = lc._unified_fit_margin_mib(CARVE_OUT_POOL, env = {})
    # The fitter may fill the carve-out plus what available RAM backs, less the host side and margin.
    assert fit_target == pytest.approx(margin + OS_RAM - (OS_AVAIL - 2560), abs = 1)
    # The Auto budget takes the same credit; without it the context stops at 171008.
    assert cmd[cmd.index("-c") + 1] == "1048576"


def test_integrated_cuda_above_total_ram_stays_capped_by_the_host(tmp_path, monkeypatch):
    # A Windows N1X driver reads 112 GB free on a 64 GB host: no carve-out, so no credit.
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 64 * 1024)
    )
    box = dict(m.SPARK, memory = [(0, 112_000, 0)], ram_gib = 64)
    _cmd, fit_target = _plan(tmp_path, monkeypatch, box, 40_000)
    assert 112_000 - fit_target <= 40_000 - 2048
