# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared-memory GPUs are capped by what the host can still give (commit-aware on Windows), for
every pool that shares system RAM; and a fit that chose 0 layers is not reported as a CPU-only load.

Windows s05-d02 (gfx1151, Vulkan, 128 GB), DeepSeek-V4.1-Flash UD-IQ1_S, pre-load values the plan saw:
GPU heap 99437 MiB free ("reserving 1024MiB host headroom (99437->98413MiB usable)"); typeperf at
06:45:13, the last sample before llama-server started at 06:45:18: committed 16.46 GiB, available
114.61 GiB; commit limit (TotalVirtualMemorySize) 152197956 KB. Peak for reference: committed 100.2 GiB,
available 0.11 GiB (mapped weight pages), GPU shared usage 81.2 GiB.
"""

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


def _plan(tmp_path, monkeypatch, box, host_mib):
    # raising=False: the base has no such reader, and its plan is the one under comparison.
    monkeypatch.setattr(
        LlamaCppBackend, "_unified_host_available_mib", lambda self: host_mib, raising = False
    )
    cmd, _backend = m._auto(tmp_path, **box)
    targets = [float(cmd[i + 1]) for i, t in enumerate(cmd) if t == "--fit-target"]
    return cmd, max(targets) if targets else 0.0


def test_windows_reader_is_commit_aware():
    assert lc._unified_host_available_mib(60_000, 20_000, windows = True) == 20_000
    assert lc._unified_host_available_mib(60_000, 20_000, windows = False) == 60_000
    assert lc._unified_host_available_mib(None, None, windows = True) is None
    assert lc._unified_host_available_mib(AVAIL, COMMIT_HEADROOM, windows = True) == AVAIL


def test_windows_s05_d02_keeps_host_and_commit_headroom(tmp_path, monkeypatch):
    host = lc._unified_host_available_mib(AVAIL, COMMIT_HEADROOM, windows = True)
    box = dict(m.GFX1151, memory = [(0, HEAP, 0)], ram_gib = 128)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    used = HEAP - fit_target  # what the fitter may fill on the shared heap
    assert fit_target >= 2048
    assert AVAIL - used >= 2048
    assert COMMIT_HEADROOM - used >= 2048


def test_a_small_pagefile_binds_through_commit(tmp_path, monkeypatch):
    # 64 GB box, small page file: commit headroom 40000 MiB below available physical 60000 MiB.
    host = lc._unified_host_available_mib(60_000, 40_000, windows = True)
    box = dict(m.GFX1151, memory = [(0, 50_000, 0)], ram_gib = 64)
    _cmd, fit_target = _plan(tmp_path, monkeypatch, box, host)
    assert host == 40_000
    assert 50_000 - fit_target <= 40_000 - 2048


@pytest.mark.parametrize(
    "name, memory, host, ram_gib",
    [
        # RTX Spark (Windows, integrated CUDA): 64 GB OS-visible, the host has less than the device says.
        ("spark-windows", [(0, 50_225, 65_536)], 40_000, 64),
        # GB10 (Linux, integrated CUDA), discussion 214: 128 GB.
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
    assert fit_target == int(lc._unified_fit_margin_mib(131_072, env = {}))  # 2% of 128 GiB


# b_vast, RTX 3090, discussion-213 settings (pinned 1040768 context): the fit kept 0 layers.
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
# A prebuilt whose GPU backend did not load: only CPU buffers.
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
    """RTX Spark task 0356 (Windows ARM64, CUDA unified SoC, UD-IQ1_S, Auto): Studio sized the device
    against the shared pool (71321 MiB free of a 112350 MiB pool) with about 52 GB of host memory
    available, then logged "host RAM cannot hold a 32768-token spill of this reasoning model",
    reduced the slots 4 -> 1 and auto-reduced 1048576 -> 8192. The same box served 32768 at 4 slots."""
    box = dict(m.SPARK, memory = [(0, 71_321, 112_350)], ram_gib = 52)
    cmd, fit_target = _plan(tmp_path, monkeypatch, box, 52 * 1024)
    ctx = int(cmd[cmd.index("-c") + 1])
    assert ctx >= 32768, ctx
    # The fitter keeps the margin plus what host memory cannot back of the device's free reading.
    assert 71_321 - fit_target <= 52 * 1024 - 2048


def test_spark_windows_fitter_reads_the_driver_free_and_keeps_host_headroom(tmp_path, monkeypatch):
    """0356 at plan time: llama.cpp's fitter reads the driver's 112148 MiB free; Studio capped the
    row at commit (72343 MiB less its 1022 MiB reserve: 71321) and added the 39805 MiB gap to
    --fit-target. Physical memory available was 57.6 GB (58950 MiB), below commit, so the fitter
    could still fill 71.8 GB of a pool that had 57.6 GB: lowest available RAM 1.1 GB on base."""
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
    used = driver_free - fit_target  # what the fitter may fill
    assert used <= host - 2048, (fit_target, used)
    assert int(cmd[cmd.index("-c") + 1]) >= 32768
