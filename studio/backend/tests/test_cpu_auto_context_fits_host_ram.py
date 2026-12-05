# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto context on a machine with no GPU fits host RAM instead of the model's native window."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_placement_harness_cpu_auto_ctx", _TESTS_DIR / "test_llama_cpp_placement.py"
)
_placement = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_placement)

from core.inference.llama_cpp import _FIT_MIN_CTX, _HOST_RAM_HEADROOM_MIB, LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
WEIGHTS = int(2.5 * GIB)
COMPUTE = 512 * MIB
NATIVE = 262144


def _qwen3_4b_header(backend, native):
    def read(_path):
        backend._context_length = native
        backend._n_layers = 36
        backend._n_kv_heads = 8
        backend._n_heads = 32
        backend._embedding_length = 2560
        backend._kv_key_length = 128
        backend._kv_value_length = 128

    return read


def _cpu_load(
    tmp_path,
    monkeypatch,
    *,
    available_mib,
    native = NATIVE,
    cpu_only_build = True,
    vulkan_lists_no_gpu = False,
    total_mib = None,
    **load_kwargs,
):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_host_memory_capacity_mib",
        staticmethod(lambda: total_mib if total_mib is not None else available_mib),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_binary_ships_no_gpu_backend",
        staticmethod(lambda *_a, **_kw: cpu_only_build),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_vulkan_only_build_lists_no_gpu",
        staticmethod(lambda *_a, **_kw: vulkan_lists_no_gpu),
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: available_mib)
    )
    backend, gguf = _placement._backend(tmp_path, vulkan = False, memory = [])
    del backend._can_estimate_kv
    backend._read_gguf_metadata = _qwen3_4b_header(backend, native)
    backend._get_gguf_size_bytes = lambda _path: WEIGHTS
    backend._estimate_compute_buffer_bytes = lambda **_kw: COMPUTE
    backend._compute_buffer_ctx_bytes = lambda *_a, **_kw: 0
    result = _placement._launch(backend, gguf, **load_kwargs)
    return backend, int(_placement._launched(result, "-c"))


def test_auto_on_a_roomy_cpu_host_does_not_reserve_the_whole_native_window(tmp_path, monkeypatch):
    # 36 GB of KV at the native 262144 against a 32 GB share of 64 GB: past the 65536 floor, short of native.
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 64 * 1024, n_ctx = 0)
    assert 65536 < ctx < NATIVE
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= 32 * 1024 * MIB


def test_auto_on_a_16gb_cpu_host_keeps_the_65536_floor(tmp_path, monkeypatch):
    # Weights + KV at 65536 (about 12 GB) already exceed half of 16 GB: no raise, the floor fitted to free RAM.
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 15 * 1024, total_mib = 16 * 1024, n_ctx = 0
    )
    assert ctx == 65536


def test_auto_on_a_large_cpu_host_gets_the_native_window(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 120 * 1024, total_mib = 128 * 1024, n_ctx = 0
    )
    assert ctx == NATIVE


def test_the_raise_never_goes_below_the_old_floor_on_a_busy_host(tmp_path, monkeypatch):
    # Little free RAM on a big box: the share is not the binding limit, free RAM is.
    backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 20 * 1024, total_mib = 256 * 1024, n_ctx = 0
    )
    assert ctx >= 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (20 * 1024 - _HOST_RAM_HEADROOM_MIB) * MIB


def test_auto_on_a_small_cpu_host_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0)
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


def test_auto_never_grows_the_context_as_free_ram_shrinks(tmp_path, monkeypatch):
    ctxs = []
    for gib in (8, 6, 5, 4, 3):
        home = tmp_path / str(gib)
        home.mkdir()
        ctxs.append(_cpu_load(home, monkeypatch, available_mib = gib * 1024, n_ctx = 0)[1])
    assert ctxs == sorted(ctxs, reverse = True)
    assert ctxs[-1] <= _FIT_MIN_CTX


def test_a_shorter_native_window_keeps_its_own_length(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 64 * 1024, native = 40960, n_ctx = 0)
    assert ctx == 40960


@pytest.mark.parametrize("available_mib", [8 * 1024, 64 * 1024])
def test_an_explicit_context_is_launched_as_asked(tmp_path, monkeypatch, available_mib):
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 131072)
    assert ctx == 131072


@pytest.mark.parametrize("via_env", [False, True])
def test_rpc_offload_is_not_sized_against_coordinator_ram(tmp_path, monkeypatch, via_env):
    if via_env:
        monkeypatch.setenv("LLAMA_ARG_RPC", "10.0.0.2:50052")
        extra = {}
    else:
        monkeypatch.delenv("LLAMA_ARG_RPC", raising = False)
        extra = {"extra_args": ["--rpc", "10.0.0.2:50052"]}
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 8 * 1024, n_ctx = 0, **extra)
    assert ctx == NATIVE


def test_an_empty_gpu_probe_on_a_gpu_build_is_not_sized_against_host_ram(tmp_path, monkeypatch):
    # A failed / unreadable probe, or a non-Vulkan GPU build (SYCL is never probed): keep the unsized launch.
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 8 * 1024, cpu_only_build = False, n_ctx = 0
    )
    assert ctx == NATIVE


# Intel macOS VMs (GitHub macos-15-intel): the paravirtual Metal pin turns Auto into manual/0, and the CPU-only
# sizing was skipped for "manual", so Auto launched the native 262144 window (27B IQ2: 16.6 GB of KV on a 14 GB
# runner, 657 s load, 0.6 tok/s).
def _paravirtual(monkeypatch):
    import core.inference.llama_cpp as llama_cpp
    monkeypatch.setattr(llama_cpp, "_metal_device_is_paravirtual", lambda: True)


def test_auto_on_a_paravirtual_mac_is_sized_like_any_cpu_host(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    _backend, ctx = _cpu_load(
        tmp_path, monkeypatch, available_mib = 15 * 1024, total_mib = 16 * 1024, n_ctx = 0
    )
    assert ctx == 65536


def test_auto_on_a_small_paravirtual_mac_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = available_mib, n_ctx = 0)
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


def test_an_explicit_context_on_a_paravirtual_mac_is_launched_as_asked(tmp_path, monkeypatch):
    _paravirtual(monkeypatch)
    _backend, ctx = _cpu_load(tmp_path, monkeypatch, available_mib = 8 * 1024, n_ctx = 131072)
    assert ctx == 131072


# GitHub runners: the Vulkan build on a box with no GPU (or Mesa llvmpipe only) launched -c 262144 unsized,
# where the CPU build of the same release launched 65536 fitted to RAM.
def test_a_vulkan_build_that_lists_no_hardware_gpu_is_sized_like_a_cpu_host(tmp_path, monkeypatch):
    _backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = 15 * 1024,
        total_mib = 16 * 1024,
        cpu_only_build = False,
        vulkan_lists_no_gpu = True,
        n_ctx = 0,
    )
    assert ctx == 65536


def test_a_small_vulkan_host_with_no_gpu_fits_the_kv_cache_in_free_ram(tmp_path, monkeypatch):
    available_mib = 8 * 1024
    backend, ctx = _cpu_load(
        tmp_path,
        monkeypatch,
        available_mib = available_mib,
        cpu_only_build = False,
        vulkan_lists_no_gpu = True,
        n_ctx = 0,
    )
    assert _FIT_MIN_CTX <= ctx < 65536
    need = WEIGHTS + COMPUTE + backend._estimate_kv_cache_bytes(ctx)
    assert need <= (available_mib - _HOST_RAM_HEADROOM_MIB) * MIB


class _Ran:
    def __init__(self, returncode, stdout):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def _vulkan_build(tmp_path, libs = ("libggml-base.so", "libggml-cpu-x64.so", "libggml-vulkan.so")):
    binary = tmp_path / "llama-server"
    binary.write_text("")
    for name in libs:
        (tmp_path / name).write_text("")
    return str(binary)


_HW = "Available devices:\n  Vulkan0: AMD Radeon 840M Graphics (RADV GFX1152) (15872 MiB, 15000 MiB free)\n"
_LVP = (
    "Available devices:\n  Vulkan0: llvmpipe (LLVM 20.1.2, 128 bits) (15941 MiB, 15941 MiB free)\n"
)
_NONE = "load_backend: loaded Vulkan backend\nAvailable devices:\n  (none)\n"


@pytest.mark.parametrize(
    "ran, verdict",
    [
        (_Ran(0, _NONE), True),
        (_Ran(0, _LVP), True),
        (_Ran(0, _HW), False),
        (_Ran(1, ""), False),  # probe failed: maybe a real GPU, keep the unsized launch
        (_Ran(0, "ggml_vulkan: error\n"), False),  # no header: no evidence
        (OSError("boom"), False),
    ],
    ids = ["none", "llvmpipe", "hardware", "rc1", "no-header", "raised"],
)
def test_the_vulkan_no_gpu_probe(tmp_path, monkeypatch, ran, verdict):
    import core.inference.llama_cpp as llama_cpp

    monkeypatch.setattr(LlamaCppBackend, "_vulkan_no_gpu_verdicts", {})
    monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising = False)
    monkeypatch.delenv("GGML_BACKEND_PATH", raising = False)

    def fake_run(*_a, **_kw):
        if isinstance(ran, Exception):
            raise ran
        return ran

    monkeypatch.setattr(llama_cpp.subprocess, "run", fake_run)
    assert LlamaCppBackend._vulkan_only_build_lists_no_gpu(_vulkan_build(tmp_path)) is verdict


@pytest.mark.parametrize(
    "libs, env",
    [
        (("libggml-cpu-x64.so", "libggml-vulkan.so", "libggml-cuda.so"), {}),
        (("libggml-cpu-x64.so",), {}),
        (("libggml-cpu-x64.so", "libggml-vulkan.so"), {"GGML_VK_VISIBLE_DEVICES": "1"}),
    ],
    ids = ["also-cuda", "cpu-only", "vk-mask"],
)
def test_the_vulkan_no_gpu_probe_only_answers_for_a_vulkan_only_build(
    tmp_path, monkeypatch, libs, env
):
    import core.inference.llama_cpp as llama_cpp

    monkeypatch.setattr(LlamaCppBackend, "_vulkan_no_gpu_verdicts", {})
    calls = []
    monkeypatch.setattr(
        llama_cpp.subprocess, "run", lambda *a, **k: calls.append(a) or _Ran(0, _NONE)
    )
    assert (
        LlamaCppBackend._vulkan_only_build_lists_no_gpu(_vulkan_build(tmp_path, libs), env = env)
        is False
    )
    assert calls == []
