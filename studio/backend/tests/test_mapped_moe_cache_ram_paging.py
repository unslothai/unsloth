# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Mapped --moe-cache-mib auto must price all routed experts in host RAM to avoid disk paging; a host that
cannot hold them gets a fixed 2048 MiB cache where RAM holds the plain mapped load. The fixed cache is opt-in
(UNSLOTH_MOE_CACHE_LOWRAM_FIXED=1); unset keeps auto, which won on cards with spare VRAM."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402, I001
from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)
from test_spilled_moe_auto_context import (  # noqa: E402
    _flag,
    _rocm_without_torch,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3


def _low_ram_spilled_moe(
    tmp_path,
    monkeypatch,
    *,
    arch,
    model_identifier,
    size_gib,
    expert_gib,
    vram_mib = 15_800,
    vram_total_mib = 16_304,
    avail_mib = 13 * 1024,
    total_mib = 15 * 1024,
    table_tensors = None,
    rocm = True,
    extra_args = None,
):
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    monkeypatch.setattr(lc, "_llama_lib_reuses_pageable_moe_cache", lambda *a, **k: True)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: total_mib)
    )
    if rocm:
        _rocm_without_torch(monkeypatch, "hip_lib")
        monkeypatch.setattr(
            LlamaCppBackend,
            "_enumerated_gpu_devices",
            classmethod(lambda cls, *a, **k: ["CPU", "ROCm0"]),
        )
    else:
        # Pins the CUDA signals too: a ROCm torch or AMD host running the suite reads as ROCm.
        _rocm_without_torch(monkeypatch, "cuda_lib")
        monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: (13, 1))
        monkeypatch.setattr(
            LlamaCppBackend,
            "_enumerated_gpu_devices",
            classmethod(lambda cls, *a, **k: ["CPU", "CUDA0"]),
        )
    backend, gguf = placement._moe_backend(
        tmp_path, size_gib = size_gib, memory = [(0, vram_mib, vram_total_mib)], moe = True
    )
    backend._context_length = 262144
    backend._can_estimate_kv = lambda: True
    backend._estimate_kv_cache_bytes = lambda n, *a, **k: int(n) * 16 * 1024
    backend._available_system_memory_mib = lambda: avail_mib
    backend._gguf_tensor_scan = lambda _path: (
        arch,
        dict(table_tensors or {}),
        int(expert_gib * GIB),
    )
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(placement._CACHE_CAPS_ON)
    backend.probe_server_capabilities = lambda _binary = None: caps
    out = placement._launch(
        backend,
        gguf,
        model_identifier = model_identifier,
        n_ctx = 0,
        extra_args = extra_args,
    )
    return backend, out["cmd"]


def test_fleet3_9060xt_15gb_host_gemma4_skips_mapped_moe_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # Fleet3 9060 XT (16 GB card, 15 GiB host, ~13 GiB available) + Gemma-4-26B-A4B (18 GiB GGUF,
    # 13.75 GiB routed experts): without --moe-cache-mib auto, --fit keeps ~6.4 GiB of experts in
    # VRAM and spills ~9 GiB (fits RAM); with --moe-cache-mib auto, all 13.75 GiB of experts move
    # to host RAM and page from disk (~2.6 tok/s).
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "gemma4",
        model_identifier = "unsloth/gemma-4-26B-A4B-it-GGUF",
        size_gib = 18,
        expert_gib = 13.75,
        avail_mib = 13 * 1024,
        total_mib = 15 * 1024,
        rocm = True,
    )
    assert not placement._has_moe_cache(cmd), cmd


def test_fleet3_9060xt_15gb_host_qwen4_iq3_skips_mapped_moe_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # 16 GB card + 15 GiB host (~13 GiB available) + Qwen4-35B-IQ3 (25 GiB GGUF = 10.7 GiB lazy
    # lookup table + 13.5 GiB routed experts): all 13.5 GiB experts exceed usable RAM (11 GiB).
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "1")
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "qwen4exp",
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        size_gib = 25,
        expert_gib = 13.5,
        avail_mib = 13 * 1024,
        total_mib = 15 * 1024,
        table_tensors = {"per_layer_token_embd.weight": int(10.7 * GIB)},
        rocm = True,
    )
    assert not placement._has_moe_cache(cmd), cmd


def test_cuda_16gb_r16_qwen4_iq3_skips_mapped_moe_cache(tmp_path, _moe_cache_host, monkeypatch):
    # 16 GB CUDA card + 16 GiB host (11.5 GiB available): 13.5 GiB routed experts exceed RAM.
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "qwen4exp",
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        size_gib = 25,
        expert_gib = 13.5,
        avail_mib = int(11.5 * 1024),
        total_mib = 16 * 1024,
        table_tensors = {"per_layer_token_embd.weight": int(10.7 * GIB)},
        rocm = False,
    )
    assert not placement._has_moe_cache(cmd), cmd
    # RAM does not even hold the plain mapped load: no cache at all.
    assert _flag(cmd, "--moe-cache-mib") is None, cmd


def test_ample_ram_host_keeps_mapped_moe_cache(tmp_path, _moe_cache_host, monkeypatch):
    # 16 GB card + 32 GiB host (24 GiB available, 22 GiB usable): all 20 GiB of routed experts fit
    # beside the server baseline, so mapped --moe-cache-mib auto is still admitted.
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "qwen4exp",
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        size_gib = 23,
        expert_gib = 20.0,
        avail_mib = 24 * 1024,
        total_mib = 32 * 1024,
        rocm = True,
    )
    assert placement._has_moe_cache(cmd), cmd


def test_boundary_host_where_plain_fit_fits_but_all_routed_experts_page_skips_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # 16 GB card + 24 GiB host (20 GiB available, 18 GiB usable): 23 GiB Qwen4-Q4 with 20 GiB
    # routed experts has ~9 GiB plain spill (<= 18 GiB), but --moe-cache-mib auto puts all 20 GiB
    # routed experts on host (> 18 GiB usable), so Auto must omit --moe-cache-mib auto.
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "qwen4exp",
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        size_gib = 23,
        expert_gib = 20.0,
        avail_mib = 20 * 1024,
        total_mib = 24 * 1024,
        rocm = True,
    )
    assert not placement._has_moe_cache(cmd), cmd


def test_mapped_moe_cache_falls_back_to_lazy_table_when_resident_table_plus_experts_exceed_ram(
    tmp_path, _moe_cache_host, monkeypatch
):
    # 16 GB card + 32 GiB host (22 GiB available, 20 GiB usable): 13.5 GiB experts + 10.7 GiB
    # resident table = 24.2 GiB > 20 GiB, so the mapped cache drops --lazy-mode off to keep the
    # 10.7 GiB table streamed lazily while all 13.5 GiB routed experts stay in RAM.
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        arch = "qwen4exp",
        model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
        size_gib = 25,
        expert_gib = 13.5,
        avail_mib = 22 * 1024,
        total_mib = 32 * 1024,
        table_tensors = {"per_layer_token_embd.weight": int(10.7 * GIB)},
        rocm = True,
    )
    assert placement._has_moe_cache(cmd), cmd
    assert _flag(cmd, "--lazy-mode") != "off", cmd


@pytest.mark.parametrize(
    "model_gib, expert_gib, vram_mib, avail_mib, with_cache, warns",
    [
        # Fleet3 9060 XT Gemma-4: 18 GiB GGUF on 15.8 GiB free VRAM -> ordinary spill 2.2 GiB (no
        # warn), but --moe-cache-mib auto puts all 13.75 GiB routed experts on host (> 11 GiB usable).
        (18.0, 13.75, 15_800, 13 * 1024, False, False),
        (18.0, 13.75, 15_800, 13 * 1024, True, True),
        # Lazy-discounted model smaller than free VRAM (14.5 GiB vs 15.8 GiB) still warns with
        # --moe-cache-mib auto because all 13.5 GiB routed experts reside on host (> 9.5 GiB usable).
        (14.5, 13.5, 15_800, int(11.5 * 1024), True, True),
        # Ample RAM host (64 GiB): no false warning even with --moe-cache-mib auto.
        (18.0, 13.75, 15_800, 64 * 1024, True, False),
    ],
)
def test_launch_host_shortfall_prices_routed_experts_under_moe_cache_auto(
    tmp_path, monkeypatch, model_gib, expert_gib, vram_mib, avail_mib, with_cache, warns
):
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "1")
    backend = object.__new__(LlamaCppBackend)
    backend._get_gguf_size_bytes = lambda _path: int(model_gib * GIB)
    backend._gguf_tensor_scan = lambda _path: ("gemma4", {}, int(expert_gib * GIB))
    backend.probe_server_capabilities = lambda _binary = None: {}
    cmd = ["llama-server", "-m", str(tmp_path / "model.gguf")]
    if with_cache:
        cmd += ["--moe-cache-mib", "auto"]
    msg = backend._launch_host_shortfall_message(cmd, [(0, vram_mib)], avail_mib = avail_mib)
    assert (msg is not None) is warns, msg
    if warns:
        assert "pages them in from disk" in msg
        assert "Loading anyway" in msg


_QWEN4_IQ3 = dict(
    arch = "qwen4exp",
    model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
    size_gib = 25,
    expert_gib = 13.5,
    table_tensors = {"per_layer_token_embd.weight": int(10.7 * GIB)},
)


@pytest.mark.parametrize(
    "avail_gib, total_gib, rocm, expected",
    [
        # Fleet3 9060 XT host (15 GiB, 13 GiB available): the 2048 MiB cache measured there (Qwen4
        # IQ3 53 tok/s, against 33 without a cache and 41 / 48 at 512 / 1024 MiB).
        (13, 15, True, "2048"),
        (14, 16, True, "2048"),
        (14, 16, False, "2048"),
        (15, 18, True, "2048"),
        (16, 20, True, "2048"),
        (16, 20, False, "2048"),
        # RAM holds all 13.5 GiB of routed experts: auto as before.
        (17, 20, True, "auto"),
        (17, 20, False, "auto"),
    ],
)
def test_low_ram_host_gets_a_fixed_moe_cache_instead_of_auto(
    tmp_path, _moe_cache_host, monkeypatch, avail_gib, total_gib, rocm, expected
):
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "1")
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = avail_gib * 1024,
        total_mib = total_gib * 1024,
        rocm = rocm,
        **_QWEN4_IQ3,
    )
    assert _flag(cmd, "--moe-cache-mib") == expected, cmd
    assert cmd.count("--moe-cache-mib") == 1, cmd


@pytest.mark.parametrize("switch", [None, "0"])
@pytest.mark.parametrize("avail_gib, total_gib, rocm", [(13, 15, True), (16, 20, False)])
def test_lowram_fixed_switch_off_restores_moe_cache_auto(
    tmp_path, _moe_cache_host, monkeypatch, avail_gib, total_gib, rocm, switch
):
    # Unset is the default: auto, as before #23584.
    if switch is None:
        monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    else:
        monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, switch)
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = avail_gib * 1024,
        total_mib = total_gib * 1024,
        rocm = rocm,
        **_QWEN4_IQ3,
    )
    assert _flag(cmd, "--moe-cache-mib") == "auto", cmd


def test_fixed_moe_cache_is_the_launch_owned_flag_a_retry_drops(
    tmp_path, _moe_cache_host, monkeypatch
):
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "1")
    backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = 16 * 1024,
        total_mib = 20 * 1024,
        rocm = True,
        **_QWEN4_IQ3,
    )
    assert backend._moe_cache_flags[:2] == ["--moe-cache-mib", "2048"]
    assert _flag(backend._drop_moe_cache(cmd), "--moe-cache-mib") is None
    # A cache the user named is theirs: the retry keeps it.
    backend._moe_cache_flags = ["--moe-cache-mib", "2048"]
    user = ["--fit", "on", "--moe-cache-mib", "1024"]
    assert backend._drop_moe_cache(user) == user


def test_lowram_fixed_switch_off_restores_the_plain_shortfall_warning(tmp_path, monkeypatch):
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "0")
    backend = object.__new__(LlamaCppBackend)
    backend._get_gguf_size_bytes = lambda _path: int(18.0 * GIB)
    backend._gguf_tensor_scan = lambda _path: ("gemma4", {}, int(13.75 * GIB))
    backend.probe_server_capabilities = lambda _binary = None: {}
    cmd = ["llama-server", "-m", str(tmp_path / "model.gguf"), "--moe-cache-mib", "auto"]
    assert backend._launch_host_shortfall_message(cmd, [(0, 15_800)], avail_mib = 13 * 1024) is None
