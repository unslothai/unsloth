# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Mapped --moe-cache-mib auto must price all routed experts in host RAM to avoid disk paging; a host that
cannot hold them gets a fixed cache where RAM holds the plain mapped load, sized to the RAM that load leaves
(at least 2048 MiB). UNSLOTH_MOE_CACHE_LOWRAM_FIXED=1 keeps the flat 2048 MiB of #23584, =0 plain auto."""

from __future__ import annotations

import re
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


@pytest.mark.parametrize("avail_gib, total_gib, rocm", [(13, 15, True), (16, 20, False)])
def test_lowram_fixed_switch_off_restores_moe_cache_auto(
    tmp_path, _moe_cache_host, monkeypatch, avail_gib, total_gib, rocm
):
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "0")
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


def _default_cache(tmp_path, monkeypatch, avail_gib, total_gib, rocm):
    monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = avail_gib * 1024,
        total_mib = total_gib * 1024,
        rocm = rocm,
        **_QWEN4_IQ3,
    )
    assert cmd.count("--moe-cache-mib") <= 1, cmd
    return _flag(cmd, "--moe-cache-mib"), cmd


def test_default_rocm_keeps_2048_where_ram_leaves_no_room_for_more(
    tmp_path, _moe_cache_host, monkeypatch
):
    # The #23584 host (RX 9060 XT 16 GB, 15 GiB RAM, 13 GiB available): RAM leaves nothing past the
    # plain mapped load, so the measured 2048 MiB stands (auto paged there at 6-17 tok/s).
    value, cmd = _default_cache(tmp_path, monkeypatch, 13, 15, True)
    assert value == "2048", cmd


def test_default_rocm_sizes_the_fixed_cache_to_the_ram_left(tmp_path, _moe_cache_host, monkeypatch):
    # More RAM past the plain mapped load buys a larger cache, never past what auto would take,
    # and auto itself once RAM holds every routed expert.
    sizes = []
    for avail_gib, total_gib in ((13, 15), (15, 18), (16, 20)):
        value, cmd = _default_cache(tmp_path, monkeypatch, avail_gib, total_gib, True)
        assert value is not None and value != "auto", cmd
        assert int(value) % lc._MOE_CACHE_LOWRAM_STEP_MIB == 0, cmd
        sizes.append(int(value))
    assert sizes[0] == 2048 and sizes[0] < sizes[1] < sizes[2], sizes
    assert sizes[2] < int(13.5 * 1024), sizes
    value, cmd = _default_cache(tmp_path, monkeypatch, 17, 20, True)
    assert value == "auto", cmd


def test_default_cuda_sizes_to_the_experts_ram_holds(tmp_path, _moe_cache_host, monkeypatch):
    # CUDA reads only the mapped experts it misses, so the cache may grow while the experts off the
    # card plus 1 GiB still fit available RAM, never below ROCm's strict size; once RAM misses at most
    # 10% of the routed experts, auto's light paging wins and auto stays.
    plans = []
    for avail_gib, total_gib in ((12, 15), (13, 15), (14, 17), (15, 18), (16, 20), (17, 20)):
        value, cmd = _default_cache(tmp_path, monkeypatch, avail_gib, total_gib, False)
        assert value is not None, cmd
        rocm = _default_cache(tmp_path, monkeypatch, avail_gib, total_gib, True)[0]
        plans.append((avail_gib, value, rocm))
    sizes = [int(v) for _a, v, _r in plans if v != "auto"]
    assert sizes and sizes[0] >= 2048 and sizes == sorted(sizes), plans
    assert all(int(v) % lc._MOE_CACHE_LOWRAM_STEP_MIB == 0 for v in map(str, sizes)), plans
    assert all(int(v) >= int(r) for _a, v, r in plans if v != "auto" and r != "auto"), plans
    # Fixed sizes first, then auto from some RAM level on, never back.
    first_auto = next(i for i, (_a, v, _r) in enumerate(plans) if v == "auto")
    assert all(v == "auto" for _a, v, _r in plans[first_auto:]), plans
    # A host ROCm still gives a fixed cache, CUDA keeps auto (within 10% of the experts).
    assert any(v == "auto" and r != "auto" for _a, v, r in plans), plans


def test_cuda_keeps_auto_only_within_the_short_share(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setattr(lc, "_MOE_CACHE_LOWRAM_AUTO_SHORT_FRAC", 0.0)
    value, cmd = _default_cache(tmp_path, monkeypatch, 13, 15, False)
    assert value not in (None, "auto"), cmd
    monkeypatch.setattr(lc, "_MOE_CACHE_LOWRAM_AUTO_SHORT_FRAC", 0.10)
    value, cmd = _default_cache(tmp_path, monkeypatch, 13, 15, False)
    assert value == "auto", cmd
    # The flat opt-in and ROCm never take the CUDA auto share.
    monkeypatch.setenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, "1")
    _backend, cmd = _low_ram_spilled_moe(
        tmp_path, monkeypatch, avail_mib = 13 * 1024, total_mib = 15 * 1024, rocm = False, **_QWEN4_IQ3
    )
    assert _flag(cmd, "--moe-cache-mib") == "2048", cmd
    assert _default_cache(tmp_path, monkeypatch, 13, 15, True)[0] not in (None, "auto"), cmd


def test_sized_cache_is_the_launch_owned_flag_a_retry_drops(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    backend, cmd = _low_ram_spilled_moe(
        tmp_path,
        monkeypatch,
        avail_mib = 16 * 1024,
        total_mib = 20 * 1024,
        rocm = True,
        **_QWEN4_IQ3,
    )
    size = _flag(cmd, "--moe-cache-mib")
    assert size not in (None, "auto", "2048"), cmd
    assert backend._moe_cache_flags[:2] == ["--moe-cache-mib", size]
    assert _flag(backend._drop_moe_cache(cmd), "--moe-cache-mib") is None


def test_default_does_not_price_every_expert_in_the_shortfall_warning(tmp_path, monkeypatch):
    # Only the flat opt-in prices all routed experts there: by default a mapped auto is admitted
    # only where RAM holds them, and pricing a pinned auto that way flipped it to mmap and dropped
    # the cache entirely (Qwen4-35B-A3B Q4_K_XL, 24 GB card, about 22 GB available).
    monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    backend = object.__new__(LlamaCppBackend)
    backend._get_gguf_size_bytes = lambda _path: int(18.0 * GIB)
    backend._gguf_tensor_scan = lambda _path: ("gemma4", {}, int(13.75 * GIB))
    backend.probe_server_capabilities = lambda _binary = None: {}
    cmd = ["llama-server", "-m", str(tmp_path / "model.gguf"), "--moe-cache-mib", "auto"]
    assert backend._launch_host_shortfall_message(cmd, [(0, 15_800)], avail_mib = 13 * 1024) is None


def _fits_below(limit_bytes):
    return lambda host_bytes: host_bytes <= limit_bytes


@pytest.mark.parametrize(
    "short_gib, ram_gib, expected",
    [
        # Unpriced fit: the floor.
        (None, 100, 2048),
        # RAM holds only the plain fit's spill plus the floor: the floor.
        (8, 8, 2048),
        (8, 10.2, 2048),
        # 4.5 GiB past the spill: 4608 MiB of cache, in 256 MiB steps.
        (8, 12.5, 4608),
        (8, 12.6, 4608),
        # Capped at the experts the fit keeps on the card (20 - 8 = 12 GiB).
        (8, 40, 12288),
        # The fit already keeps under 2 GiB of experts on the card: the floor.
        (18.5, 40, 2048),
    ],
)
def test_lowram_fixed_mib_takes_the_largest_cache_ram_holds(short_gib, ram_gib, expected):
    short = None if short_gib is None else short_gib * GIB
    got = lc._moe_cache_lowram_fixed_mib(int(20 * GIB), short, _fits_below(int(ram_gib * GIB)))
    assert got == expected


def test_lowram_fixed_mib_without_experts_is_the_floor():
    assert lc._moe_cache_lowram_fixed_mib(0, 1.0, lambda _b: True) == 2048


# Host shapes for the low-RAM sweep: Qwen4-35B-A3B Q4_K_XL / IQ3_XXS (10.7 GiB lazily read table) and
# Gemma-4-26B-A4B (no table), on 12 / 16 / 24 GB cards.
_QWEN4_Q4 = dict(_QWEN4_IQ3, size_gib = 34, expert_gib = 20.4)
_GEMMA4 = dict(
    arch = "gemma4", model_identifier = "unsloth/gemma-4-26B-A4B-it-GGUF", size_gib = 18, expert_gib = 13.75
)
_CARDS = {12: (11_800, 12_288), 16: (15_800, 16_304), 24: (23_800, 24_564)}
_SHORT_RE = re.compile(r"(-?\d+\.\d)% short")


def _sweep_launch(
    tmp_path,
    monkeypatch,
    model,
    card_gb,
    avail_gib,
    rocm,
    total_gib = None,
    extra_args = None,
):
    """(--moe-cache-mib, RAM shortfall % logged by the low-RAM rule or None, sizing calls)."""
    monkeypatch.delenv(lc._MOE_CACHE_LOWRAM_FIXED_ENV, raising = False)
    calls = []
    real = getattr(lc._moe_cache_lowram_fixed_mib, "__wrapped__", lc._moe_cache_lowram_fixed_mib)

    def spy(expert_bytes, short, holds, **kw):
        got = real(expert_bytes, short, holds, **kw)
        calls.append((expert_bytes, short, holds, got))
        return got

    spy.__wrapped__ = real
    monkeypatch.setattr(lc, "_moe_cache_lowram_fixed_mib", spy)
    vram_mib, vram_total_mib = _CARDS[card_gb]
    lines = []
    real_logger = lc.logger

    class _Recorder:
        def __getattr__(self, attr):
            return getattr(real_logger, attr)

        def info(self, msg, *args, **kw):
            lines.append(str(msg) % args if args else str(msg))
            return real_logger.info(msg, *args, **kw)

    monkeypatch.setattr(lc, "logger", _Recorder())
    try:
        _backend, cmd = _low_ram_spilled_moe(
            tmp_path,
            monkeypatch,
            avail_mib = int(avail_gib * 1024),
            total_mib = int((avail_gib + 5 if total_gib is None else total_gib) * 1024),
            vram_mib = vram_mib,
            vram_total_mib = vram_total_mib,
            rocm = rocm,
            extra_args = extra_args,
            **model,
        )
    finally:
        monkeypatch.setattr(lc, "logger", real_logger)
    assert cmd.count("--moe-cache-mib") <= 1, cmd
    m = next(filter(None, (_SHORT_RE.search(line) for line in lines if "MoE cache" in line)), None)
    return _flag(cmd, "--moe-cache-mib"), (float(m.group(1)) if m else None), calls


_SWEEP = [
    (name, model, card, rocm)
    for name, model in (("q4kxl", _QWEN4_Q4), ("iq3xxs", _QWEN4_IQ3), ("gemma4", _GEMMA4))
    for card in (12, 16, 24)
    for rocm in (False, True)
]


@pytest.mark.parametrize(
    "name, model, card, rocm",
    _SWEEP,
    ids = [f"{n}-v{c}-{'rocm' if r else 'cuda'}" for n, _m, c, r in _SWEEP],
)
def test_lowram_sweep_never_returns_the_flat_2048_problem(
    tmp_path, _moe_cache_host, monkeypatch, name, model, card, rocm
):
    # #23584 shipped a flat 2048 MiB; on cards with spare VRAM it cut decode from about 120 to 80 tok/s.
    # Over available RAM 13..30 GiB: a CUDA host at most 10% short of the routed experts keeps auto, and
    # a fixed cache is the 2048 MiB floor only where RAM left holds no larger one.
    floor, step = lc._MOE_CACHE_LOWRAM_FIXED_MIB, lc._MOE_CACHE_LOWRAM_STEP_MIB
    band = 100 * lc._MOE_CACHE_LOWRAM_AUTO_SHORT_FRAC
    seen = []
    for avail_gib in range(13, 31):
        value, short, calls = _sweep_launch(tmp_path, monkeypatch, model, card, avail_gib, rocm)
        seen.append((avail_gib, value, short))
        if short is not None and short <= band and not rocm:
            assert value == "auto", seen
        if value in (None, "auto"):
            continue
        assert int(value) >= floor and int(value) % step == 0, seen
        if not rocm:
            assert short is not None and short > band, seen
        for expert_bytes, host_short, holds, got in calls:
            if host_short is None:
                continue
            host0 = int(min(expert_bytes, max(0.0, float(host_short))))
            ceiling = (expert_bytes - host0) // MIB // step * step
            if got < ceiling:
                # The largest size: one more step would no longer fit RAM.
                assert not holds(min(expert_bytes, host0 + (got + step) * MIB)), (
                    avail_gib,
                    got,
                    seen,
                )
        if int(value) == floor:
            assert calls, seen
            for expert_bytes, host_short, holds, _got in calls:
                if host_short is None:
                    continue
                host0 = int(min(expert_bytes, max(0.0, float(host_short))))
                assert not holds(min(expert_bytes, host0 + (floor + step) * MIB)), (avail_gib, seen)


def test_23584_collapse_host_is_short_and_keeps_its_fixed_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # RX 9060 XT 16 GB, 15 GiB RAM, 13 GiB available, Qwen4-35B-A3B IQ3_XXS: RAM is 3.7% short of the
    # routed experts by the CUDA band's measure, yet auto paged there at 6-17 tok/s vs 37-53 for 2048
    # MiB. ROCm therefore takes no auto band: the host keeps its fixed cache.
    value, short, _calls = _sweep_launch(
        tmp_path, monkeypatch, _QWEN4_IQ3, 16, 13, True, total_gib = 15
    )
    assert short is not None and 0 < short <= 100 * lc._MOE_CACHE_LOWRAM_AUTO_SHORT_FRAC, short
    assert value == "2048", value


def test_cuda_sized_cache_leaves_room_for_a_named_prompt_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # Studio never shrinks a prompt cache the user named (--cache-ram, cache_ram, LLAMA_ARG_CACHE_RAM),
    # so the CUDA expert cache must fit beside all of it.
    plain = _sweep_launch(tmp_path, monkeypatch, _QWEN4_Q4, 24, 17, False)[0]
    named = _sweep_launch(
        tmp_path, monkeypatch, _QWEN4_Q4, 24, 17, False, extra_args = ["--cache-ram", "1024"]
    )[0]
    assert plain not in (None, "auto") and named not in (None, "auto"), (plain, named)
    assert int(named) <= int(plain) - 1024, (plain, named)


def test_cuda_auto_band_counts_a_named_prompt_cache(tmp_path, _moe_cache_host, monkeypatch):
    # A named prompt cache takes RAM nothing gives back: a host inside the 10% band without one falls
    # out of it with one, and keeps the fixed cache instead of auto.
    plain, plain_short, _calls = _sweep_launch(
        tmp_path, monkeypatch, _QWEN4_IQ3, 16, 13, False, total_gib = 15
    )
    named, named_short, _calls = _sweep_launch(
        tmp_path,
        monkeypatch,
        _QWEN4_IQ3,
        16,
        13,
        False,
        total_gib = 15,
        extra_args = ["--cache-ram", "1024"],
    )
    band = 100 * lc._MOE_CACHE_LOWRAM_AUTO_SHORT_FRAC
    assert plain == "auto" and plain_short is not None and plain_short <= band, (plain, plain_short)
    assert named not in (None, "auto") and named_short > band, (named, named_short)
