# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The expert cache on a memory-mapped (pageable) load, and the load-mode log that matches the argv."""

from __future__ import annotations

import inspect
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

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
    _spilled_arch,
    _spilled_qwen4,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402

GIB = 1024**3


def _refuse_pin(monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)


def _reuse_build(monkeypatch, reuse):
    monkeypatch.setattr(lc, "_llama_lib_reuses_pageable_moe_cache", lambda *a, **k: reuse)


def _info_lines(monkeypatch):
    """structlog, so caplog cannot see it."""
    lines = []
    monkeypatch.setattr(
        lc.logger, "info", lambda msg, *a, **kw: lines.append(msg % a if a else msg)
    )
    return lines


@pytest.mark.parametrize("keeps", [True, False], ids = ["pinned", "growth_refuses"])
def test_the_load_mode_none_line_is_logged_only_when_the_argv_carries_it(
    tmp_path, _moe_cache_host, monkeypatch, keeps
):
    # The fit's verdict used to be logged before the growth check, so a refused pin printed
    # "using --load-mode none" and then "keeping mmap" for a launch without --load-mode.
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: keeps)
    monkeypatch.setenv(lc._MOE_CACHE_MMAP_ENV, "off")
    lines = _info_lines(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    announced = [l for l in lines if "fits without paging, using --load-mode" in l]
    assert (_flag(cmd, "--load-mode") == "none") is keeps, cmd
    assert bool(announced) is keeps, lines


@pytest.mark.parametrize(
    "reuse, switch, cached",
    [
        (True, None, True),
        (False, None, False),
        (False, "on", True),
        (True, "off", False),
    ],
    ids = ["reuse_build", "older_build", "forced_on", "forced_off"],
)
@pytest.mark.parametrize("signal", ["hip_lib", "rocm_marker"])
def test_rocm_takes_the_mapped_expert_cache_only_on_a_prompt_reuse_build(
    tmp_path, _moe_cache_host, monkeypatch, signal, reuse, switch, cached
):
    # HIP never maps the experts for the batched copy: an older libllama re-uploads every
    # routed expert of every prompt micro-batch (R9700: 16K prompt 12.7 s vs 10.2 s without).
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, signal)
    _reuse_build(monkeypatch, reuse)
    if switch is not None:
        monkeypatch.setenv(lc._MOE_CACHE_PAGEABLE_ENV, switch)
    lines = _info_lines(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert placement._has_moe_cache(cmd) is cached, cmd
    if not cached and switch is None:
        assert any("re-uploads every expert" in l for l in lines), lines


def test_rocm_keeps_the_mapped_cache_off_switch(tmp_path, _moe_cache_host, monkeypatch):
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, "hip_lib")
    _reuse_build(monkeypatch, True)
    monkeypatch.setenv(lc._MOE_CACHE_MMAP_ENV, "off")
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert not placement._has_moe_cache(cmd), cmd


def _child_env(monkeypatch):
    """The env of the last placement._launch, which _spilled_qwen4 drops."""
    seen = {}
    real = placement._launch

    def launch(*a, **k):
        got = real(*a, **k)
        seen.update(got.get("env") or {})
        return got

    monkeypatch.setattr(placement, "_launch", launch)
    return seen


def _lists(monkeypatch, *gpus):
    """What llama-server --list-devices reports; None stands for a failed probe."""
    listed = None if gpus == (None,) else ["CPU", *gpus]
    monkeypatch.setattr(
        LlamaCppBackend, "_enumerated_gpu_devices", classmethod(lambda cls, *a, **k: listed)
    )


def _copy_fits(monkeypatch, fits):
    """Whether RAM holds llama.cpp's copy of the routed experts beside the planned peak."""
    monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", lambda self, *a, **k: fits)


@pytest.mark.parametrize("signal", ["hip_lib", "rocm_marker", "amd_host"])
@pytest.mark.parametrize("fits", [False, True], ids = ["no_room", "room"])
def test_rocm_mapped_cache_keeps_the_experts_copy_only_where_ram_holds_it(
    tmp_path, _moe_cache_host, monkeypatch, signal, fits
):
    # A 6900 XT could not register the read-only file mapping, so llama.cpp's materialize_mapped
    # copied every routed expert into RAM (20,928 MiB). The copy enables GPU lookups (2.3x decode on
    # an R9700), so it is skipped only when RAM cannot hold it, and priced when it is kept.
    monkeypatch.delenv(lc._MOE_CACHE_MATERIALIZE_ENV, raising = False)
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, signal)
    _reuse_build(monkeypatch, True)
    _lists(monkeypatch, "ROCm0")
    _copy_fits(monkeypatch, fits)
    env = _child_env(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd), cmd
    assert env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == (None if fits else "0"), env.get(
        lc._MOE_CACHE_MATERIALIZE_ENV
    )


@pytest.fixture
def _rocm_cache_env(_moe_cache_host, monkeypatch):
    for name in lc._MOE_CACHE_MAPPING_ENVS:
        monkeypatch.delenv(name, raising = False)
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, "hip_lib")
    _reuse_build(monkeypatch, True)
    _lists(monkeypatch, "ROCm0")
    return _child_env(monkeypatch)


@pytest.mark.parametrize("locked", [False, True], ids = ["mmap", "mlock"])
def test_a_kept_copy_is_priced_in_the_host_peak(tmp_path, _rocm_cache_env, monkeypatch, locked):
    monkeypatch.setattr(lc, "_argv_locks_pages", lambda cmd: locked)
    peaks = {}
    for fits in (False, True):
        _copy_fits(monkeypatch, fits)
        (tmp_path / str(fits)).mkdir()
        backend, _cmd = _spilled_qwen4(tmp_path / str(fits))
        peaks[fits] = backend._host_peak_estimate_bytes
    assert peaks[False] is not None
    added = peaks[True] - peaks[False]
    # _spilled_qwen4 scans 20 GiB of routed experts. Locked source pages can stay resident beside
    # the copy; unlocked ones are released per tensor, so the experts the mapped peak already
    # spills (33 GiB on a 24 GB card) are not paid twice.
    if locked:
        assert added == 20 * GIB, peaks
    else:
        assert 0 < added < 20 * GIB, peaks


def test_the_copy_does_not_charge_the_spilled_experts_twice(tmp_path, _rocm_cache_env, monkeypatch):
    # 50 GiB available when the copy is judged: the 31.7 GiB mapped peak plus all 20 GiB of experts
    # and the 2 GiB margin would not fit, but the copy replaces the spilled experts' mapped pages
    # (materialize_mapped releases each source tensor), so the copy is kept.
    backend, cmd = _spilled_qwen4(tmp_path, avail_mib = 50 * 1024)
    assert placement._has_moe_cache(cmd)
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert backend._host_peak_estimate_bytes + 2 * GIB <= 50 * GIB


def test_argv_locks_pages_reads_the_last_load_mode():
    locks = lc._argv_locks_pages
    assert not locks(["-m", "x.gguf"])
    assert locks(["--load-mode", "mmap+mlock"])
    assert locks(["-lm", "mlock"])
    assert locks(["--load-mode=mmap+mlock"])
    assert locks(["--mlock"])
    assert not locks(["--load-mode", "mmap+mlock", "--load-mode", "mmap"])
    assert not locks(["-m", "mlock.gguf"])


def test_the_copy_fits_beside_the_peak_with_llama_cpps_margin():
    fits = LlamaCppBackend()._rocm_expert_copy_fits
    # The peak carries the copy. 20 GiB of experts keep a 2 GiB margin: 62 of 64 GiB fits, 63 does not.
    assert fits(62 * GIB, 20 * GIB, 64 * 1024)
    assert not fits(63 * GIB, 20 * GIB, 64 * 1024)
    # 48 GiB of experts keep 1/16 of them (3 GiB).
    assert fits(97 * GIB, 48 * GIB, 100 * 1024)
    assert not fits(98 * GIB, 48 * GIB, 100 * 1024)
    assert not fits(1 * GIB, 0, 100 * 1024)
    assert not fits(1 * GIB, 1 * GIB, None)


@pytest.mark.parametrize(
    "base_peak_gib, materialize, device, copy_gib, child_materialize",
    [
        (50, "1", None, 20, "1"),
        (5, "0", None, 0, "0"),
        (5, "", None, 0, ""),
        (5, None, "0", 0, None),
        (5, "1", "0", 0, "1"),
        (None, None, None, None, "0"),
    ],
)
def test_rocm_peak_prices_the_copy_allowed_by_the_launch_env(
    tmp_path,
    _rocm_cache_env,
    monkeypatch,
    base_peak_gib,
    materialize,
    device,
    copy_gib,
    child_materialize,
):
    for name, value in (
        (lc._MOE_CACHE_MATERIALIZE_ENV, materialize),
        ("LLAMA_MOE_CACHE_DEVICE", device),
    ):
        if value is not None:
            monkeypatch.setenv(name, value)
    base = None if base_peak_gib is None else base_peak_gib * GIB
    monkeypatch.setattr(LlamaCppBackend, "_host_peak_bytes", lambda *a: base)
    # Page-locked: the whole copy is priced on top of the mapped peak.
    monkeypatch.setattr(lc, "_argv_locks_pages", lambda cmd: True)
    backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd)
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == child_materialize
    assert _rocm_cache_env.get("LLAMA_MOE_CACHE_DEVICE") == device
    assert backend._host_peak_estimate_bytes == (None if base is None else base + copy_gib * GIB)


@pytest.mark.parametrize("source", ["setting", "argv", "env"])
def test_a_named_prompt_cache_is_priced_before_keeping_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch, source
):
    peaks = []
    for mib in (0, 512):
        directory = tmp_path / str(mib)
        directory.mkdir()
        kwargs = {}
        if source == "setting":
            kwargs["cache_ram"] = mib
        elif source == "argv":
            kwargs["extra_args"] = ["--cache-ram", str(mib)]
        else:
            monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", str(mib))
        _rocm_cache_env.clear()
        backend, cmd = _spilled_qwen4(directory, **kwargs)
        assert placement._has_moe_cache(cmd)
        assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
        peaks.append(backend._host_peak_estimate_bytes)
    assert peaks[1] - peaks[0] == 512 * 1024**2


MIB = 1024**2


def _windows_hip(monkeypatch, refuses = True):
    monkeypatch.setattr(lc, "_rocm_copies_mapped_experts", lambda: refuses)


def _planned(tmp_path, name, **kwargs):
    directory = tmp_path / name
    directory.mkdir()
    backend, cmd = _spilled_qwen4(directory, **kwargs)
    return backend, cmd, _flag(cmd, "--cache-ram")


def _room_for_half_the_cache(tmp_path, monkeypatch, **kwargs):
    backend, _cmd, full = _planned(tmp_path, "ample", **kwargs)
    full_mib = int(full)
    return (backend._host_peak_estimate_bytes + 2 * GIB) // MIB - full_mib // 2, full_mib


def _copy_kept_within(backend, cmd, env, avail_mib):
    assert placement._has_moe_cache(cmd), cmd
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in env
    assert backend._host_peak_estimate_bytes + 2 * GIB <= avail_mib * MIB


@pytest.mark.parametrize("lock", [None, "setting", "extra_args", "no_reserve_strips_mlock"])
def test_the_prompt_cache_gives_way_to_the_rocm_copy(tmp_path, _rocm_cache_env, monkeypatch, lock):
    # v0.1.933 skipped the copy when the full prompt cache left no room for it (#22854).
    _windows_hip(monkeypatch)
    kwargs = {}
    if lock == "setting":
        import utils.model_memory_settings as memory_settings
        monkeypatch.setattr(
            memory_settings, "capture_model_memory_settings", lambda publish: (True, False)
        )
    elif lock == "extra_args":
        kwargs["extra_args"] = ["--mlock"]
    elif lock == "no_reserve_strips_mlock":
        # "No RAM reserve" strips the user's --mlock, so the launch prices the copy unlocked.
        import utils.model_memory_settings as memory_settings
        monkeypatch.setattr(
            memory_settings, "capture_model_memory_settings", lambda publish: (False, True)
        )
        kwargs["extra_args"] = ["--mlock"]
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch, **kwargs)
    _rocm_cache_env.clear()
    backend, cmd, lowered = _planned(tmp_path, "tight", avail_mib = avail_mib, **kwargs)
    assert lc._argv_locks_pages(cmd) is (lock in ("setting", "extra_args"))
    _copy_kept_within(backend, cmd, _rocm_cache_env, avail_mib)
    assert full_mib // 2 - 64 <= int(lowered) <= full_mib // 2, (full_mib, lowered)
    assert backend._sized_cache_ram_flags == ["--cache-ram", lowered]


@pytest.fixture
def _cuda_cache_env(_moe_cache_host, monkeypatch):
    for name in (*lc._MOE_CACHE_MAPPING_ENVS, lc._MOE_CACHE_COPY_RAM_ENV):
        monkeypatch.delenv(name, raising = False)
    _refuse_pin(monkeypatch)
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"cuda"}))
    )
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: (13, 0))
    _reuse_build(monkeypatch, True)
    # The pinned RAM decides what Windows maps, not the PC running the tests.
    _shares(monkeypatch)
    return _child_env(monkeypatch)


def _plans_on(monkeypatch, platform):
    """Fakes the platform for the launch alone: setting a backend up needs the real one (shutil.which)."""
    launch = placement._launch

    def on_platform(*a, **k):
        with monkeypatch.context() as launching:
            launching.setattr(lc.sys, "platform", platform)
            return launch(*a, **k)

    monkeypatch.setattr(placement, "_launch", on_platform)


def _shares(monkeypatch, *gib):
    """The shared GPU memory of each NVIDIA adapter in the Windows registry."""
    import utils.hardware.hardware as hw

    records = {luid: {"shared_memory_bytes": int(g * GIB)} for luid, g in enumerate(gib)}
    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", lambda *_a, **_k: records)


def test_cuda_lowers_the_prompt_cache_so_ram_holds_the_expert_copy(
    tmp_path, _cuda_cache_env, monkeypatch
):
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    _cuda_cache_env.clear()
    backend, cmd, lowered = _planned(tmp_path, "tight", avail_mib = avail_mib)
    _copy_kept_within(backend, cmd, _cuda_cache_env, avail_mib)
    assert full_mib // 2 - 64 <= int(lowered) <= full_mib // 2, (full_mib, lowered)


@pytest.mark.parametrize(
    ("platform", "total_gib", "shared", "copied"),
    [
        pytest.param("win32", 32, (), False, id = "half_of_32"),
        pytest.param("win32", 32, (8, 26), True, id = "windows_shares_more"),
        pytest.param("win32", 64, (), True, id = "48_of_64"),
        pytest.param(
            "linux",
            32,
            (),
            True,
            id = "linux",
            marks = pytest.mark.skipif(sys.platform == "win32", reason = "the plan reads os.uname"),
        ),
    ],
)
def test_cuda_copies_only_experts_windows_can_map(
    tmp_path, _cuda_cache_env, monkeypatch, platform, total_gib, shared, copied
):
    # RTX 5070 Laptop, 32 GB: llama.cpp copied 16640 MiB of experts for 42 s, could not map the copy
    # either ("out of memory") and used host lookups. Here 20 GiB, with room for half the cache.
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: total_gib * 1024)
    )
    _plans_on(monkeypatch, platform)
    _shares(monkeypatch, *shared)
    _cuda_cache_env.clear()
    _backend, cmd, cache = _planned(tmp_path, "tight", avail_mib = avail_mib)
    assert placement._has_moe_cache(cmd), cmd
    assert _cuda_cache_env.get(lc._MOE_CACHE_DEVICE_ENV) == (None if copied else "0")
    # Only a copy that gets mapped is worth prompt cache.
    assert (int(cache) <= full_mib // 2) is copied, (full_mib, cache)


@pytest.mark.parametrize(("avail_gib", "device"), [(41, "0"), (42, None)])
def test_cuda_keeps_the_plan_llama_cpp_loads_without_mmap(
    tmp_path, _cuda_cache_env, monkeypatch, avail_gib, device
):
    # llama.cpp reads files within 80% of the available RAM (here 33 GiB) into buffers of its own:
    # no copy to skip, and turning the device lookup off would bring the mmap load back.
    _plans_on(monkeypatch, "win32")
    _shares(monkeypatch, 16)
    _backend, cmd, _cache = _planned(tmp_path, "roomy", avail_mib = avail_gib * 1024)
    assert placement._has_moe_cache(cmd), cmd
    assert _cuda_cache_env.get(lc._MOE_CACHE_DEVICE_ENV) == device


@pytest.mark.parametrize(
    ("experts_mib", "total_mib", "shared_mib", "mapped"),
    [
        pytest.param(15_392, 32_470, 16_235, True, id = "rtx_5070_laptop_limit"),
        pytest.param(16_640, 32_470, 16_235, False, id = "rtx_5070_laptop_qwen4"),
        pytest.param(45_696, 65_330, 32_665, False, id = "64_gb_windows_10_nemochonk"),
        pytest.param(45_696, 65_330, 48_946, True, id = "64_gb_windows_11_nemochonk"),
        pytest.param(45_696, 65_330, None, True, id = "64_gb_no_number"),
        pytest.param(45_696, 49_000, None, False, id = "48_gb_no_number"),
        pytest.param(45_696, 130_560, None, True, id = "128_gb_no_number"),
    ],
)
def test_the_shared_gpu_memory_decides_which_copy_windows_maps(
    monkeypatch, experts_mib, total_mib, shared_mib, mapped
):
    monkeypatch.setattr(lc.sys, "platform", "win32")
    _shares(monkeypatch, *([] if shared_mib is None else [shared_mib / 1024]))
    assert lc._cuda_maps_expert_copy(experts_mib * MIB, total_mib) is mapped


@pytest.mark.parametrize(("shared", "cached"), [(16, False), (26, True)])
def test_a_refused_band_load_gets_the_cache_only_where_windows_maps_the_copy(
    tmp_path, _cuda_cache_env, monkeypatch, shared, cached
):
    # The cache on host lookups was never measured against this load's plan without it.
    fit, cap = LlamaCppBackend._fit_derived_load_mode, 30 * GIB
    monkeypatch.setattr(
        LlamaCppBackend,
        "_fit_derived_load_mode",
        lambda self, **kw: None if kw.get("host_only_bytes", 0) > cap else fit(self, **kw),
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, kw, growth, *, announce = True: kw.get("host_only_bytes", 0)
        + int(kw.get("_avail_host_expert_extra", 0) or 0)
        + growth
        <= cap,
    )
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: None)
    _plans_on(monkeypatch, "win32")
    _shares(monkeypatch, shared)
    _backend, cmd = _spilled_arch(tmp_path, "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8)
    assert placement._has_moe_cache(cmd) is cached, cmd
    assert (_flag(cmd, "--load-mode") == "none") is not cached, cmd
    assert lc._MOE_CACHE_DEVICE_ENV not in _cuda_cache_env


@pytest.mark.parametrize("switch", [None, "off"])
def test_cuda_skips_the_copy_when_no_prompt_cache_makes_room(
    tmp_path, _cuda_cache_env, monkeypatch, switch
):
    if switch:
        monkeypatch.setenv(lc._MOE_CACHE_COPY_RAM_ENV, switch)
    else:
        monkeypatch.setattr(LlamaCppBackend, "_rocm_copy_cache_cap", lambda self, *a, **k: None)
        _copy_fits(monkeypatch, False)
    _backend, cmd, kept = _planned(tmp_path, "short")
    assert placement._has_moe_cache(cmd) and int(kept) > 0, cmd
    assert _cuda_cache_env.get(lc._MOE_CACHE_DEVICE_ENV) == (None if switch else "0")
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _cuda_cache_env


@pytest.mark.parametrize("fits", [False, True])
def test_cuda_drops_the_cache_when_an_older_build_would_reupload_the_experts(
    tmp_path, _cuda_cache_env, monkeypatch, fits
):
    _reuse_build(monkeypatch, False)
    _copy_fits(monkeypatch, fits)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd) is fits, cmd
    assert not set(lc._MOE_CACHE_MAPPING_ENVS) & set(_cuda_cache_env)


@pytest.mark.parametrize(
    ("windows", "total_gib", "user", "expected"),
    [
        (True, 16, None, None),
        (True, 128, None, "0"),
        (True, 128, "1", "1"),
        (False, 128, None, None),
    ],
)
def test_windows_cuda_drops_the_pin_only_where_it_would_fill_the_ram(
    tmp_path, _cuda_cache_env, monkeypatch, windows, total_gib, user, expected
):
    # RTX 5090, Windows, b13559: LLAMA_MOE_CACHE_DEVICE=0 alone still pinned every mapped expert.
    if user:
        monkeypatch.setenv(lc._CUDA_REGISTER_HOST_ENV, user)
    else:
        monkeypatch.delenv(lc._CUDA_REGISTER_HOST_ENV, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_host_memory_capacity_mib", staticmethod(lambda: total_gib * 1024)
    )
    monkeypatch.setattr(LlamaCppBackend, "_rocm_copy_cache_cap", lambda self, *a, **k: None)
    monkeypatch.setattr(lc, "_cuda_pins_mapped_experts", lambda: windows)
    _planned(tmp_path, "pin", avail_mib = 30 * 1024)
    assert _cuda_cache_env.get(lc._MOE_CACHE_DEVICE_ENV) == "0"
    assert _cuda_cache_env.get(lc._CUDA_REGISTER_HOST_ENV) == expected


@pytest.mark.parametrize(
    ("experts", "total", "avail", "pinned"),
    [(20, 32, 23, 12), (20, 64, 23, 19), (20, 128, 60, 20), (20, 32, 3, 0), (20, None, 23, 19)],
)
def test_the_pin_estimate_follows_llama_cpps_budget(experts, total, avail, pinned):
    total_mib = None if total is None else total * 1024
    assert lc._cuda_expert_pin_bytes(experts * GIB, total_mib, avail * 1024) == pinned * GIB


def test_cuda_with_room_for_the_copy_keeps_its_plan(tmp_path, _cuda_cache_env, monkeypatch):
    _backend, _cmd, on = _planned(tmp_path, "on")
    assert not set(lc._MOE_CACHE_MAPPING_ENVS) & set(_cuda_cache_env)
    monkeypatch.setenv(lc._MOE_CACHE_COPY_RAM_ENV, "off")
    _backend, _cmd, off = _planned(tmp_path, "off")
    assert on == off


@pytest.mark.parametrize("name", lc._MOE_CACHE_MAPPING_ENVS)
def test_cuda_keeps_the_users_own_copy_setting(tmp_path, _cuda_cache_env, monkeypatch, name):
    monkeypatch.setenv(name, "1")
    _reuse_build(monkeypatch, False)
    _copy_fits(monkeypatch, False)
    _backend, cmd, _cache = _planned(tmp_path, "user")
    assert placement._has_moe_cache(cmd), cmd
    assert {
        k: _cuda_cache_env.get(k) for k in lc._MOE_CACHE_MAPPING_ENVS if k in _cuda_cache_env
    } == {name: "1"}


def test_an_architecture_that_holds_more_server_ram_gets_a_smaller_prompt_cache(
    tmp_path, _cuda_cache_env, monkeypatch
):
    avail_mib, _full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    backend, _cmd, before = _planned(tmp_path, "before", avail_mib = avail_mib)
    monkeypatch.setitem(lc._MOE_CACHE_COPY_SERVER_EXTRA_MIB, backend._architecture or "", 256)
    _backend, _cmd, after = _planned(tmp_path, "after", avail_mib = avail_mib)
    assert int(before) - int(after) == 256


@pytest.mark.parametrize("extra_args", [None, ["--cache-ram", "1024"]])
def test_the_extra_server_ram_never_costs_a_load_its_expert_copy(
    tmp_path, _cuda_cache_env, monkeypatch, extra_args
):
    avail_mib, _full_mib = _room_for_half_the_cache(tmp_path, monkeypatch, extra_args = extra_args)
    backend, _cmd, before = _planned(
        tmp_path, "before", avail_mib = avail_mib + 640, extra_args = extra_args
    )
    monkeypatch.setitem(lc._MOE_CACHE_COPY_SERVER_EXTRA_MIB, backend._architecture or "", 64 * 1024)
    _cuda_cache_env.clear()
    _backend, _cmd, after = _planned(
        tmp_path, "after", avail_mib = avail_mib + 640, extra_args = extra_args
    )
    assert lc._MOE_CACHE_DEVICE_ENV not in _cuda_cache_env
    assert int(after) == (int(before) if extra_args else lc._MOE_CACHE_COPY_MIN_CACHE_RAM_MIB)


@pytest.mark.parametrize(("shared", "device"), [(16, "0"), (26, None)])
def test_the_extra_server_ram_never_brings_back_a_copy_windows_cannot_map(
    tmp_path, _cuda_cache_env, monkeypatch, shared, device
):
    # Without the extra RAM the copy fits beside this small prompt cache, so RAM allows it again.
    named = {"extra_args": ["--cache-ram", "1024"]}
    avail_mib, _full_mib = _room_for_half_the_cache(tmp_path, monkeypatch, **named)
    backend, _cmd, _cache = _planned(tmp_path, "before", avail_mib = avail_mib + 640, **named)
    monkeypatch.setitem(lc._MOE_CACHE_COPY_SERVER_EXTRA_MIB, backend._architecture or "", 64 * 1024)
    _plans_on(monkeypatch, "win32")
    _shares(monkeypatch, shared)
    _cuda_cache_env.clear()
    _backend, cmd, cache = _planned(tmp_path, "named", avail_mib = avail_mib + 640, **named)
    assert placement._has_moe_cache(cmd) and cache == "1024", cmd
    assert _cuda_cache_env.get(lc._MOE_CACHE_DEVICE_ENV) == device


def test_cuda_keeps_room_for_one_saved_chat_or_skips_the_copy(monkeypatch):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    floor = lc._MOE_CACHE_COPY_MIN_CACHE_RAM_MIB
    room = {"mib": floor}
    monkeypatch.setattr(LlamaCppBackend, "_llama_server_growth_bytes", staticmethod(lambda b, s: b))
    monkeypatch.setattr(LlamaCppBackend, "_rocm_copy_peak_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_rocm_expert_copy_fits",
        staticmethod(lambda peak, experts, avail, commit, growth: growth <= room["mib"] * MIB),
    )
    cap = lambda **kwargs: backend._rocm_copy_cache_cap(  # noqa: E731
        {}, 8192, 0, GIB, locked = False, avail_mib = 1, **kwargs
    )
    assert cap(min_mib = floor) == floor
    room["mib"] = floor - 1
    assert cap(min_mib = floor) is None
    assert cap() == floor - 1


@pytest.mark.parametrize(
    ("arch", "rocm", "backends", "expected"),
    [
        ("qwen4", False, {"cuda"}, True),
        ("nemochonk", False, {"cuda"}, True),
        ("qwen4", True, {"cuda"}, False),
        ("qwen4", False, {"vulkan"}, False),
        ("gemma4", False, {"cuda"}, False),
        ("inkling2", False, {"cuda"}, False),
        ("inkling2_loop", False, {"cuda"}, False),
    ],
)
def test_only_cuda_models_with_device_lookups_are_priced_for_the_copy(
    monkeypatch, arch, rocm, backends, expected
):
    monkeypatch.delenv(lc._MOE_CACHE_COPY_RAM_ENV, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset(backends))
    )
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = arch
    assert backend._cuda_copies_mapped_experts("llama-server", rocm) is expected


def test_linux_keeps_the_planned_prompt_cache(tmp_path, _rocm_cache_env, monkeypatch):
    _windows_hip(monkeypatch, refuses = False)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    _rocm_cache_env.clear()
    _backend, cmd, kept = _planned(tmp_path, "tight", avail_mib = avail_mib)
    assert int(kept) == full_mib
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"


def test_the_copy_and_its_prompt_cache_share_one_ram_reading(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, _full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    reads = iter(range(avail_mib, 0, -1))
    _rocm_cache_env.clear()
    backend, cmd, _lowered = _planned(tmp_path, "drift", avail_mib = lambda: next(reads))
    _copy_kept_within(backend, cmd, _rocm_cache_env, avail_mib)


def test_an_unread_ram_budget_keeps_the_planned_prompt_cache(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    real = LlamaCppBackend._host_ram_budget_mib
    launch_reads = []

    def budget(self):
        if self._moe_cache_flags:
            launch_reads.append(None)
            if len(launch_reads) == 1:
                return None
        return real(self)

    monkeypatch.setattr(LlamaCppBackend, "_host_ram_budget_mib", budget)
    _rocm_cache_env.clear()
    _backend, cmd, kept = _planned(tmp_path, "unread", avail_mib = avail_mib)
    assert int(kept) == full_mib
    assert placement._has_moe_cache(cmd)
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"


def test_dropping_the_expert_cache_gives_the_prompt_cache_back(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    backend, cmd, lowered = _planned(tmp_path, "tight", avail_mib = avail_mib)
    assert int(lowered) < full_mib
    flags_before = list(backend._sized_cache_ram_flags)
    retry = backend._drop_moe_cache(cmd, "retry")
    assert not placement._has_moe_cache(retry)
    assert _flag(retry, "--cache-ram") == str(full_mib)
    assert backend._sized_cache_ram_flags == flags_before
    assert _flag(cmd, "--cache-ram") == lowered


def _crash_once_on_the_cache(monkeypatch):
    spawned = []
    crash = "llama_init_from_model: MoE cache is too small to hold the experts of one token"

    def launch(
        backend,
        gguf,
        model_identifier = "test",
        **load_kwargs,
    ):
        def fake_popen(cmd, **kwargs):
            if not cmd or str(cmd[0]) != "/fake/llama-server":
                return placement._REAL_POPEN(cmd, **kwargs)
            spawned.append(list(cmd))
            crashed = len(spawned) == 1
            return type(
                "Process",
                (),
                {
                    "pid": 100 + len(spawned),
                    "stdout": iter([crash + "\n"]) if crashed else iter(()),
                    "returncode": 1 if crashed else None,
                    "poll": lambda self: 1 if crashed else None,
                    "terminate": lambda self: None,
                    "wait": lambda self, timeout = None: 1 if crashed else 0,
                    "kill": lambda self: None,
                },
            )()

        def health(timeout, **_kw):
            if len(spawned) == 1:
                backend._stdout_lines = [crash]
                return False
            return True

        backend._wait_for_health = health
        with patch.object(subprocess, "Popen", side_effect = fake_popen):
            assert backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf), model_identifier = model_identifier, **load_kwargs
                )
            )
        return {"cmd": spawned[-1]}

    monkeypatch.setattr(placement, "_launch", launch)
    return spawned


def test_a_retry_without_the_expert_cache_runs_the_planned_prompt_cache(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    spawned = _crash_once_on_the_cache(monkeypatch)
    backend, _cmd, _final = _planned(tmp_path, "retry", avail_mib = avail_mib)
    assert len(spawned) == 2, spawned
    first, retry = spawned
    assert placement._has_moe_cache(first) and int(_flag(first, "--cache-ram")) < full_mib
    assert not placement._has_moe_cache(retry)
    assert _flag(retry, "--cache-ram") == str(full_mib)
    assert backend._sized_cache_ram_flags == ["--cache-ram", str(full_mib)]


def _crash_spawns(monkeypatch, outcomes):
    spawned = []

    def outcome():
        n = len(spawned) - 1
        return outcomes[n] if n < len(outcomes) else None

    def launch(
        backend,
        gguf,
        model_identifier = "test",
        **load_kwargs,
    ):
        def fake_popen(cmd, **kwargs):
            if not cmd or str(cmd[0]) != "/fake/llama-server":
                return placement._REAL_POPEN(cmd, **kwargs)
            env = kwargs.get("env") or {}
            spawned.append((list(cmd), env.get(lc._MOE_CACHE_MATERIALIZE_ENV)))
            end = outcome()
            rc = None if end is None else end[0]
            return type(
                "Process",
                (),
                {
                    "pid": 100 + len(spawned),
                    "stdout": iter(()) if end is None else iter([end[1] + "\n"]),
                    "returncode": rc,
                    "poll": lambda self: rc,
                    "terminate": lambda self: None,
                    "wait": lambda self, timeout = None: 0 if rc is None else rc,
                    "kill": lambda self: None,
                },
            )()

        def health(timeout, **_kw):
            end = outcome()
            if end is None:
                return True
            backend._stdout_lines = [end[1]]
            return False

        backend._wait_for_health = health
        with patch.object(subprocess, "Popen", side_effect = fake_popen):
            assert backend.load_model(
                GgufLoadIntent(
                    gguf_path = str(gguf), model_identifier = model_identifier, **load_kwargs
                )
            )
        return {"cmd": spawned[-1][0]}

    monkeypatch.setattr(placement, "_launch", launch)
    return spawned


def test_the_22854_retry_chain_runs_the_planned_prompt_cache(
    tmp_path, _rocm_cache_env, monkeypatch
):
    # #22854's log: a warm-up abort, a --flash-attn off retry that also aborts, then no speculative decoding.
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    abort = (-6, "GGML_ASSERT(n_ubatch > n_keep_tail) failed")
    spawned = _crash_spawns(monkeypatch, [abort, abort])
    # The fake GGUF has no MTP head: mark the launch as an MTP one once it has run.
    monkeypatch.setattr(lc, "_extra_args_requests_mtp", lambda *a, **k: bool(spawned))
    _rocm_cache_env.clear()
    backend, _cmd, _final = _planned(tmp_path, "chain", avail_mib = avail_mib)
    assert len(spawned) == 3, [c for c, _ in spawned]
    (first, first_env), (no_flash, no_flash_env), (no_spec, no_spec_env) = spawned
    assert placement._has_moe_cache(first) and int(_flag(first, "--cache-ram")) < full_mib
    assert first_env is None
    assert _flag(no_flash, "--flash-attn") == "off"
    for retry, env_value in ((no_flash, no_flash_env), (no_spec, no_spec_env)):
        assert not placement._has_moe_cache(retry), retry
        assert _flag(retry, "--cache-ram") == str(full_mib), retry
        assert env_value is None
    assert backend._sized_cache_ram_flags == ["--cache-ram", str(full_mib)]


_LAUNCH_PRIVATE_MIB, _LAUNCH_GPU_MIB = 3 * 1024, 15 * 1024


def _stub_windows_commit(
    monkeypatch,
    commit_mib,
    launch_priced = True,
):
    priced_argv = []

    def launch_commit(self, cmd, *a, **k):
        priced_argv.append(list(cmd))
        return (_LAUNCH_PRIVATE_MIB * MIB, _LAUNCH_GPU_MIB * MIB) if launch_priced else None

    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: commit_mib)
    monkeypatch.setattr(lc, "_windows_pagefile_state", lambda: None)
    monkeypatch.setattr(LlamaCppBackend, "_windows_launch_commit_bytes", launch_commit)
    return priced_argv


def _copy_commit_need(tmp_path, monkeypatch):
    seen = []
    real = LlamaCppBackend._rocm_expert_copy_fits

    def spy(
        self,
        peak,
        expert,
        avail,
        commit = None,
        growth = 0,
    ):
        seen.append((expert, growth))
        return real(self, peak, expert, avail, commit, growth)

    monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", spy)
    _planned(tmp_path, "commit_ample")
    monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", real)
    return seen[0]


@pytest.mark.parametrize(
    "room", ["ample", "half_the_cache", "none", "no_launch_room", "launch_unpriced"]
)
def test_windows_commit_bounds_the_rocm_copy(tmp_path, _rocm_cache_env, monkeypatch, room):
    _windows_hip(monkeypatch)
    expert, growth = _copy_commit_need(tmp_path, monkeypatch)
    launch_mib = _LAUNCH_PRIVATE_MIB + _LAUNCH_GPU_MIB
    full_mib = (growth - lc._LLAMA_SERVER_HOST_MIB * MIB) // MIB
    margin = max(lc._MOE_CACHE_MATERIALIZE_MIN_MARGIN, expert // 16)
    need_mib = (expert + growth + margin) // MIB + 1
    commit_mib = {
        "ample": launch_mib + need_mib,
        "half_the_cache": launch_mib + need_mib - full_mib // 2,
        "none": launch_mib + (expert + margin) // MIB - 1,
        "no_launch_room": need_mib,
        "launch_unpriced": need_mib,
    }[room]
    priced_argv = _stub_windows_commit(monkeypatch, commit_mib, room != "launch_unpriced")
    _rocm_cache_env.clear()
    backend, cmd, size = _planned(tmp_path, "commit")
    assert priced_argv and all(placement._has_moe_cache(argv) for argv in priced_argv)
    if room in ("none", "no_launch_room"):
        assert int(size) == full_mib
        assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"
        return
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert placement._has_moe_cache(cmd)
    if room in ("ample", "launch_unpriced"):
        assert int(size) == full_mib
    else:
        assert full_mib // 2 - 64 <= int(size) <= full_mib // 2 + 1, (full_mib, size)
        cache_growth = int(size) * MIB + lc._LLAMA_SERVER_HOST_MIB * MIB
        assert launch_mib * MIB + expert + cache_growth + margin <= commit_mib * MIB


def test_the_commit_budget_reserves_the_launch_and_its_checkpoints(monkeypatch):
    _stub_windows_commit(monkeypatch, 64 * 1024)
    monkeypatch.setattr(LlamaCppBackend, "_other_sized_cache_mib", lambda self: 1024)
    monkeypatch.setattr(LlamaCppBackend, "_auto_load_mode_unmapped", lambda self, *a, **k: False)
    budget = LlamaCppBackend()._host_commit_budget_mib
    launch = _LAUNCH_PRIVATE_MIB + _LAUNCH_GPU_MIB
    assert budget(["-m", "x"], {}, [(0, 1)], None) == 64 * 1024 - 1024 - launch
    assert budget(["-m", "x"], {}, [(0, 1)], None, checkpoint_bytes = 6 * GIB) == (
        64 * 1024 - 1024 - launch - 6 * 1024
    )
    assert budget(
        ["-m", "x"], {}, [(0, 1)], None, checkpoint_bytes = 6 * GIB, draft_bytes = 3 * GIB
    ) == (64 * 1024 - 1024 - launch - 9 * 1024)


def test_a_cpu_drafter_reserves_its_private_kv_and_compute(monkeypatch):
    backend = LlamaCppBackend()
    monkeypatch.setattr(LlamaCppBackend, "_get_gguf_size_bytes", lambda self, p: 2 * GIB)
    assert backend._cpu_draft_private_bytes(5 * GIB, "draft.gguf") == 3 * GIB
    assert backend._cpu_draft_private_bytes(5 * GIB, None) == 0
    assert backend._cpu_draft_private_bytes(None, "draft.gguf") == 0
    src = inspect.getsource(LlamaCppBackend.load_model)
    assert "draft_bytes = _rocm_copy_draft" in src
    assert (
        "_sidecar_fit_reserve_mib or 0" in src[src.index("draft_bytes = _rocm_copy_draft") :][:300]
    )
    assert '_cache_fit.get("mmproj_pinned_bytes")' in src


def test_an_unread_commit_leaves_the_copy_to_ram(tmp_path, _rocm_cache_env, monkeypatch):
    _windows_hip(monkeypatch)
    _stub_windows_commit(monkeypatch, None)
    _backend, cmd, size = _planned(tmp_path, "unread")
    assert placement._has_moe_cache(cmd)
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env


def test_another_servers_prompt_cache_is_reserved_from_the_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    backend, _cmd, full = _planned(tmp_path, "ample")
    avail_mib = (backend._host_peak_estimate_bytes + 2 * GIB) // MIB + 1
    reserved_mib = 4096
    monkeypatch.setattr(LlamaCppBackend, "_other_sized_cache_mib", lambda self: reserved_mib)
    _rocm_cache_env.clear()
    backend, cmd, lowered = _planned(tmp_path, "reserved", avail_mib = avail_mib)
    _copy_kept_within(backend, cmd, _rocm_cache_env, avail_mib - reserved_mib)
    assert int(lowered) < int(full)


def test_a_tensor_spill_plan_keeps_the_planned_prompt_cache(tmp_path, _rocm_cache_env, monkeypatch):
    from core.inference.offload_planner import Plan

    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    spill = Plan(spilled_blocks = (0,), ot_patterns = ("blk.0.ffn_.*",))
    monkeypatch.setattr(LlamaCppBackend, "_planned_tensor_spill", lambda *a, **k: spill)
    monkeypatch.setenv(lc._MOE_CACHE_ENV, "on")
    _rocm_cache_env.clear()
    _backend, cmd, kept = _planned(tmp_path, "spill", avail_mib = avail_mib)
    assert "-ot" in cmd
    assert not placement._has_moe_cache(cmd)
    assert int(kept) == full_mib


def test_a_named_prompt_cache_is_not_lowered_for_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    _rocm_cache_env.clear()
    _backend, _cmd, named = _planned(tmp_path, "named", avail_mib = avail_mib, cache_ram = full_mib)
    assert int(named) == full_mib
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"


def test_the_planned_prompt_cache_stays_when_no_size_makes_room_for_the_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    # 512 MiB short of the copy with no prompt cache at all.
    avail_mib -= full_mib - full_mib // 2 + 512
    _rocm_cache_env.clear()
    _backend, cmd, kept = _planned(tmp_path, "short", avail_mib = avail_mib)
    assert int(kept) == full_mib
    assert placement._has_moe_cache(cmd)
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"


@pytest.mark.parametrize(
    "name, value, lowered",
    [
        (lc._MOE_CACHE_MATERIALIZE_ENV, "0", False),
        (lc._MOE_CACHE_MATERIALIZE_ENV, "1", False),
        ("LLAMA_MOE_CACHE_DEVICE", "0", False),
        # Forcing the device lookup still needs the copy.
        ("LLAMA_MOE_CACHE_DEVICE", "1", True),
    ],
)
def test_a_user_copy_switch_decides_whether_the_prompt_cache_gives_way(
    tmp_path, _rocm_cache_env, monkeypatch, name, value, lowered
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    monkeypatch.setenv(name, value)
    _rocm_cache_env.clear()
    _backend, _cmd, kept = _planned(tmp_path, "user", avail_mib = avail_mib)
    assert (int(kept) < full_mib) is lowered
    assert _rocm_cache_env.get(name) == value


@pytest.mark.parametrize("mlock_extra", [False, True], ids = ["no_extras", "mlock_extra"])
@pytest.mark.parametrize(
    "keep_resident, no_reserve",
    [(False, False), (True, False), (False, True), (True, True)],
    ids = ["defaults", "keep_resident", "no_reserve", "both"],
)
def test_a_lowered_prompt_cache_always_launches_the_copy(
    tmp_path, _rocm_cache_env, monkeypatch, keep_resident, no_reserve, mlock_extra
):
    import utils.model_memory_settings as memory_settings

    _windows_hip(monkeypatch)
    monkeypatch.setattr(
        memory_settings,
        "capture_model_memory_settings",
        lambda publish: (keep_resident, no_reserve),
    )
    kwargs = {"extra_args": ["--mlock"]} if mlock_extra else {}
    half_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch, **kwargs)
    lowered_cells = 0
    ram_steps = (half_mib - full_mib // 4, half_mib, half_mib + full_mib // 4)
    for step, avail_mib in enumerate(ram_steps):
        _rocm_cache_env.clear()
        backend, cmd, size = _planned(tmp_path, f"ram{step}", avail_mib = avail_mib, **kwargs)
        if int(size) < full_mib:
            lowered_cells += 1
            _copy_kept_within(backend, cmd, _rocm_cache_env, avail_mib)
    assert lowered_cells, (full_mib, half_mib)


def test_tensor_spill_omits_the_cache_and_its_copy_from_the_peak(
    tmp_path, _rocm_cache_env, monkeypatch
):
    from core.inference.offload_planner import Plan

    spill = Plan(spilled_blocks = (0,), ot_patterns = ("blk.0.ffn_.*",))
    monkeypatch.setattr(LlamaCppBackend, "_planned_tensor_spill", lambda *a, **k: spill)
    monkeypatch.setenv(lc._MOE_CACHE_ENV, "on")
    monkeypatch.setattr(LlamaCppBackend, "_host_peak_bytes", lambda *a: 5 * GIB)
    backend, cmd = _spilled_qwen4(tmp_path)
    assert "-ot" in cmd
    assert not placement._has_moe_cache(cmd)
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert backend._host_peak_estimate_bytes == 5 * GIB


@pytest.mark.parametrize(
    "planner_rocm, gpus, expected",
    [
        (True, ("ROCm0",), lc._MOE_CACHE_MATERIALIZE_ENV),
        (True, ("CUDA0",), None),
        (True, ("CUDA0", "ROCm0"), None),
        (True, (None,), None),
        (False, ("CUDA0",), lc._MOE_CACHE_DEVICE_ENV),
    ],
    ids = ["rocm", "cuda_misread", "mixed", "probe_failed", "cuda"],
)
def test_a_launch_without_room_skips_the_copy_unless_its_backend_is_misread(
    tmp_path, _moe_cache_host, monkeypatch, planner_rocm, gpus, expected
):
    for name in lc._MOE_CACHE_MAPPING_ENVS:
        monkeypatch.delenv(name, raising = False)
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, "cuda_lib")
    _reuse_build(monkeypatch, True)
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: (13, 1))
    monkeypatch.setattr(
        LlamaCppBackend, "_llama_server_runs_on_rocm", staticmethod(lambda *a: planner_rocm)
    )
    _lists(monkeypatch, *gpus)
    _copy_fits(monkeypatch, False)
    env = _child_env(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd), cmd
    sent = {k: env[k] for k in lc._MOE_CACHE_MAPPING_ENVS if k in env}
    assert sent == ({expected: "0"} if expected else {})


@pytest.mark.parametrize("case", ["user_value", "rocm_pinned", "user_cache"])
def test_the_experts_copy_is_left_alone_outside_studios_rocm_mapped_cache(
    tmp_path, _moe_cache_host, monkeypatch, case
):
    monkeypatch.delenv(lc._MOE_CACHE_MATERIALIZE_ENV, raising = False)
    _reuse_build(monkeypatch, True)
    _rocm_without_torch(monkeypatch, "hip_lib")
    _lists(monkeypatch, "ROCm0")
    _copy_fits(monkeypatch, False)
    extra = {}
    if case == "user_value":
        monkeypatch.setenv(lc._MOE_CACHE_MATERIALIZE_ENV, "1")
    if case == "rocm_pinned":
        monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: True)
    else:
        _refuse_pin(monkeypatch)
    if case == "user_cache":
        extra = {"extra_args": ["--moe-cache-mib", "4096"]}
    env = _child_env(monkeypatch)
    _backend, cmd = _spilled_qwen4(tmp_path, **extra)
    assert placement._has_moe_cache(cmd) or _flag(cmd, "--moe-cache-mib"), cmd
    expected = "1" if case == "user_value" else None
    assert env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == expected, case


def test_the_pageable_guard_truth_table():
    guard = lc._skip_mapped_experts_copy
    cache = ["llama-server", "--moe-cache-mib", "auto"]
    copy, lookup = lc._MOE_CACHE_MATERIALIZE_ENV, lc._MOE_CACHE_DEVICE_ENV
    for name in (copy, lookup):
        env = {}
        assert guard(cache, env, name) and env == {name: "0"}
        env = {}
        assert guard(["x", "--moe-cache-mib=auto"], env, name)
        assert env == {name: "0"}
    for args, name, env in (
        (cache, None, {}),
        (["llama-server"], copy, {}),
        (cache, copy, {copy: "1"}),
        (cache, lookup, {copy: "1"}),
        (cache, lookup, {lookup: "1"}),
        (cache, copy, {copy: ""}),
        (cache, lookup, {lookup: ""}),
    ):
        before = dict(env)
        assert not guard(args, env, name)
        assert env == before


@pytest.mark.parametrize("reuse", [True, False], ids = ["reuse_build", "older_build"])
@pytest.mark.parametrize(
    "cause", ["mapped", "toolkit_12_4", "device_lookup_off", "materialize_off"]
)
def test_cuda_pageable_mapped_experts_need_the_prompt_reuse_build(
    tmp_path, _moe_cache_host, monkeypatch, cause, reuse
):
    _refuse_pin(monkeypatch)
    _reuse_build(monkeypatch, reuse)
    toolkit = (12, 4) if cause == "toolkit_12_4" else (13, 1)
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: toolkit)
    if cause == "device_lookup_off":
        monkeypatch.setenv("LLAMA_MOE_CACHE_DEVICE", "0")
    if cause == "materialize_off":
        monkeypatch.setenv("LLAMA_MOE_CACHE_MATERIALIZE", "0")
    _backend, cmd = _spilled_qwen4(tmp_path)
    # Mapped experts llama.cpp can map keep the cache on any build, as measured.
    assert placement._has_moe_cache(cmd) is (cause == "mapped" or reuse), cmd


def test_the_cuda_pageable_truth_table(monkeypatch):
    pageable = LlamaCppBackend._cuda_mapped_experts_stay_pageable
    for name in lc._MOE_CACHE_MAPPING_ENVS:
        monkeypatch.delenv(name, raising = False)
    toolkit = [None]
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a, **k: toolkit[0])
    # llama.cpp copies the mapped experts into host memory when they plus max(2 GiB, 1/16) fit.
    assert not pageable("/x", 14 * GIB, 17 * GIB)
    assert pageable("/x", 14 * GIB, 15 * GIB)
    assert pageable("/x", 48 * GIB, 50 * GIB)  # 1/16 of 48 GiB is 3 GiB
    assert not pageable("/x", 48 * GIB, 52 * GIB)
    assert not pageable("/x", 14 * GIB, None)
    assert not pageable("/x", 0, 1 * GIB)
    for found, expected in (((12, 4), True), ((12, 8), False), ((13, 3), False), (None, False)):
        toolkit[0] = found
        assert pageable("/x", 14 * GIB, 64 * GIB) is expected, found
    toolkit[0] = None
    assert pageable("/x", 14 * GIB, 64 * GIB, {"LLAMA_MOE_CACHE_DEVICE": "0"})
    assert pageable("/x", 14 * GIB, 64 * GIB, {"LLAMA_MOE_CACHE_MATERIALIZE": "0"})
    assert not pageable("/x", 14 * GIB, 64 * GIB, {"LLAMA_MOE_CACHE_DEVICE": "1"})


def test_vulkan_keeps_its_mapped_cache_plan(monkeypatch):
    # Vulkan has no batched device copy, so the reuse change never runs there: the gate leaves it.
    monkeypatch.setenv(lc._MOE_CACHE_PAGEABLE_ENV, "off")
    backend = LlamaCppBackend()
    assert backend._moe_cache_pageable_admits(
        "/x", rocm = False, is_vulkan_backend = True, host_expert_bytes = 20 * GIB, growth_bytes = 0
    )
    # A known non-CUDA build (SYCL here) keeps its plan too.
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"sycl"}))
    )
    monkeypatch.setattr(LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 1024))
    assert backend._moe_cache_pageable_admits(
        "/x", rocm = False, is_vulkan_backend = False, host_expert_bytes = 20 * GIB, growth_bytes = 0
    )
    # The same RAM on a CUDA build leaves the experts pageable: off by the switch.
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"cuda"}))
    )
    assert not backend._moe_cache_pageable_admits(
        "/x", rocm = False, is_vulkan_backend = False, host_expert_bytes = 20 * GIB, growth_bytes = 0
    )


def _lib_dir(tmp_path, payload):
    server = tmp_path / "llama-server"
    server.write_bytes(b"\x7fELF server")
    (tmp_path / "libllama.so.1.1.1").write_bytes(b"\x00junk" + payload + b"junk")
    return str(server)


def test_the_prompt_reuse_probe_reads_libllama(tmp_path, monkeypatch):
    monkeypatch.delenv(lc._MOE_CACHE_PROMPT_REUSE_ENV, raising = False)
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    new = _lib_dir(tmp_path / "new", b"LLAMA_MOE_CACHE_PROMPT_REUSE\x00")
    # A longer name that only starts the same is not the variable.
    old = _lib_dir(tmp_path / "old", b"LLAMA_MOE_CACHE_PROMPT_REUSE_X\x00")
    probe = lc._llama_lib_reuses_pageable_moe_cache
    assert probe(new) and not probe(old)
    assert not probe(None)
    assert not probe(str(tmp_path / "missing" / "llama-server"))
    # The user's own LLAMA_MOE_CACHE_PROMPT_REUSE=0 turns the change off, so the cache is not added.
    assert not probe(new, {lc._MOE_CACHE_PROMPT_REUSE_ENV: "0"})
    assert probe(new, {lc._MOE_CACHE_PROMPT_REUSE_ENV: "1"})
    assert probe(new, {lc._MOE_CACHE_PROMPT_REUSE_ENV: ""})


def test_an_explicit_moe_cache_on_rocm_is_kept_on_an_older_build(
    tmp_path, _moe_cache_host, monkeypatch
):
    _refuse_pin(monkeypatch)
    _rocm_without_torch(monkeypatch, "hip_lib")
    _reuse_build(monkeypatch, False)
    _backend, cmd = _spilled_qwen4(tmp_path, extra_args = ["--moe-cache-mib", "4096"])
    assert _flag(cmd, "--moe-cache-mib") == "4096", cmd


def test_the_cuda_toolkit_probe_reads_the_nvcc_stamp(tmp_path):
    # Prebuilt markers record only the runtime line (cuda12 / cuda13), not the toolkit minor.
    for name, payload, expected in (
        ("libggml-cuda.so", b"Cuda compilation tools, release 12.4, V12.4.131", (12, 4)),
        ("ggml-cuda.dll", b"Cuda compilation tools, release 13.3, V.33", (13, 3)),
        ("libggml-cuda.so", b"no stamp here", None),
    ):
        lib_dir = tmp_path / f"{name}-{expected}"
        lib_dir.mkdir()
        (lib_dir / name).write_bytes(b"\x00junk" + payload + b"\x00junk")
        assert lc._ggml_cuda_toolkit(lib_dir) == expected, name
    assert lc._ggml_cuda_toolkit(tmp_path / "missing") is None


def _registered_cap(
    monkeypatch,
    avail_mib,
    *,
    arch = "qwen4",
    platform = "linux",
    env = None,
):
    monkeypatch.setattr(lc.sys, "platform", platform)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = arch
    return backend._rocm_registered_cache_cap(8192, 20 * GIB, avail_mib, env or {})


def test_linux_rocm_leaves_ram_free_beside_the_registered_experts(monkeypatch):
    monkeypatch.delenv(lc._ROCM_REGISTERED_RAM_ENV, raising = False)
    caps = [_registered_cap(monkeypatch, avail) for avail in range(20 * 1024, 48 * 1024, 256)]
    assert caps == sorted(caps)
    assert caps[0] == lc._ROCM_REGISTERED_MIN_CACHE_RAM_MIB and caps[-1] == 8192
    # 30 GB available - 20 GB of experts - 3 GB for the server - 2 GB free.
    assert _registered_cap(monkeypatch, 30 * 1024) == 5 * 1024


@pytest.mark.parametrize(
    "case",
    [
        {"platform": "win32"},
        {"arch": "gemma4"},
        {"env": {"LLAMA_MOE_CACHE_DEVICE": "0"}},
        {"avail_mib": None},
    ],
)
def test_the_registered_experts_count_only_where_hip_registers_them(monkeypatch, case):
    monkeypatch.delenv(lc._ROCM_REGISTERED_RAM_ENV, raising = False)
    assert _registered_cap(monkeypatch, **{"avail_mib": 28 * 1024, **case}) == 8192


@pytest.mark.parametrize("switch", [None, "0"])
def test_the_prompt_cache_gives_way_to_the_registered_experts(
    tmp_path, _rocm_cache_env, monkeypatch, switch
):
    monkeypatch.setattr(lc, "_ROCM_REGISTERED_MIN_CACHE_RAM_MIB", 512)
    monkeypatch.setenv(lc._ROCM_REGISTERED_RAM_ENV, "0")
    backend, cmd, full = _planned(tmp_path, "today")
    peak = backend._host_peak_estimate_bytes
    if switch is None:
        monkeypatch.delenv(lc._ROCM_REGISTERED_RAM_ENV)
    monkeypatch.setattr(lc, "_ROCM_REGISTERED_FREE_MIB", 1 << 20)
    backend, head, cache = _planned(tmp_path, "head")
    if switch == "0":
        assert cache == full and backend._moe_cache_cache_ram_swap is None
        return
    assert (cache, _flag(head, "--moe-cache-mib")) == ("512", _flag(cmd, "--moe-cache-mib"))
    assert backend._sized_cache_ram_flags == ["--cache-ram", "512"]
    assert backend._host_peak_estimate_bytes < peak
    # A retry without the expert cache registers nothing, so it gets the full prompt cache back.
    assert _flag(backend._drop_moe_cache(head), "--cache-ram") == full


def test_a_prompt_cache_the_user_named_is_kept(tmp_path, _rocm_cache_env, monkeypatch):
    monkeypatch.delenv(lc._ROCM_REGISTERED_RAM_ENV, raising = False)
    monkeypatch.setattr(lc, "_ROCM_REGISTERED_FREE_MIB", 1 << 20)
    _backend, _cmd, cache = _planned(tmp_path, "named", extra_args = ["--cache-ram", "8000"])
    assert cache == "8000"
