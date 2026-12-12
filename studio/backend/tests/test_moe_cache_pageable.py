# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The expert cache on a memory-mapped (pageable) load, and the load-mode log that matches the argv."""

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
    _spilled_qwen4,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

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
    real = LlamaCppBackend._rocm_expert_copy_fits

    def fits_in_50_gib(self, *a):
        self._available_system_memory_mib = lambda: 50 * 1024
        return real(self, *a)

    monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", fits_in_50_gib)
    backend, cmd = _spilled_qwen4(tmp_path)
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


def test_the_copy_fits_beside_the_peak_with_llama_cpps_margin(monkeypatch):
    backend = LlamaCppBackend()
    avail = [64 * 1024]
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail[0])
    )
    fits = backend._rocm_expert_copy_fits
    # The peak carries the copy. 20 GiB of experts keep a 2 GiB margin: 62 of 64 GiB fits, 63 does not.
    assert fits(62 * GIB, 20 * GIB)
    assert not fits(63 * GIB, 20 * GIB)
    # 48 GiB of experts keep 1/16 of them (3 GiB).
    avail[0] = 100 * 1024
    assert fits(97 * GIB, 48 * GIB)
    assert not fits(98 * GIB, 48 * GIB)
    assert not fits(1 * GIB, 0)
    avail[0] = None
    assert not fits(1 * GIB, 1 * GIB)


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
        (True, ("ROCm0",), "0"),
        # A CUDA server the planner misreads as ROCm (a ROCm torch beside it) keeps its copy.
        (True, ("CUDA0",), None),
        (True, ("CUDA0", "ROCm0"), None),
        (True, (None,), None),
        (False, ("CUDA0",), None),
    ],
    ids = ["rocm", "cuda_misread", "mixed", "probe_failed", "read_as_cuda"],
)
def test_only_a_confirmed_rocm_launch_skips_the_copy(
    tmp_path, _moe_cache_host, monkeypatch, planner_rocm, gpus, expected
):
    monkeypatch.delenv(lc._MOE_CACHE_MATERIALIZE_ENV, raising = False)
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
    assert env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == expected, env.get(
        lc._MOE_CACHE_MATERIALIZE_ENV
    )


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
    guard = lc._skip_rocm_mapped_experts_copy
    cache = ["llama-server", "--moe-cache-mib", "auto"]
    env = {}
    assert guard(cache, env, True) and env == {lc._MOE_CACHE_MATERIALIZE_ENV: "0"}
    env = {}
    assert guard(["x", "--moe-cache-mib=auto"], env, True)
    assert env[lc._MOE_CACHE_MATERIALIZE_ENV] == "0"
    for args, planned, env in (
        (cache, False, {}),
        # A retry without the cache sets nothing; a value an earlier attempt left is inert there.
        (["llama-server"], True, {}),
        (cache, True, {lc._MOE_CACHE_MATERIALIZE_ENV: "1"}),
        # Any value the user set is theirs, an empty one included.
        (cache, True, {lc._MOE_CACHE_MATERIALIZE_ENV: ""}),
    ):
        before = dict(env)
        assert not guard(args, env, planned)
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


_REAL_COPY_FITS = LlamaCppBackend._rocm_expert_copy_fits


def _avail_when_judging_copy(monkeypatch, mib):
    # A roomy host for the rest of the plan, so the prompt cache sizes to its default.
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 10**7)
    )

    def fits(self, *a):
        # Only the copy's judgment sees this RAM; the rest of the plan keeps the host's.
        self._available_system_memory_mib = lambda: mib
        try:
            return _REAL_COPY_FITS(self, *a)
        finally:
            del self._available_system_memory_mib

    monkeypatch.setattr(LlamaCppBackend, "_rocm_expert_copy_fits", fits)


@pytest.mark.parametrize("short_mib", [1024, 4096])
def test_the_prompt_cache_shrinks_to_keep_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch, short_mib
):
    # #22880: a 9070 XT decoded ~2x slower after the update because the prompt cache was grown
    # first and then left no room for the experts copy. A smaller prompt cache keeps the copy.
    (tmp_path / "roomy").mkdir()
    _avail_when_judging_copy(monkeypatch, 10**7)
    backend, cmd = _spilled_qwen4(tmp_path / "roomy")
    full_cache = int(_flag(cmd, "--cache-ram"))
    assert full_cache >= 2 * short_mib, cmd
    full_peak = backend._host_peak_estimate_bytes
    # RAM holds the copy only with short_mib less prompt cache.
    _rocm_cache_env.clear()
    _avail_when_judging_copy(monkeypatch, (full_peak + 2 * GIB) // 1024**2 - short_mib)
    backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd), cmd
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env, _rocm_cache_env
    cache = int(_flag(cmd, "--cache-ram"))
    assert full_cache - short_mib - 1 <= cache <= full_cache - short_mib, (cache, full_cache)
    assert (
        backend._host_peak_estimate_bytes + 2 * GIB <= (full_peak + 2 * GIB) - short_mib * 1024**2
    )


def test_the_prompt_cache_is_kept_when_no_cache_size_fits_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    (tmp_path / "roomy").mkdir()
    _avail_when_judging_copy(monkeypatch, 10**7)
    _backend, cmd = _spilled_qwen4(tmp_path / "roomy")
    full_cache = _flag(cmd, "--cache-ram")
    _rocm_cache_env.clear()
    _avail_when_judging_copy(monkeypatch, 1024)
    _backend, cmd = _spilled_qwen4(tmp_path)
    assert placement._has_moe_cache(cmd), cmd
    assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0", _rocm_cache_env
    assert _flag(cmd, "--cache-ram") == full_cache, cmd


def test_the_keep_resident_lock_is_priced_when_sizing_for_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    # Model Memory's keep-resident adds --load-mode mmap+mlock after the cache is sized; locked
    # source pages stay beside the copy, so the sizer must price the full copy on top.
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (True, False))
    (tmp_path / "roomy").mkdir()
    _avail_when_judging_copy(monkeypatch, 10**7)
    backend, cmd = _spilled_qwen4(tmp_path / "roomy")
    assert lc._argv_locks_pages(cmd), cmd
    full_cache = int(_flag(cmd, "--cache-ram"))
    full_peak = backend._host_peak_estimate_bytes
    short_mib = 1024
    _rocm_cache_env.clear()
    _avail_when_judging_copy(monkeypatch, (full_peak + 2 * GIB) // 1024**2 - short_mib)
    backend, cmd = _spilled_qwen4(tmp_path)
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env, _rocm_cache_env
    assert int(_flag(cmd, "--cache-ram")) <= full_cache - short_mib, cmd


@pytest.mark.parametrize("source", ["request", "extra_args"])
def test_a_named_load_mode_never_reaches_the_rocm_mapped_cache_sizer(
    tmp_path, _rocm_cache_env, monkeypatch, source
):
    # The sizer prices only Model Memory's lock because a named load mode keeps the mapped plan
    # off (_moe_cache_dropped_by_mmap). If that changes, the sizer must price the named lock too.
    kwargs = (
        {"load_mode": "mmap+mlock"}
        if source == "request"
        else {"extra_args": ["--load-mode", "mmap+mlock"]}
    )
    backend, cmd = _spilled_qwen4(tmp_path, **kwargs)
    assert lc._argv_locks_pages(cmd), cmd
    assert not placement._has_moe_cache(cmd), cmd


def test_a_stripped_mlock_is_not_priced_when_sizing_for_the_rocm_copy(
    tmp_path, _rocm_cache_env, monkeypatch
):
    # Model Memory's no-reserve strips a pass-through --mlock before launch, so the copy is
    # priced unlocked: the source pages it replaces are released.
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (False, True))
    (tmp_path / "roomy").mkdir()
    _avail_when_judging_copy(monkeypatch, 10**7)
    backend, cmd = _spilled_qwen4(tmp_path / "roomy", extra_args = ["--mlock"])
    assert not lc._argv_locks_pages(cmd), cmd
    full_cache = int(_flag(cmd, "--cache-ram"))
    full_peak = backend._host_peak_estimate_bytes
    short_mib = 1024
    _rocm_cache_env.clear()
    _avail_when_judging_copy(monkeypatch, (full_peak + 2 * GIB) // 1024**2 - short_mib)
    backend, cmd = _spilled_qwen4(tmp_path, extra_args = ["--mlock"])
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env, _rocm_cache_env
    cache = int(_flag(cmd, "--cache-ram"))
    assert full_cache - short_mib - 1 <= cache <= full_cache - short_mib, (cache, full_cache)


@pytest.mark.parametrize("extra_args", [[], ["--mlock"]], ids = ["plain", "mlock"])
@pytest.mark.parametrize("settings", [(False, False), (True, False), (False, True), (True, True)])
def test_the_launch_never_refuses_a_rocm_copy_the_sizer_kept(
    tmp_path, _rocm_cache_env, monkeypatch, settings, extra_args
):
    # The sizer reads the page lock from the Model Memory policy; the launch check reads the final
    # argv. If they disagree, the sizer shrinks the prompt cache for a copy the launch then skips.
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: settings)
    (tmp_path / "roomy").mkdir()
    _avail_when_judging_copy(monkeypatch, 10**7)
    backend, cmd = _spilled_qwen4(tmp_path / "roomy", extra_args = list(extra_args))
    if not placement._has_moe_cache(cmd):
        pytest.skip("no mapped expert cache for this argv")
    full_cache = int(_flag(cmd, "--cache-ram"))
    full_room = (backend._host_peak_estimate_bytes + 2 * GIB) // 1024**2
    shrunk = 0
    for short_mib in (512, 2048, full_cache // 2, full_cache - 256, 20 * 1024):
        (tmp_path / str(short_mib)).mkdir()
        _rocm_cache_env.clear()
        _avail_when_judging_copy(monkeypatch, full_room - short_mib)
        _backend, cmd = _spilled_qwen4(tmp_path / str(short_mib), extra_args = list(extra_args))
        if int(_flag(cmd, "--cache-ram")) < full_cache:
            shrunk += 1
            assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env, (short_mib, cmd)
    # The sweep must reach the sizer's shrink, or it pins nothing.
    assert shrunk, settings
