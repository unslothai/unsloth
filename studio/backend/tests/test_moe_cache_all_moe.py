# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every spilled MoE (expert_count > 1) gets the Qwen4 / gemma-4 expert cache paths, gated on its resident share."""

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
from test_spilled_moe_auto_context import _flag, _spilled_arch  # noqa: E402

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3


@pytest.mark.parametrize(
    "share, admitted",
    [
        (0.05, True),
        (0.27, True),
        (0.53, True),
        (0.79, True),
        (0.8, False),
        (0.9, False),
        (1.0, False),
        (None, False),
    ],
)
def test_the_all_moe_gate_admits_every_share_below_0_80(share, admitted):
    admits = lc._moe_cache_share_admits
    assert admits(share, drafter = False, all_moe = True) is admitted
    assert admits(share, drafter = True, all_moe = True) is admitted
    assert admits(share, drafter = False, switch = "off", all_moe = True) is False
    assert admits(0.05, drafter = False) is False
    assert admits(0.79, drafter = False) is False


@pytest.mark.parametrize(
    "arch, n_experts, ident, expected",
    [
        ("qwen35moe", 256, "unsloth/Qwen3.6-35B-A3B-GGUF", True),
        # gpt-oss keeps its band plans (measured slower with the cache on an 8 GB card).
        ("gpt-oss", 32, "unsloth/gpt-oss-20b-GGUF", False),
        ("inkling2", 64, "unsloth/Inkling-2-Mini-GGUF", True),
        # Flash-Next shares Qwen4's arch but not its name: the all-MoE gate, not any spill.
        ("qwen4exp", 512, "unsloth/Qwen3.8-Flash-Next-GGUF", True),
        ("qwen4exp", 256, "unsloth/Qwen4-GGUF", False),
        ("gemma4", 128, "unsloth/gemma-4-26B-A4B-it-GGUF", False),
        ("qwen35", None, "unsloth/Qwen3.8-27B-GGUF", False),
        ("llama", 1, "x/one-expert", False),
        ("qwen3moe", 128, "x/no-used-count", None),
    ],
)
def test_moe_is_read_from_the_expert_count_not_the_name(
    tmp_path, monkeypatch, arch, n_experts, ident, expected
):
    monkeypatch.delenv(lc._MOE_CACHE_ALL_ENV, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: frozenset({"cuda"}))
    )
    backend = LlamaCppBackend()
    backend._architecture = arch
    backend._n_experts = n_experts
    backend._model_identifier = ident
    backend._expert_used_count = 8 if expected is not None else None
    expected = bool(expected)
    assert backend._moe_cache_all_moe(None) is expected
    assert backend._moe_pins_for_cache(None) is (
        expected or arch in ("gemma4",) or ident.endswith("Qwen4-GGUF")
    )


@pytest.mark.parametrize("gate", ["kill_switch", "rocm_torch", "hip_lib", "amd_host"])
def test_the_all_moe_paths_stay_off_where_main_kept_them_off(tmp_path, monkeypatch, gate):
    monkeypatch.setattr(
        LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: gate == "rocm_torch")
    )
    backends = {"hip_lib": frozenset({"hip"}), "amd_host": frozenset({"base", "cpu"})}.get(
        gate, frozenset({"cuda"})
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_installed_ggml_backends", staticmethod(lambda *a: backends)
    )
    if gate == "kill_switch":
        monkeypatch.setenv(lc._MOE_CACHE_ALL_ENV, "off")
    if gate == "amd_host":
        # Torchless ROCm with no HIP lib or marker: only the host's GPU vendor tells (#21766).
        import utils.llama_cpp_freshness as freshness
        import utils.llama_cpp_path_settings as path_settings

        monkeypatch.setattr(freshness, "read_install_marker", lambda *a, **k: None)
        monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda **k: {"amd"})
    backend = LlamaCppBackend()
    backend._architecture = "qwen35moe"
    backend._n_experts = 256
    backend._expert_used_count = 8
    backend._model_identifier = "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert backend._moe_cache_all_moe(None) is False
    assert backend._moe_pins_for_cache(None) is False


@pytest.mark.parametrize("gate", ["kill_switch", "rocm"])
def test_an_unmeasured_build_or_the_kill_switch_keeps_a_spilled_moe_mapped(
    tmp_path, _moe_cache_host, monkeypatch, gate
):
    # Main kept a non-Qwen4 / gemma4 MoE mapped here; the kill switch and ROCm still do.
    limit = 2 * GIB
    monkeypatch.setattr(
        LlamaCppBackend,
        "_pinned_load_mode_keeps",
        lambda self, fit_kwargs, growth_bytes, *, announce = True: growth_bytes <= limit,
    )
    if gate == "kill_switch":
        monkeypatch.setenv(lc._MOE_CACHE_ALL_ENV, "off")
    else:
        monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    backend, cmd = _spilled_arch(tmp_path, "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert not placement._has_moe_cache(cmd), cmd


def test_a_refused_pin_gives_any_moe_the_mapped_cache(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    _backend, cmd = _spilled_arch(
        tmp_path, "qwen35moe", "unsloth/Qwen3.6-35B-A3B-GGUF", expert_used = 8
    )
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "n_experts, n_used, expert_gib, floor",
    [
        # gpt-oss-20b: 4 of 32 per token, two tokens' worth = 0.25; the 3 GiB minimum is 0.27 of 11 GiB.
        (32, 4, 11, 3 / 11),
        # Qwen3.6-35B-A3B: 8 of 256, but the 3 GiB minimum cache sets the floor.
        (256, 8, 20, 0.15),
        # Flash-Next: 10 of 512 over 60 GiB of experts: the 3 GiB minimum (0.05) is above 2 x 10 / 512.
        (512, 10, 60, 3 / 60),
        # Used count unknown: nothing is admitted (and _moe_cache_all_moe keeps the band).
        (128, None, 16, 1.0),
    ],
)
def test_the_small_cache_floor(monkeypatch, n_experts, n_used, expert_gib, floor):
    backend = LlamaCppBackend()
    backend._n_experts = n_experts
    backend._expert_used_count = n_used
    backend._gguf_tensor_scan = lambda _path: ("qwen35moe", {}, int(expert_gib * GIB))
    got = backend._moe_cache_all_min_share(None)
    assert got == pytest.approx(floor, rel = 1e-6)
    admits = lc._moe_cache_share_admits
    assert admits(min(0.79, got + 0.01), drafter = False, all_moe = True, min_share = got) is (got < 0.79)
    assert admits(got - 0.01, drafter = False, all_moe = True, min_share = got) is False


def test_a_cache_below_the_floor_keeps_the_split(tmp_path, _moe_cache_host, monkeypatch):
    # gpt-oss-style routing (4 of 32): the fit leaves well under two tokens' experts on the GPU.
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: False)
    monkeypatch.setattr(LlamaCppBackend, "_moe_cache_all_min_share", lambda self, _p: 0.99)
    _backend, cmd = _spilled_arch(tmp_path, "gpt-oss", "unsloth/gpt-oss-20b-GGUF", expert_used = 4)
    assert not placement._has_moe_cache(cmd), cmd


def test_a_load_the_band_already_caches_keeps_mains_plan(tmp_path, _moe_cache_host, monkeypatch):
    # The band and a plain pin already cache this load: the plan stays main's, byte for byte.
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", lambda self, *a, **k: True)
    keys = ("-c", "--load-mode", "--moe-cache-mib", "--cache-ram", "--ubatch-size", "--parallel")
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    backend, on = _spilled_arch(
        tmp_path / "on", "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8
    )
    assert placement._has_moe_cache(on), on
    assert backend._moe_cache_follow_main is True
    monkeypatch.setenv(lc._MOE_CACHE_ALL_ENV, "off")
    _backend, off = _spilled_arch(
        tmp_path / "off", "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8
    )
    assert [_flag(on, k) for k in keys] == [_flag(off, k) for k in keys]


def test_a_band_load_mains_all_expert_check_refuses_falls_back_to_all_moe_mapped_cache(
    tmp_path, _moe_cache_host, monkeypatch
):
    # The spill alone fits pinned, all experts do not (NemoChonk, 32 GB card, 64 GB of RAM on Windows):
    # the load takes the memory-mapped cache instead of --load-mode none without a cache.
    fit = LlamaCppBackend._fit_derived_load_mode
    cap = 30 * GIB

    def fit_shortfall_only(self, **kw):
        if kw.get("host_only_bytes", 0) > cap:
            return None
        return fit(self, **kw)

    def keeps_shortfall_only(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        extra = int(fit_kwargs.get("_avail_host_expert_extra", 0) or 0)
        return fit_kwargs.get("host_only_bytes", 0) + extra + growth_bytes <= cap

    monkeypatch.setattr(LlamaCppBackend, "_fit_derived_load_mode", fit_shortfall_only)
    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps_shortfall_only)
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    backend, on = _spilled_arch(
        tmp_path / "on", "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8
    )
    assert backend._moe_cache_follow_main is False
    assert _flag(on, "--load-mode") != "none", on
    assert placement._has_moe_cache(on), on

    monkeypatch.setenv(lc._MOE_CACHE_ALL_FOLLOW_MAIN_RAM_ENV, "off")
    backend_off, off = _spilled_arch(
        tmp_path / "off", "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8
    )
    assert backend_off._moe_cache_follow_main is True
    assert _flag(off, "--load-mode") == "none", off
    assert not placement._has_moe_cache(off), off


@pytest.mark.parametrize("room", [True, False])
def test_a_refused_band_load_keeps_its_plan_when_ram_cannot_hold_the_expert_copy(
    tmp_path, _moe_cache_host, monkeypatch, room
):
    # Without room for llama.cpp's copy the cache would run on host lookups, which was never measured here.
    fit = LlamaCppBackend._fit_derived_load_mode
    cap = 30 * GIB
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
    monkeypatch.setattr(LlamaCppBackend, "_mapped_expert_copy_has_room", lambda *a: room)
    _backend, cmd = _spilled_arch(tmp_path, "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8)
    assert placement._has_moe_cache(cmd) is room, cmd
    assert (_flag(cmd, "--load-mode") == "none") is not room, cmd


def test_the_expert_copy_needs_available_ram_and_commit(monkeypatch):
    # NemoChonk UD-Q4_K_XL, two slots, 64 GB of RAM: 55.9 GiB available holds the copy, 55.8 does not.
    mib = 1024**2
    monkeypatch.setattr(LlamaCppBackend, "_cuda_copies_mapped_experts", lambda *a: True)
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._architecture = "nemochonk"
    fit = {"host_only_bytes": (816 + 3251) * mib, "mmproj_pinned_bytes": 3184 * mib}
    env = {}
    toolkit = commit = None
    pagefile = lc._WindowsPagefile("custom", 4096)
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: commit)
    monkeypatch.setattr(lc, "_windows_pagefile_state", lambda: pagefile)
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda *a: None)
    monkeypatch.setattr(lc, "_ggml_cuda_toolkit", lambda *a: toolkit)

    def has_room(avail_mib, named = 0):
        monkeypatch.setattr(LlamaCppBackend, "_host_ram_budget_mib", lambda self: avail_mib)
        return backend._mapped_expert_copy_has_room(
            None, False, fit, 45_696 * mib, 3251 * mib, named * mib, 30_000, env
        )

    assert has_room(int(55.9 * 1024))
    assert not has_room(int(55.8 * 1024))
    assert not has_room(None)
    assert has_room(int(59.4 * 1024), 4096) and not has_room(int(59.3 * 1024), 4096)
    # Windows with a small page file: the commit also has to hold the 30,000 MiB of GPU memory.
    commit = 86_000
    assert has_room(64 * 1024)
    commit = 76_000
    assert not has_room(64 * 1024)
    commit = None
    env = {lc._MOE_CACHE_DEVICE_ENV: "0"}
    assert not has_room(64 * 1024)
    env, toolkit = {}, (12, 6)
    assert not has_room(64 * 1024)
    toolkit = (12, 8)
    assert has_room(64 * 1024)
    monkeypatch.setattr(LlamaCppBackend, "_cuda_copies_mapped_experts", lambda *a: False)
    assert has_room(None)


@pytest.mark.parametrize("ram_holds_full_raise", [True, False])
def test_the_completed_raise_is_priced_on_the_host(
    tmp_path, _moe_cache_host, monkeypatch, ram_holds_full_raise
):
    # 1536 -> 2048 grows the compute buffer, so the fit leaves more experts on the CPU: host RAM
    # must still hold them pinned, else the started 1536 raise stays.
    monkeypatch.setattr(lc, "_MOE_CACHE_MIN_RESIDENT_SHARE", 2.0)
    placement._ubatch_sized_compute_buffer(monkeypatch, 2.0)
    fit = LlamaCppBackend._fit_derived_load_mode
    priced = []

    def fit_at(self, **kw):
        priced.append(kw.get("compute_buffer_flat", 0))
        if not ram_holds_full_raise and kw.get("compute_buffer_flat", 0) > GIB:
            return None
        return fit(self, **kw)

    monkeypatch.setattr(LlamaCppBackend, "_fit_derived_load_mode", fit_at)
    _b, cmd = _spilled_arch(tmp_path, "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8)
    assert placement._has_moe_cache(cmd), cmd
    assert max(priced) > GIB
    expected = "2048" if ram_holds_full_raise else str(lc._MOE_SPILL_PARTIAL_N_UBATCHES[0])
    assert placement._ubatch_values(cmd) == [expected], cmd


def _rocm_pin(monkeypatch, *, past_share):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        if past_share:
            self._rocm_pin_past_share = True
        return True

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)


@pytest.mark.parametrize(
    "arch, ident", [("qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF"), ("qwen4exp", "unsloth/Qwen4-GGUF")]
)
def test_a_rocm_pin_past_the_share_without_the_cache_keeps_mmap(
    tmp_path, _moe_cache_host, monkeypatch, arch, ident
):
    _rocm_pin(monkeypatch, past_share = True)
    monkeypatch.setenv(lc._MOE_CACHE_ENV, "off")
    _backend, cmd = _spilled_arch(tmp_path, arch, ident, expert_used = 8)
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert not placement._has_moe_cache(cmd), cmd


@pytest.mark.parametrize(
    "arch, ident", [("qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF"), ("qwen4exp", "unsloth/Qwen4-GGUF")]
)
def test_a_rocm_pin_past_the_share_with_the_cache_pins(
    tmp_path, _moe_cache_host, monkeypatch, arch, ident
):
    _rocm_pin(monkeypatch, past_share = True)
    _backend, cmd = _spilled_arch(tmp_path, arch, ident, expert_used = 8)
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert placement._has_moe_cache(cmd), cmd


def test_a_rocm_pin_within_the_share_needs_no_cache(tmp_path, _moe_cache_host, monkeypatch):
    _rocm_pin(monkeypatch, past_share = False)
    monkeypatch.setenv(lc._MOE_CACHE_ENV, "off")
    _backend, cmd = _spilled_arch(tmp_path, "qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", expert_used = 8)
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert not placement._has_moe_cache(cmd), cmd


def test_a_rocm_cache_pin_the_host_cannot_hold_keeps_mmap(tmp_path, _moe_cache_host, monkeypatch):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    calls = []

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        calls.append(fit_kwargs.get("host_only_bytes", 0))
        self._rocm_pin_past_share = True
        return len(calls) == 1

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    _backend, cmd = _spilled_arch(tmp_path, "qwen4exp", "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--load-mode") != "none", cmd
    assert not placement._has_moe_cache(cmd), cmd
    assert len(calls) >= 2 and calls[1] > calls[0], calls


def test_a_rocm_cache_pin_reads_the_table_lazily_before_giving_up(
    tmp_path, _moe_cache_host, monkeypatch
):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    calls = []

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        calls.append((fit_kwargs.get("host_only_bytes", 0), fit_kwargs.get("lazy_read_bytes", 0)))
        self._rocm_pin_past_share = True
        assert calls[-1][1] == calls[0][1], calls
        return len(calls) == 1 or (len(calls) >= 3 and calls[-1][0] < calls[1][0])

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    _backend, cmd = _spilled_arch(tmp_path, "qwen4exp", "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert placement._has_moe_cache(cmd), cmd
    assert _flag(cmd, "--lazy-mode") != "off", cmd


def test_a_cuda_cache_pin_discounts_a_lazy_table_only_once(tmp_path, _moe_cache_host, monkeypatch):
    calls = []

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        calls.append((fit_kwargs.get("host_only_bytes", 0), fit_kwargs.get("lazy_read_bytes", 0)))
        return len(calls) > 1

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    _backend, cmd = _spilled_arch(tmp_path, "qwen4exp", "unsloth/Qwen4-GGUF")
    assert _flag(cmd, "--load-mode") == "none", cmd
    assert placement._has_moe_cache(cmd), cmd
    assert _flag(cmd, "--lazy-mode") != "off", cmd
    assert len(calls) >= 2 and all(c[1] == calls[0][1] for c in calls), calls


@pytest.mark.parametrize(
    "arch, ident, rocm_pin_env, answered, expected_pin",
    [
        ("qwen4exp", "unsloth/Qwen4-GGUF", None, True, True),
        ("qwen4exp", "unsloth/Qwen4-GGUF", "off", True, False),
        # No torch to tell an APU from a discrete card: the install keeps its plan (#21766).
        ("qwen4exp", "unsloth/Qwen4-GGUF", None, False, False),
        ("qwen3moe", "unsloth/Qwen3-30B-A3B-GGUF", None, True, False),
    ],
)
def test_a_rocm_pin_refused_with_default_cache_retries_with_lazy_cache_pin(
    tmp_path, _moe_cache_host, monkeypatch, arch, ident, rocm_pin_env, answered, expected_pin
):
    # #24172: when the resident lookup table + default prompt cache exceed the ROCm pin margin,
    # Qwen4 retries the cache pin with the table read lazily and a smaller prompt cache; unmeasured
    # MoE families and UNSLOTH_ROCM_MOE_PIN=off keep mmap.
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: True))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_classification_answered", staticmethod(lambda: answered)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_moe_pin_ignores_share", lambda self, gpus = (): rocm_pin_env != "off"
    )
    if rocm_pin_env is not None:
        monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", rocm_pin_env)

    def keeps(
        self,
        fit_kwargs,
        growth_bytes,
        *,
        announce = True,
    ):
        # Simulate refusing the initial full-growth (8 GiB prompt cache) pin while admitting the
        # cache-floor pin once the lazy table is dropped.
        return growth_bytes <= 2 * GIB

    monkeypatch.setattr(LlamaCppBackend, "_pinned_load_mode_keeps", keeps)
    _backend, cmd = _spilled_arch(tmp_path, arch, ident, expert_used = 8)
    assert (_flag(cmd, "--load-mode") == "none") is expected_pin, cmd
    if expected_pin:
        assert placement._has_moe_cache(cmd), cmd
        assert _flag(cmd, "--lazy-mode") != "off", cmd
