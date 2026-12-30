# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_llama_cpp_placement as placement  # noqa: E402
import utils.hardware as hardware  # noqa: E402
from _sidecar_fit_helpers import last  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from test_llama_cpp_placement import (  # noqa: E402,F401
    _discrete_linux_host,
    _moe_cache_host,
    _pinned_host_ram,
)
from test_prompt_cache_sized_to_context import (  # noqa: E402,F401
    KV_BYTES_PER_TOKEN,
    SINGLE_SLOT_MIB,
    cache_ram_flags,
    launch,
)

SWITCH = "UNSLOTH_WINDOWS_PROMPT_CACHE"
IDLE = "--no-cache-idle-slots"
MIB = 1024 * 1024


@pytest.fixture(autouse = True)
def _nvidia_windows(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a, **k: True)
    )
    commit(monkeypatch, None)


def commit(
    monkeypatch,
    free_mib,
    growth_mib = 0,
):
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: free_mib)
    monkeypatch.setattr(
        lc, "_windows_pagefile_state", lambda: lc._WindowsPagefile("system", growth_mib)
    )


def win(launch, **kw):
    caps = {"supports_cache_idle_slots": True, **(kw.pop("caps", None) or {})}
    return launch(platform = "win32", caps = caps, **kw)


def test_one_slot_can_hold_the_chat_a_title_displaces(launch):
    cmd = win(launch)
    assert cache_ram_flags(cmd) == [str(SINGLE_SLOT_MIB)]
    assert IDLE not in cmd


def test_windows_and_linux_size_the_same_cache(launch):
    for avail in (64 * 1024, 9 * 1024):
        linux = last(launch(avail_mib = avail), "--cache-ram")
        assert last(win(launch, avail_mib = avail), "--cache-ram") == linux


def test_a_default_that_fits_is_stated(launch):
    assert "--cache-ram" not in launch(n_ctx = 16384)
    assert cache_ram_flags(win(launch, n_ctx = 16384)) == [str(lc._LLAMA_CACHE_RAM_DEFAULT_MIB)]


def test_a_host_without_room_keeps_the_cache_off(launch):
    assert cache_ram_flags(win(launch, avail_mib = 2048)) == ["0"]
    assert cache_ram_flags(win(launch, avail_mib = 2048 + 1024 + 100)) == ["0"]


def test_commit_bounds_the_cache(launch, monkeypatch):
    full = SINGLE_SLOT_MIB
    commit(monkeypatch, 256 * 1024)
    assert cache_ram_flags(win(launch)) == [str(full)]
    # The whole load, VRAM included, is charged to commit.
    sizes = []
    for free in range(64 * 1024, 0, -4096):
        commit(monkeypatch, free)
        sizes.append(int(cache_ram_flags(win(launch, n_parallel = 2))[0]))
    assert sizes == sorted(sizes, reverse = True)
    assert sizes[-1] == 0
    assert any(0 < size < lc._LLAMA_CACHE_RAM_DEFAULT_MIB for size in sizes)
    commit(monkeypatch, 4096)
    cmd = win(launch, n_parallel = 2)
    assert cache_ram_flags(cmd) == ["0"] and IDLE not in cmd
    # A page file that can grow counts for the load, and for 2,048 MiB of saved chats.
    commit(monkeypatch, 4096, growth_mib = 256 * 1024)
    assert cache_ram_flags(win(launch)) == [str(lc._SAVED_CHATS_PAGEFILE_MIB)]


def test_the_commit_rule_charges_what_the_kit_measured(monkeypatch):
    """Loop pairs are (footprint, measured Windows server commit) in MiB."""
    backend = lc.LlamaCppBackend()
    # The machine's own free RAM also bounds the cache and must not decide here.
    monkeypatch.setattr(backend, "_host_ram_budget_mib", lambda: 256 * 1024)
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
    for footprint, measured in ((44_910, 46_045), (27_977, 27_830)):
        need = footprint + lc._LLAMA_SERVER_HOST_MIB + lc._HOST_RAM_HEADROOM_MIB
        assert need >= measured + lc._WINDOWS_GPU_COMMIT_CAP_RESERVE_MIB
        size = backend._sized_cache_ram_mib(
            {
                "model_size": footprint * MIB,
                "host_only_bytes": 0,
                "gpus": [(0, 64 * 1024)],
            },
            0,
            unfit = 0,
            commit_mib = need + 4096,
        )
        assert size == 2048  # half of the 4,096 MiB left


@pytest.mark.parametrize("supported", [True, False])
def test_more_slots_keep_idle_chats_on_the_card(launch, supported):
    cmd = win(launch, n_parallel = 2, caps = {"supports_cache_idle_slots": supported})
    assert int(cache_ram_flags(cmd)[0]) > 0
    assert (IDLE in cmd) is supported
    assert IDLE not in launch(n_parallel = 2, caps = {"supports_cache_idle_slots": True})


def test_slots_from_custom_arguments_keep_idle_chats_on_the_card(launch):
    assert IDLE in win(launch, extra_args = ["--parallel", "3"])
    assert IDLE not in win(launch, n_parallel = 2, extra_args = ["--parallel", "1"])


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_the_switch_restores_the_zero(launch, monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    cmd = win(launch, n_parallel = 2)
    assert cache_ram_flags(cmd) == ["0"]
    assert IDLE not in cmd


def test_a_windows_build_without_cuda_keeps_the_zero(launch, monkeypatch):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a, **k: False)
    )
    cmd = win(launch, n_parallel = 2)
    assert cache_ram_flags(cmd) == ["0"]
    assert IDLE not in cmd


@pytest.fixture
def radeon(monkeypatch):
    cls = lc.LlamaCppBackend
    monkeypatch.setattr(cls, "_sysmem_fallback_risk", staticmethod(lambda *a, **k: False))
    monkeypatch.setattr(cls, "_llama_server_runs_on_rocm", staticmethod(lambda *a, **k: True))
    monkeypatch.setattr(cls, "_rocm_unified_memory_gpu_ids", staticmethod(lambda *a, **k: set()))


def test_a_windows_radeon_parks_idle_chats_in_ram(launch, radeon):
    cmd = win(launch, n_parallel = 2)
    assert last(cmd, "--cache-ram") == last(launch(n_parallel = 2), "--cache-ram")
    assert IDLE not in cmd


@pytest.mark.parametrize("avail_mib", [9 * 1024, 6 * 1024, 2048])
def test_a_radeon_pc_short_of_ram_keeps_idle_chats_on_the_card(launch, radeon, avail_mib):
    assert cache_ram_flags(win(launch, n_parallel = 2, avail_mib = avail_mib)) == ["0"]


def test_a_lowered_cache_that_holds_every_chat_still_parks(launch, radeon):
    small = win(launch, n_parallel = 2, n_ctx = 8192, avail_mib = 9 * 1024)
    assert 8192 * KV_BYTES_PER_TOKEN <= int(last(small, "--cache-ram")) * MIB < 8192 * MIB


def test_an_nvidia_build_beside_a_rocm_torch_keeps_idle_chats_on_the_card(
    launch, radeon, monkeypatch
):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda *a, **k: True)
    )
    assert IDLE in win(launch, n_parallel = 2)


def test_a_radeon_with_one_slot_saves_the_chat_a_title_displaces(launch, radeon, monkeypatch):
    commit(monkeypatch, 64 * 1024)
    for cmd in (win(launch), win(launch, n_parallel = 2, extra_args = ["--parallel", "1"])):
        assert cache_ram_flags(cmd) == [str(SINGLE_SLOT_MIB)]
        assert IDLE not in cmd
    assert cache_ram_flags(win(launch, cache_ram = 0)) == ["0"]
    assert cache_ram_flags(win(launch, cache_ram = 4096)) == ["4096"]
    assert last(win(launch, extra_args = ["--cache-ram", "2048"]), "--cache-ram") == "2048"
    assert "--cache-ram" not in win(launch, caps = {"supports_cache_ram": False})
    monkeypatch.setenv(SWITCH, "off")
    assert cache_ram_flags(win(launch)) == ["0"]
    monkeypatch.delenv(SWITCH)
    monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", "2048")
    assert "--cache-ram" not in win(launch)


def test_one_slot_on_a_radeon_apu_does_not_change(launch, radeon, monkeypatch):
    monkeypatch.setattr(
        lc.LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0})
    )
    before = cache_ram_flags(win(launch))
    monkeypatch.setenv(SWITCH, "off")
    assert cache_ram_flags(win(launch)) == before


def test_the_one_slot_cache_takes_no_rewind_points(launch, radeon, monkeypatch):
    monkeypatch.setattr(lc.LlamaCppBackend, "_rollback_state_bytes", lambda *a: 128 * MIB)
    monkeypatch.setattr(lc.LlamaCppBackend, "_host_memory_capacity_mib", lambda *a: 64 * 1024)
    monkeypatch.setattr(lc, "_lib_reads_env", lambda _, globs, name: name == lc._HYBRID_KEEP_ENV)
    caps = {"ctx_checkpoints_flag": "--ctx-checkpoints"}
    after = win(launch, avail_mib = 9 * 1024, n_ctx = 12288, caps = caps)
    monkeypatch.setenv(SWITCH, "off")
    before = win(launch, avail_mib = 9 * 1024, n_ctx = 12288, caps = caps)
    assert cache_ram_flags(after) == ["3072"]
    assert last(before, "--ctx-checkpoints") is not None
    assert last(after, "--ctx-checkpoints") == last(before, "--ctx-checkpoints")


def test_a_one_slot_radeon_stays_in_ram_and_commit(launch, radeon, monkeypatch):
    commit(monkeypatch, 64 * 1024)
    reduced = int(last(win(launch, avail_mib = 9 * 1024), "--cache-ram"))
    assert 0 < reduced < lc._LLAMA_CACHE_RAM_DEFAULT_MIB
    assert cache_ram_flags(win(launch, avail_mib = 2048)) == ["0"]
    commit(monkeypatch, 32 * 1024)
    assert int(last(win(launch), "--cache-ram")) < SINGLE_SLOT_MIB


def test_the_switch_restores_the_zero_on_a_radeon(launch, radeon, monkeypatch):
    monkeypatch.setenv(SWITCH, "0")
    assert cache_ram_flags(win(launch, n_parallel = 2)) == ["0"]


def test_the_user_value_wins(launch, monkeypatch):
    assert cache_ram_flags(win(launch, cache_ram = 4096)) == ["4096"]
    assert cache_ram_flags(win(launch, cache_ram = 0)) == ["0"]
    assert cache_ram_flags(win(launch, extra_args = ["--cache-ram", "2048"]))[-1] == "2048"
    monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", "2048")
    assert "--cache-ram" not in win(launch)


def test_a_build_without_the_flag_gets_none(launch):
    assert "--cache-ram" not in win(launch, caps = {"supports_cache_ram": False})


def test_the_size_is_charged_to_the_next_server(launch, monkeypatch):
    seen, real = [], placement._backend

    def tracked(*args, **kwargs):
        backend, gguf = real(*args, **kwargs)
        seen.append(backend)
        return backend, gguf

    monkeypatch.setattr(placement, "_backend", tracked)
    cmd = win(launch)
    assert seen[-1]._sized_cache_ram_flags == ["--cache-ram", last(cmd, "--cache-ram")]
