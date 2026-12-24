# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#23388: the ROCm copy of the routed experts is admitted only if RAM also holds the lazily read
lookup table every token reads (Qwen4's n-gram table, llama.cpp's CPU_Mapped buffer)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_llama_cpp_placement import (  # noqa: F401, E402 -- fixtures by name
    _discrete_linux_host,
    _moe_cache_host,
)
from test_moe_cache_pageable import (  # noqa: F401, E402 -- fixtures by name
    _planned,
    _rocm_cache_env,
    _room_for_half_the_cache,
    _windows_hip,
)

import core.inference.llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

MIB = 1024**2
GIB = 1024**3

# The reporter's llama-server log: RX 9070 XT (16 GB), 32 GB RAM, Qwen4-35B-A3B UD-Q4_K_XL.
REPORTER_COPY_MIB = 13_569  # ROCm_Host buffer: the copy of the routed experts
REPORTER_TABLE_MIB = 10_986  # CPU_Mapped buffer: the n-gram table
# What a 32 GB / 64 GB Windows host reports available before the load (launch-plan harness).
AVAIL_32_MIB = 28_160
AVAIL_64_MIB = 60_928
# Host-side weights, KV, checkpoints and the server beside the copy (28 of 31 GB in use).
OTHER_HOST_MIB = 4_000


@pytest.fixture
def _no_switch(monkeypatch):
    monkeypatch.delenv(lc._ROCM_COPY_COUNT_TABLE_ENV, raising = False)


def test_the_table_is_the_lazily_read_bytes(_no_switch, monkeypatch):
    table = REPORTER_TABLE_MIB * MIB
    assert lc._rocm_copy_table_bytes({"lazy_read_bytes": table}) == table
    assert lc._rocm_copy_table_bytes({"lazy_read_bytes": 0}) == 0
    assert lc._rocm_copy_table_bytes({}) == 0
    assert lc._rocm_copy_table_bytes(None) == 0
    for off in ("0", "off", "false"):
        monkeypatch.setenv(lc._ROCM_COPY_COUNT_TABLE_ENV, off)
        assert lc._rocm_copy_table_bytes({"lazy_read_bytes": table}) == 0
    monkeypatch.setenv(lc._ROCM_COPY_COUNT_TABLE_ENV, "1")
    assert lc._rocm_copy_table_bytes({"lazy_read_bytes": table}) == table


def _cap(
    monkeypatch,
    avail_mib,
    table_mib,
    cache_mib = 8192,
):
    """_rocm_copy_cache_cap with the copy peak = copy + other host bytes + growth."""

    def peak(self, fit_kwargs, growth, expert_bytes, *, locked):
        return expert_bytes + OTHER_HOST_MIB * MIB + growth

    monkeypatch.setattr(LlamaCppBackend, "_rocm_copy_peak_bytes", peak)
    return LlamaCppBackend()._rocm_copy_cache_cap(
        {},
        cache_mib,
        0,
        REPORTER_COPY_MIB * MIB,
        locked = False,
        avail_mib = avail_mib,
        table_bytes = table_mib * MIB,
    )


def test_reporter_32gb_skips_the_copy_once_the_table_is_counted(monkeypatch):
    # Without the table the copy fits with a smaller prompt cache (what v0.1.934 launched).
    assert _cap(monkeypatch, AVAIL_32_MIB, 0) > 0
    # 13,569 + 10,986 + 4,000 + 2,048 margin + 1,024 server = 31,627 MiB > 28,160: no copy at all.
    assert _cap(monkeypatch, AVAIL_32_MIB, REPORTER_TABLE_MIB) is None
    fits = LlamaCppBackend()._rocm_expert_copy_fits
    peak = (REPORTER_COPY_MIB + OTHER_HOST_MIB) * MIB
    assert fits(peak, REPORTER_COPY_MIB * MIB, AVAIL_32_MIB)
    assert not fits(peak + REPORTER_TABLE_MIB * MIB, REPORTER_COPY_MIB * MIB, AVAIL_32_MIB)


def test_a_64gb_host_keeps_the_copy_and_its_prompt_cache(monkeypatch):
    without = _cap(monkeypatch, AVAIL_64_MIB, 0)
    assert without == 8192 - 1
    assert _cap(monkeypatch, AVAIL_64_MIB, REPORTER_TABLE_MIB) == without


def _with_table(monkeypatch, table_mib):
    """Give the planned launch a lazily read table, through the real helper (kill switch included)."""
    real = lc._rocm_copy_table_bytes
    monkeypatch.setattr(
        lc,
        "_rocm_copy_table_bytes",
        lambda fit: real({**(fit or {}), "lazy_read_bytes": table_mib * MIB}),
    )


@pytest.mark.parametrize("switch", [None, "0"], ids = ["counted", "kill_switch"])
def test_a_tight_windows_host_skips_the_copy_for_the_table(
    tmp_path, _rocm_cache_env, monkeypatch, _no_switch, switch
):
    _windows_hip(monkeypatch)
    avail_mib, full_mib = _room_for_half_the_cache(tmp_path, monkeypatch)
    _rocm_cache_env.clear()
    _backend, _cmd, before = _planned(tmp_path, "no_table", avail_mib = avail_mib)
    # Today's plan: the copy is kept with a smaller prompt cache.
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert int(before) < full_mib
    if switch is not None:
        monkeypatch.setenv(lc._ROCM_COPY_COUNT_TABLE_ENV, switch)
    _with_table(monkeypatch, REPORTER_TABLE_MIB)
    _rocm_cache_env.clear()
    _backend, cmd, after = _planned(tmp_path, "table", avail_mib = avail_mib)
    if switch == "0":
        # Exactly today's launch.
        assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
        assert after == before
    else:
        assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"
        # No copy to make room for: the planned prompt cache stays.
        assert int(after) == full_mib
        assert "--moe-cache-mib" in cmd


def test_an_ample_windows_host_is_unchanged_by_the_table(
    tmp_path, _rocm_cache_env, monkeypatch, _no_switch
):
    _windows_hip(monkeypatch)
    _rocm_cache_env.clear()
    _b, cmd_before, before = _planned(tmp_path, "no_table", avail_mib = 256 * 1024)
    env_before = dict(_rocm_cache_env)
    _with_table(monkeypatch, REPORTER_TABLE_MIB)
    _rocm_cache_env.clear()
    _b, cmd_after, after = _planned(tmp_path, "table", avail_mib = 256 * 1024)
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert dict(_rocm_cache_env) == env_before
    assert after == before
    assert _plan_args(cmd_after) == _plan_args(cmd_before)


def _plan_args(cmd):
    """The argv without its port and per-test paths (model, API key file)."""
    out = list(cmd)
    if "--port" in out:
        i = out.index("--port")
        del out[i : i + 2]
    return [a for a in out if not os.path.isabs(str(a))]
