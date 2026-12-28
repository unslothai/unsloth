# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

REPORTER_COPY_MIB = 13_569  # ROCm_Host buffer: the copy of the routed experts
REPORTER_TABLE_MIB = 10_986  # CPU_Mapped buffer: the n-gram table
AVAIL_32_MIB = 28_160
AVAIL_64_MIB = 60_928
# Host weights, KV, checkpoints and the server beside the copy.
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
    assert _cap(monkeypatch, AVAIL_32_MIB, 0) > 0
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
    assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
    assert int(before) < full_mib
    if switch is not None:
        monkeypatch.setenv(lc._ROCM_COPY_COUNT_TABLE_ENV, switch)
    _with_table(monkeypatch, REPORTER_TABLE_MIB)
    _rocm_cache_env.clear()
    _backend, cmd, after = _planned(tmp_path, "table", avail_mib = avail_mib)
    if switch == "0":
        assert lc._MOE_CACHE_MATERIALIZE_ENV not in _rocm_cache_env
        assert after == before
    else:
        assert _rocm_cache_env.get(lc._MOE_CACHE_MATERIALIZE_ENV) == "0"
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
    out = list(cmd)
    if "--port" in out:
        i = out.index("--port")
        del out[i : i + 2]
    return [a for a in out if not os.path.isabs(str(a))]
