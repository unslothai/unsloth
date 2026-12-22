# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Windows commit gap in --fit-target against a fitter that caps an integrated GPU itself.

RTX Spark N1X (Windows 11 ARM64): CUDA reports 112150 MiB free, Windows commit had 55156 MiB, so
Studio's margin carried a 56994 MiB commit gap (61602 MiB in all). The r14.2 prebuilt's fitter
(unslothai/llama.cpp#489) already reads an unmapped integrated GPU as min(driver free, available
RAM - input layer) = 55019 MiB, so the target exceeded its whole reading and the load was refused.
"""

from __future__ import annotations

import os
import sys

import pytest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from core.inference import llama_cpp as L  # noqa: E402

SPARK_GAP, SPARK_COMMIT, SPARK_AVAIL = 56994, 55156, 55355


def _backend(
    monkeypatch,
    plan = None,
    avail = SPARK_AVAIL,
    caps = True,
):
    b = L.LlamaCppBackend.__new__(L.LlamaCppBackend)
    b._windows_commit_gap_plan = {0: (SPARK_GAP, SPARK_COMMIT)} if plan is None else plan
    monkeypatch.setattr(
        L.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail)
    )
    monkeypatch.setattr(L, "_fitter_caps_unified_free", lambda *_a, **_k: caps)
    return b


def _cmd(*extra, ft = "61602"):
    return ["llama-server", "-m", "m.gguf", "--fit", "on", "--fit-target", ft, *extra]


def test_spark_auto_load_drops_the_double_counted_gap(monkeypatch):
    out = _backend(monkeypatch)._unified_cap_fit_target_argv(_cmd(), {})
    # 61602 - min(56994, 55156 + 56994 - 55355): the fitter keeps 112150 - 61602 less its input layer.
    assert out[out.index("--fit-target") + 1] == "4807"


@pytest.mark.parametrize("mode", ["mmap", "mmap+mlock"])
def test_mapped_load_keeps_the_gap(monkeypatch, mode):
    # A mapped load is not capped by #489: the fitter reads the driver's 112150 MiB.
    cmd = _cmd("--load-mode", mode)
    assert _backend(monkeypatch)._unified_cap_fit_target_argv(cmd, {}) == cmd


@pytest.mark.parametrize("mode", ["none", "dio", "mlock"])
def test_unmapped_modes_are_capped(monkeypatch, mode):
    out = _backend(monkeypatch)._unified_cap_fit_target_argv(_cmd("--load-mode", mode), {})
    assert out[out.index("--fit-target") + 1] == "4807"


def test_env_load_mode_and_kill_switch(monkeypatch):
    b = _backend(monkeypatch)
    cmd = _cmd()
    assert b._unified_cap_fit_target_argv(cmd, {"LLAMA_ARG_LOAD_MODE": "mmap"}) == cmd
    # LLAMA_FIT_UMA_INPUT=0 turns the fitter's cap off, so the whole gap is needed again.
    assert b._unified_cap_fit_target_argv(cmd, {"LLAMA_FIT_UMA_INPUT": "0"}) == cmd


def test_fitter_without_the_cap_keeps_the_gap(monkeypatch):
    cmd = _cmd()
    assert _backend(monkeypatch, caps = False)._unified_cap_fit_target_argv(cmd, {}) == cmd


def test_ram_above_the_driver_reading_keeps_the_gap(monkeypatch):
    # The fitter's min(driver free, RAM) is the driver's reading: nothing counts twice.
    cmd = _cmd()
    b = _backend(monkeypatch, avail = SPARK_COMMIT + SPARK_GAP + 10)
    assert b._unified_cap_fit_target_argv(cmd, {}) == cmd


def test_ram_below_commit_drops_the_whole_gap_only(monkeypatch):
    # RAM below commit: the fitter is stricter than the commit cap, the margin keeps its non-gap part.
    out = _backend(monkeypatch, avail = 40000)._unified_cap_fit_target_argv(_cmd(), {})
    assert out[out.index("--fit-target") + 1] == str(61602 - SPARK_GAP)


@pytest.mark.parametrize(
    "plan, cmd",
    [
        ({}, _cmd()),
        ({0: (SPARK_GAP, SPARK_COMMIT), 1: (SPARK_GAP, SPARK_COMMIT)}, _cmd()),
        (None, ["llama-server", "-m", "m.gguf", "--fit", "off", "--fit-target", "61602"]),
        (None, ["llama-server", "-m", "m.gguf", "--fit", "on"]),
        (None, _cmd(ft = "61602,1024")),
    ],
)
def test_out_of_scope_launches_are_unchanged(monkeypatch, plan, cmd):
    assert _backend(monkeypatch, plan = plan)._unified_cap_fit_target_argv(cmd, {}) == cmd


def test_floor_is_kept(monkeypatch):
    out = _backend(monkeypatch)._unified_cap_fit_target_argv(_cmd(ft = "57000"), {})
    assert int(out[out.index("--fit-target") + 1]) >= L._VRAM_FLOOR_RESERVE_MIB


def test_marker_is_read_with_the_other_fitter_markers():
    # One read per library per load (#24613): the marker must ride the shared scan.
    assert set(L._FIT_CAPS_UNIFIED_FREE_MARKERS) <= set(L._FITTER_MARKERS)


def test_marker_and_kill_switch(monkeypatch, tmp_path):
    lib = tmp_path / "llama-server"
    lib.write_bytes(
        b"\0unified memory: %s reports %lld MiB free, %zu MiB of input-layer weights resident on the host\0"
    )
    assert L._fitter_caps_unified_free(str(lib))
    monkeypatch.setenv(L._FIT_UNIFIED_CAP_AWARE_ENV, "0")
    assert not L._fitter_caps_unified_free(str(lib))
    plain = tmp_path / "plain-server"
    plain.write_bytes(b"\0fit ladder v1\0")
    monkeypatch.delenv(L._FIT_UNIFIED_CAP_AWARE_ENV)
    assert not L._fitter_caps_unified_free(str(plain))


def test_child_on_a_device_outside_the_plan_keeps_the_gap(monkeypatch):
    cmd = _cmd()
    b = _backend(monkeypatch)
    assert b._unified_cap_fit_target_argv(cmd, {}, child_ids = (1,)) == cmd
    assert b._unified_cap_fit_target_argv(cmd, {}, child_ids = (0, 1)) == cmd
    out = b._unified_cap_fit_target_argv(cmd, {}, child_ids = (0,))
    assert out[out.index("--fit-target") + 1] == "4807"


def test_user_fit_target_is_kept(monkeypatch):
    b = _backend(monkeypatch)
    b._gpu_oom_recovery = None
    cmd = _cmd("--load-mode", "none", "--fit-target", "8192")
    out = b._device_fit_target_argv(cmd, {}, (0,), ["--fit-target", "8192", "--load-mode", "none"])
    assert out[out.index("--fit-target") + 1] == "8192"
    out = b._device_fit_target_argv(_cmd(), {}, (0,), [])
    assert out[out.index("--fit-target") + 1] == "4807"
