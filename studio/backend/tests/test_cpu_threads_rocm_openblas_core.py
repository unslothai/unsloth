# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm's Linux OpenBLAS runs AVX2 code in its pre-Haswell kernels: an AVX-only CPU is pinned to Prescott."""

import importlib.machinery
import sys

import pytest

import utils.cpu_threads as cpu_threads
from utils.cpu_threads import configure_cpu_threads


_IVY_BRIDGE = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2667 v2 @ 3.30GHz\nflags\t\t: fpu sse sse2 ssse3 sse4_1 sse4_2 popcnt aes xsave avx f16c rdrand\n"
_ZEN3 = "processor\t: 0\nmodel name\t: AMD Ryzen 9 5950X 16-Core Processor\nflags\t\t: fpu sse sse2 ssse3 sse4_1 sse4_2 avx fma f16c avx2 bmi2 vaes\n"


@pytest.fixture(autouse = True)
def _no_cpu_quota(monkeypatch):
    monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", lambda: None)
    monkeypatch.setattr(sys, "platform", "linux")


def _fake_host(
    monkeypatch,
    tmp_path,
    cpuinfo,
    rocm = True,
):
    info = tmp_path / "cpuinfo"
    info.write_text(cpuinfo)
    root = tmp_path / "site" / "_rocm_sdk_core"
    lib = root / "lib" / "host-math" / "lib"
    lib.mkdir(parents = True)
    if rocm:
        (lib / "librocm-openblas.so.0").write_bytes(b"")
    spec = importlib.machinery.ModuleSpec("_rocm_sdk_core", None, is_package = True)
    spec.submodule_search_locations = [str(root)]
    real_find_spec = cpu_threads.importlib.util.find_spec
    monkeypatch.setattr(
        cpu_threads.importlib.util,
        "find_spec",
        lambda name, *a, **k: spec if name == "_rocm_sdk_core" else real_find_spec(name, *a, **k),
    )
    real_open = open

    def fake_open(path, *a, **k):
        return real_open(info if str(path) == "/proc/cpuinfo" else path, *a, **k)

    monkeypatch.setattr("builtins.open", fake_open)


def test_avx_only_cpu_with_rocm_openblas_is_pinned_to_prescott(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE)
    env = {}
    configure_cpu_threads(env)
    assert env.get("OPENBLAS_CORETYPE") == "Prescott"


def test_pin_also_applies_with_an_explicit_thread_count(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE)
    env = {"UNSLOTH_CPU_THREADS": "4"}
    configure_cpu_threads(env)
    assert env.get("OPENBLAS_CORETYPE") == "Prescott"


def test_avx2_cpu_keeps_openblas_core_detection(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _ZEN3)
    env = {}
    configure_cpu_threads(env)
    assert "OPENBLAS_CORETYPE" not in env


def test_no_rocm_openblas_leaves_other_blas_alone(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE, rocm = False)
    env = {}
    configure_cpu_threads(env)
    assert "OPENBLAS_CORETYPE" not in env


def test_user_coretype_wins(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE)
    env = {"OPENBLAS_CORETYPE": "Nehalem"}
    configure_cpu_threads(env)
    assert env["OPENBLAS_CORETYPE"] == "Nehalem"


def test_windows_is_untouched(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE)
    monkeypatch.setattr(sys, "platform", "win32")
    env = {}
    configure_cpu_threads(env)
    assert "OPENBLAS_CORETYPE" not in env


def test_unreadable_cpuinfo_changes_nothing(monkeypatch, tmp_path):
    _fake_host(monkeypatch, tmp_path, _IVY_BRIDGE)
    (tmp_path / "cpuinfo").unlink()
    env = {}
    configure_cpu_threads(env)
    assert "OPENBLAS_CORETYPE" not in env
