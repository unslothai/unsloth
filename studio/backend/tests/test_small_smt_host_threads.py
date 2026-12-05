# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Small SMT hosts (2 physical cores x 2, e.g. GitHub x64 runners) launch on every logical CPU."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

import core.inference.llama_cpp as llama_cpp

_TESTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_cpu_auto_ctx_for_threads", _TESTS_DIR / "test_cpu_auto_context_fits_host_ram.py"
)
_ctx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctx)


def _host(
    monkeypatch,
    n_logical,
    physical,
    affinity = None,
):
    # A bare stand-in: importing the real psutil here races other tests that re-import it.
    fake = types.ModuleType("psutil")
    fake.cpu_count = lambda logical = True: n_logical if logical else physical
    monkeypatch.setitem(sys.modules, "psutil", fake)
    # raising=False: Windows / macOS lack the API, and the helper checks it with hasattr.
    monkeypatch.setattr(
        llama_cpp.os,
        "sched_getaffinity",
        lambda _pid: set(range(affinity or n_logical)),
        raising = False,
    )


@pytest.mark.parametrize(
    "logical, physical, affinity, extra, want",
    [
        (4, 2, None, None, 4),  # GitHub ubuntu-latest / windows-latest
        (2, 1, None, None, 2),
        (4, 4, None, None, None),
        (8, 4, None, None, None),
        (32, 16, None, None, None),
        (4, 2, 2, None, None),
        (4, 2, None, ["-C", "0x3"], None),
    ],
)
def test_small_smt_host_threads(monkeypatch, logical, physical, affinity, extra, want):
    _host(monkeypatch, logical, physical, affinity)
    assert llama_cpp._small_smt_host_threads(extra) == want


def _smt_host(monkeypatch):
    monkeypatch.setattr(llama_cpp, "_small_smt_host_threads", lambda *_a, **_k: 4)
    monkeypatch.setattr(llama_cpp, "_restricted_cpu_default_threads", lambda *_a, **_k: None)


def _cpu_only(monkeypatch):
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend,
        "_binary_ships_no_gpu_backend",
        staticmethod(lambda *_a, **_kw: True),
    )
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 16 * 1024)
    )


@pytest.mark.parametrize("n_threads, want", [(None, "4"), (3, "3")])
def test_a_small_smt_cpu_host_launches_on_every_logical_cpu(tmp_path, monkeypatch, n_threads, want):
    _smt_host(monkeypatch)
    _cpu_only(monkeypatch)
    backend, gguf = _ctx._placement._backend(tmp_path, vulkan = False, memory = [])
    kwargs = {} if n_threads is None else {"n_threads": n_threads}
    result = _ctx._placement._launch(backend, gguf, n_ctx = 8192, **kwargs)
    assert _ctx._placement._launched(result, "--threads") == want


@pytest.mark.parametrize(
    "kwargs", [{}, {"gpu_memory_mode": "manual", "gpu_layers": 99}], ids = ["auto", "manual"]
)
def test_a_launch_with_a_gpu_keeps_the_llama_cpp_default(tmp_path, monkeypatch, kwargs):
    _smt_host(monkeypatch)
    backend, gguf = _ctx._placement._backend(tmp_path, vulkan = False, memory = [(0, 14000, 15360)])
    result = _ctx._placement._launch(backend, gguf, n_ctx = 8192, **kwargs)
    assert _ctx._placement._launched(result, "--threads") is None
