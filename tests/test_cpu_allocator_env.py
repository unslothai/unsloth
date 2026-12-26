# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`import unsloth` sets mimalloc's purge delay on Windows before torch loads, so the large CPU buffers a training
step frees stay committed for the next step instead of being faulted in again as fresh zero-filled pages."""

import ast
import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_cpu_allocator_env.py"


def _load():
    # By path: importing unsloth._cpu_allocator_env would run unsloth/__init__.py (and import torch).
    spec = importlib.util.spec_from_file_location("_unsloth_cpu_allocator_env_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sets_purge_delay_on_windows_before_torch():
    m = _load()
    env = {}
    assert m.keep_freed_cpu_memory_committed(env, "win32", {}) == (
        True,
        "mimalloc purge delay 10000 ms",
    )
    assert env == {"MIMALLOC_PURGE_DELAY": "10000"}


@pytest.mark.parametrize(
    "env, platform, modules, reason",
    [
        ({}, "linux", {}, "not Windows"),
        ({}, "darwin", {}, "not Windows"),
        ({"UNSLOTH_CPU_HEAP_REUSE": "0"}, "win32", {}, "UNSLOTH_CPU_HEAP_REUSE=0"),
        (
            {"MIMALLOC_PURGE_DELAY": "-1"},
            "win32",
            {},
            "MIMALLOC_PURGE_DELAY set by the environment",
        ),
        ({}, "win32", {"torch": object()}, "torch was imported first"),
    ],
)
def test_keeps_defaults(env, platform, modules, reason):
    m = _load()
    before = dict(env)
    engaged, why = m.keep_freed_cpu_memory_committed(env, platform, modules)
    assert not engaged and why == reason
    assert env == before


def test_runs_before_anything_imports_torch():
    # Only the stdlib-only import helpers (gc threshold, metadata cache) and stdlib imports may precede the call.
    body = ast.parse((ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")).body
    call = next(
        i
        for i, node in enumerate(body)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "_keep_freed_cpu_memory_committed"
    )
    early = {
        "_import_gc",
        "_import_metadata_cache",
        "_import_transformers_index",
        "_windows_refused_libraries",
        "_windows_without_scipy",
        "_windows_empty_cuda_mask",
        "_cpu_allocator_env",
    }
    for node in body[:call]:
        for sub in ast.walk(node):
            if isinstance(sub, ast.ImportFrom):
                assert sub.level == 1 and sub.module in early, ast.dump(sub)
            elif isinstance(sub, ast.Import):
                assert {a.name for a in sub.names} <= {
                    "os",
                    "importlib.util",
                    "platform",
                    "sys",
                }, ast.dump(sub)
    for name in early - {"_cpu_allocator_env"}:  # the helpers before it never import torch
        tree = ast.parse((ROOT / "unsloth" / f"{name}.py").read_text(encoding = "utf-8"))
        mods = {
            a.name.split(".")[0]
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for a in n.names
        }
        mods |= {
            (n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
        }
        assert not mods & {"torch", "transformers", "trl", "peft", "accelerate", "unsloth_zoo"}, (
            name,
            mods,
        )


_CHURN = textwrap.dedent("""
    import ctypes, os, sys, time
    from ctypes import wintypes
    {pre}
    import torch

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("a", "b", "c", "d", "e", "f", "g", "h")]

    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]

    def faults():
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PageFaultCount

    # One CPU full finetuning step's large buffers on Qwen3-0.6B shapes: the fp32 [V, H] head gradient and its bf16
    # cast, two fp32 [rows, V] logit chunks, 20 fp32 [3072, H] gradients. Allocated, first touched, freed; then the
    # gap to the next step.
    V, H = 151936, 1024
    src = torch.randn(80, V)
    rounds = []
    for _ in range(7):
        f0 = faults()
        gw = torch.empty(V, H).fill_(1.0)
        gb = gw.to(torch.bfloat16)
        l1 = src * 1.0
        l2 = l1 * 0.5
        gs = [torch.empty(3072, H).fill_(0.5) for _ in range(20)]
        del gw, gb, l1, l2, gs
        rounds.append(faults() - f0)
        time.sleep(0.05)
    rounds = sorted(rounds[2:])
    print("FAULTS", os.environ.get("MIMALLOC_PURGE_DELAY"), rounds[len(rounds) // 2])
""")


# Test-harness switches a user never sets: they pick unsloth's route, which is not under test here.
_ROUTE_ENV = (
    "UNSLOTH_IS_PRESENT",
    "UNSLOTH_ZOO_DISABLE_GPU_INIT",
    "UNSLOTH_ALLOW_CPU",
    "UNSLOTH_FORCE_GPU_PATH",
    "UNSLOTH_COMPILE_DISABLE",
)
# The setting happens before torch loads; a route that fails later (no accelerator) has still loaded torch after it.
_IMPORT_UNSLOTH = (
    "try:\n    import unsloth\nexcept Exception as e:\n    print('ROUTE', type(e).__name__)"
)


def _faults(pre, **env):
    env = {k: v for k, v in dict(os.environ, **env).items() if k not in _ROUTE_ENV}
    out = subprocess.run(
        [sys.executable, "-c", _CHURN.format(pre = pre)],
        capture_output = True,
        text = True,
        timeout = 600,
        cwd = str(ROOT),
        env = env,
    )
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("FAULTS")]
    assert out.returncode == 0 and line, out.stdout[-2000:] + out.stderr[-4000:]
    _, delay, n = line[-1].split()
    return delay, int(n)


@pytest.mark.skipif(
    sys.platform != "win32", reason = "torch's mimalloc CPU allocator: Windows wheels"
)
def test_import_unsloth_reuses_freed_buffers_on_windows(monkeypatch):
    pages = (151936 * 1024 * 6 + 80 * 151936 * 8 + 20 * 3072 * 1024 * 4) // 4096  # about 310K
    for k in list(os.environ):
        if k.startswith("MIMALLOC_"):
            monkeypatch.delenv(k)
    # Kill switch: mimalloc's defaults fault every round's buffer in again (shows the check can fail).
    delay, killed = _faults(_IMPORT_UNSLOTH, UNSLOTH_CPU_HEAP_REUSE = "0")
    assert delay == "None" and killed > pages // 4, (killed, pages)
    delay, reused = _faults(_IMPORT_UNSLOTH, UNSLOTH_CPU_HEAP_REUSE = "1")
    assert delay == "10000" and reused < pages // 16, (reused, pages)
