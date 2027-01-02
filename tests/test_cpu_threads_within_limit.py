# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torch starts a thread per core of the machine, also in a container that may use only a few of them."""

import ast
import importlib.util
import os
import pathlib
import subprocess
import sys
import textwrap
import types

import pytest

psutil = pytest.importorskip("psutil")
torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1] / "unsloth"
SET_BY_USERS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "UNSLOTH_CPU_THREADS")
OTHERS = (
    "UNSLOTH_CPU_THREADS_WITHIN_LIMIT",
    "UNSLOTH_CPU_OPTIMIZER_STEP_THREADS",
    "LOCAL_RANK",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "GOMP_CPU_AFFINITY",
    "KMP_AFFINITY",
)


def _load(name, path):
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT)]
    inner = types.ModuleType(f"{name}.optimizers")
    inner.__path__ = [str(ROOT / "optimizers")]
    sys.modules.update({name: package, f"{name}.optimizers": inner})
    full = f"{name}.{path}"
    spec = importlib.util.spec_from_file_location(full, ROOT / f"{path.replace('.', '/')}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def machine(monkeypatch):
    """A machine of 24 cores / 48 logical CPUs; torch is a stand-in that only counts."""
    for name in (*SET_BY_USERS, *OTHERS):
        monkeypatch.delenv(name, raising = False)
    limits = _load("_thr", "_cpu_thread_limit")

    class Machine:
        module, asked = limits, []

        def set(
            self,
            quota = None,
            visible = 48,
            threads = 24,
        ):
            self.threads, self.asked = threads, []
            torch_ = types.ModuleType("torch")
            torch_.get_num_threads = lambda: self.threads
            torch_.set_num_threads = lambda n: (self.asked.append(n), setattr(self, "threads", n))
            monkeypatch.setitem(sys.modules, "torch", torch_)
            monkeypatch.setattr(limits, "_cpu_quota", lambda: quota)
            monkeypatch.setattr(limits.os, "cpu_count", lambda: 48)
            monkeypatch.setattr(psutil, "cpu_count", lambda logical = True: 48 if logical else 24)
            if visible is None:  # Windows, macOS
                monkeypatch.delattr(limits.os, "sched_getaffinity", raising = False)
            else:
                monkeypatch.setattr(
                    limits.os, "sched_getaffinity", lambda pid: set(range(visible)), raising = False
                )
            return limits.keep_torch_within_the_cpu_limit

    yield Machine()
    for name in [n for n in sys.modules if n == "_thr" or n.startswith("_thr.")]:
        del sys.modules[name]


@pytest.mark.parametrize(
    "quota, visible, threads, want",
    [
        (2.0, 48, 24, 2),
        (6.6, 48, 24, 6),
        (0.5, 48, 24, 1),
        (7.68, 48, 48, 7),  # torch without MKL: one thread per logical CPU
        (None, 4, 24, 4),
        (12.0, 4, 24, 4),
        (6.0, None, 24, 6),
    ],
)
def test_torch_takes_no_more_threads_than_the_limit(machine, quota, visible, threads, want):
    assert machine.set(quota, visible, threads)() == want
    assert machine.asked == [want]


@pytest.mark.parametrize(
    "quota, visible, threads",
    [
        (None, 48, 24),  # no limit
        (None, 48, 48),
        (48.0, 48, 24),  # a quota of the whole machine
        (32.0, 48, 24),  # above torch's count
        (24.0, 48, 24),
        (None, 32, 24),
        (None, None, 24),  # Windows and macOS: neither a cgroup nor an affinity
        (None, None, 48),
        (4.0, 48, 1),  # a data loader worker
        (4.0, 48, 3),
    ],
)
def test_nothing_changes_without_a_limit_below_the_count(machine, quota, visible, threads):
    assert machine.set(quota, visible, threads)() is None
    assert machine.asked == []


@pytest.mark.parametrize("name", SET_BY_USERS)
def test_a_users_thread_count_stays(machine, monkeypatch, name):
    fit = machine.set(2.0)
    monkeypatch.setenv(name, "24")
    assert fit() is None and machine.asked == []
    assert machine.module.cpu_limit() is None


def test_a_call_of_set_num_threads_before_the_import_stays(machine):
    assert machine.set(2.0, threads = 10)() is None
    assert machine.asked == []
    assert machine.module.cpu_limit() is None


def test_one_switch_brings_everything_back(machine, monkeypatch):
    fit = machine.set(2.0)
    monkeypatch.setenv("UNSLOTH_CPU_THREADS_WITHIN_LIMIT", "0")
    assert fit() is None and machine.asked == []
    assert machine.module.cpu_limit() is None


def test_a_second_import_changes_nothing(machine):
    fit = machine.set(4.0)
    assert fit() == 4
    machine.threads = 24  # the user's own choice, later
    assert fit() is None and machine.threads == 24
    again = _load("_thr", "_cpu_thread_limit")
    assert again.keep_torch_within_the_cpu_limit() is None and machine.threads == 24


def test_the_count_of_a_launcher_is_not_the_users(machine, monkeypatch):
    fit = machine.set(4.0, threads = 1)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert machine.module.cpu_limit() is None
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert machine.module.cpu_limit() == 4
    assert fit() is None and machine.asked == []


def test_a_pinned_main_thread_is_not_taken_for_a_limit(machine, monkeypatch):
    monkeypatch.setenv("OMP_PROC_BIND", "true")
    assert machine.set(None, visible = 1)() is None
    assert machine.set(6.0, visible = 1)() == 6


def _engine(
    machine,
    monkeypatch,
    visible = 48,
):
    monkeypatch.delitem(sys.modules, "torch")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(visible)), raising = False)
    step = _load("_thr", "optimizers.cpu_offload_step")
    monkeypatch.setitem(sys.modules, "_thr._cpu_thread_limit", machine.module)
    return step


@pytest.mark.parametrize(
    "quota, visible, threads, trials",
    [
        (None, 48, 23, [47, 23]),  # as before
        (None, 8, 3, [7, 3]),
        (6.6, 48, 6, [6]),
        (2.0, 48, 2, [2]),
        (30.0, 48, 23, [30, 23]),
        (48.0, 48, 23, [47, 23]),
    ],
)
def test_the_step_in_ram_never_tries_more_than_the_limit(
    machine, monkeypatch, quota, visible, threads, trials
):
    machine.set(quota, visible)
    step = _engine(machine, monkeypatch, visible)
    assert step.cpu_step_threads() == threads
    engine = types.SimpleNamespace(threads = step.cpu_step_threads())
    assert step.CpuStepEngine._trial_counts(engine) == trials


def test_the_step_in_ram_keeps_a_users_count(machine, monkeypatch):
    machine.set(2.0)
    step = _engine(machine, monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "24")
    assert step.cpu_step_threads() == 23
    monkeypatch.delenv("OMP_NUM_THREADS")
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_THREADS", "40")
    assert step.cpu_step_threads() == 40


@pytest.mark.parametrize(
    "quota, one, each_of_two", [(None, None, 48), (6.6, 6, 3), (1.0, 1, 1), (48.0, None, 48)]
)
def test_llama_quantize_gets_the_limit(machine, monkeypatch, quota, one, each_of_two):
    machine.set(quota)
    source = (ROOT / "save.py").read_text(encoding = "utf-8")
    save = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "save_to_gguf"
    )
    body = [ast.get_source_segment(source, n) for n in save.body]
    first = next(i for i, text in enumerate(body) if text.startswith("n_cpus = psutil.cpu_count()"))
    last = next(i for i, text in enumerate(body) if text.startswith("if thread_limit is not None"))
    lines = "\n".join(textwrap.dedent(text) for text in body[first : last + 1])
    scope = {"psutil": psutil, "__package__": "_thr", "__name__": "_thr.save"}
    exec(lines, scope)
    assert scope["thread_limit"] == one
    assert max(1, scope["n_cpus"] // 2) == each_of_two
    assert "_quantize_one(quant_method, thread_limit)" in source


def test_real_torch_in_a_new_process():
    code = f"""
import sys, types, torch
before = torch.get_num_threads()
package = types.ModuleType("u"); package.__path__ = [{str(ROOT)!r}]; sys.modules["u"] = package
from u import _cpu_thread_limit as limits
limits._cpu_quota = lambda: 1.0
print(before, limits.keep_torch_within_the_cpu_limit(), torch.get_num_threads())
"""
    env = {k: v for k, v in os.environ.items() if k not in (*SET_BY_USERS, *OTHERS)}
    out = subprocess.run(
        [sys.executable, "-c", code], env = env, capture_output = True, text = True, timeout = 300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    before, fitted, after = out.stdout.split()
    assert (fitted, after) == (("1", "1") if int(before) > 1 else ("None", before))


def test_the_gpu_import_asks_before_anything_compiles():
    source = (ROOT / "_gpu_init.py").read_text(encoding = "utf-8")
    at = source.index("keep_torch_within_the_cpu_limit()")
    assert source.index("raise _CPUBackendSelected()") < at < source.index("compile_threads")
