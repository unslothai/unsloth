# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""NVIDIA's driver builds GPU code on one CPU thread unless CUDA_BINARY_LOADER_THREAD_COUNT says otherwise."""

import ast
import importlib.util
from pathlib import Path

import pytest

_PACKAGE = Path(__file__).resolve().parents[1] / "unsloth"
_ENV = "CUDA_BINARY_LOADER_THREAD_COUNT"


def _module():
    spec = importlib.util.spec_from_file_location(
        "cuda_build_threads_under_test", _PACKAGE / "_cuda_build_threads.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _set(
    monkeypatch,
    cpus,
    env,
    platform = "linux",
    quota = None,
):
    module = _module()
    monkeypatch.setattr(module, "_cpu_quota", lambda: quota)
    monkeypatch.setattr(module, "_usable_cpus", lambda: cpus)
    monkeypatch.setattr(module.sys, "platform", platform)
    module.build_gpu_code_on_several_threads(env)
    return env.get(_ENV)


@pytest.mark.parametrize(
    ("cpus", "expected"), [(64, "8"), (12, "8"), (8, "3"), (4, "2"), (3, None), (1, None)]
)
def test_part_of_the_cpus_at_most_8(monkeypatch, cpus, expected):
    assert _set(monkeypatch, cpus, {}) == expected


@pytest.mark.parametrize("value", ["0", "1", "16"])
def test_a_users_value_wins(monkeypatch, value):
    assert _set(monkeypatch, 12, {_ENV: value}) == value


@pytest.mark.parametrize(
    ("ranks", "expected"), [("2", "8"), ("4", "2"), ("8", None), ("junk", "8")]
)
def test_the_processes_of_one_launch_share_the_cpus(monkeypatch, ranks, expected):
    assert _set(monkeypatch, 24, {"LOCAL_WORLD_SIZE": ranks}) == expected


@pytest.mark.parametrize(
    ("quota", "env", "expected"),
    [
        (6.5, {}, "2"),
        (0.5, {}, None),
        (128.0, {}, "8"),
        (24.0, {"LOCAL_WORLD_SIZE": "4"}, "2"),
        (None, {"UNSLOTH_CPU_THREADS": "3"}, "3"),
        (None, {"UNSLOTH_CPU_THREADS": "1"}, None),
        (None, {"UNSLOTH_CPU_THREADS": "junk"}, "8"),
    ],
)
def test_a_container_limit_and_unsloth_cpu_threads_lower_it(monkeypatch, quota, env, expected):
    assert _set(monkeypatch, 64, env, quota = quota) == expected


@pytest.mark.parametrize(
    ("own", "files", "expected"),
    [
        ("0::/pod/box", {"pod/cpu.max": "150000 100000", "pod/box/cpu.max": "max 100000"}, 1.5),
        ("0::/../other", {"cpu.max": "400000 100000"}, 4.0),
        ("0::/", {"cpu.max": "max 100000"}, None),
        (
            "4:cpu,cpuacct:/docker/id\n0::/",
            {"cpu/cpu.cfs_quota_us": "200000", "cpu/cpu.cfs_period_us": "100000"},
            2.0,
        ),
        (
            "4:cpu,cpuacct:/box\n",
            {
                "cpu,cpuacct/box/cpu.cfs_quota_us": "300000",
                "cpu,cpuacct/box/cpu.cfs_period_us": "100000",
            },
            3.0,
        ),
        ("4:cpu:/", {"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, None),
        ("junk", {}, None),
    ],
)
def test_reads_the_container_limit(tmp_path, own, files, expected):
    (tmp_path / "self").write_text(own + "\n", encoding = "utf-8")
    for name, text in files.items():
        path = tmp_path / "cgroup" / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text + "\n", encoding = "utf-8")
    assert _module()._cpu_quota(str(tmp_path / "cgroup"), str(tmp_path / "self")) == expected


def test_an_unreadable_cpu_count_does_not_stop_the_import(monkeypatch):
    module = _module()

    def refused(*_):
        raise OSError("refused")

    monkeypatch.setattr(module.os, "process_cpu_count", refused, raising = False)
    monkeypatch.setattr(module.os, "sched_getaffinity", refused, raising = False)
    monkeypatch.setattr(module.os, "cpu_count", lambda: None)
    monkeypatch.setattr(module, "_cpu_quota", lambda: None)
    assert module.build_gpu_code_on_several_threads({}) is None


def test_not_on_a_mac(monkeypatch):
    assert _set(monkeypatch, 12, {}, platform = "darwin") is None


_REBUILD = "CUDA_SELECTIVE_DEVICE_CODE_RECOMPILE"


def _with_bitsandbytes(monkeypatch, platform, installed):
    module = _module()
    monkeypatch.setattr(module.sys, "platform", platform)
    find = module.importlib.machinery.PathFinder.find_spec
    monkeypatch.setattr(
        module.importlib.machinery.PathFinder,
        "find_spec",
        lambda name, *args: (
            (object() if installed else None) if name == "bitsandbytes" else find(name, *args)
        ),
    )
    return module


@pytest.mark.parametrize("env", [{}, {_REBUILD: ""}])
def test_the_driver_patches_older_gpu_code(monkeypatch, env):
    module = _with_bitsandbytes(monkeypatch, "linux", False)
    assert module.patch_gpu_code_instead_of_rebuilding(env) is True
    assert env[_REBUILD] == "DISABLED"


@pytest.mark.parametrize(
    ("platform", "stand_in", "patched"),
    [
        ("linux", None, False),
        ("linux", "0", False),
        ("linux", "1", True),
        ("win32", None, True),
        ("win32", "auto", True),
        ("win32", "0", False),
    ],
)
def test_bitsandbytes_is_rebuilt_for_the_card_where_it_runs(
    monkeypatch, platform, stand_in, patched
):
    module = _with_bitsandbytes(monkeypatch, platform, True)
    env = {} if stand_in is None else {"UNSLOTH_BNB_SHIM": stand_in}
    assert module.patch_gpu_code_instead_of_rebuilding(env) is patched
    assert env.get(_REBUILD) == ("DISABLED" if patched else None)


@pytest.mark.parametrize("value", ["DEFAULT", "FORCED", "DISABLED"])
def test_a_users_choice_between_patching_and_rebuilding_wins(value):
    env = {_REBUILD: value}
    assert _module().patch_gpu_code_instead_of_rebuilding(env) is False
    assert env == {_REBUILD: value}


def test_a_mac_has_no_nvidia_driver_to_tell(monkeypatch):
    module, env = _module(), {}
    monkeypatch.setattr(module.sys, "platform", "darwin")
    assert module.patch_gpu_code_instead_of_rebuilding(env) is False and env == {}


@pytest.mark.parametrize(
    "name", ["_build_gpu_code_on_several_threads", "_patch_gpu_code_instead_of_rebuilding"]
)
def test_unsloth_sets_it_before_torch_can_start_cuda(name):
    body = ast.parse((_PACKAGE / "__init__.py").read_text(encoding = "utf-8")).body
    calls = [
        n.lineno
        for n in body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", "") == name
    ]
    binds = [
        n.lineno
        for n in body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", "") == "_bind_local_cuda_device"
    ]
    assert len(calls) == 1 and len(binds) == 1 and calls[0] < binds[0]
