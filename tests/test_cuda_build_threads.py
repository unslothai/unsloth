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
):
    module = _module()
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


def test_not_on_a_mac(monkeypatch):
    assert _set(monkeypatch, 12, {}, platform = "darwin") is None


def test_unsloth_sets_it_before_torch_can_start_cuda():
    body = ast.parse((_PACKAGE / "__init__.py").read_text(encoding = "utf-8")).body
    calls = [
        n.lineno
        for n in body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", "") == "_build_gpu_code_on_several_threads"
    ]
    binds = [
        n.lineno
        for n in body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and getattr(n.value.func, "id", "") == "_bind_local_cuda_device"
    ]
    assert len(calls) == 1 and len(binds) == 1 and calls[0] < binds[0]
