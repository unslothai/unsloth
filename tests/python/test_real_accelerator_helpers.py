# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The helpers in tests/_shared/real_accelerator.py agree with each other and with Unsloth."""

import ast
import textwrap
from pathlib import Path

import real_accelerator as ra

_DEVICE_TYPE_PY = Path(__file__).resolve().parents[2] / "unsloth" / "device_type.py"


def _get_device_type_returns() -> set[str]:
    tree = ast.parse(_DEVICE_TYPE_PY.read_text(encoding = "utf-8"))
    func = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "get_device_type"
    )
    return {
        n.value.value
        for n in ast.walk(func)
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Constant)
    }


def test_unsloth_device_types_follow_get_device_type():
    # "hip" is ROCm, which torch reports as "cuda"; "cpu" and "mlx" are not torch accelerators.
    names = _get_device_type_returns()
    expected = {"cuda" if n == "hip" else n for n in names} - {"cpu", "mlx"}
    assert set(ra.UNSLOTH_DEVICE_TYPES) == expected, names


def test_nvidia_and_rocm_split_the_cuda_family():
    assert ra.has_real_cuda() == (ra.has_real_nvidia() or ra.has_real_rocm())
    assert not (ra.has_real_nvidia() and ra.has_real_rocm())


def test_the_unsloth_device_is_a_real_accelerator_or_cpu():
    device_type = ra.unsloth_device_type()
    assert (device_type != "cpu") == ra.has_real_unsloth_accelerator()
    if device_type != "cpu":
        assert device_type == ra.real_accelerator_type()


def test_feature_helpers_answer_on_the_device():
    if not ra.has_real_unsloth_accelerator():
        return
    graph = ra.device_graph()
    assert graph is None or type(graph).__module__.startswith("torch")
    backend = ra.device_collective_backend()
    assert backend is None or isinstance(backend, str)


def test_accel_prefers_torch_accelerator(monkeypatch):
    import torch

    marker = object()
    monkeypatch.setattr(
        torch, "accelerator", type("A", (), {"synchronize": marker})(), raising = False
    )
    assert ra.accel.synchronize is marker


def test_accel_falls_back_to_the_device_module_on_older_torch(monkeypatch):
    import types

    import torch

    module = types.SimpleNamespace(
        synchronize = object(), current_device = object(), mem_get_info = object()
    )
    monkeypatch.delattr(torch, "accelerator", raising = False)
    monkeypatch.setattr(ra, "device_module", lambda: module)
    assert ra.accel.synchronize is module.synchronize
    assert ra.accel.current_device_index is module.current_device
    assert ra.accel.get_memory_info is module.mem_get_info


def _defines_accel(script):
    """The script binds accel itself (accel = ..., import ... as accel, def accel)."""
    try:
        tree = ast.parse(textwrap.dedent(script))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "accel" and isinstance(node.ctx, ast.Store):
            return True
        if isinstance(node, ast.alias) and (node.asname or node.name) == "accel":
            return True
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == "accel":
            return True
    return False


def test_no_subprocess_script_uses_accel():
    # accel exists only in the test's own process; a script a test runs in a child (python -c) must not use it.
    tests = Path(__file__).resolve().parents[1]
    found = []
    for path in sorted(tests.rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding = "utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "accel." in node.value
            ):
                if "import" in node.value and "\n" in node.value and not _defines_accel(node.value):
                    found.append(f"{path.relative_to(tests)}:{node.lineno}")
    assert not found, found
