# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The helpers in tests/_shared/real_accelerator.py agree with each other and with Unsloth."""

import ast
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
