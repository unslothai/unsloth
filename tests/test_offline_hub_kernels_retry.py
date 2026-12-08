# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""transformers >= 5.24 kernelizes every load by default; offline (local_files_only) with the Hub kernel not cached,
the kernels package raised and the whole load failed (Inkling 2 / Qwen4 GGUF runs on transformers 5.27)."""

import ast
import re
import types
from pathlib import Path

import pytest

LOADER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "loader.py"
_NAMES = {
    "_OFFLINE_KERNEL_MISS",
    "_offline_kernel_miss",
    "_from_pretrained_without_offline_kernels",
}
_MISS = (
    "Version 7 of 'kernels-community/mamba-ssm' is not available in the local cache and Hugging Face Hub is in "
    "offline mode. Download the kernel while online first, or pass an explicit `revision=<commit>`."
)


def _helpers():
    """The real helpers compiled from loader.py source, without importing unsloth."""
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in _NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _NAMES for t in n.targets))
    ]
    assert len(nodes) == 3
    fake_torch = types.SimpleNamespace(cuda = types.SimpleNamespace(is_available = lambda: False))
    ns = {"re": re, "torch": fake_torch}
    exec(compile(ast.Module(body = nodes, type_ignores = []), str(LOADER), "exec"), ns)
    return ns["_from_pretrained_without_offline_kernels"]


class _Loads:
    def __init__(self, error = None):
        self.calls, self.error = [], error

    def __call__(self, cls, *args, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("use_kernels", None) is not False and self.error is not None:
            raise self.error
        return "model"


def test_offline_kernel_miss_retries_without_kernels():
    load = _Loads(ValueError(_MISS))
    out = _helpers()(load, object, ("repo",), {"local_files_only": True})
    assert out == "model"
    assert load.calls == [
        {"local_files_only": True},
        {"local_files_only": True, "use_kernels": False},
    ]


def test_trust_lookup_failure_retries_without_kernels():
    # Seen online on Windows (transformers 5.27) when the Hub refused unauthenticated requests.
    trust = (
        "Kernel repository 'kernels-community/activation' could not verify publisher trust status. Set "
        "trust_remote_code=True or add the repository ID to the trust_remote_code allowlist to allow loading "
        "kernels from untrusted sources."
    )
    load = _Loads(ValueError(trust))
    assert _helpers()(load, object, (), {}) == "model"
    assert load.calls == [{}, {"use_kernels": False}]


def test_chained_miss_is_found():
    try:
        try:
            raise ValueError(_MISS)
        except ValueError as inner:
            raise RuntimeError("kernelize failed") from inner
    except RuntimeError as outer:
        error = outer
    load = _Loads(error)
    assert _helpers()(load, object, (), {}) == "model"
    assert len(load.calls) == 2


def test_explicit_use_kernels_is_not_overridden():
    load = _Loads(ValueError(_MISS))
    with pytest.raises(ValueError, match = "offline mode"):
        _helpers()(load, object, (), {"use_kernels": True})
    assert len(load.calls) == 1


def test_other_errors_propagate_once():
    load = _Loads(ValueError("something else"))
    with pytest.raises(ValueError, match = "something else"):
        _helpers()(load, object, (), {})
    assert len(load.calls) == 1


def test_patch_installed_on_import():
    tree = ast.parse(LOADER.read_text(encoding = "utf-8"))
    calls = [
        n.value.func.id
        for n in tree.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
    ]
    assert "_patch_from_pretrained_offline_kernels" in calls
