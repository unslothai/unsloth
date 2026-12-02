# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm runtime defaults (PAL_DISABLE_SDMA=1, AMD_SERIALIZE_COPY=3) for processes that skip main.py.
CPU only, no torch import."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from utils.rocm_pal_env import (
    AMD_SERIALIZE_COPY_ENV,
    PAL_DISABLE_SDMA_ENV,
    apply_windows_rocm_runtime_defaults,
)

BACKEND = Path(__file__).resolve().parent.parent
ROCM = lambda: "2.11.0+rocm7.14.0"  # noqa: E731
CUDA = lambda: "2.11.0+cu128"  # noqa: E731


@pytest.mark.parametrize(
    "platform, version, expected",
    [
        ("win32", ROCM, {PAL_DISABLE_SDMA_ENV: "1", AMD_SERIALIZE_COPY_ENV: "3"}),
        ("win32", CUDA, {}),
        ("win32", lambda: None, {}),
        ("linux", ROCM, {}),
        ("linux", CUDA, {}),
        ("darwin", ROCM, {}),
    ],
)
def test_both_defaults_only_for_windows_rocm(platform, version, expected):
    env: dict = {}
    names = apply_windows_rocm_runtime_defaults(env, platform = platform, torch_version = version)
    assert env == expected
    assert sorted(names) == sorted(expected)


@pytest.mark.parametrize("name", [PAL_DISABLE_SDMA_ENV, AMD_SERIALIZE_COPY_ENV])
@pytest.mark.parametrize("value", ["0", "1", "3", ""])
def test_explicit_value_is_the_kill_switch(name, value):
    env = {name: value}
    names = apply_windows_rocm_runtime_defaults(env, platform = "win32", torch_version = ROCM)
    assert env[name] == value
    assert name not in names
    assert len(env) == 2  # the other default is still applied


def test_never_raises():
    def boom():
        raise RuntimeError("metadata broken")

    env: dict = {}
    assert apply_windows_rocm_runtime_defaults(env, platform = "win32", torch_version = boom) == []
    assert env == {}


def test_core_inference_applies_them_before_torch():
    """core/inference/__init__.py calls the helper at module scope and imports no torch before it."""
    tree = ast.parse((BACKEND / "core" / "inference" / "__init__.py").read_text(encoding = "utf-8"))
    call_line = torch_line = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "_apply_windows_rocm_runtime_defaults"
        ):
            call_line = node.lineno
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            )
            if any(n == "torch" or n.startswith("torch.") for n in names):
                torch_line = node.lineno if torch_line is None else min(torch_line, node.lineno)
    assert call_line is not None
    assert torch_line is None or call_line < torch_line


def _import_core_inference(prelude: str = "") -> str:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (PAL_DISABLE_SDMA_ENV, AMD_SERIALIZE_COPY_ENV)
    }
    code = (
        prelude + "import os, core.inference\n"
        f"print(os.environ.get({PAL_DISABLE_SDMA_ENV!r}), os.environ.get({AMD_SERIALIZE_COPY_ENV!r}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND,
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip().splitlines()[-1]


@pytest.mark.skipif(
    sys.platform == "win32", reason = "a Windows host with ROCm torch would legitimately set them"
)
def test_import_leaves_other_platforms_untouched():
    assert _import_core_inference() == "None None"


def test_import_sets_both_on_windows_rocm():
    """Spoofed Windows + ROCm torch: importing core.inference alone sets both variables."""
    prelude = (
        "import sys, importlib.metadata as md\n"
        "sys.platform = 'win32'\n"
        "_v = md.version\n"
        "md.version = lambda n: '2.11.0+rocm7.14.0' if n == 'torch' else _v(n)\n"
    )
    assert _import_core_inference(prelude) == "1 3"
