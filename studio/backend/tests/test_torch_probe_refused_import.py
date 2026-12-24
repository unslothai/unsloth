# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An `import torch` that Windows refuses by policy is not a broken torch: ask again, and never reinstall for it."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_STACK = Path(__file__).resolve().parents[2] / "install_python_stack.py"

_REFUSED = (
    "Traceback (most recent call last):\n"
    "OSError: [WinError 4551] An Application Control policy has blocked this file. "
    'Error loading "C:\\venv\\Lib\\site-packages\\torch\\lib\\c10.dll" or one of its dependencies.\n'
)
_REFUSED_GERMAN = (
    "OSError: [WinError 4551] Eine Anwendungssteuerungsrichtlinie hat diese Datei blockiert. "
    'Error loading "C:\\venv\\Lib\\site-packages\\torch\\lib\\c10.dll" or one of its dependencies.\n'
)
_BROKEN = "OSError: [WinError 126] The specified module could not be found.\n"
_BAD_SIGNATURE = (
    "OSError: [WinError 577] Windows cannot verify the digital signature for this file.\n"
)


@pytest.fixture(scope = "module")
def stack():
    """install_python_stack is loaded by path; it is a script, not a package module."""
    spec = importlib.util.spec_from_file_location("_unsloth_stack_refused_probe", _STACK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse = True)
def _fresh(stack, monkeypatch):
    stack._invalidate_torch_runtime_probe()
    monkeypatch.setattr(stack, "_TORCH_PROBE_REFUSED_DELAY_S", 0, raising = False)
    monkeypatch.setattr(stack, "_installed_torch_version_label", lambda: "2.9.0+rocm7.1")
    monkeypatch.setattr(stack, "_torch_hip_version_on_disk", lambda: "7.1")
    monkeypatch.setattr(stack, "_torch_version_py_value", lambda name: "", raising = False)
    yield
    stack._invalidate_torch_runtime_probe()


def _answers(stack, monkeypatch, *answers):
    """Each probe launch takes the next answer, the last one for ever: None imports, a string is the traceback."""
    launches = []

    def _run(argv, **kwargs):
        error = answers[min(len(launches), len(answers) - 1)]
        launches.append(argv)
        if error is None:
            line = stack._TORCH_PROBE_MARKER + "2.9.0+rocm7.1|7.1||\n"
            return subprocess.CompletedProcess(argv, 0, line, "")
        captured = kwargs.get("stderr") is subprocess.PIPE
        return subprocess.CompletedProcess(argv, 1, "", error if captured else None)

    monkeypatch.setattr(stack.subprocess, "run", _run)
    return launches


def test_a_refusal_is_asked_again_in_a_new_process(stack, monkeypatch):
    launches = _answers(stack, monkeypatch, _REFUSED, None)
    assert stack._probe_torch_runtime() == (True, True, "2.9.0+rocm7.1", "7.1", "")
    assert len(launches) == 2


@pytest.mark.parametrize("error", [_REFUSED, _REFUSED_GERMAN])
def test_a_lasting_refusal_keeps_the_installed_build(stack, monkeypatch, error):
    launches = _answers(stack, monkeypatch, error)
    assert stack._probe_torch_runtime() == (True, True, "2.9.0+rocm7.1", "7.1", "")
    assert len(launches) == 3


@pytest.mark.parametrize("error", [_BROKEN, _BAD_SIGNATURE])
def test_a_broken_torch_is_still_reported_at_once(stack, monkeypatch, error):
    launches = _answers(stack, monkeypatch, error)
    assert stack._probe_torch_runtime()[:2] == (True, False)
    assert len(launches) == 1


def test_the_windows_rocm_repair_does_not_reinstall_a_refused_torch(stack, monkeypatch):
    for name in (
        "UNSLOTH_ROCM_TORCH_INSTALLED",
        "UNSLOTH_TORCH_INDEX_URL",
        "UNSLOTH_TORCH_INDEX_FAMILY",
    ):
        monkeypatch.delenv(name, raising = False)
    _answers(stack, monkeypatch, _REFUSED)
    for name, value in (("IS_WINDOWS", True), ("IS_MACOS", False), ("_TORCH_BACKEND", "")):
        monkeypatch.setattr(stack, name, value)
    monkeypatch.setattr(stack, "_has_usable_nvidia_gpu", lambda: False)
    monkeypatch.setattr(stack, "_detect_windows_gfx_arch", lambda: "gfx1151")
    monkeypatch.setattr(stack, "_windows_routes_multiarch", lambda gfx: False)
    monkeypatch.setattr(stack, "_installed_rocm_wheel_family", lambda: None)
    monkeypatch.setattr(stack, "_install_bnb_windows_rocm", lambda: True)
    reinstalls = []
    monkeypatch.setattr(
        stack, "pip_install_try", lambda *args, **kwargs: reinstalls.append(args) or True
    )
    stack._ensure_rocm_torch()
    assert reinstalls == []
