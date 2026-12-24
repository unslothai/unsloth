# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every entry point that loads native libraries or starts Python children turns the loader's error boxes off.

The child gets a fake kernel32 whose mode starts at 0, the state of a program started from Explorer, so no test
depends on the mode pytest inherited and none can open a box.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason = "Windows error mode")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FAKE_KERNEL32 = """
import ctypes, runpy, sys
_real_windll = ctypes.WinDLL
mode = [0]

class _Kernel32:
    def __init__(self, real):
        self._real = real
    def __getattr__(self, name):
        return getattr(self._real, name)
    def GetErrorMode(self):
        return mode[0]
    def SetErrorMode(self, value):
        previous, mode[0] = mode[0], value
        return previous

def _windll(name, *args, **kwargs):
    dll = _real_windll(name, *args, **kwargs)
    return _Kernel32(dll) if str(name).lower() in ("kernel32", "kernel32.dll") else dll

ctypes.WinDLL = _windll
"""


def _error_mode_after(code: str) -> int:
    script = _FAKE_KERNEL32 + code + "\nprint('ERROR_MODE', mode[0])\n"
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd = _REPO_ROOT,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 180,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("ERROR_MODE ")]
    assert lines, done.stderr
    return int(lines[-1].split()[1])


def test_the_cli_console_script_turns_the_boxes_off():
    # Also the desktop app's `python -c` bootstrap, which sets argv[0] before importing the package.
    assert _error_mode_after("sys.argv = ['unsloth', 'studio']\nimport unsloth_cli") == 0x0001


def test_python_dash_m_unsloth_cli_turns_the_boxes_off():
    code = (
        "sys.argv = ['-m', 'studio']\n"
        "sys.orig_argv = [sys.executable, '-m', 'unsloth_cli', 'studio']\n"
        "import unsloth_cli"
    )
    assert _error_mode_after(code) == 0x0001


def test_a_host_that_imports_the_cli_keeps_its_error_mode():
    assert _error_mode_after("sys.argv = ['host.py']\nimport unsloth_cli") == 0


@pytest.mark.parametrize(
    "script, argument",
    [
        # An unknown flag exits before anything is installed.
        ("studio/install_python_stack.py", "--no-such-flag"),
        ("studio/backend/run.py", "--help"),
    ],
)
def test_a_script_run_directly_turns_the_boxes_off(script, argument):
    code = (
        f"sys.argv = [{script!r}, {argument!r}]\n"
        "try:\n"
        f"    runpy.run_path({script!r}, run_name = '__main__')\n"
        "except SystemExit:\n"
        "    pass"
    )
    assert _error_mode_after(code) == 0x0001
