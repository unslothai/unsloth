# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""setup.ps1 installs Python 3.13 only when no Python is found, and keeps a supported one."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from unsloth_pwsh_runner import run_pwsh

SETUP_PS1 = Path(__file__).resolve().parents[2] / "studio" / "setup.ps1"
PWSH = shutil.which("pwsh")
pytestmark = pytest.mark.skipif(PWSH is None, reason = "PowerShell is unavailable")

STUBS = """
$CondaSkipPattern = 'conda'
$ReusedSetupPython = $null
function Write-StudioLine { param($Text, $ForegroundColor) [Console]::Out.WriteLine($Text) }
function substep { param($Text) [Console]::Out.WriteLine("USING $Text") }
function step { param($Label, $Text) [Console]::Out.WriteLine("USING $Text") }
function Exit-SetupFailure { param($Reason) [Console]::Out.WriteLine("FAILED $Reason"); exit 7 }
function Refresh-Environment { }
"""

WINGET = """
function winget {
    [Console]::Out.WriteLine("WINGET $args")
    $id = $args[[array]::IndexOf($args, '--id') + 1]
    $global:Installed = $id -replace '^Python\\.Python\\.', ''
    function global:python { "Python $global:Installed.0" }
}
"""


def _python_block() -> str:
    text = SETUP_PS1.read_text(encoding = "utf-8-sig")
    start = text.index("$HasPython = $null -ne (Get-Command python")
    return text[start : text.index("# Add user-scheme Python Scripts dir to PATH", start)]


def _run(tmp_path: Path, stubs: str):
    # An empty PATH hides the host's own py and python.
    return run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", STUBS + stubs + _python_block()],
        capture_output = True,
        text = True,
        env = {**os.environ, "PATH": str(tmp_path)},
        timeout = 120,
    )


def test_no_python_installs_313(tmp_path):
    result = _run(tmp_path, WINGET)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WINGET install -e --id Python.Python.3.13 " in result.stdout
    assert "USING Python 3.13.0" in result.stdout


@pytest.mark.parametrize("version", ["3.11.9", "3.12.10", "3.13.17"])
def test_a_supported_python_is_kept(tmp_path, version):
    result = _run(tmp_path, WINGET + f"function python {{ 'Python {version}' }}\n")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WINGET" not in result.stdout
    assert f"USING Python {version.rsplit('.', 1)[0]}" in result.stdout


@pytest.mark.parametrize("stubs", ["", "function python { 'Python 3.14.0' }\n"])
def test_the_manual_instruction_names_313(tmp_path, stubs):
    result = _run(tmp_path, stubs)
    assert result.returncode == 7, result.stdout + result.stderr
    assert "Install Python 3.13 from https://python.org/downloads/" in result.stdout
