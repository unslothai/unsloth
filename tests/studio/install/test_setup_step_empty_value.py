# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""setup.ps1's status line survives a tool that prints nothing.

Smart App Control blocks Git for Windows ARM64's own DLLs, so `git --version` prints nothing and
`step "git" "$(git --version)"` used to abort the whole Studio setup on a mandatory empty value.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SETUP_PS1 = REPO_ROOT / "studio" / "setup.ps1"
PWSH = shutil.which("pwsh")

HARNESS = r"""
$ErrorActionPreference = 'Stop'
$tokens = $null; $errs = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:SETUP_PS1, [ref]$tokens, [ref]$errs)
$fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'step' }, $true)
. ([scriptblock]::Create($fn.Extent.Text))
function Write-StudioStdoutMirror { param($Line) Write-Output $Line }
$script:StudioStdoutRedirected = $true
step "git" "$(& { })"
step "cmake" ""
step "git" "git version 2.56.1"
"""


@pytest.mark.skipif(PWSH is None, reason = "pwsh is not installed")
def test_an_empty_tool_version_is_reported_not_fatal():
    proc = subprocess.run(
        [PWSH, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", HARNESS],
        capture_output = True,
        text = True,
        timeout = 120,
        env = {"SETUP_PS1": str(SETUP_PS1), "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr
    lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
    assert lines == [
        "git            found, but it did not run",
        "cmake          found, but it did not run",
        "git            git version 2.56.1",
    ], proc.stdout
