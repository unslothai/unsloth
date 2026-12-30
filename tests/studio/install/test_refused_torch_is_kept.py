# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A PyTorch that Windows refuses (error 4551) is not broken: an update must not install the same file again."""

import json
import os
import shutil
from pathlib import Path

import pytest
from unsloth_pwsh_runner import run_pwsh

SETUP = Path(__file__).resolve().parents[3] / "studio" / "setup.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell")
REFUSED = "OSError: [WinError 4551] Blocked. Error loading shm.dll or one of its dependencies."
BROKEN = "OSError: [WinError 126] The specified module could not be found."

_SCRIPT = r"""
Set-StrictMode -Version Latest
$text = [IO.File]::ReadAllText($env:SETUP)
$ast = [System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$null, [ref]$null)
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    if ($f.Name -like '*-VenvTorch*') { . ([scriptblock]::Create($f.Extent.Text)) }
}
$block = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.IfStatementAst] -and
    $n.Extent.Text -match '^if \(Test-Path -LiteralPath \$VenvPyExe\) \{\s*\$_verProbe = ' }, $true)
$said = [System.Collections.Generic.List[string]]::new()
function substep { param($Message, $Color) $said.Add($Message) }
function Invoke-BoundedPythonProbe { param($PythonExe, $Code)
    [pscustomobject]@{ Ok = $false; Output = ''; Error = $env:PROBE_ERROR; TimedOut = $false } }
$VenvDir = $env:VENV
$VenvPyExe = Join-Path $VenvDir 'python.exe'
$installedTorchTag = $null
$shouldRebuild = $false
$script:TorchImportDefinitivelyFailed = $false
. ([scriptblock]::Create($block.Extent.Text))
@{ tag = $installedTorchTag; rebuild = $shouldRebuild; reinstall = $script:TorchImportDefinitivelyFailed
   said = $said -join ' ' } | ConvertTo-Json -Compress
"""


@pytest.mark.skipif(SHELL is None, reason = "needs PowerShell")
@pytest.mark.parametrize(
    "error, build, tag, rebuild, reinstall",
    [
        (REFUSED, "cu126", "cu126", False, False),
        (REFUSED, "cpu", "cpu", False, False),
        (REFUSED, "rocm7.14.0", "rocm", False, False),
        (BROKEN, "cu126", "cu126", False, True),
        (BROKEN, "cpu", None, True, False),
    ],
)
def test_a_refused_torch_is_kept(tmp_path, error, build, tag, rebuild, reinstall):
    torch = tmp_path / "Lib" / "site-packages" / "torch"
    torch.mkdir(parents = True)
    (torch / "version.py").write_text(f"__version__ = '2.14.1+{build}'\n")
    (tmp_path / "python.exe").touch()
    script = tmp_path / "run.ps1"
    script.write_text(_SCRIPT)
    env = {"SETUP": str(SETUP), "VENV": str(tmp_path), "PROBE_ERROR": error}
    done = run_pwsh(
        [SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        env = {**os.environ, **env},
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert (result["tag"], result["rebuild"], result["reinstall"]) == (tag, rebuild, reinstall)
    assert ("Windows blocked" in result["said"]) is (error == REFUSED)
