# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""install.ps1 imports torch, and with it numpy: under Smart App Control the signed copies must be there first."""

import json
import os
import shutil
from pathlib import Path

import pytest
from unsloth_pwsh_runner import run_pwsh

INSTALL = Path(__file__).resolve().parents[3] / "install.ps1"
SHELL = shutil.which("pwsh") or shutil.which("powershell")

_SCRIPT = r"""
Set-StrictMode -Version Latest
$text = [IO.File]::ReadAllText($env:INSTALL)
$ast = [System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$null, [ref]$null)
$wanted = 'Use-SignedLibraries', 'ConvertTo-TorchFlavorTag', 'Get-InstalledTorchTag', 'Get-InstalledTorchVersion'
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    if ($f.Name -in $wanted) { . ([scriptblock]::Create($f.Extent.Text)) }
}
$calls = [System.Collections.Generic.List[string]]::new()
function substep { param($Message, $Color) $calls.Add("said $Message") }
function Test-SmartAppControlOn { $env:SAC -eq '1' }
function Invoke-BoundedPythonProbe { param($PythonExe, $Code)
    $calls.Add('torch')
    [pscustomobject]@{ Ok = $true; Output = '2.14.1+cu126'; Error = ''; TimedOut = $false } }
function fake-python { $calls.Add("client $($args[1])"); $env:CLIENT_SAYS }
Set-Alias -Name $env:PYTHON -Value fake-python
$RepoRoot = $env:REPO
$answer = & $env:PROBE -PythonExe $env:PYTHON
@{ answer = @($answer); calls = @($calls) } | ConvertTo-Json -Compress
"""


def _run(
    tmp_path,
    probe,
    *,
    sac = "1",
    installed = True,
    repo = False,
    says = "2 files replaced",
):
    site = tmp_path / "venv" / "Lib" / "site-packages"
    checkout = tmp_path / "checkout"
    for root, wanted in ((site, installed), (checkout, repo)):
        (root / "unsloth").mkdir(parents = True)
        if wanted:
            (root / "unsloth" / "_windows_signed_files.py").touch()
    python = tmp_path / "venv" / "Scripts" / "python.exe"
    python.parent.mkdir()
    python.touch()
    script = tmp_path / "run.ps1"
    script.write_text(_SCRIPT)
    env = {
        "INSTALL": str(INSTALL),
        "PYTHON": str(python),
        "PROBE": probe,
        "SAC": sac,
        "REPO": str(checkout) if repo else "",
        "CLIENT_SAYS": says,
    }
    done = run_pwsh(
        [SHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        env = {**os.environ, **env},
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    kinds = [call.split(" ")[0] for call in result["calls"]]
    return result["answer"], kinds, result["calls"]


pytestmark = pytest.mark.skipif(SHELL is None, reason = "needs PowerShell")


@pytest.mark.parametrize(
    "probe, answer",
    [("Get-InstalledTorchTag", "cu126"), ("Get-InstalledTorchVersion", "2.14.1+cu126")],
)
def test_signed_copies_come_before_torch(tmp_path, probe, answer):
    got, kinds, _ = _run(tmp_path, probe)
    assert kinds == ["client", "said", "torch"]
    assert got == [answer]


def test_nothing_runs_without_smart_app_control(tmp_path):
    got, kinds, _ = _run(tmp_path, "Get-InstalledTorchTag", sac = "0")
    assert kinds == ["torch"]
    assert got == ["cu126"]


def test_an_unsloth_without_the_client_still_installs(tmp_path):
    got, kinds, _ = _run(tmp_path, "Get-InstalledTorchTag", installed = False)
    assert kinds == ["torch"]
    assert got == ["cu126"]


def test_a_checkout_brings_its_own_client(tmp_path):
    _, kinds, calls = _run(tmp_path, "Get-InstalledTorchTag", installed = False, repo = True)
    assert kinds[0] == "client"
    assert "checkout" in calls[0]


def test_nothing_replaced_says_nothing(tmp_path):
    _, kinds, _ = _run(tmp_path, "Get-InstalledTorchTag", says = "0 files replaced")
    assert kinds == ["client", "torch"]
