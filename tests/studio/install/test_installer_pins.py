# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""install.sh and install.ps1 resolve with the pins of the wheel they just installed, and without them where that fails."""

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from unsloth_pwsh_runner import run_pwsh

from studio import install_python_stack as ips

ROOT = Path(__file__).resolve().parents[3]
PWSH = shutil.which("pwsh") or shutil.which("powershell")
WRITE = "--write-installer-constraints"
CORE = {"unsloth": "2026.12.18", "unsloth-zoo": "2026.12.15"}

needs_pwsh = pytest.mark.skipif(PWSH is None, reason = "needs PowerShell")


def _pins(
    monkeypatch,
    tmp_path,
    *,
    windows = False,
    arm64 = False,
    **installed,
):
    installed = {**CORE, **installed}

    def version(name):
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(ips, "IS_WINDOWS", windows)
    monkeypatch.setattr(ips, "_is_win_arm64_interpreter", lambda: arm64)
    target = tmp_path / "pins.txt"
    before = sorted(ips.REQ_ROOT.rglob("*"))
    ips._write_installer_constraints(str(target))
    assert sorted(ips.REQ_ROOT.rglob("*")) == before
    rows = [line.split(" #", 1)[0].strip() for line in target.read_text("utf-8").splitlines()]
    return [Requirement(row) for row in rows if row and not row.startswith("#")]


def _allows(
    reqs,
    name,
    version,
    python = "3.13",
):
    env = {"python_version": python, "sys_platform": "linux", "platform_machine": "x86_64"}
    found = [r for r in reqs if r.name.lower().replace("_", "-") == name]
    live = [r for r in found if r.marker is None or r.marker.evaluate(env)]
    assert live, name
    return all(r.specifier.contains(version, prereleases = True) for r in live)


def test_the_pins_of_the_dependency_pass_reach_the_installer(monkeypatch, tmp_path):
    reqs = _pins(monkeypatch, tmp_path, torchvision = "0.25.0")
    # uv refuses a constraint with an extra, and a URL would be a source of its own.
    assert not [r for r in reqs if r.extras or r.url]
    for file in (
        "single-env/constraints.txt",
        "extras-no-deps.txt",
        "studio.txt",
        "diffusers-pin.txt",
    ):
        for line in (ips.REQ_ROOT / file).read_text("utf-8").splitlines():
            if re.match(r"[A-Za-z]", line):
                assert Requirement(line.split(" #", 1)[0]) in reqs, line
    assert _allows(reqs, "datasets", "4.3.0")
    # Without these uv may settle a conflict with an older release of the core pair.
    for name, version in CORE.items():
        assert str(next(r for r in reqs if r.name == name).specifier) == f"=={version}"
    assert not [r for r in reqs if r.name == "triton-windows"]


def test_a_newer_torchvision_gets_the_datasets_that_the_pass_installs(monkeypatch, tmp_path):
    reqs = _pins(monkeypatch, tmp_path, torchvision = "0.26.0+cu128")
    assert _allows(reqs, "datasets", "4.8.4") and not _allows(reqs, "datasets", "4.3.0")


@pytest.mark.parametrize(
    "torch, arm64, spec",
    [
        ("2.11.0+cu128", False, "<3.7"),
        ("2.14.1+cu130", False, "<3.9,>=3.8"),
        ("2.14.1+cu130", True, "<3.9,>=3.8.0.post28"),
        ("2.12.0+rocm7.2", False, "<3.9,>=3.8"),
        ("2.14.1+cpu", False, None),
        ("2.14.1+xpu", False, None),
    ],
)
def test_windows_gets_the_triton_of_its_torch(monkeypatch, tmp_path, torch, arm64, spec):
    reqs = _pins(monkeypatch, tmp_path, windows = True, arm64 = arm64, torch = torch)
    found = [str(r.specifier) for r in reqs if r.name == "triton-windows"]
    assert found == ([] if spec is None else [spec])


@needs_pwsh
def test_the_triton_ranges_are_those_of_setup_ps1(tmp_path):
    torches = [f"2.{minor}.{patch}" for minor in range(6, 20) for patch in (0, 1)]
    script = tmp_path / "ranges.ps1"
    script.write_text(
        r"""
$ast = [System.Management.Automation.Language.Parser]::ParseInput([IO.File]::ReadAllText($env:SETUP), [ref]$null, [ref]$null)
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    if ($f.Name -in 'Get-TritonWindowsSpec', 'Get-TritonWindowsRocmSpec') { . ([scriptblock]::Create($f.Extent.Text)) }
}
$rows = foreach ($t in ($env:TORCHES -split ' ')) {
    , @($t, (Get-TritonWindowsSpec -TorchVersion $t), (Get-TritonWindowsSpec -TorchVersion $t -WinArm64 $true), (Get-TritonWindowsRocmSpec -TorchVersion $t))
}
ConvertTo-Json -Compress -InputObject @($rows)
""",
        encoding = "utf-8",
    )
    env = {**os.environ, "SETUP": str(ROOT / "studio" / "setup.ps1"), "TORCHES": " ".join(torches)}
    done = run_pwsh(
        [PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        env = env,
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    rows = json.loads(done.stdout.strip().splitlines()[-1])
    assert [row[0] for row in rows] == torches
    for torch, x64, arm64, rocm in rows:
        ours = (
            ips._triton_windows_range(f"{torch}+cu128", False),
            ips._triton_windows_range(f"{torch}+cu128", True),
            ips._triton_windows_range(f"{torch}+rocm7.2", False),
        )
        want = tuple(spec and spec.removeprefix("triton-windows") for spec in (x64, arm64, rocm))
        assert ours == want, torch


# What the installers run. A line per command; $FAIL names the one that fails.
_FAKE = """import os, sys
args = " ".join(sys.argv[1:])
if "{write}" in args:
    open(sys.argv[-1], "w").write("pins")
if "-c" in sys.argv:
    assert open(sys.argv[sys.argv.index("-c") + 1]).read() == "pins"
with open(os.environ["CALLS"], "a") as f:
    f.write(args + "\\n")
sys.exit(os.environ.get("FAIL", "none") in args)
""".format(write = WRITE)


def _calls(path):
    lines = path.read_text().splitlines() if path.exists() else []
    shown = []
    for line in lines:
        # A PowerShell function, which stands in for uv here, does not get to see a bare `--`.
        line = re.sub(r" --python \S+| --(?= )", "", line)
        shown.append(re.sub(r"(-c|--overrides|" + WRITE + r") \S+", r"\1 FILE", line))
    return shown


def _run_sh(tmp_path, **env):
    source = (ROOT / "install.sh").read_text("utf-8")
    start = source.index(
        '        _unsloth_install_pkg="$PACKAGE_NAME"\n        if [ "$PACKAGE_NAME" = "unsloth" ]'
    )
    branch = source[
        start : source.index('\n    fi\n    [ -n "$_UNSLOTH_TORCH_OVERRIDES" ] && rm', start)
    ]
    helpers = "_write_studio_pins|_drop_studio_pins|_pinned_attempt"
    helpers = re.findall(rf"(?ms)^(?:{helpers})\(\) \{{\n.*?^\}}\n", source)
    fake = tmp_path / "fake.py"
    fake.write_text(_FAKE)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("uv", "python"):
        (bin_dir / name).write_text(f'#!/bin/sh\nexec "$REAL_PYTHON" "{fake}" "$@"\n')
        (bin_dir / name).chmod(0o755)
    script = tmp_path / "run.sh"
    script.write_text(
        "set -e\nsubstep() { :; }\n"
        'run_install_cmd() { shift; "$@" || { _UNSLOTH_MIRROR_SPARE=; return 1; }; }\n'
        'run_install_cmd_retry() { shift; [ "${_UNSLOTH_MIRROR_SPARE:-}" = "${WANT_SPARE:-}" ] && "$@"; }\n'
        + "".join(helpers)
        + f'_VENV_PY="{bin_dir}/python"\n_unsloth_zoo_install_spec="unsloth-zoo>=2026.12.15"\n'
        + '_UNSLOTH_TORCH_OVERRIDES=/overrides\n: "${OS:=linux}" "${PACKAGE_NAME:=unsloth}"\n'
        + branch
        + "\n"
    )
    calls, temp = tmp_path / "calls", tmp_path / "tmp"
    temp.mkdir()
    clean = {
        k: v for k, v in os.environ.items() if k not in ("UV_CONSTRAINT", "OS", "PACKAGE_NAME")
    }
    clean |= {"PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "TMPDIR": str(temp)}
    clean |= {"REAL_PYTHON": sys.executable, "CALLS": str(calls), **env}
    done = subprocess.run(["sh", str(script)], env = clean, capture_output = True, text = True)
    assert not list(temp.iterdir())
    return done.returncode, _calls(calls)


def _run_ps1(tmp_path, **env):
    fake = tmp_path / "fake.py"
    fake.write_text(_FAKE)
    script = tmp_path / "run.ps1"
    script.write_text(
        r"""
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseInput([IO.File]::ReadAllText($env:INSTALL), [ref]$null, [ref]$null)
$wanted = 'Remove-UnslothTempFileQuietly', 'Get-UvSafeRequirementsPath', 'New-StudioPinsFile', 'Invoke-PinnedAttempt'
foreach ($f in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) {
    if ($f.Name -in $wanted) { . ([scriptblock]::Create($f.Extent.Text)) }
}
function substep {}
function Invoke-InstallCommand {
    param([ScriptBlock]$Command, [string]$Label)
    & $Command | Out-Null
    if ($LASTEXITCODE) { $env:_UNSLOTH_MIRROR_SPARE = '' }
    [int]$LASTEXITCODE
}
function Invoke-InstallCommandRetry {
    param([ScriptBlock]$Command, [string]$Label)
    if ("$env:_UNSLOTH_MIRROR_SPARE" -ne "$env:WANT_SPARE") { return 9 }
    Invoke-InstallCommand -Label $Label $Command
}
function New-UnslothTorchOverridesFile { param($PythonExe) $f = [IO.Path]::GetTempFileName(); $f }
function fake { & $env:REAL_PYTHON $env:FAKE @args }
$script:UvExe = 'fake'; $VenvPython = 'fake'
$_unslothZooInstallSpec = 'unsloth-zoo>=2026.12.15'; $_typerCapSpec = 'typer<0.29'
$PackageName = if ($env:PACKAGE_NAME) { $env:PACKAGE_NAME } else { 'unsloth' }
$branch = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.IfStatementAst] -and $n.ElseClause -and
    $n.ElseClause.Extent.Text -match '-Label "install unsloth" ' -and $n.ElseClause.Extent.Text -notmatch 'install unsloth \(auto' }, $true) |
    Sort-Object { $_.ElseClause.Extent.Text.Length } | Select-Object -Last 1
. ([scriptblock]::Create($branch.ElseClause.Extent.Text.Trim('{', '}')))
exit $baseInstallExit
""",
        encoding = "utf-8",
    )
    calls, temp = tmp_path / "calls", tmp_path / "tmp"
    temp.mkdir()
    clean = {k: v for k, v in os.environ.items() if k not in ("UV_CONSTRAINT", "PACKAGE_NAME")}
    clean |= {k: str(temp) for k in ("TMPDIR", "TEMP", "TMP")}
    clean |= {"INSTALL": str(ROOT / "install.ps1"), "FAKE": str(fake), "CALLS": str(calls), **env}
    clean["REAL_PYTHON"] = sys.executable
    done = run_pwsh(
        [PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        env = clean,
        capture_output = True,
        text = True,
    )
    assert not done.stderr.strip(), done.stderr
    assert not [p for p in temp.iterdir() if p.is_file() and not p.name.startswith("__PS")]
    return done.returncode, _calls(calls)


INSTALLERS = [
    pytest.param(
        _run_sh,
        id = "install.sh",
        marks = pytest.mark.skipif(os.name == "nt", reason = "install.sh does not run on Windows"),
    ),
    pytest.param(_run_ps1, id = "install.ps1", marks = needs_pwsh),
]
FETCH = (
    "pip install --no-deps --upgrade-package unsloth --upgrade-package unsloth-zoo "
    "unsloth unsloth-zoo>=2026.12.15"
)


def _plain(calls):
    """The resolve of an installer that knows no pins."""
    return [c for c in calls if not re.search(f"--no-deps|{WRITE}|-c FILE", c)]


@pytest.mark.parametrize("run", INSTALLERS)
def test_a_fresh_install_resolves_with_the_pins_of_its_own_wheel(run, tmp_path):
    code, calls = run(tmp_path)
    assert code == 0
    assert calls[0] == FETCH
    assert calls[1].endswith(f"-I -m studio.install_python_stack {WRITE} FILE")
    assert "-c FILE" in calls[2] and "--overrides FILE" in calls[2] and " unsloth" in calls[2]
    assert len(calls) == 3


@pytest.mark.parametrize("run", INSTALLERS)
@pytest.mark.parametrize("broken, before", [("--no-deps", 1), (WRITE, 2), (" -c ", 3)])
def test_the_old_command_runs_when_the_pins_do_not_work(run, tmp_path, broken, before):
    # A failed attempt uses up the mirror, which the old command may need.
    spare = "pypi|UV_DEFAULT_INDEX=https://mirror"
    code, calls = run(tmp_path, FAIL = broken, _UNSLOTH_MIRROR_SPARE = spare, WANT_SPARE = spare)
    assert code == 0
    assert len(calls) == before + 1 and _plain(calls) == [calls[-1]]
    assert "--overrides FILE" in calls[-1] and "--upgrade-package unsloth " in calls[-1]


@pytest.mark.parametrize("run", INSTALLERS)
@pytest.mark.parametrize("env", [{"UV_CONSTRAINT": "mine.txt"}, {"PACKAGE_NAME": "other"}])
def test_an_own_constraint_or_package_keeps_the_old_command(run, tmp_path, env):
    code, calls = run(tmp_path, **env)
    assert code == 0 and calls == _plain(calls) and len(calls) == 1


@pytest.mark.skipif(os.name == "nt", reason = "install.sh does not run on Windows")
def test_a_mac_keeps_the_old_command(tmp_path):
    code, calls = _run_sh(tmp_path, OS = "macos")
    assert code == 0 and calls == _plain(calls) and len(calls) == 1
