# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from unsloth_pwsh_runner import run_pwsh

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "Test-InstallerLaunch.ps1"
USE = SCRIPT.with_name("Test-InstalledStudio.ps1")
RELEASE = ROOT / ".github" / "workflows" / "release-desktop.yml"
WATCH = ROOT / ".github" / "workflows" / "windows-installer-reputation.yml"


def _load(path):
    return yaml.safe_load(path.read_text(encoding = "utf-8"))


@pytest.mark.parametrize(
    "job, scan, launch",
    [
        (
            "build",
            "Scan Windows bundles with Defender",
            "Start the Windows bundles like a user would",
        ),
        (
            "windows-installer",
            "Scan the signed combined installer with Defender",
            "Start the combined installer like a user would",
        ),
    ],
)
def test_every_windows_installer_is_started_before_anything_is_published(job, scan, launch):
    """The other checks get the file before this one is done; publishing waits for the whole job."""
    jobs = _load(RELEASE)["jobs"]
    steps = jobs[job]["steps"]
    names = [step.get("name") for step in steps]
    step = steps[names.index(launch)]
    assert names.index(scan) < names.index(launch)
    wait = next(s for s in jobs["publish-release"]["steps"] if "LEGS=(" in s.get("run", ""))["run"]
    legs = jobs[job].get("strategy", {}).get("matrix", {}).get("include", [{}])
    for leg in legs:
        name = jobs[job]["name"].replace("${{ matrix.label }}", leg.get("label", ""))
        assert f"'{name}'" in wait
    assert "continue-on-error" not in step and "continue-on-error" not in jobs[job]
    assert "Test-InstallerLaunch.ps1" in step["run"]
    assert step["env"]["ARTIFACT_PATHS"] == steps[names.index(scan)]["env"]["ARTIFACT_PATHS"]
    assert re.findall(r"exit \S+", step["run"]) == ["exit 0", "exit $code"]
    assert "-eq 2) { exit 0 }" in step["run"]


def test_the_released_installers_are_checked_again_after_publishing():
    workflow = _load(WATCH)
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"]
    assert workflow["permissions"] == {"contents": "read"}
    legs = workflow["jobs"]["start"]["strategy"]["matrix"]["include"]
    assert {(leg["guard"], leg["sac"]) for leg in legs} == {
        ("Defender", False),
        ("Smart App Control", True),
    }


@pytest.mark.parametrize(
    "reports, code",
    [
        ({"defender-1": False, "sac-1": False}, 0),
        ({"defender-1": True, "sac-1": False}, 1),
        ({"defender-1": False, "sac-1": True, "sac-2": False}, 1),
        # A machine that hung leaves no report: not checked, not refused.
        ({"defender-1": False}, 0),
        ({}, 0),
    ],
)
def test_only_a_refusal_turns_the_watch_red(tmp_path, reports, code):
    for name, refused in reports.items():
        folder = tmp_path / "reports" / f"verdict-{name}"
        folder.mkdir(parents = True)
        guard = "Defender" if name.startswith("defender") else "Smart App Control"
        row = {
            "guard": guard,
            "file": "a.exe",
            "refused": refused,
            "reason": "",
            "sha256": "0",
            "proven": True,
        }
        (folder / "verdict.json").write_text(json.dumps([row]), encoding = "utf-8")
        (folder / "tag.txt").write_text("v1", encoding = "utf-8")
    script = _load(WATCH)["jobs"]["verdict"]["steps"][-1]["run"]
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd = tmp_path,
        env = {**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        capture_output = True,
        text = True,
    )
    assert done.returncode == code, done.stderr
    summary = (tmp_path / "summary.md").read_text(encoding = "utf-8")
    assert ("**refused**" in summary) == bool(code)
    working = {n.split("-")[0] for n in reports}
    assert ("Not checked" in summary) == (working != {"defender", "sac"})


def test_the_watch_does_not_call_a_lenient_smart_app_control_clean(tmp_path):
    folder = tmp_path / "reports" / "verdict-sac-1"
    folder.mkdir(parents = True)
    row = {"guard": "Smart App Control", "file": "a.exe", "refused": False, "reason": "", "sha256": "0", "proven": False}  # fmt: skip
    (folder / "verdict.json").write_text(json.dumps([row]), encoding = "utf-8")
    (folder / "tag.txt").write_text("v1", encoding = "utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _load(WATCH)["jobs"]["verdict"]["steps"][-1]["run"]],
        cwd = tmp_path,
        env = {**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")},
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr
    assert "**Not checked:** Smart App Control" in done.stdout and "a.exe" not in done.stdout


def test_the_check_runs_installer_code_only_on_request_and_needs_working_controls():
    text = SCRIPT.read_text(encoding = "utf-8")
    assert "false, 4, IntPtr.Zero" in text, "the process is no longer created suspended"
    assert text.count("Start-Shell $file") == 1
    assert "Test-Install $Rows[0].path" in text and "if ($Install -and" in text
    verdict = text.index("$rows = @(foreach")
    assert text.index("$measured = Test-EicarRefused") < verdict
    assert text.index("$proven = Test-UnsignedRefused 12 -Refresh") < verdict
    assert text.index("if (-not ($measured -and $cloud))") < verdict
    # A pass counts only while the unsigned program is still refused.
    after = text.index("$proven = Test-UnsignedRefused 2")
    assert verdict < after < text.index("if ($Install -and") < text.index("if ($Report)")
    # Without this Defender removes GitHub's agent, and the machine hangs.
    agent = text.index("provjobd")
    assert agent < text.index("-DisableRealtimeMonitoring $false")
    for setting in (
        "-DisableBlockAtFirstSeen $false",
        "-SubmitSamplesConsent SendSafeSamples",
        "-CloudBlockLevel Default",
    ):
        assert setting in text, "the check no longer sees what a user's Defender does"
    # The EICAR string must not make this file a sample itself.
    assert "STANDARD-ANTIVIRUS-TEST-FILE!' +" in text and "7}$EICAR" not in text


@pytest.mark.parametrize("script", [SCRIPT, USE], ids = lambda path: path.name)
def test_windows_powershell_reads_the_scripts_too(script):
    assert script.read_bytes().isascii()


# (answers of each check in turn, -Recheck) -> refused
@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh is not installed")
@pytest.mark.parametrize(
    "answers, recheck, refused, asked",
    [
        ("A", 3, "False", 1),
        ("RRR", 3, "True", 3),
        ("RARR", 3, "True", 4),
        ("RAAA", 3, "False", 4),
        ("RRAA", 3, "False", 4),  # one more refusal is not enough
        ("R", 0, "True", 1),  # the Defender steps: a refusal counts at once
    ],
)
def test_one_unlucky_answer_is_not_a_refusal(tmp_path, answers, recheck, refused, asked):
    text = SCRIPT.read_text(encoding = "utf-8")
    start = text.index("function Resolve-Row")
    function = text[start : text.index("\n}\n", start) + 3]
    script = tmp_path / "t.ps1"
    script.write_text(
        f"""$guard = 'x'; $Recheck = {recheck}; $RecheckSeconds = 0; $script:n = 0
function Invoke-Check($Rows) {{ $a = '{answers}'[$script:n]; $script:n++; [pscustomobject]@{{ refused = $a -eq 'R'; reason = 'why' }} }}
{function}
$row = [pscustomobject]@{{ file = 'a.exe'; refused = $null; reason = ''; again = 0 }}
Resolve-Row $row
"RESULT $($row.refused) $script:n"
""",
        encoding = "utf-8",
    )
    done = run_pwsh(
        ["pwsh", "-NoProfile", "-File", str(script)], capture_output = True, text = True, timeout = 120
    )
    assert f"RESULT {refused} {asked}" in done.stdout, done.stdout + done.stderr


@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh is not installed")
@pytest.mark.parametrize("script", [SCRIPT, USE], ids = lambda path: path.name)
def test_the_script_parses(script):
    command = (
        "$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{script}', [ref]$null, [ref]$e); $e | ForEach-Object {{ $_.Message }}; exit $e.Count"
    )
    done = run_pwsh(
        ["pwsh", "-NoProfile", "-Command", command], capture_output = True, text = True, timeout = 120
    )
    assert done.returncode == 0, done.stdout
