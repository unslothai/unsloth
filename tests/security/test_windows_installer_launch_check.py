# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The released Windows installers are started, not only scanned (#25581)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "Test-InstallerLaunch.ps1"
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
def test_every_windows_installer_is_started_before_it_is_handed_to_publish(job, scan, launch):
    steps = _load(RELEASE)["jobs"][job]["steps"]
    names = [step.get("name") for step in steps]
    step = steps[names.index(launch)]
    assert names.index(scan) < names.index(launch)
    uploads = [
        i
        for i, s in enumerate(steps)
        if "upload-artifact" in s.get("uses", "")
        and s["with"]["name"].startswith("desktop-release-")
    ]
    assert uploads and names.index(launch) < min(uploads)
    assert "Test-InstallerLaunch.ps1" in step["run"]
    assert step["env"]["ARTIFACT_PATHS"] == steps[names.index(scan)]["env"]["ARTIFACT_PATHS"]
    # Only "cannot tell" is let through; a refusal keeps its non-zero exit.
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


def test_the_check_never_runs_installer_code_and_needs_working_controls():
    text = SCRIPT.read_text(encoding = "utf-8")
    assert "false, 4, IntPtr.Zero" in text, "the process is no longer created suspended"
    assert "Start-Process $file" not in text
    verdict = text.index("$rows = foreach")
    assert text.index("if (-not ($measured -and $cloud))") < verdict
    # The EICAR string must not make this file a sample itself.
    assert "STANDARD-ANTIVIRUS-TEST-FILE!' +" in text and "7}$EICAR" not in text


@pytest.mark.skipif(shutil.which("pwsh") is None, reason = "pwsh is not installed")
def test_the_script_parses():
    command = (
        "$e = $null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{SCRIPT}', [ref]$null, [ref]$e); $e | ForEach-Object {{ $_.Message }}; exit $e.Count"
    )
    done = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", command], capture_output = True, text = True, timeout = 120
    )
    assert done.returncode == 0, done.stdout
