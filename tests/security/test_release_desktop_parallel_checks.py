# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The checks of a desktop release start as soon as their file is signed, and publishing waits for all."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "fetch-release-files.sh"
X64, UNIVERSAL = "Build Windows (x64)", "Package Windows installer"


def _jobs():
    path = ROOT / ".github" / "workflows" / "release-desktop.yml"
    return yaml.safe_load(path.read_text(encoding = "utf-8"))["jobs"]


def _order(job, *names):
    steps = [step.get("name", step.get("uses", "")) for step in job["steps"]]
    places = [steps.index(name) for name in names]
    assert places == sorted(places), names


def test_signed_files_are_handed_over_before_their_own_checks():
    jobs = _jobs()
    _order(
        jobs["build"],
        "Build Windows app",
        "Verify every executable in the Windows bundles is signed",
        "Stage release assets",
        "Upload signed release assets",
        "Scan Windows bundles with Defender",
        "Start the Windows bundles like a user would",
    )
    _order(
        jobs["windows-installer"],
        "Fetch NSIS",
        "Fetch the two signed native installers",
        "Package and sign both architectures",
        "Upload the signed combined installer",
        "Scan the signed combined installer with Defender",
        "Start the combined installer like a user would",
    )


def test_publishing_still_waits_for_every_job_that_checks_something():
    jobs = _jobs()
    wait = next(
        step
        for step in jobs["publish-release"]["steps"]
        if step.get("name") == "Wait for the build matrix"
    )["run"]
    legs = re.search(r"^LEGS=\((.*)\)$", wait, re.M)[1]
    for entry in jobs["build"]["strategy"]["matrix"]["include"]:
        assert f"'Build {entry['label']}'" in legs
    for job in ("windows-installer", "virustotal-windows", "smart-app-control"):
        assert f"'{jobs[job]['name']}'" in legs


def test_an_upload_can_be_repeated_when_a_check_after_it_failed():
    uploads = [
        step
        for job in _jobs().values()
        for step in job.get("steps", [])
        if str(step.get("with", {}).get("name", "")).startswith("desktop-release-")
    ]
    assert len(uploads) == 2
    assert all(step["with"]["overwrite"] is True for step in uploads)


def test_the_script_knows_the_jobs_and_files_by_their_real_names():
    jobs, script = _jobs(), SCRIPT.read_text(encoding = "utf-8")
    known = dict(re.findall(r"^    (windows-\w+)\) job='(.+)' ;;$", script, re.M))
    made = {
        entry["artifact"]: f"Build {entry['label']}"
        for entry in jobs["build"]["strategy"]["matrix"]["include"]
        if entry["artifact"].startswith("windows-")
    }
    assert known == {**made, "windows-universal": jobs["windows-installer"]["name"]}
    for job in jobs.values():
        for step in job.get("steps", []):
            if "fetch-release-files.sh" in step.get("run", ""):
                assert job["permissions"]["actions"] == "read"
                assert step["env"]["GH_TOKEN"] == "${{ github.token }}"


FAKE_GH = '''#!{python}
import json, pathlib, sys
here = pathlib.Path(__file__).parent
now = int((here / "clock").read_text())
story = json.loads((here / "story.json").read_text())
args = " ".join(sys.argv[1:])
with open(here / "calls", "a") as calls:
    print(now, args, file = calls)
def at(rows):
    """The last entry whose time has come."""
    return [row for row in rows if row[0] <= now][-1:]
if "run download" in args:
    sys.exit(0)
if now < story.get("outage", 0):
    sys.exit(1)
if "/jobs?" in args:
    for name, rows in story["jobs"].items():
        for _, status, conclusion, began in at(rows):
            print(name, status, conclusion, began, sep = "\\t")
elif "/artifacts?" in args:
    for name, rows in story["files"].items():
        if "name=desktop-release-" + name in args:
            for _, created in at(rows):
                print(created)
'''


def _fetch(
    tmp_path,
    story,
    *names,
    minutes = 60,
):
    (tmp_path / "gh").write_text(FAKE_GH.replace("{python}", sys.executable))
    (tmp_path / "date").write_text(f'#!/bin/sh\ncat "{tmp_path}/clock"\n')
    (tmp_path / "sleep").write_text(
        f'#!/bin/sh\necho $(( $(cat "{tmp_path}/clock") + $1 )) > "{tmp_path}/next"\n'
        f'mv "{tmp_path}/next" "{tmp_path}/clock"\n'
    )
    for tool in ("gh", "date", "sleep"):
        (tmp_path / tool).chmod(0o755)
    (tmp_path / "clock").write_text("0")
    (tmp_path / "story.json").write_text(json.dumps(story))
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "7",
    }
    done = subprocess.run(
        ["bash", str(SCRIPT), str(minutes), str(tmp_path / "out"), *names],
        env = env,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    calls = (tmp_path / "calls").read_text().splitlines()
    return done, int((tmp_path / "clock").read_text()), calls


bash = pytest.mark.skipif(
    shutil.which("bash") is None or os.name == "nt", reason = "needs a POSIX shell"
)
RUNNING = [0, "in_progress", "none", "2027-01-01T10:00:00Z"]


@bash
def test_a_file_is_fetched_while_the_checks_of_its_job_still_run(tmp_path):
    story = {
        "jobs": {X64: [RUNNING], UNIVERSAL: [RUNNING]},
        "files": {
            "windows-x64": [[700, "2027-01-01T10:11:40Z"]],
            "windows-universal": [[760, "2027-01-01T10:12:40Z"]],
        },
    }
    done, clock, calls = _fetch(tmp_path, story, "windows-x64", "windows-universal")
    assert done.returncode == 0, done.stdout
    assert 760 <= clock <= 800
    assert sum("run download" in call for call in calls) == 2
    # GitHub allows 1,000 calls an hour for the whole repository.
    assert len(calls) < 50


@bash
@pytest.mark.parametrize("conclusion", ["failure", "cancelled"])
def test_a_failed_build_ends_the_wait(tmp_path, conclusion):
    story = {
        "jobs": {X64: [RUNNING, [300, "completed", conclusion, RUNNING[3]]]},
        "files": {"windows-x64": [[200, "2027-01-01T10:03:20Z"]]},
    }
    story["files"] = {}
    done, clock, _ = _fetch(tmp_path, story, "windows-x64")
    assert done.returncode == 1 and f"'{X64}' did not succeed ({conclusion})" in done.stdout
    assert clock <= 420


@bash
def test_a_job_that_runs_again_is_waited_for_and_its_old_file_is_not_used(tmp_path):
    again = "2027-01-01T12:00:00Z"
    story = {
        "jobs": {X64: [[0, "queued", "none", again], [200, "in_progress", "none", again]]},
        "files": {"windows-x64": [[0, "2027-01-01T10:11:40Z"], [900, "2027-01-01T12:14:00Z"]]},
    }
    done, clock, _ = _fetch(tmp_path, story, "windows-x64")
    assert done.returncode == 0 and 900 <= clock <= 960


@bash
def test_a_job_not_run_again_hands_over_what_it_made(tmp_path):
    story = {
        "jobs": {X64: [[0, "completed", "success", RUNNING[3]]]},
        "files": {"windows-x64": [[0, "2027-01-01T10:11:40Z"]]},
    }
    done, clock, _ = _fetch(tmp_path, story, "windows-x64")
    assert done.returncode == 0 and clock == 0


@bash
def test_trouble_with_the_api_is_waited_out_and_a_missing_file_is_said(tmp_path):
    story = {
        "outage": 400,
        "jobs": {X64: [RUNNING, [900, "completed", "success", RUNNING[3]]]},
        "files": {},
    }
    done, clock, _ = _fetch(tmp_path, story, "windows-x64")
    assert done.returncode == 1 and "succeeded without uploading windows-x64" in done.stdout
    assert clock < 1100
    story["jobs"] = {X64: [RUNNING]}
    done, clock, _ = _fetch(tmp_path, story, "windows-x64", minutes = 30)
    assert done.returncode == 1 and "did not arrive in 30 minutes" in done.stdout
