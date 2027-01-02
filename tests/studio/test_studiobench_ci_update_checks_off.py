# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An update card shown mid-run covers controls and times out clicks."""

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
SWITCH = "UNSLOTH_DISABLE_UPDATE_CHECK"
_BROWSER = re.compile(r"playwright install|-m studiobench|studiobench\.")
_DRIVES = re.compile(r"python3? \S*playwright_\w+\.py|run-studio-[\w-]*(?:browser|lane)\.sh")
KNOWN = {
    ("studio-ui-smoke.yml", "ui-smoke"),
    ("studio-windows-ui-smoke.yml", "ui-smoke"),
    ("studio-mac-ui-smoke.yml", "ui-smoke"),
    ("studiobench-ci.yml", "liveness"),
    ("studiobench-ui-parity.yml", "arms"),
}


def _browser_jobs():
    found = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        jobs = yaml.safe_load(path.read_text(encoding = "utf-8")).get("jobs") or {}
        for name, job in jobs.items():
            runs = " ".join(str(step.get("run", "")) for step in job.get("steps") or [])
            boots = "boot-studio" in runs and "playwright" in runs.lower()
            if boots or _BROWSER.search(runs):
                found[(path.name, name)] = job
    return found


def test_discovery_still_finds_the_ui_lanes():
    missing = KNOWN - set(_browser_jobs())
    assert (
        not missing
    ), f"no longer recognised as browser jobs: {sorted(missing)}; update this guard"


@pytest.mark.parametrize("key", sorted(_browser_jobs()), ids = lambda k: f"{k[0]}:{k[1]}")
def test_every_browser_job_turns_update_checks_off(key):
    workflow, name = key
    job = _browser_jobs()[key]
    env = job.get("env") or {}
    drivers = [s for s in job.get("steps") or [] if _DRIVES.search(str(s.get("run", "")))]
    # A job that also runs API phases sets it only where a browser runs, so those keep the check.
    own = drivers and all(str((s.get("env") or {}).get(SWITCH)) == "1" for s in drivers)
    assert str(env.get(SWITCH)) == "1" or own, (
        f"{workflow} job {name!r} drives a browser without {SWITCH}=1, so a release published "
        "mid-run can put an update card over the controls its scripts click"
    )
    for step in job.get("steps", []):
        step_env = step.get("env") or {}
        assert (
            SWITCH not in step_env or str(step_env[SWITCH]) == "1"
        ), f"{workflow} job {name!r} step {step.get('name')!r} sets {SWITCH} back on"


def test_the_switch_is_what_the_backend_reads():
    source = (REPO / "studio" / "backend" / "utils" / "update_status.py").read_text(
        encoding = "utf-8"
    )
    assert f'"{SWITCH}"' in source
