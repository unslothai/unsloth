# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"

# Not anchored on engine names: the defect is apt running at all.
_WITH_DEPS = re.compile(r"playwright\s+install\b[^\n]*--with-deps")


def _run_steps(path: Path):
    doc = yaml.safe_load(path.read_text()) or {}
    for job_name, job in (doc.get("jobs") or {}).items():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if not isinstance(step, dict):
                continue
            run = step.get("run")
            if isinstance(run, str):
                yield job_name, step.get("name", "<unnamed>"), run


def _workflow_files() -> list[Path]:
    return sorted(WORKFLOWS.glob("*.yml"))


@pytest.mark.parametrize("path", _workflow_files(), ids = lambda p: p.name)
def test_no_workflow_installs_playwright_browsers_with_deps(path: Path) -> None:
    offenders = [
        f"{path.name}::{job}::{step}"
        for job, step, run in _run_steps(path)
        if _WITH_DEPS.search(run)
    ]
    assert not offenders, (
        "`playwright install --with-deps` runs apt-get update inside itself, "
        "bypassing the shared retry helper, the 20s transfer cap and "
        "APT_ACQUIRE_RETRIES: '0'. Download the engine, probe by launching it, "
        "and call `playwright install-deps` only when the probe fails -- see the "
        "`Install Chromium for browser smokes` step in studio-frontend-ci.yml. "
        f"Offending steps: {offenders}"
    )


def test_the_guard_can_see_the_pattern_it_forbids() -> None:
    for body in (
        "python3 -m playwright install --with-deps chromium",
        "python -m playwright install --with-deps chromium firefox webkit",
        "playwright install --with-deps",
        "playwright install chromium --with-deps",
    ):
        assert _WITH_DEPS.search(body), body


def test_the_guard_does_not_fire_on_the_supported_shape() -> None:
    for body in (
        "python3 -m playwright install chromium",
        "python -m playwright install-deps chromium",
        "python scripts/scan_packages.py --with-deps requirements.txt",
    ):
        assert not _WITH_DEPS.search(body), body


def test_at_least_one_workflow_installs_playwright_browsers() -> None:
    installers = [
        f"{path.name}::{step}"
        for path in _workflow_files()
        for _job, step, run in _run_steps(path)
        if re.search(r"playwright\s+install\b", run)
    ]
    assert installers, (
        "no workflow step runs `playwright install`; either the suite moved or "
        "this guard is no longer reading the workflows it thinks it is"
    )
