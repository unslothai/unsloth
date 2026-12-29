# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""git waits forever on a stalled download, so a retry loop around it never gets its next attempt."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
GITHUB = REPO_ROOT / ".github"

LIMIT = "GIT_HTTP_LOW_SPEED_LIMIT"
TIME = "GIT_HTTP_LOW_SPEED_TIME"
LONGEST_STALL_SECONDS = 120

# A package or repository fetched over git, not a fetch inside the checkout.
_DOWNLOAD = re.compile(r"git\+https://|\bgit clone\b|\bremote add origin\b")

EXEMPT = {
    # Maintained separately, with its own install steps.
    "distributed-cpu-ci.yml",
}


def _download_steps() -> list[tuple[str, dict]]:
    """Each step that downloads with git, with the environment it runs in."""
    found = []
    files = [*GITHUB.glob("workflows/*.yml"), *GITHUB.glob("actions/*/action.yml")]
    for path in sorted(files):
        if path.name in EXEMPT:
            continue
        doc = yaml.safe_load(path.read_text(encoding = "utf-8"))
        jobs = doc.get("jobs") or {"action": doc.get("runs") or {}}
        for job_id, job in jobs.items():
            for step in job.get("steps") or []:
                run = "\n".join(
                    line
                    for line in str(step.get("run") or "").splitlines()
                    if not line.lstrip().startswith("#")
                )
                if not _DOWNLOAD.search(run):
                    continue
                env = {
                    **(doc.get("env") or {}),
                    **(job.get("env") or {}),
                    **(step.get("env") or {}),
                }
                name = path.name if "jobs" in doc else f"{path.parent.name}/{path.name}"
                found.append((f"{name}: {job_id}: {step.get('name', '<unnamed>')}", env))
    return found


@pytest.mark.parametrize("env", [pytest.param(env, id = name) for name, env in _download_steps()])
def test_a_stalled_git_download_gives_up(env: dict) -> None:
    limit, seconds = int(env.get(LIMIT, 0)), int(env.get(TIME, 0))
    assert limit > 0 and 0 < seconds <= LONGEST_STALL_SECONDS, (
        f"set {LIMIT} and {TIME} (at most {LONGEST_STALL_SECONDS}s): without both, git "
        f"waits on a stalled connection until the job is cancelled, and no retry runs"
    )


def test_the_guard_sees_the_downloads() -> None:
    names = [name for name, _ in _download_steps()]
    assert len(names) >= 8, names
    assert any(name.startswith("core-cpu-setup/") for name in names), names
