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

# A package or repository fetched over git, not a fetch inside the checkout. A --local install
# or update fetches unsloth-zoo.
_DOWNLOAD = re.compile(
    r"git\+https://|\bgit clone\b|\bremote add origin\b|\bgit fetch\b.*https://"
    r"|\binstall\.(?:sh|ps1)\b.*--local\b|\bstudio update\b.*--local\b"
)
_SCRIPT = re.compile(r"\.github/scripts/[\w./-]+\.sh")

EXEMPT = {
    # Maintained separately, with its own install steps.
    "distributed-cpu-ci.yml",
}


def _commands(script: str) -> str:
    """The script without comment lines and with continued lines joined."""
    lines = [line for line in script.splitlines() if not line.lstrip().startswith("#")]
    return re.sub(r"\\\n\s*", " ", "\n".join(lines))


def _downloads(run: str) -> bool:
    run = _commands(run)
    scripts = [REPO_ROOT / name for name in _SCRIPT.findall(run)]
    texts = [run, *(_commands(p.read_text(encoding = "utf-8")) for p in scripts if p.is_file())]
    return any(_DOWNLOAD.search(text) for text in texts)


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
                if not _downloads(str(step.get("run") or "")):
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
    assert any(name.startswith("install-unsloth-local/") for name in names), names
    assert any(name.startswith("interrupted-install-ci.yml") for name in names), names


@pytest.mark.parametrize("kernel", ["kaggle_t4_ci", "kaggle_studio_ci"])
def test_the_kaggle_kernels_give_up_too(kernel: str) -> None:
    source = (GITHUB / "scripts" / kernel / "build_kernel.py").read_text(encoding = "utf-8")
    env = dict(re.findall(r'^os\.environ\["(GIT_HTTP_\w+)"\] = "(\d+)"$', source, re.M))
    test_a_stalled_git_download_gives_up(env)
