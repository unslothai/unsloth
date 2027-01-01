#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""On any error everything runs. --plan runs before any install, so packaging may be missing."""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

try:
    from packaging.requirements import Requirement
    from packaging.version import InvalidVersion, Version
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.version import InvalidVersion, Version

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "consolidated-tests-ci.yml"
KEEP = "pyproject"  # runs the python floor gate; never left out
MAY_LEAVE_OUT = ("tlatest5-trl1latest",)
SENTINEL = "__from_pyproject__"
PACKAGES = ("transformers", "trl")
# All of unsloth/: unsloth_zoo's conftest imports it and patches torch, transformers and TRL.
ZOO_SUITE_INPUTS = (
    "unsloth/",
    "pyproject.toml",
    "studio/backend/requirements/",
    ".github/actions/core-cpu-setup/",
    ".github/actions/pip-cache-restore/",
    ".github/actions/pip-cache-save/",
    ".github/scripts/core_ci_plan.py",
    ".github/scripts/distributed_ci_plan.py",
    ".github/scripts/pytest_file_shard.py",
    ".github/scripts/retry-with-apt-lock.sh",
    ".github/scripts/zoo_ci_plan.py",
    ".github/scripts/zoo_files.py",
    ".github/scripts/zoo_ran_record.py",
    ".github/workflows/consolidated-tests-ci.yml",
    # The fused lm_head step and the llama.cpp smoke use this repo's conftest and CUDA spoof.
    "tests/_shared/",
    "tests/_zoo_aggressive_cuda_spoof.py",
    "tests/conftest.py",
)
PYTHON = "3.12"  # must match both Core jobs' setup-python


def legs(text: str) -> dict[str, dict[str, str]]:
    out = {}
    for name, transformers, trl in re.findall(
        r'- id: (\S+)\n(?:\s+(?:label:|#).*\n)*\s+transformers_spec: "([^"]+)"\n\s+trl_spec: "([^"]+)"',
        text,
    ):
        out.setdefault(name, {"transformers": transformers, "trl": trl})
    return out


def pyproject_requirement(package: str, text: str) -> str:
    """First pyproject requirement on ``package``, as .github/actions/core-cpu-setup picks it."""
    import tomllib

    project = tomllib.loads(text).get("project", {})
    declared = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        declared.extend(extra)
    return next((d for d in declared if Requirement(d).name.lower() == package), package)


def newest(requirement: str, releases: dict) -> str:
    from_spec = Requirement(requirement).specifier
    allowed = []
    for name, files in releases.items():
        try:
            version = Version(name)
        except InvalidVersion:
            continue
        usable = any(
            not f.get("yanked")
            and (
                not f.get("requires_python")
                or Requirement(f"x{f['requires_python']}").specifier.contains(PYTHON)
            )
            for f in files
        )
        if usable and not version.is_prerelease and from_spec.contains(version):
            allowed.append(version)
    return str(max(allowed))


def _releases(package: str) -> dict:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout = 30) as response:
        return json.load(response)["releases"]


def resolved(leg: dict[str, str], pyproject: str) -> dict[str, str]:
    return {
        p: pyproject_requirement(p, pyproject) if leg[p] == SENTINEL else leg[p] for p in PACKAGES
    }


def plan(
    workflow: str,
    pyproject: str,
    releases_of = _releases,
) -> list[dict]:
    known = legs(workflow)
    releases = {p: releases_of(p) for p in PACKAGES}
    picks = {
        name: {p: newest(spec, releases[p]) for p, spec in resolved(known[name], pyproject).items()}
        for name in (KEEP, *MAY_LEAVE_OUT)
    }
    print(json.dumps(picks), file = sys.stderr)
    return [{"combo": {"id": name}} for name in MAY_LEAVE_OUT if picks[name] == picks[KEEP]]


def check(name: str, workflow: str, pyproject: str) -> list[str]:
    from importlib.metadata import version
    return [
        f"{p} {version(p)} is outside {spec}"
        for p, spec in resolved(legs(workflow)[name], pyproject).items()
        if not Requirement(spec).specifier.contains(version(p), prereleases = True)
    ]


def zoo_inputs(event: str, changed: list[str]) -> set[str]:
    """The ZOO_SUITE_INPUTS a run may change; all of them when it is not a pull request."""
    if event != "pull_request" or not changed:
        return set(ZOO_SUITE_INPUTS)
    return {
        entry
        for path in changed
        for entry in ZOO_SUITE_INPUTS
        if (path.startswith(entry) if entry.endswith("/") else path == entry)
    }


ZOO_ANSWERS = {
    "--zoo-suite": bool,
    # zoo_ci_plan.py can pick the test files: nothing but unsloth/ changes.
    "--zoo-affected": lambda inputs: inputs == {"unsloth/"},
    # The llama.cpp build imports unsloth_zoo alone.
    "--llama-cpp": lambda inputs: bool(inputs - {"unsloth/"}),
}


def _changed() -> list[str]:
    import subprocess
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"],
        cwd = REPO,
        check = True,
        capture_output = True,
        text = True,
    ).stdout
    return [path for path in out.split("\0") if path]


def main(argv: list[str]) -> int:
    texts = (
        WORKFLOW.read_text(encoding = "utf-8"),
        (REPO / "pyproject.toml").read_text(encoding = "utf-8"),
    )
    if argv[:1] == ["--check"] and len(argv) == 2:
        for entry in json.loads(argv[1]):
            wrong = check(entry["combo"]["id"], *texts)
            if wrong:
                print(
                    f"::error::{entry['combo']['id']} was left out of this run, but this leg does not cover it: {wrong}"
                )
                return 1
            print(f"this leg also covers {entry['combo']['id']}")
        return 0
    if argv == ["--plan"]:
        try:
            print(json.dumps(plan(*texts)))
        except Exception as e:  # noqa: BLE001 - PyPI down, a new spec shape: run every leg
            print(
                f"::warning::could not compare the Core legs, running all of them: {type(e).__name__}: {e}",
                file = sys.stderr,
            )
            print("[]")
        return 0
    if len(argv) == 2 and argv[0] in ZOO_ANSWERS:
        try:
            inputs = zoo_inputs(argv[1], _changed() if argv[1] == "pull_request" else [])
        except Exception as e:  # noqa: BLE001 - no parent commit, git missing: run everything
            print(
                f"::warning::could not read what this pull request changes, running the unsloth_zoo suite: {e}",
                file = sys.stderr,
            )
            inputs = set(ZOO_SUITE_INPUTS)
        print("true" if ZOO_ANSWERS[argv[0]](inputs) else "false")
        return 0
    print(
        "usage: core_ci_plan.py --plan | --check EXCLUDE_JSON | --zoo-suite | --zoo-affected | --llama-cpp EVENT",
        file = sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
