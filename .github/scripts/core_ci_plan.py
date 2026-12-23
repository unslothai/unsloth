#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Leaves out a Core CI leg that would install the same transformers and TRL as the pyproject leg.

The "latest" leg exists for the days when a release is newer than what pyproject allows. On every other day
its two specs pick the versions the pyproject leg picks, and both legs run the same tests on the same packages.
``--plan`` (resolve job) prints the matrix exclude list; anything unexpected prints an empty one, so every leg runs.
``--check LEG`` (pyproject leg, after the install) fails if the installed versions are not what LEG asks for.
Standard library plus packaging (pip's own copy will do)."""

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
KEEP = "pyproject"  # the one leg that runs the python floor gate, so never left out
MAY_LEAVE_OUT = ("tlatest5-trl1latest",)
SENTINEL = "__from_pyproject__"
PACKAGES = ("transformers", "trl")
PYTHON = "3.12"  # both Core jobs' setup-python


def legs(text: str) -> dict[str, dict[str, str]]:
    """{leg id: {package: requirement}} of the first matrix; tests keep the two jobs' matrices equal."""
    out = {}
    for name, transformers, trl in re.findall(
        r'- id: (\S+)\n(?:\s+(?:label:|#).*\n)*\s+transformers_spec: "([^"]+)"\n\s+trl_spec: "([^"]+)"',
        text,
    ):
        out.setdefault(name, {"transformers": transformers, "trl": trl})
    return out


def pyproject_requirement(package: str, text: str) -> str:
    """The first requirement on ``package`` in pyproject.toml, as .github/actions/core-cpu-setup picks it."""
    import tomllib

    project = tomllib.loads(text).get("project", {})
    declared = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        declared.extend(extra)
    return next((d for d in declared if Requirement(d).name.lower() == package), package)


def newest(requirement: str, releases: dict) -> str:
    """The newest final release pip may install for ``requirement`` on PYTHON."""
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
    """The matrix exclude entries: each leg whose specs pick the versions the pyproject leg's specs pick."""
    known = legs(workflow)
    releases = {p: releases_of(p) for p in PACKAGES}
    picks = {
        name: {p: newest(spec, releases[p]) for p, spec in resolved(known[name], pyproject).items()}
        for name in (KEEP, *MAY_LEAVE_OUT)
    }
    print(json.dumps(picks), file = sys.stderr)
    return [{"combo": {"id": name}} for name in MAY_LEAVE_OUT if picks[name] == picks[KEEP]]


def check(name: str, workflow: str, pyproject: str) -> list[str]:
    """What the environment has that leg ``name`` does not allow; empty when it stands in for the leg."""
    from importlib.metadata import version
    return [
        f"{p} {version(p)} is outside {spec}"
        for p, spec in resolved(legs(workflow)[name], pyproject).items()
        if not Requirement(spec).specifier.contains(version(p), prereleases = True)
    ]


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
    print("usage: core_ci_plan.py --plan | --check EXCLUDE_JSON", file = sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
