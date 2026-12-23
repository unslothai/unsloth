# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A Core leg is left out only when it would install the pyproject leg's transformers and TRL."""

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".github" / "scripts"))
import core_ci_plan as plan  # noqa: E402

WORKFLOW = plan.WORKFLOW.read_text(encoding = "utf-8")
PYPROJECT = (REPO / "pyproject.toml").read_text(encoding = "utf-8")
JOBS = yaml.safe_load(WORKFLOW)["jobs"]
LATEST = "tlatest5-trl1latest"


def _file(**kw):
    return [{"yanked": False, "requires_python": ">=3.10", **kw}]


def _cap(package):
    """The version pyproject caps ``package`` at, and one past it."""
    spec = plan.Requirement(plan.pyproject_requirement(package, PYPROJECT)).specifier
    (cap,) = [s.version for s in spec if s.operator == "<="]
    major, minor, *_ = cap.split(".")
    return cap, f"{major}.{int(minor) + 1}.0"


def _releases(**extra):
    out = {p: {_cap(p)[0]: _file()} for p in plan.PACKAGES}
    out["transformers"]["4.57.6"] = _file()
    for package, versions in extra.items():
        out[package].update(versions)
    return out.__getitem__


def test_the_legs_read_are_the_matrix():
    for job in ("consolidated", "consolidated-zoo"):
        combos = JOBS[job]["strategy"]["matrix"]["combo"]
        assert plan.legs(WORKFLOW) == {
            c["id"]: {"transformers": c["transformers_spec"], "trl": c["trl_spec"]} for c in combos
        }
    assert {plan.KEEP, *plan.MAY_LEAVE_OUT} <= set(plan.legs(WORKFLOW))


def test_the_same_versions_leave_the_leg_out():
    assert plan.plan(WORKFLOW, PYPROJECT, _releases()) == [{"combo": {"id": LATEST}}]


def test_a_trl_release_past_the_cap_brings_the_leg_back():
    newer = _cap("trl")[1]
    assert plan.plan(WORKFLOW, PYPROJECT, _releases(trl = {newer: _file()})) == []


@pytest.mark.parametrize(
    "files", [_file(yanked = True), _file(requires_python = ">=3.13"), []], ids = str
)
def test_a_release_pip_would_not_pick_does_not_count(files):
    newer = _cap("trl")[1]
    assert plan.plan(WORKFLOW, PYPROJECT, _releases(trl = {newer: files})) != []


def test_a_prerelease_does_not_count():
    assert plan.plan(WORKFLOW, PYPROJECT, _releases(trl = {_cap("trl")[1] + "rc1": _file()})) != []


def test_a_failure_runs_every_leg(monkeypatch, capsys):
    def down(package):
        raise OSError("no network")

    monkeypatch.setattr(plan.plan, "__defaults__", (down,))
    assert plan.main(["--plan"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_the_check_refuses_an_environment_the_left_out_leg_does_not_allow(monkeypatch, capsys):
    import importlib.metadata as metadata

    left_out = json.dumps([{"combo": {"id": LATEST}}])
    installed = {"transformers": _cap("transformers")[0], "trl": _cap("trl")[0]}
    monkeypatch.setattr(metadata, "version", installed.__getitem__)
    assert plan.main(["--check", left_out]) == 0
    installed["trl"] = "0.29.1"
    assert plan.main(["--check", left_out]) == 1
    assert "trl 0.29.1" in capsys.readouterr().out
    assert plan.main(["--check", "[]"]) == 0


def test_both_jobs_apply_the_plan_and_the_kept_leg_checks_it():
    excludes = {
        JOBS[j]["strategy"]["matrix"]["exclude"] for j in ("consolidated", "consolidated-zoo")
    }
    assert excludes == {"${{ fromJSON(needs.resolve-zoo-ref.outputs.exclude) }}"}
    steps = JOBS["consolidated"]["steps"]
    (check,) = [s for s in steps if "core_ci_plan.py --check" in str(s.get("run", ""))]
    assert check["if"] == f"matrix.combo.id == '{plan.KEEP}'"
    setup = [i for i, s in enumerate(steps) if "core-cpu-setup" in str(s.get("uses", ""))]
    assert steps.index(check) == setup[0] + 1
