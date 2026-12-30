# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


def test_the_setup_replaces_the_older_transformers_that_peft_pulls_in():
    # Without -U the legs called default and latest kept 5.24.1 while the plan compared 5.27.1.
    action = (plan.REPO / ".github" / "actions" / "core-cpu-setup" / "action.yml").read_text(
        encoding = "utf-8"
    )
    lines = [l.strip() for l in action.splitlines() if "pip install" in l]
    (wanted,) = [l for l in lines if "$RESOLVED_TRANSFORMERS_SPEC" in l]
    assert wanted == 'pip install -U "$RESOLVED_TRANSFORMERS_SPEC"'


@pytest.mark.parametrize(
    "changed, runs",
    [
        (["studio/backend/routes/inference.py", "studio/frontend/src/app.tsx"], False),
        (["tests/test_added_tokens.py", "README.md"], False),
        (["studio/backend/main.py", "unsloth/save.py"], True),
        (["pyproject.toml"], True),
        (["studio/backend/requirements/studio.txt"], True),
        ([".github/workflows/consolidated-tests-ci.yml"], True),
        ([".github/scripts/pytest_file_shard.py"], True),
        (["tests/_zoo_aggressive_cuda_spoof.py"], True),
        (["tests/_shared/torch_config_guard.py"], True),
        ([], True),  # nothing read back from git: run it
    ],
)
def test_a_pull_request_runs_the_zoo_suite_when_it_can_change_the_result(changed, runs):
    assert bool(plan.zoo_inputs("pull_request", changed)) is runs


@pytest.mark.parametrize(
    "changed, affected, llama_cpp",
    [
        (["unsloth/save.py"], "true", "false"),
        (["unsloth/save.py", "studio/backend/main.py", "tests/test_x.py"], "true", "false"),
        (["studio/backend/main.py"], "false", "false"),
        (["unsloth/save.py", "pyproject.toml"], "false", "true"),
        (["tests/_shared/ran_record.py"], "false", "true"),
        ([".github/scripts/zoo_ci_plan.py", "unsloth/save.py"], "false", "true"),
        ([], "false", "true"),
    ],
)
def test_only_a_change_of_unsloth_alone_is_narrowed(
    changed, affected, llama_cpp, monkeypatch, capsys
):
    monkeypatch.setattr(plan, "_changed", lambda: changed)
    for event, answers in (("pull_request", (affected, llama_cpp)), ("push", ("false", "true"))):
        for question, answer in zip(("--zoo-affected", "--llama-cpp"), answers):
            assert plan.main([question, event]) == 0
            assert capsys.readouterr().out.strip() == answer, (event, question)


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_main_the_nightly_and_a_dispatch_always_run_the_zoo_suite(event, capsys):
    assert plan.zoo_inputs(event, ["studio/backend/main.py"]) == set(plan.ZOO_SUITE_INPUTS)
    assert plan.main(["--zoo-suite", event]) == 0
    assert capsys.readouterr().out.strip() == "true"


def test_the_changed_files_come_from_the_merge_commit(tmp_path, monkeypatch, capsys):
    import subprocess

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            + list(args),
            cwd = tmp_path,
            check = True,
            capture_output = True,
        )

    def commit(name):
        path = tmp_path / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(name)
        git("add", "-A")
        git("commit", "--no-verify", "-m", name)

    git("init", "-b", "main")
    (tmp_path / "pyproject.toml").write_text(PYPROJECT)
    commit("unsloth/a.py")
    monkeypatch.setattr(plan, "REPO", tmp_path)
    assert plan.main(["--zoo-suite", "pull_request"]) == 0
    assert capsys.readouterr().out.strip() == "true"
    git("checkout", "-b", "pr")
    commit("studio/b.py")
    git("checkout", "main")
    commit("unsloth/on_main.py")  # merged meanwhile: not what the pull request changes
    git("merge", "--no-ff", "--no-edit", "pr")
    assert plan._changed() == ["studio/b.py"]
    assert plan.main(["--zoo-suite", "pull_request"]) == 0
    assert capsys.readouterr().out.strip() == "false"
    git("checkout", "pr")
    git("mv", "studio/b.py", "unsloth/b.py")
    git("commit", "--no-verify", "-m", "move")
    git("checkout", "main")
    git("merge", "--no-ff", "--no-edit", "pr")
    assert plan.main(["--zoo-suite", "pull_request"]) == 0
    assert capsys.readouterr().out.strip() == "true"


def test_the_gated_jobs_and_nothing_else_follow_the_answer():
    suite = "needs.resolve-zoo-ref.outputs.zoo_suite"
    records = "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    other = "github.event_name != 'schedule' && github.event_name != 'workflow_dispatch'"
    gates = {
        # An empty answer, from a step that failed, runs both.
        "consolidated-zoo": f"{suite} != 'false' && {suite} != 'affected' && {other}",
        # The same files on the events the other leaves out.
        "recorded-zoo": records,
        "llama-cpp-smoke": "needs.resolve-zoo-ref.outputs.llama_cpp != 'false'",
        "affected-zoo": f"{suite} == 'affected' && needs.resolve-zoo-ref.outputs.zoo_jobs != '[]'",
    }
    gated = {name: job["if"] for name, job in JOBS.items() if job.get("if")}
    assert (
        gated.pop("zoo-record") == "${{ !cancelled() && needs.recorded-zoo.result != 'skipped' }}"
    )
    assert gated == gates
    for name in gates:
        assert JOBS[name]["needs"] == "resolve-zoo-ref"
    steps = JOBS["resolve-zoo-ref"]["steps"]
    (checkout,) = [s for s in steps if "actions/checkout" in str(s.get("uses", ""))]
    assert checkout["with"]["fetch-depth"] == 2, "the pull request's parents must be there"


def test_what_the_gated_jobs_use_of_this_repository_is_an_input():
    import re

    used = set()
    for name in ("resolve-zoo-ref", "consolidated-zoo", "affected-zoo", "llama-cpp-smoke"):
        for step in JOBS[name]["steps"]:
            uses = str(step.get("uses", ""))
            if uses.startswith("./"):
                used.add(uses[2:] + "/")
            run = str(step.get("run", ""))
            used |= set(re.findall(r"\.github/scripts/[\w.-]+", run))
            if step.get("working-directory"):
                continue  # unsloth_zoo's checkout, with its own tests/
            helpers = {f"tests/{m}.py" for m in re.findall(r"^\s*import (_\w+)", run, re.M)}
            used |= {h for h in helpers if (REPO / h).is_file()}
            if "-m pytest" in run:
                used |= {"tests/conftest.py", "tests/_shared/"}
    assert {"tests/_zoo_aggressive_cuda_spoof.py", "tests/conftest.py"} <= used, "the scan is wrong"
    assert used <= set(plan.ZOO_SUITE_INPUTS), used - set(plan.ZOO_SUITE_INPUTS)


def test_a_change_to_an_input_starts_the_workflow():
    on = yaml.safe_load(WORKFLOW)[True]
    for event in ("pull_request", "push"):
        paths = on[event]["paths"]
        for entry in plan.ZOO_SUITE_INPUTS:
            assert any(
                entry.startswith(p[:-2]) if p.endswith("/**") else entry == p for p in paths
            ), (event, entry)


def test_the_full_run_on_main_happens_every_night():
    on = yaml.safe_load(WORKFLOW)[True]
    assert (
        on["schedule"] and "github.event_name" in yaml.safe_load(WORKFLOW)["concurrency"]["group"]
    )
