# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / ".github" / "scripts"))
import backend_ci_plan as plan  # noqa: E402

DOCUMENT = yaml.safe_load(plan.WORKFLOW.read_text(encoding = "utf-8"))
JOB = DOCUMENT["jobs"]["pytest"]
SHARDS = [entry["shard"] for entry in JOB["strategy"]["matrix"]["include"]]
STEPS = {step.get("name", str(step.get("uses"))): step for step in JOB["steps"]}


def _shell_words(run):
    return " ".join(run.replace("\\\n", " ").split())


@pytest.mark.parametrize(
    "changed, found",
    [
        (["studio/frontend/src/a.tsx", "studio/src-tauri/src/main.rs"], {"frontend"}),
        (["unsloth/save.py", "tests/test_a.py"], {"unsloth", "tests"}),
        (["unsloth/save.py", "unsloth/import_fixes.py"], None),
        (["studio/frontend/src/a.tsx", "studio/backend/main.py"], None),
        (["unsloth/save.py", "pyproject.toml"], None),
        (["unsloth/save.py", "tests/_shared/growth.py"], None),
        (["unsloth_cli/a.py"], None),
        (["studio/install_manifest.py"], None),
        ([".github/workflows/studio-backend-ci.yml"], None),
        ([], None),
    ],
)
def test_only_a_change_limited_to_the_areas_is_narrow(changed, found):
    assert plan.areas(changed) == found


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_main_the_nightly_and_a_dispatch_run_every_shard(event, monkeypatch, capsys):
    monkeypatch.setattr(plan, "changed_files", lambda: ["unsloth/save.py"])
    for shard in SHARDS:
        assert plan.main([event, shard]) == 0
    assert capsys.readouterr().out == ""


def test_a_narrow_run_uses_one_shard(monkeypatch, capsys):
    monkeypatch.setattr(plan, "changed_files", lambda: ["unsloth/save.py"])
    assert plan.SHARD in SHARDS
    for shard in SHARDS:
        assert plan.main(["pull_request", shard]) == 0
        out = capsys.readouterr().out
        assert ("skip=true" in out) == (shard != plan.SHARD), shard
        assert ("tests=" in out) == (shard == plan.SHARD), shard


def test_a_failure_runs_every_shard(monkeypatch, capsys):
    def gone():
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(plan, "changed_files", gone)
    assert plan.main(["pull_request", "rest"]) == 0
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(plan, "changed_files", lambda: ["unsloth/save.py"])
    monkeypatch.setattr(plan, "test_files", list)
    for shard in SHARDS:
        assert plan.main(["pull_request", shard]) == 0
    assert capsys.readouterr().out == ""


def test_the_changed_files_come_from_the_merge_commit(tmp_path, monkeypatch):
    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd = tmp_path, check = True, capture_output = True)

    def commit(name):
        path = tmp_path / name
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(name)
        git("add", "-A")
        git("commit", "--no-verify", "-m", name)

    git("init", "-b", "main")
    commit("studio/backend/a.py")
    git("checkout", "-b", "pr")
    commit("unsloth/b.py")
    git("checkout", "main")
    commit("studio/backend/on_main.py")
    git("merge", "--no-ff", "--no-edit", "pr")
    monkeypatch.setattr(plan, "REPO", tmp_path)
    assert plan.changed_files() == ["unsloth/b.py"]
    git("checkout", "pr")
    git("mv", "unsloth/b.py", "studio/backend/b.py")
    git("commit", "--no-verify", "-m", "move")
    git("checkout", "main")
    git("merge", "--no-ff", "--no-edit", "pr")
    assert plan.changed_files() == ["studio/backend/b.py", "unsloth/b.py"]
    assert plan.areas(plan.changed_files()) is None


def test_the_lists_name_files_that_exist():
    assert set(plan.UNNAMED) == set(plan.AREAS)
    listed = {f"studio/backend/{path}" for paths in plan.UNNAMED.values() for path in paths}
    gone = [
        path for path in sorted(listed | plan.LOADED_THROUGH_OTHERS) if not (REPO / path).is_file()
    ]
    assert not gone, f"renamed or deleted, update .github/scripts/backend_ci_plan.py: {gone}"


def test_unsloth_files_the_backend_names_by_path_run_every_shard(tmp_path, monkeypatch):
    found = plan.loaded_by_the_backend()
    by_path = {"unsloth/import_fixes.py", "unsloth/nccl_env.py", "unsloth/torch_native_fallback.py"}
    assert by_path <= found - plan.LOADED_THROUGH_OTHERS, "the scan is wrong"
    assert all(plan.areas([path]) is None for path in found)
    for name in (
        "unsloth/new.py",
        "unsloth/other.py",
        "backend/utils/new.py",
        "backend/tests/test_a.py",
    ):
        (tmp_path / name).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / name).touch()
    (tmp_path / "backend/utils/new.py").write_text(
        'find_spec("unsloth")\nos.path.join(root, "new.py")\n"gone.py"'
    )
    (tmp_path / "backend/tests/test_a.py").write_text('find_spec("unsloth")\n"other.py"')
    monkeypatch.setattr(plan, "REPO", tmp_path)
    monkeypatch.setattr(plan, "BACKEND", tmp_path / "backend")
    assert plan.loaded_by_the_backend() - plan.LOADED_THROUGH_OTHERS == {
        "unsloth/new.py",
        "unsloth/gone.py",
    }
    assert plan.areas(["unsloth/new.py"]) is None and plan.areas(["unsloth/gone.py"]) is None
    assert plan.areas(["unsloth/other.py"]) == {"unsloth"}


def test_a_test_that_names_an_area_is_picked_up_by_itself(tmp_path, monkeypatch):
    tests = tmp_path / "tests"
    tests.mkdir()
    for name, text in {
        "test_a.py": 'ROOT / "studio" / "frontend" / "src"',
        "test_b.py": "from unsloth.models import loader",
        "test_c.py": 'PACKAGE = REPO / "unsloth"',
        "test_d.py": 'REPO / "tests" / "studio"',
        "test_e.py": 'model = "unsloth/Qwen3-0.6B"; the = "tests/_shared/growth.py"',
    }.items():
        (tests / name).write_text(text)
    monkeypatch.setattr(plan, "BACKEND", tmp_path)
    assert plan.readers({"frontend"}) == ["tests/test_a.py"]
    assert plan.readers({"unsloth"}) == ["tests/test_b.py", "tests/test_c.py"]
    assert plan.readers({"tests"}) == ["tests/test_d.py"]


def test_the_hub_tests_read_none_of_the_areas():
    known = {"test_model_services.py"}
    found = {
        path.name
        for path in (plan.BACKEND / "hub" / "tests").rglob("test_*.py")
        for pattern in plan.NAMES.values()
        if pattern.search(path.read_text(encoding = "utf-8"))
    }
    assert found <= known, "run the hub step in a narrow run too, or name the file here"


def test_every_step_follows_the_plan():
    (checkout,) = [s for s in JOB["steps"] if "actions/checkout" in str(s.get("uses"))]
    assert checkout["with"]["fetch-depth"] == 2, "the pull request's parents must be there"
    names = list(STEPS)
    after = names[names.index("What this pull request can change") + 1 :]
    install, wait = (n for n in names if "bubblewrap" in n)
    assert STEPS[wait]["wait"] == STEPS[install]["id"]
    assert "if" not in STEPS[wait], "GitHub rejects a workflow with an `if:` on a `wait:` step"
    assert "steps.plan.outputs.skip" in STEPS[install]["env"]["SKIP"]
    after = [n for n in after if n not in (install, wait)]
    skipped = {shard: [] for shard in SHARDS}
    for name in after:
        condition = str(STEPS[name].get("if", ""))
        assert (
            "steps.plan.outputs." in condition or "failure()" in condition
        ), f"{name!r} would run in a shard the plan stops"
        for shard in SHARDS:
            if (
                "outputs.skip" not in condition
                and f"matrix.shard == '{plan.SHARD}'" not in condition
            ):
                skipped[shard].append(name)
    assert all(
        set(left) <= {"Backend tests that read what this pull request changes", after[-1]}
        for left in skipped.values()
    ), skipped


def test_the_narrow_step_runs_the_commands_of_the_full_run():
    parallel = _shell_words(STEPS["Backend tests"]["run"])
    ignored = re.findall(r"--ignore=(\S+)", parallel)
    serial = _shell_words(STEPS["Backend tests that cannot share a worker"]["run"])
    files = plan.serial_files()
    cross = yaml.safe_load(
        plan.WORKFLOW.with_name("studio-cross-tests-ci.yml").read_text(encoding = "utf-8")
    )["jobs"]["studio-cross-tests"]["steps"]
    (cross,) = [
        s["run"] for s in cross if s.get("name") == "Backend tests that read unsloth or the CLI"
    ]
    elsewhere = {*re.findall(r"tests/\S+\.py", cross), "tests/test_studio_api.py"}
    assert files and plan.run_elsewhere() == elsewhere == set(ignored) - set(files)
    narrow = _shell_words(STEPS["Backend tests that read what this pull request changes"]["run"])
    parallel = re.sub(r" --ignore=\S+", "", parallel).replace("${{ matrix.selection }}", "$TESTS")
    serial = serial.replace(" ".join(files), "$SERIAL")
    assert narrow == f'{parallel} if [ -n "$SERIAL" ]; then {serial} fi'
    for found in ({"frontend"}, {"unsloth"}, {"tests"}, set(plan.AREAS)):
        out = plan.plan(plan.SHARD, found)
        tests, apart = out["tests"].split(), out["serial"].split()
        assert not set(tests) & set(ignored) and set(apart) <= set(files)
        assert {*tests, *apart} == set(plan.readers(found)) - elsewhere


def test_an_area_starts_the_workflow_on_main_and_every_night():
    # A pull request starts it only for the files the shards read (tests/studio/test_ci_path_gates.py).
    assert {"studio/**", "unsloth/**", "tests/**"} <= set(DOCUMENT[True]["push"]["paths"])
    assert ".github/scripts/backend_ci_plan.py" in DOCUMENT[True]["pull_request"]["paths"]
    assert DOCUMENT[True]["schedule"] and "github.event_name" in DOCUMENT["concurrency"]["group"]
    checked = [
        name for name, step in STEPS.items() if "UNSLOTH_BACKEND_READS" in step.get("env", {})
    ]
    assert checked == ["Backend tests"]
    assert "'schedule'" in STEPS["Backend tests"]["env"]["UNSLOTH_BACKEND_READS"]


def test_the_nightly_check_names_a_test_that_is_not_on_the_list(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "backend_reads", REPO / "tests" / "_shared" / "backend_reads.py"
    )
    reads = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reads)
    recorder = reads.Recorder()
    listed = plan.readers({"unsloth"})[0]
    for name in ("tests/test_not_on_the_list.py", listed):
        recorder.current = name
        for path in (
            "unsloth/import_fixes.py",
            "unsloth/__pycache__/import_fixes.cpython-313.pyc",
            "unsloth/save.py",
            "tests/_shared/growth.py",
            "studio/backend/main.py",
        ):
            recorder.hook("open", (str(REPO / path), "r", 0))
        recorder.hook("open", (str(tmp_path / "unsloth" / "save.py"), "r", 0))
        recorder.hook("open", (3, "r", 0))
    assert recorder.missing("tests/test_not_on_the_list.py") == {
        "unsloth": str(REPO / "unsloth/save.py")
    }
    assert recorder.missing(listed) == {}
