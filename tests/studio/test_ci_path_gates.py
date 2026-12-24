# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Path-gated Studio jobs must fail, not go stale, when a test reads a file their paths leave out."""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "scripts"))
import ci_lock_untriggered_paths as gate  # noqa: E402
import ci_run_elsewhere as elsewhere  # noqa: E402

GATED = {
    "studio-backend-ci.yml": "pytest",
    "studio-contract-tests-ci.yml": "studio-contract-tests",
    "studio-cross-tests-ci.yml": "studio-cross-tests",
    "studio-installer-tests-ci.yml": "studio-installer-tests",
}
_INSTALLS = ("pip install", "install_hnsw_prebuilt.py", "apt-get install")


def _doc(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding = "utf-8"))


def _on(name: str) -> dict:
    doc = _doc(name)
    return doc[True] if True in doc else doc["on"]


def _runs(name: str) -> list:
    return [str(step.get("run", "")) for step in _doc(name)["jobs"][GATED[name]]["steps"]]


@pytest.mark.parametrize("name", sorted(GATED))
def test_the_job_locks_what_does_not_trigger_it_before_its_first_test(name):
    assert list(_doc(name)["jobs"]) == [GATED[name]], "a new job here needs the lock step too"
    runs = _runs(name)
    lock = f"python scripts/ci_lock_untriggered_paths.py .github/workflows/{name}"
    assert runs.count(lock) == 1, f"{name} must lock against its own paths"
    at = runs.index(lock)
    tests = [i for i, run in enumerate(runs) if "python -m pytest" in run]
    assert tests and at < tests[0], "a test runs before the lock"
    assert any(
        any(word in run for word in _INSTALLS) for run in runs[:at]
    ), "locked before the install"
    step = _doc(name)["jobs"][GATED[name]]["steps"][at]
    # Only there: a test that skips on an unreadable file still runs on main and in the nightly run.
    # The backend shards also stop early for what .github/scripts/backend_ci_plan.py rules out.
    condition = step["if"].removesuffix(" && steps.plan.outputs.skip != 'true'")
    assert condition == "github.event_name == 'pull_request'" and "continue-on-error" not in step


@pytest.mark.parametrize("name", sorted(GATED))
def test_push_to_main_and_a_nightly_run_everything(name):
    on = _on(name)
    assert on["push"]["branches"] == ["main"]
    assert "studio/**" in on["push"]["paths"] and "unsloth/**" in on["push"]["paths"]
    assert on["schedule"][0]["cron"].endswith(
        "* * *"
    ), "the nightly run catches unpinned dependencies"
    assert "workflow_dispatch" in on


@pytest.mark.parametrize("name", sorted(GATED))
def test_the_workflow_and_what_it_runs_trigger_it(name):
    patterns = gate.trigger_paths(WORKFLOWS / name)
    needed = [
        f".github/workflows/{name}",
        "scripts/ci_lock_untriggered_paths.py",
        ".github/actions/merge-ref-age/action.yml",
        "studio/backend/requirements/studio.txt",
        "pyproject.toml",
    ]
    if any("ci_run_elsewhere.py" in run for run in _runs(name)):
        needed.append("scripts/ci_run_elsewhere.py")
        # Naming a file in one of these moves it out of this job.
        needed += [f".github/workflows/{other}" for other in elsewhere.WORKFLOWS]
    missed = [path for path in needed if not gate.triggers(path, patterns)]
    assert not missed, f"{name} runs these but does not start when they change: {missed}"


def test_every_unsloth_file_the_backend_loads_starts_its_tests():
    """The backend swallows some of these reads, so the lock alone would not name the file."""
    sys.path.insert(0, str(ROOT / ".github" / "scripts"))
    import backend_ci_plan as plan

    patterns = gate.trigger_paths(WORKFLOWS / "studio-backend-ci.yml")
    loaded = {path for path in plan.loaded_by_the_backend() if (ROOT / path).is_file()}
    assert "unsloth/import_fixes.py" in loaded, "the scan is wrong"
    assert not gate.untriggered(sorted(loaded), patterns)


@pytest.mark.parametrize("name", sorted(GATED))
def test_a_pattern_that_matches_nothing_is_stale(name):
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "-co", "--exclude-standard"],
        capture_output = True,
        text = True,
    ).stdout.split("\0")
    if len(files) < 100:
        pytest.skip("needs a git checkout")
    stale = [
        pattern
        for pattern in gate.trigger_paths(WORKFLOWS / name)
        if len(gate.untriggered(files, [pattern.lstrip("!")])) == len(files)
    ]
    assert not stale, f"{name} lists paths that no longer exist: {stale}"


class TestTheMatcherIsGithubs:
    @pytest.mark.parametrize(
        "path, patterns, expected",
        [
            ("studio/setup.sh", ["studio/*"], True),
            ("studio/backend/main.py", ["studio/*"], False),
            ("studio/backend/main.py", ["studio/**"], True),
            ("studio/backend/a/b.py", ["studio/**/*.py"], True),
            ("studio/b.py", ["studio/**/*.py"], True),
            ("a/studio/b.py", ["studio/**"], False),
            ("scripts/build_x.py", ["scripts/build_*.py"], True),
            ("scripts/build_x.pyc", ["scripts/build_*.py"], False),
            ("tests/studio/install/t.py", ["tests/studio/**", "!tests/studio/install/**"], False),
            ("tests/studio/t.py", ["tests/studio/**", "!tests/studio/install/**"], True),
            ("a/b.py", ["a/**", "!a/b.py", "a/*.py"], True),
        ],
    )
    def test_the_last_matching_pattern_decides(self, path, patterns, expected):
        assert gate.triggers(path, patterns) is expected
        assert (gate.untriggered([path], patterns) == []) is expected

    @pytest.mark.parametrize("pattern", ["a?.py", "a+.py"])
    def test_syntax_it_would_misread_is_refused(self, pattern):
        with pytest.raises(ValueError):
            gate.untriggered(["a.py"], [pattern])


@pytest.mark.skipif(os.name != "posix", reason = "file modes")
class TestTheLock:
    @pytest.fixture
    def repo(self, tmp_path):
        for path in ("in/a.py", "out/b.py", "out/untracked.py"):
            (tmp_path / path).parent.mkdir(exist_ok = True)
            (tmp_path / path).write_text("x = 1\n")
        for args in (["init", "-q"], ["add", "in", "out/b.py"]):
            subprocess.run(["git", "-C", str(tmp_path), *args], check = True)
        return tmp_path

    def test_only_tracked_files_outside_the_paths_lose_read_permission(self, repo):
        assert gate.lock(repo, ["in/**"]) == ["out/b.py"]
        modes = {
            path: stat.S_IMODE((repo / path).stat().st_mode)
            for path in ("in/a.py", "out/b.py", "out/untracked.py")
        }
        assert modes["out/b.py"] == 0
        assert modes["in/a.py"] and modes["out/untracked.py"]
        if os.geteuid():
            with pytest.raises(PermissionError):
                (repo / "out/b.py").read_text()

    def test_it_refuses_to_run_outside_a_runner(self, monkeypatch):
        monkeypatch.setenv("GITHUB_ACTIONS", "false")
        monkeypatch.setattr(gate, "lock", lambda *_: pytest.fail("locked a local checkout"))
        assert gate.main([".github/workflows/studio-contract-tests-ci.yml"]) == 2

    @pytest.mark.parametrize("locked, code", [([], 1), (["a"], 0)])
    def test_locking_nothing_is_an_error(self, monkeypatch, locked, code):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setattr(gate.os, "geteuid", lambda: 1000)
        monkeypatch.setattr(gate, "lock", lambda *_: locked)
        assert gate.main([".github/workflows/studio-contract-tests-ci.yml"]) == code


def test_a_path_named_in_a_workflow_runs_only_there(tmp_path):
    for path in ("tests/studio/test_a.py", "tests/studio/test_b.py", "tests/python/test_c.py"):
        (tmp_path / path).parent.mkdir(parents = True, exist_ok = True)
        (tmp_path / path).touch()
    (tmp_path / "tests/studio/suite").mkdir()
    (tmp_path / ".github/workflows").mkdir(parents = True)
    lint, cross, core = elsewhere.WORKFLOWS
    for name, text in {
        lint: "run: pytest tests/studio/test_a.py\n# tests/studio/test_b.py\n",
        cross: "run: pytest tests/studio/suite tests/studio/test_gone.py\npaths: ['tests/python/**']\n",
        core: "selection: tests/python/test_c.py --ignore=tests/studio/test_b.py\n",
    }.items():
        (tmp_path / ".github/workflows" / name).write_text(text)
    assert elsewhere.named_paths(tmp_path) == {
        "tests/studio/test_a.py": lint,
        "tests/studio/suite": cross,
        "tests/python/test_c.py": core,
    }
