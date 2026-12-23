# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""core-repo-tests-ci.yml does not run for a Studio-only change, so no test in its shards may read Studio's files.

A root test that does belongs in Backend CI's `studio` shard, or the file it reads in the workflow's paths. The
scan sees paths that are written out; a test that walks the whole repository must be placed by hand."""

import ast
import fnmatch
import importlib.util
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "core-repo-tests-ci.yml"
SHARDS = ("saving", "rest", "rest-2", "rest-3", "rest-4")

# Reads studio/, and another workflow runs it when only studio/ changes.
RUN_ELSEWHERE = {
    "tests/test_python39_compatibility.py": "Core CI's python floor gate, on every studio/ .py change",
    "tests/test_callback_signature_drift.py": "Core CI, on every studio/ .py change",
}
THIS = "tests/test_core_repo_tests_scope.py"  # names Studio files as examples
SECURITY = "tests/security/"  # workflow-trigger-lint.yml runs it on every pull request, without a path filter
# Name studio/backend itself, to build a path to a file the workflow's paths list or to put it on sys.path.
FOLDER_ONLY = {"studio/backend"}


def _paths(event: str = "pull_request") -> list:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    return (workflow.get(True) or workflow["on"])[event]["paths"]


def _triggers(path: str, patterns: list) -> bool:
    """Whether a change to ``path`` starts the workflow; the last matching pattern wins."""
    hit = False
    for pattern in patterns:
        negated, pattern = pattern.startswith("!"), pattern.lstrip("!")
        if "/" not in pattern and "/" in path:
            continue  # `*` does not cross a slash
        if fnmatch.fnmatch(path, pattern.replace("**", "*")):
            hit = not negated
    return hit


def _studio_paths(source: str) -> set:
    """Existing files and folders under studio/ that the source names, as "studio/..." or ROOT / "studio" / ..."""

    def joined(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return joined(node.left) + joined(node.right)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        return []

    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            found.add("/".join(joined(node)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            found.add(node.value if len(node.value) < 200 else "")
        elif isinstance(node, ast.Call):
            names = [
                a.value
                for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)
            ]
            if "studio" in names:
                found.add("/".join(names[names.index("studio") :]))
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("studio."):
            found.add(node.module.replace(".", "/"))
    found = {path.strip("/") for path in found}
    return {
        path
        for path in found
        if path.startswith("studio/")
        and "\n" not in path
        and ((REPO / path).exists() or (REPO / f"{path}.py").exists())
    }


def _leaves(paths: set) -> set:
    """Without the folders that are only the way to another path in the set."""
    return {p for p in paths if not any(q != p and q.startswith(p + "/") for q in paths)}


def _core_files() -> list:
    spec = importlib.util.spec_from_file_location(
        "_repo_cpu_shards", REPO / "tests" / "test_ci_repo_cpu_shards.py"
    )
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    shards = guard._shards()
    assert set(SHARDS) <= set(shards), "a shard was renamed; its tests would not be checked"
    return [f for f in guard._test_files() if set(guard._claiming_shards(f, shards)) & set(SHARDS)]


def test_no_core_shard_test_reads_a_studio_file_that_does_not_start_the_workflow():
    patterns, files = _paths(), _core_files()
    assert len(files) > 1000, "the core shards select almost nothing; the scan is wrong"
    outside = {}
    for path in files:
        if path in RUN_ELSEWHERE or path == THIS or path.startswith(SECURITY):
            continue
        named = _leaves(_studio_paths((REPO / path).read_text(encoding = "utf-8"))) - FOLDER_ONLY
        missed = sorted(
            p for p in named if not _triggers(p, patterns) and not _triggers(p + "/x", patterns)
        )
        if missed:
            outside[path] = missed
    assert not outside, (
        "a change to these Studio files would not run the test that reads them. Move the test to the `studio` "
        f"shard of studio-backend-ci.yml, or add the file to core-repo-tests-ci.yml's paths: {outside}"
    )


def test_the_scan_finds_what_the_studio_shard_was_given():
    read = _studio_paths((REPO / "tests/test_stale_kernel_hint.py").read_text(encoding = "utf-8"))
    assert "studio/backend/utils/wheel_utils.py" in _leaves(read)
    assert not _triggers("studio/backend/utils/wheel_utils.py", _paths())
    assert not _triggers("tests/studio/test_push_filters.py", _paths())
    assert _triggers("unsloth/models/llama.py", _paths()) and _triggers("tests/test_a.py", _paths())
    assert not _triggers("studio/cli.py", ["*.py"])


def test_the_tests_left_here_do_run_for_studio_changes_elsewhere():
    workflows = REPO / ".github" / "workflows"
    core = (workflows / "consolidated-tests-ci.yml").read_text(encoding = "utf-8")
    for path in RUN_ELSEWHERE:
        assert f"tests/{Path(path).name}" in core, path
    lint = yaml.safe_load((workflows / "workflow-trigger-lint.yml").read_text(encoding = "utf-8"))
    assert (lint.get(True) or lint["on"])["pull_request"] is None, "it has a path filter now"
    assert "tests/security" in str(lint["jobs"])


def test_backend_ci_runs_whenever_this_workflow_does():
    """The root tests moved to its `studio` shard must also run when unsloth/ or tests/ change."""
    backend = yaml.safe_load(
        (REPO / ".github" / "workflows" / "studio-backend-ci.yml").read_text(encoding = "utf-8")
    )
    paths = (backend.get(True) or backend["on"])["pull_request"]["paths"]
    for changed in (
        "unsloth/save.py",
        "tests/test_a.py",
        "studio/setup.sh",
        "scripts/a.py",
        "pyproject.toml",
    ):
        assert _triggers(changed, _paths()) and _triggers(changed, paths), changed


def test_a_nightly_run_covers_what_no_path_can_see():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    on = workflow.get(True) or workflow["on"]
    assert on["schedule"] and on["push"]["branches"] == ["main"]
