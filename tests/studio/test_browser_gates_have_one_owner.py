# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Browser checks that need no backend run once per OS and engine for one change, never less.

The long-chat typing gate builds the frontend and takes 7 to 9 minutes on Linux. It used to run in three
workflows for the same change, with the same script, browser and inputs.
"""

import ast
import fnmatch
import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO / ".github" / "workflows"
TESTS = REPO / "tests" / "studio"

OWNERS = {
    ("playwright_long_thread_gate.py", "Linux"): ("studio-frontend-ci.yml", "build"),
    ("playwright_long_thread_gate.py", "Windows"): ("studio-frontend-ci.yml", "windows"),
    ("playwright_long_thread_gate.py", "macOS"): (
        "studio-composer-compatibility.yml",
        "composer",
    ),
    ("_webkit_leg.py", "Linux"): ("studio-frontend-ci.yml", "webkit-firefox"),
    ("_firefox_leg.py", "Linux"): ("studio-frontend-ci.yml", "webkit-firefox"),
    # No backend: it serves its own page, so a backend change cannot move it.
    ("playwright_tool_activity.py", "Linux"): ("studio-frontend-ci.yml", "build"),
}
GATES = sorted({script for script, _ in OWNERS})
# What decides the result besides the checks' own modules.
FRONTEND_INPUTS = (
    "studio/frontend/src/index.css",
    "studio/frontend/src/features/chat/runtime-provider.tsx",
    "studio/frontend/smoke-thread-weight.html",
    "studio/frontend/vite.long-thread.config.ts",
    "studio/frontend/vite.config.ts",
    "studio/frontend/package.json",
    "studio/frontend/package-lock.json",
)


def _os(label: str) -> str:
    if label.startswith("windows"):
        return "Windows"
    if label.startswith(("macos", "xcode")):
        return "macOS"
    return "Linux"


def _legs(job: dict) -> list[dict]:
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    if not isinstance(matrix, dict):
        return [{}]
    legs = [{}]
    for key, values in matrix.items():
        if key not in ("include", "exclude") and isinstance(values, list):
            legs = [{**leg, key: value} for leg in legs for value in values]
    lists = set(legs[0])
    extra = []
    for entry in matrix.get("include") or []:
        if not isinstance(entry, dict):  # `include: ${{ fromJSON(...) }}`
            continue
        # GitHub extends the combinations an entry fits, and adds a leg for one that fits none.
        fits = [leg for leg in legs if all(leg[k] == entry.get(k, leg[k]) for k in lists)]
        if lists and fits:
            for leg in fits:
                leg.update(entry)
        else:
            extra.append(dict(entry))
    return (legs if lists else []) + extra or [{}]


def _step_runs(condition, leg: dict, os_name: str) -> bool:
    """Only `matrix.x == 'y'` and `runner.os == 'y'` terms joined by && can switch a leg off."""
    text = str(condition or "").strip()
    if "||" in text:
        return True
    for left, op, right in re.findall(r"([\w.-]+)\s*(==|!=)\s*'([^']*)'", text):
        if left == "runner.os":
            actual = os_name
        elif left.startswith("matrix."):
            actual = str(leg.get(left.removeprefix("matrix."), ""))
        else:
            continue
        if (actual == right) != (op == "=="):
            return False
    return True


def _runs_of(script: str) -> list[tuple[str, str, str]]:
    """(OS, workflow, job) for each runner that executes the script."""
    pattern = re.compile(rf"python3?\s+tests/studio/{re.escape(script)}\b")
    found = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        doc = yaml.safe_load(path.read_text(encoding = "utf-8")) or {}
        for name, job in (doc.get("jobs") or {}).items():
            for leg in _legs(job):
                label = re.sub(
                    r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}",
                    lambda m: str(leg.get(m.group(1), "")),
                    str(job.get("runs-on")),
                )
                for step in job.get("steps") or []:
                    if not pattern.search(str(step.get("run", ""))):
                        continue
                    if _step_runs(step.get("if"), leg, _os(label)):
                        found.append((_os(label), path.name, name))
    return found


def _paths(workflow: str) -> list[str]:
    doc = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding = "utf-8"))
    return (doc.get(True) or doc["on"])["pull_request"]["paths"]


def _matches(path: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if pattern.endswith("/**"):
            if path.startswith(pattern[:-2]):
                return True
        elif fnmatch.fnmatchcase(path, pattern) and path.count("/") == pattern.count("/"):
            return True
    return False


def _modules(script: str) -> set[str]:
    """The script and every tests/studio module it imports, directly or not."""
    seen: set[str] = set()
    todo = [script]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(ast.parse((TESTS / name).read_text(encoding = "utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            todo += [f"{mod}.py" for mod in names if (TESTS / f"{mod}.py").is_file()]
    return seen


@pytest.mark.parametrize("script", GATES)
def test_each_os_runs_the_gate_exactly_once(script):
    expected = sorted(
        (os_name, *where) for (name, os_name), where in OWNERS.items() if name == script
    )
    assert sorted(_runs_of(script)) == expected, (
        f"{script} must run once per OS for one change: a second copy repeats minutes of the same "
        "check, a missing one drops that OS. Update OWNERS only when the owner moves."
    )


@pytest.mark.parametrize("cell", sorted(OWNERS))
def test_the_owner_starts_on_every_frontend_input(cell):
    workflow, _ = OWNERS[cell]
    paths = _paths(workflow)
    missed = [path for path in FRONTEND_INPUTS if not _matches(path, paths)]
    assert not missed, f"{workflow} owns {cell} but does not start on {missed}"


@pytest.mark.parametrize(
    "cell", sorted(c for c in OWNERS if OWNERS[c][0] == "studio-frontend-ci.yml")
)
def test_the_owner_starts_on_the_gate_itself(cell):
    paths = _paths(OWNERS[cell][0])
    inputs = {f"tests/studio/{name}" for name in _modules(cell[0])}
    if cell[0] == "playwright_long_thread_gate.py":
        inputs.add("tests/studio/has_subject_allowlist.txt")
    missed = sorted(path for path in inputs if not _matches(path, paths))
    assert not missed, f"{OWNERS[cell][0]} runs {cell[0]} but does not start on {missed}"


@pytest.mark.parametrize("cell", sorted(OWNERS))
def test_the_owner_cannot_pass_a_failing_gate(cell):
    workflow, job = OWNERS[cell]
    doc = yaml.safe_load((WORKFLOWS / workflow).read_text(encoding = "utf-8"))
    steps = [s for s in doc["jobs"][job]["steps"] if f"tests/studio/{cell[0]}" in str(s.get("run"))]
    assert len(steps) == 1
    assert not steps[0].get("continue-on-error")
    lines = [line for line in steps[0]["run"].splitlines() if cell[0] in line]
    assert not any("||" in line for line in lines), lines
    assert not doc["jobs"][job].get("continue-on-error")


def test_a_second_copy_would_be_seen(tmp_path, monkeypatch):
    for path in WORKFLOWS.glob("*.yml"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "copy.yml").write_text(
        "jobs:\n  again:\n    runs-on: ${{ matrix.os }}\n    strategy:\n      matrix:\n"
        "        os: [ubuntu-latest, macos-latest]\n        include:\n"
        "          - os: windows-latest\n          - os: macos-latest\n            slow: true\n    steps:\n"
        "      - run: python tests/studio/playwright_long_thread_gate.py\n",
        encoding = "utf-8",
    )
    before = len(_runs_of("playwright_long_thread_gate.py"))
    monkeypatch.setitem(globals(), "WORKFLOWS", tmp_path)
    after = _runs_of("playwright_long_thread_gate.py")
    assert len(after) == before + 3
    assert {os_name for os_name, name, _ in after if name == "copy.yml"} == {
        "Linux",
        "macOS",
        "Windows",
    }
