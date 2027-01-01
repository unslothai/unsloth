#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse a Studio backend test that names a file whose change does not start its workflow, and a workflow that names a test that is gone."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "scripts"), str(REPO_ROOT / ".github" / "scripts")]
from backend_ci_plan import run_elsewhere  # noqa: E402
from ci_lock_untriggered_paths import trigger_paths, untriggered  # noqa: E402

WORKFLOW = "studio-backend-ci.yml"
ELSEWHERE = "studio-cross-tests-ci.yml"
TEST = re.compile(r"studio/backend/(?:tests|hub/tests)/.+\.py")
BASES = ("", "studio/", "studio/backend/", "studio/frontend/", "studio/frontend/src/")
PATH = re.compile(r"[\w@.-]+(?:/[\w@.-]+)+")
NODE = re.compile(r"([\w./-]+\.py)::(\w+(?:::\w+)*)")
QUOTED = re.compile(r"""["'](?:[\w@.-]+/)*([\w@.-]+)["']""")
MANY = re.compile(r"""\.glob\(|/ f["']""")


def _matcher(name: str) -> re.Pattern:
    return re.compile(
        "".join("[^/]*" if part == "*" else re.escape(part) for part in re.split(r"(\*)", name))
    )


def _resolve(name: str, files: set[str]) -> list[str]:
    if name.startswith("."):
        return []
    if "*" not in name:
        return [b + name for b in BASES if b + name in files]
    # images/*.png is mostly a folder that the test makes itself.
    if name.split("*")[0].count("/") < 2:
        return []
    matchers = [_matcher(b + name) for b in BASES]
    return sorted(file for file in files if any(m.fullmatch(file) for m in matchers))


def _written(node: ast.AST, assigned: dict[str, ast.AST]) -> str:
    """The path in "a/b.ts", or at the end of ROOT / "a" / "b.ts"; * for what only a run knows."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            part.value if isinstance(part, ast.Constant) else "*" for part in node.values
        )
    if isinstance(node, ast.Name) and node.id in assigned:
        rest = {name: value for name, value in assigned.items() if name != node.id}
        return _written(assigned[node.id], rest)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        folder = _written(node.func.value, assigned)
        if folder and node.func.attr == "glob" and node.args:
            pattern = _written(node.args[0], assigned)
            return pattern and f"{folder}/{pattern}"
        return ""
    parts: list[str] = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        part = _written(node.right, assigned)
        if not part:
            return "/".join(parts)
        parts.insert(0, part)
        node = node.left
    if parts and isinstance(node, ast.Name) and (folder := _written(node, assigned)):
        parts.insert(0, folder)
    return "/".join(parts)


def _assigned(tree: ast.Module) -> dict[str, ast.AST]:
    values: dict[str, list[ast.AST]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values.setdefault(target.id, []).append(node.value)
    return {name: found[0] for name, found in values.items() if len(found) == 1}


def named_files(source: str, files: set[str], names: set[str], folders: set[str]) -> dict[str, int]:
    # To parse all the tests takes half a minute.
    quoted = set(QUOTED.findall(source))
    if names.isdisjoint(quoted) and (folders.isdisjoint(quoted) or not MANY.search(source)):
        return {}
    found: dict[str, int] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    assigned = _assigned(tree)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.BinOp, ast.Constant, ast.Call)):
            continue
        name = _written(node, assigned)
        if PATH.fullmatch(name.replace("*", "x")) and not (
            "*" in name and isinstance(node, ast.Constant)
        ):
            for file in _resolve(name, files):
                found.setdefault(file, node.lineno)
    return found


def findings(
    tests: dict[str, str], tracked: set[str], patterns: dict[str, list], elsewhere: set[str]
) -> list[str]:
    unlisted = {name: set(untriggered(sorted(tracked), p)) for name, p in patterns.items()}
    names = {name: {file.rsplit("/", 1)[-1] for file in files} for name, files in unlisted.items()}
    folders = {
        name: {file.rsplit("/", 2)[-2] for file in files if "/" in file}
        for name, files in unlisted.items()
    }
    out = []
    for path, source in sorted(tests.items()):
        workflow = ELSEWHERE if path.removeprefix("studio/backend/") in elsewhere else WORKFLOW
        named = named_files(source, unlisted[workflow], names[workflow], folders[workflow])
        for file, line in sorted(named.items()):
            out.append(
                f"{path}:{line}: names {file}, which is not in the pull_request paths of "
                f".github/workflows/{workflow}"
            )
    return out


def gone_tests(workflows: dict[str, str], tests: dict[str, str]) -> list[str]:
    """pytest runs nothing at all when one name is not found."""
    out = []
    for workflow, text in sorted(workflows.items()):
        for file, name in sorted(set(NODE.findall(text))):
            # Some names are in tests/ and in studio/backend/tests/. None: a file of another repository.
            sources = [tests[b + file] for b in BASES if b + file in tests]
            if sources and not any(
                all(re.search(rf"\b(?:def|class) {part}\b", source) for part in name.split("::"))
                for source in sources
            ):
                out.append(f".github/workflows/{workflow}: {file} has no {name}")
    return out


def self_test() -> int:
    tracked = {"studio/frontend/src/a/b.ts", "studio/frontend/src/a/c.ts", "unsloth/d.py"}
    patterns = {
        WORKFLOW: ["studio/frontend/src/a/b.ts"],
        ELSEWHERE: ["unsloth/**"],
    }

    def found(source, name = "test_x.py"):
        test = {f"studio/backend/tests/{name}": source}
        return len(findings(test, tracked, patterns, {"tests/test_elsewhere.py"}))

    cases = [
        ("a listed file", found('P = ROOT / "frontend/src/a/b.ts"'), 0),
        ("a file that is not listed", found('P = ROOT / "frontend/src/a/c.ts"'), 1),
        ("from the frontend folder", found('P = FRONTEND / "src/a/c.ts"'), 1),
        ("from the source folder", found('P = SRC / "a/c.ts"'), 1),
        ("a file of Unsloth", found('P = REPO / "unsloth/d.py"'), 1),
        ("a path in parts", found('P = ROOT.parent / "frontend" / "src" / "a" / "c.ts"'), 1),
        ("a listed path in parts", found('P = ROOT / "frontend" / "src/a" / "b.ts"'), 0),
        ("parts after a variable", found('P = ROOT / name / "a" / "c.ts"'), 1),
        (
            "a file of a folder in a variable",
            found('D = ROOT / "frontend/src/a"\nP = D / "c.ts"'),
            1,
        ),
        ("a listed file of such a folder", found('D = ROOT / "frontend/src/a"\nP = D / "b.ts"'), 0),
        ("a variable set twice", found('D = R / "src/a"\nD = R / "b"\nP = D / "c.ts"'), 0),
        ("a name put together", found('D = ROOT / "frontend/src/a"\nP = D / f"{x}.ts"'), 1),
        ("all files of a folder", found('D = ROOT / "frontend/src/a"\nP = D.glob("*.ts")'), 1),
        ("other files of a folder", found('D = ROOT / "frontend/src/a"\nP = D.glob("*.json")'), 0),
        ("a folder of one name", found('P = tmp_path / "a" / f"{x}.ts"'), 0),
        ("a folder that is only named", found('P = ROOT / "frontend/src/a"'), 0),
        ("a file that does not exist", found('P = ROOT / "frontend/src/a/e.ts"'), 0),
        (
            "a comment and a sentence",
            found('# frontend/src/a/c.ts\nT = "see frontend/src/a/c.ts"'),
            0,
        ),
        (
            "a test of another workflow",
            found('P = REPO / "unsloth/d.py"', "test_elsewhere.py"),
            0,
        ),
        (
            "a file that the other workflow does not list",
            found('P = ROOT / "frontend/src/a/b.ts"', "test_elsewhere.py"),
            1,
        ),
    ]
    here = {
        "studio/backend/tests/test_a.py": "class TestA:\n    async def test_b(self):\n",
        "studio/backend/tests/test_d.py": "def test_backend():\n",
        "tests/test_d.py": "def test_root():\n",
    }
    for name, test, want in (
        ("a test that a workflow names", "tests/test_a.py::TestA::test_b[x-1]", 0),
        ("a test that is gone", "tests/test_a.py::test_c", 1),
        ("a class that is gone", "tests/test_a.py::TestB::test_b", 1),
        ("a file name that two folders have", "tests/test_d.py::test_backend", 0),
        ("only the start of a name", "tests/test_a.py::TestA::test", 1),
        ("a test of another repository", "tests/test_z.py::test_c", 0),
    ):
        cases.append((name, len(gone_tests({"x.yml": f"run: pytest {test}"}, here)), want))
    bad = [f"{name}: {got} findings, not {want}" for name, got, want in cases if got != want]
    print("\n".join(bad) if bad else f"self-test passed: {len(cases)} cases")
    return int(bool(bad))


def main() -> int:
    ap = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    ap.add_argument("--self-test", action = "store_true")
    if ap.parse_args().self_test:
        return self_test()
    listed = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"], check = True, capture_output = True
    ).stdout.decode()
    tracked = {path for path in listed.split("\0") if path}
    tests = {
        path: (REPO_ROOT / path).read_text(encoding = "utf-8")
        for path in tracked
        if TEST.fullmatch(path) and (REPO_ROOT / path).is_file()
    }
    folder = REPO_ROOT / ".github/workflows"
    patterns = {name: trigger_paths(folder / name) for name in (WORKFLOW, ELSEWHERE)}
    found = findings(tests, tracked, patterns, run_elsewhere())
    workflows = {path.name: path.read_text(encoding = "utf-8") for path in folder.glob("*.yml")}
    named = {
        b + file for text in workflows.values() for file, _ in NODE.findall(text) for b in BASES
    }
    sources = {
        path: (REPO_ROOT / path).read_text(encoding = "utf-8") for path in sorted(named & tracked)
    }
    found += gone_tests(workflows, sources)
    for line in found:
        print(line)
    if not found:
        print(f"every file that {len(tests)} test files name starts their workflow")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
