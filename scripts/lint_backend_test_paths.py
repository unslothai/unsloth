#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse a Studio backend test that names a file whose change does not start its workflow."""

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
QUOTED = re.compile(r"""["'](?:[\w@.-]+/)*([\w@.-]+)["']""")


def _resolve(name: str, files: set[str]) -> list[str]:
    return [] if name.startswith(".") else [b + name for b in BASES if b + name in files]


def _written(node: ast.AST) -> str:
    """The path in "a/b.ts", or at the end of ROOT / "a" / "b.ts"."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    parts: list[str] = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        part = _written(node.right)
        if not part:
            break
        parts.insert(0, part)
        node = node.left
    return "/".join(parts)


def named_files(source: str, files: set[str], names: set[str]) -> dict[str, int]:
    # To parse all the tests takes half a minute.
    if names.isdisjoint(QUOTED.findall(source)):
        return {}
    found: dict[str, int] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.Constant)) and PATH.fullmatch(name := _written(node)):
            for file in _resolve(name, files):
                found.setdefault(file, node.lineno)
    return found


def findings(
    tests: dict[str, str], tracked: set[str], patterns: dict[str, list], elsewhere: set[str]
) -> list[str]:
    unlisted = {name: set(untriggered(sorted(tracked), p)) for name, p in patterns.items()}
    names = {name: {file.rsplit("/", 1)[-1] for file in files} for name, files in unlisted.items()}
    out = []
    for path, source in sorted(tests.items()):
        workflow = ELSEWHERE if path.removeprefix("studio/backend/") in elsewhere else WORKFLOW
        named = named_files(source, unlisted[workflow], names[workflow])
        for file, line in sorted(named.items()):
            out.append(
                f"{path}:{line}: names {file}, which is not in the pull_request paths of "
                f".github/workflows/{workflow}"
            )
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
    for line in found:
        print(line)
    if not found:
        print(f"every file that {len(tests)} test files name starts their workflow")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
