#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Refuse a Studio backend test that names a file whose change does not start its workflow.

Such a file is unreadable in CI (ci_lock_untriggered_paths.py), so the test fails there for every
pull request once it is merged. #28408 added one this way.

Only a path written as one string is seen, like "frontend/src/lib/source-marks.ts".

Exit codes: 0 = every file is listed, 1 = findings, 2 = usage error.
Run from repo root: python3 scripts/lint_backend_test_paths.py
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_lock_untriggered_paths import trigger_paths, untriggered  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = "studio-backend-ci.yml"
# Tests that another workflow runs.
ELSEWHERE = {"test_sandbox_files_and_storage_roots.py": "studio-cross-tests-ci.yml"}
TEST = re.compile(r"studio/backend/(?:tests|hub/tests)/.+\.py")
# Where a test starts its paths from.
BASES = ("", "studio/", "studio/backend/", "studio/frontend/", "studio/frontend/src/")
PATH = re.compile(r"[\w@.-]+(?:/[\w@.-]+)+")
QUOTED = re.compile(rf"""["']({PATH.pattern})["']""")


def _resolve(name: str, files: set[str]) -> list[str]:
    return [] if name.startswith(".") else [b + name for b in BASES if b + name in files]


def named_files(source: str, files: set[str]) -> dict[str, int]:
    """Those of the files that a string of the source names, with its line."""
    # To parse all the tests takes half a minute.
    if not any(_resolve(name, files) for name in QUOTED.findall(source)):
        return {}
    found: dict[str, int] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if PATH.fullmatch(node.value):
                for file in _resolve(node.value, files):
                    found.setdefault(file, node.lineno)
    return found


def findings(tests: dict[str, str], tracked: set[str], patterns: dict[str, list]) -> list[str]:
    unlisted = {name: set(untriggered(sorted(tracked), p)) for name, p in patterns.items()}
    out = []
    for path, source in sorted(tests.items()):
        workflow = ELSEWHERE.get(path.rsplit("/", 1)[-1], WORKFLOW)
        for file, line in sorted(named_files(source, unlisted[workflow]).items()):
            out.append(
                f"{path}:{line}: names {file}, which is not in the pull_request paths of "
                f".github/workflows/{workflow}"
            )
    return out


def self_test() -> int:
    tracked = {"studio/frontend/src/a/b.ts", "studio/frontend/src/a/c.ts", "unsloth/d.py"}
    patterns = {
        WORKFLOW: ["studio/frontend/src/a/b.ts"],
        "studio-cross-tests-ci.yml": ["unsloth/**"],
    }

    def found(source, name = "test_x.py"):
        return len(findings({f"studio/backend/tests/{name}": source}, tracked, patterns))

    cases = [
        ("a listed file", found('P = ROOT / "frontend/src/a/b.ts"'), 0),
        ("a file that is not listed", found('P = ROOT / "frontend/src/a/c.ts"'), 1),
        ("from the frontend folder", found('P = FRONTEND / "src/a/c.ts"'), 1),
        ("from the source folder", found('P = SRC / "a/c.ts"'), 1),
        ("a file of Unsloth", found('P = REPO / "unsloth/d.py"'), 1),
        ("a file that does not exist", found('P = ROOT / "frontend/src/a/e.ts"'), 0),
        (
            "a comment and a sentence",
            found('# frontend/src/a/c.ts\nT = "see frontend/src/a/c.ts"'),
            0,
        ),
        (
            "a test of another workflow",
            found('P = REPO / "unsloth/d.py"', "test_sandbox_files_and_storage_roots.py"),
            0,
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
    patterns = {name: trigger_paths(folder / name) for name in {WORKFLOW, *ELSEWHERE.values()}}
    found = findings(tests, tracked, patterns)
    for line in found:
        print(line)
    if not found:
        print(f"every file that {len(tests)} test files name starts their workflow")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
