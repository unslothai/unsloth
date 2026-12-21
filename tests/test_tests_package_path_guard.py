# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Checks conftest undoes a leaked studio/backend sys.path entry, which shadows the repo's tests in spawned children.

Some test modules put studio/backend on sys.path at import, so the scenario only means anything from a clean
path: the outer test runs the two inner ones in a fresh pytest process.
"""

import importlib.machinery
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BACKEND = str(REPO / "studio" / "backend")
INNER = "UNSLOTH_PATH_GUARD_INNER"
inner_only = pytest.mark.skipif(
    os.environ.get(INNER) != "1", reason = "runs in the child of test_guard_restores_sys_path"
)


def _tests_origin():
    spec = importlib.machinery.PathFinder.find_spec("tests", list(sys.path))
    return os.path.realpath(spec.origin) if spec and spec.origin else None


def test_guard_restores_sys_path():
    here = Path(__file__).resolve()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-n0",
            "-q",
            "-p",
            "no:cacheprovider",
            f"{here}::test_a_leaking_test_passes",
            f"{here}::test_the_next_test_sees_the_repo_tests_package",
        ],
        cwd = REPO,
        env = {**os.environ, INNER: "1"},
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1000:]


@inner_only
def test_a_leaking_test_passes():
    if not (Path(BACKEND) / "tests" / "__init__.py").exists():
        pytest.skip(reason = "studio/backend has no tests package to shadow with")
    sys.path.insert(0, BACKEND)
    assert _tests_origin() != os.path.realpath(REPO / "tests" / "__init__.py")


@inner_only
def test_the_next_test_sees_the_repo_tests_package():
    assert _tests_origin() == os.path.realpath(REPO / "tests" / "__init__.py")
    assert sys.path[:1] != [BACKEND]
