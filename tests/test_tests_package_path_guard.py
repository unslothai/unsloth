# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tests/conftest.py restores sys.path after a test that leaves studio/backend in front of it.

studio/backend has its own ``tests`` package. Left first on sys.path (a test, or a Studio helper the test
calls, inserts it), it shadows the repo's ``tests`` for later spawned children in the same worker, which
then fail with ``No module named 'tests.<file>'``. The guard removes what the test added; it does not fail
the test, since Studio's own helpers add the path by design.
"""

import importlib.machinery
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BACKEND = str(REPO / "studio" / "backend")

pytestmark = pytest.mark.xdist_group(name = "tests_package_path_guard")


def _tests_origin():
    spec = importlib.machinery.PathFinder.find_spec("tests", list(sys.path))
    return os.path.realpath(spec.origin) if spec and spec.origin else None


def test_a_leaking_test_passes():
    if not (Path(BACKEND) / "tests" / "__init__.py").exists():
        pytest.skip("studio/backend has no tests package to shadow with")
    sys.path.insert(0, BACKEND)
    assert _tests_origin() != os.path.realpath(REPO / "tests" / "__init__.py")


def test_the_next_test_sees_the_repo_tests_package():
    assert _tests_origin() == os.path.realpath(REPO / "tests" / "__init__.py")
    assert sys.path[:1] != [BACKEND]
