# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A file that shares launch plans through a module fixture must keep its tests on one xdist worker.

Without an xdist_group, --dist loadgroup spreads the file's tests over all workers and each one plans the
same launches again (up to two minutes each time), which pushed the backend shards past their time limit.
"""

import ast
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent


def _shares_a_fixture(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for deco in node.decorator_list:
            if isinstance(deco, ast.Call) and ast.unparse(deco.func).endswith("fixture"):
                for kw in deco.keywords:
                    if kw.arg == "scope" and getattr(kw.value, "value", None) in (
                        "module",
                        "session",
                    ):
                        return True
    return False


def _test_count(tree):
    return sum(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def _is_grouped(tree):
    return any(
        isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "pytestmark" for target in node.targets)
        and "mark.xdist_group(" in ast.unparse(node.value)
        for node in tree.body
    )


def _needs_a_group(source):
    if "_launch_plan_harness" not in source:
        return False
    tree = ast.parse(source)
    return _shares_a_fixture(tree) and _test_count(tree) > 0 and not _is_grouped(tree)


def test_shared_launch_plans_stay_on_one_worker():
    missing = [
        path.name
        for path in sorted(TESTS.glob("test_*.py"))
        if path != Path(__file__).resolve() and _needs_a_group(path.read_text(encoding = "utf-8"))
    ]
    assert not missing, (
        'these files plan launches in a module fixture; add pytestmark = pytest.mark.xdist_group("<file name>") '
        f"so one worker plans them once: {missing}"
    )


@pytest.mark.parametrize(
    "mark, needs",
    [
        ("", True),
        ("pytestmark = pytest.mark.timeout(60)\n", True),
        ('pytestmark = pytest.mark.xdist_group("g")\n', False),
        ('pytestmark = [pytest.mark.timeout(60), pytest.mark.xdist_group("g")]\n', False),
    ],
)
def test_the_check_reads_the_group_mark(mark, needs):
    source = (
        "import pytest\nimport _launch_plan_harness as H\n"
        + mark
        + '@pytest.fixture(scope = "module")\ndef plans(): ...\ndef test_a(plans): ...\n'
    )
    assert _needs_a_group(source) is needs
