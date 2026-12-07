# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio clears every layout variable Core's UNSLOTH_PARALLEL writes: Core refuses a stale one that disagrees."""

from __future__ import annotations

import ast
import os

import pytest

from core.training import parallel_launch

_CORE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    os.pardir,
    os.pardir,
    "unsloth",
    "parallel_env.py",
)


def _core_layout_variables() -> set:
    if not os.path.isfile(_CORE):
        pytest.skip(
            reason = "Core source not beside Studio (installed wheel, not a checkout): "
            "unsloth/parallel_env.py is required to read its _LEGACY table"
        )
    with open(_CORE, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_LEGACY" for t in node.targets
        ):
            return set(ast.literal_eval(node.value).values())
    pytest.fail("unsloth/parallel_env.py has no _LEGACY table")


def test_every_core_layout_variable_is_cleared():
    missing = _core_layout_variables() - set(parallel_launch._LAYOUT_ENV)
    assert not missing, missing
