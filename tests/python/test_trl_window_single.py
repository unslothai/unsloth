# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Every trl requirement in pyproject.toml must declare the same window (#22264)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_pyproject_declares_one_trl_window() -> None:
    if sys.version_info < (3, 11):
        pytest.skip("tomllib needs Python 3.11+")
    import tomllib

    project = tomllib.loads(PYPROJECT.read_text(encoding = "utf-8"))["project"]
    lists = {"dependencies": project.get("dependencies") or []}
    lists.update(project.get("optional-dependencies") or {})
    windows = {}
    for name, reqs in lists.items():
        for raw in reqs:
            req = Requirement(raw)
            if req.name.lower() == "trl":
                windows.setdefault(str(req.specifier), []).append(name)
    assert windows, "pyproject.toml declares no trl requirement"
    assert len(windows) == 1, f"trl windows differ across lists: {windows}"
