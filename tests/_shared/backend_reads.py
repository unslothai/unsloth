# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fails a backend test that reads a file of studio/frontend, unsloth/ or tests/ which a pull request could change
without running that test (.github/scripts/backend_ci_plan.py). The nightly run turns it on with UNSLOTH_BACKEND_READS=1.

Not on pull requests: which of two tests fills a shared cache first depends on the xdist order."""

import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "_backend_ci_plan", REPO / ".github" / "scripts" / "backend_ci_plan.py"
)
plan = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan)


def area_of(path: str) -> str | None:
    """The plan's area of a file, None when a change to it runs every shard anyway."""
    path = os.path.normpath(os.path.join(os.getcwd(), path))
    root = f"{REPO}{os.sep}"
    if not path.startswith(root):
        return None
    path = path[len(root) :].replace(os.sep, "/")
    # A compiled module stands for its source: <folder>/__pycache__/<name>.cpython-313.pyc
    path = re.sub(r"__pycache__/([^/.]+)\.[^/]*$", r"\1.py", path)
    if path.startswith(plan.EVERY_FILE) or path in plan.LOADED_BY_THE_BACKEND:
        return None
    return next((name for name, prefixes in plan.AREAS.items() if path.startswith(prefixes)), None)


class Recorder:
    def __init__(self):
        self.current = None
        self.seen = {}
        self.listed = {}

    def hook(self, event, args):
        if self.current is None or event != "open":
            return
        path = args[0] if args else None
        if isinstance(path, (str, os.PathLike)):
            area = area_of(os.fspath(path))
            if area:
                self.seen.setdefault(self.current, {}).setdefault(area, os.fspath(path))

    def missing(self, name: str) -> dict:
        read = self.seen.pop(name, {})
        for area in read:
            if area not in self.listed:
                self.listed[area] = set(plan.readers({area}))
        return {area: path for area, path in read.items() if name not in self.listed[area]}

    @pytest.hookimpl(hookwrapper = True)
    def pytest_make_collect_report(self, collector):
        path = getattr(collector, "path", None)
        if path is not None and path.suffix == ".py" and path.is_relative_to(plan.BACKEND):
            self.current = path.relative_to(plan.BACKEND).as_posix()
        yield
        self.current = None

    @pytest.hookimpl(hookwrapper = True)
    def pytest_runtest_protocol(self, item):
        if item.path.is_relative_to(plan.BACKEND):
            self.current = item.path.relative_to(plan.BACKEND).as_posix()
        yield
        self.current = None

    @pytest.hookimpl(trylast = True)
    def pytest_runtest_teardown(self, item):
        if self.current is None:
            return
        name, self.current = self.current, None
        missing = self.missing(name)
        assert not missing, (
            f"{name} reads {missing}, and a pull request that changes only that would not run it. In "
            f".github/scripts/backend_ci_plan.py add the file to LOADED_BY_THE_BACKEND, or the test to UNNAMED."
        )


def pytest_configure(config):
    recorder = Recorder()
    sys.addaudithook(recorder.hook)
    config.pluginmanager.register(recorder, "backend-reads")
