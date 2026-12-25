# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses the native files of some releases, so Windows installs one it was seen to accept."""

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS = REPO_ROOT / "studio" / "backend" / "requirements"


def _pins(file, name, platform, machine, python):
    if file == "pyproject.toml":
        text = (REPO_ROOT / file).read_text(encoding = "utf-8")
        found = re.findall(rf'^\s*"({name}\b[^"]*)"', text, re.MULTILINE)
    else:
        lines = (REQUIREMENTS / file).read_text(encoding = "utf-8").splitlines()
        found = [line for line in lines if re.match(rf"{name}\b", line)]
    env = {"sys_platform": platform, "platform_machine": machine, "python_version": python}
    pins = [Requirement(line) for line in found]
    return [str(pin.specifier) for pin in pins if not pin.marker or pin.marker.evaluate(env)]


@pytest.mark.parametrize("file", ["studio.txt", "pyproject.toml"])
@pytest.mark.parametrize(
    "platform, machine, python, pins",
    [
        ("win32", "AMD64", "3.13", ["==2.0.2"]),
        ("win32", "AMD64", "3.10", ["==2.0.2"]),
        ("win32", "ARM64", "3.13", ["==2.0.2"]),
        # primp 2 needs Python 3.10, and only Windows has Smart App Control.
        ("win32", "AMD64", "3.9", []),
        ("linux", "x86_64", "3.13", []),
        ("darwin", "arm64", "3.13", []),
    ],
)
def test_web_search_on_windows_gets_a_primp_that_loads(file, platform, machine, python, pins):
    assert _pins(file, "primp", platform, machine, python) == pins


@pytest.mark.parametrize("python", ["3.12", "3.13", "3.14"])
def test_chat_only_numpy_loads_on_windows_arm64(python):
    assert _pins("no-torch-runtime.txt", "numpy", "win32", "ARM64", python) == ["==2.5.5"]
