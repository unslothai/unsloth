# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""caio 1.0.0 has no wheel for native ARM64 Python on Windows (used with an NVIDIA GPU) or for Intel Macs, so setup
compiled it there, which needs Rust. Windows on ARM without an NVIDIA GPU uses x64 Python, which has a wheel."""

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS = REPO_ROOT / "studio" / "backend" / "requirements"


def _caio_pin(file):
    if file == "pyproject.toml":
        text = (REPO_ROOT / file).read_text(encoding = "utf-8")
        found = re.findall(r'^\s*"(caio\b[^"]*)"', text, re.MULTILINE)
    else:
        lines = (REQUIREMENTS / file).read_text(encoding = "utf-8").splitlines()
        found = [line for line in lines if line.startswith("caio")]
    [pin] = found
    return Requirement(pin)


@pytest.mark.parametrize("file", ["studio.txt", "single-env/constraints.txt", "pyproject.toml"])
@pytest.mark.parametrize(
    "platform, machine, python, held",
    [
        ("win32", "ARM64", "3.13", True),
        ("win32", "AMD64", "3.13", True),
        ("win32", "AMD64", "3.11", True),
        ("darwin", "x86_64", "3.12", True),
        # fastmcp's Python 3.10 line needs caio 0.9, and uv cannot resolve it once caio is named.
        ("win32", "AMD64", "3.10", False),
        ("darwin", "x86_64", "3.10", False),
        ("darwin", "arm64", "3.13", False),
        ("linux", "x86_64", "3.13", False),
        ("linux", "aarch64", "3.13", False),
    ],
)
def test_the_release_without_a_wheel_is_held_back(file, platform, machine, python, held):
    pin = _caio_pin(file)
    env = {"sys_platform": platform, "platform_machine": machine, "python_version": python}
    assert pin.marker.evaluate(env) is held
    assert "0.13.0" in pin.specifier and "1.0.0" not in pin.specifier
