# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""caio 1.0.0 has no wheel for Windows on ARM and Intel Macs: setup compiled it, which needs Rust, and failed."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement

REQUIREMENTS = Path(__file__).resolve().parents[3] / "studio" / "backend" / "requirements"


@pytest.mark.parametrize("file", ["studio.txt", "single-env/constraints.txt"])
@pytest.mark.parametrize(
    "platform, machine, held",
    [
        ("win32", "ARM64", True),
        ("win32", "AMD64", True),
        ("darwin", "x86_64", True),
        ("darwin", "arm64", False),
        ("linux", "x86_64", False),
        ("linux", "aarch64", False),
    ],
)
def test_the_release_without_a_wheel_is_held_back(file, platform, machine, held):
    lines = (REQUIREMENTS / file).read_text(encoding = "utf-8").splitlines()
    [pin] = [Requirement(line) for line in lines if line.startswith("caio")]
    assert pin.marker.evaluate({"sys_platform": platform, "platform_machine": machine}) is held
    assert "0.13.0" in pin.specifier and "1.0.0" not in pin.specifier
