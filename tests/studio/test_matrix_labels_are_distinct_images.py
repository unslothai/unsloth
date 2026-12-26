# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from collections import Counter
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
WORKFLOW = REPO / ".github" / "workflows" / "studio-tool-sandbox-live.yml"

# From job logs; when GitHub moves an alias, update here and the matrix.
IMAGE_OF = {
    "windows-latest": "windows-2025-vs2026",
    "windows-2025": "windows-2025-vs2026",
    "windows-2025-vs2026": "windows-2025-vs2026",
    "windows-2022": "windows-2022",
    "windows-11-arm": "windows-11-vs2026-arm",
    "windows-11-vs2026-arm": "windows-11-vs2026-arm",
}
PLATFORMS = {
    "linux": {
        "ubuntu-26.04",
        "ubuntu-24.04",
        "ubuntu-22.04",
        "ubuntu-26.04-arm",
        "ubuntu-24.04-arm",
        "ubuntu-22.04-arm",
        "ubuntu-slim",
    },
    "macos": {"macos-15", "macos-26", "macos-15-intel", "macos-26-intel", "xcode-27"},
    "windows": {"windows-2025-vs2026", "windows-2022", "windows-11-vs2026-arm"},
}


def _images(job: str) -> Counter:
    matrix = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"][job]["strategy"]["matrix"]
    labels = list(matrix["os"]) + [entry["os"] for entry in matrix.get("include") or []]
    return Counter(IMAGE_OF.get(label, label) for label in labels)


@pytest.mark.parametrize("job", sorted(PLATFORMS))
def test_each_image_runs_the_sandbox_suites_exactly_once(job):
    assert _images(job) == Counter(PLATFORMS[job])


def test_the_wsl_leg_is_still_there():
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]
    assert "sandbox_wsl_leg.sh" in str(jobs["wsl"]["steps"])
