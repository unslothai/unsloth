# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Core runs the python floor check on one leg only, so that leg must exist in the matrix:
a mistyped id would schedule the HARD GATE on zero legs and leave every Core run green."""

import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".github" / "scripts"))
import core_ci_plan  # noqa: E402

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "consolidated-tests-ci.yml"
)
STEP = "python floor compatibility (HARD GATE)"


def test_the_floor_gate_selects_exactly_one_existing_leg():
    job = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["consolidated"]
    ids = [combo["id"] for combo in job["strategy"]["matrix"]["combo"]]
    (step,) = [s for s in job["steps"] if s.get("name") == STEP]
    condition = step["if"]
    assert condition.startswith("${{ !cancelled() &&"), condition
    selected = re.findall(r"matrix\.combo\.id == '([^']+)'", condition)
    assert len(selected) == 1 and selected[0] in ids, (selected, ids)
    # The matrix exclude is computed per run; core_ci_plan.py may never name the floor leg in it.
    assert job["strategy"]["matrix"]["exclude"] == (
        "${{ fromJSON(needs.resolve-zoo-ref.outputs.exclude) }}"
    )
    assert core_ci_plan.KEEP == selected[0] and selected[0] not in core_ci_plan.MAY_LEAVE_OUT
    assert "tests/test_python39_compatibility.py" in step["run"]
