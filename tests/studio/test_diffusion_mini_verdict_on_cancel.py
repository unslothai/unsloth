# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from pathlib import Path

import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "studio-diffusion-mini.yml"
)


def _jobs():
    return yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]


def _verdict():
    jobs = _jobs()
    [job] = [j for j in jobs.values() if j.get("name") == "diffusion mini verdict"]
    return job


def test_the_verdict_skips_a_cancelled_run():
    cond = str(_verdict()["if"])
    assert "!cancelled()" in cond, cond
    assert "always()" not in cond, cond


def test_the_verdict_still_judges_a_plan_that_failed():
    job = _verdict()
    # success() skips the verdict if plan fails.
    assert "success()" not in str(job["if"])
    assert "plan" in job["needs"]
    void = [s for s in job["steps"] if "needs.plan.result != 'success'" in str(s.get("if", ""))]
    assert void and "exit 2" in void[0]["run"], void
