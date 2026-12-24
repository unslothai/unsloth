# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The diffusion_mini verdict reports a plan that failed, but not a run that was cancelled.

With ``if: always()`` the verdict job ran after a cancelled run (a superseded push, or queued runs
cleared during a CI backlog), found the plan ``cancelled`` and failed with "VOID: the plan job did not
succeed", so every PR whose run was cancelled showed a red check with nothing compared.
"""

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
    # success() (the default) would skip the verdict when the plan fails, hiding the VOID.
    assert "success()" not in str(job["if"])
    assert "plan" in job["needs"]
    void = [s for s in job["steps"] if "needs.plan.result != 'success'" in str(s.get("if", ""))]
    assert void and "exit 2" in void[0]["run"], void
