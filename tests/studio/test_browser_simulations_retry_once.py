# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Retries a flaky browser driver once; a driver that fails twice must still fail the leg."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

WORKFLOW = (
    Path(__file__).resolve().parents[2]
    / ".github"
    / "workflows"
    / "studio-composer-compatibility.yml"
)

DRIVERS = (
    "playwright_prompt_queue_actions.py",
    "playwright_composer_settings.py",
    "playwright_queue_localization.py",
    "playwright_composer_deferred_prompt.py",
)


def _step() -> str:
    document = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))
    for job in document["jobs"].values():
        for step in job.get("steps", []):
            if step.get("name") == "Browser simulations":
                return step["run"]
    raise AssertionError(f"{WORKFLOW.name} has no `Browser simulations` step")


def test_the_step_defines_the_retry_helper():
    assert "run_driver()" in _step(), (
        "`Browser simulations` no longer defines run_driver, so a single lost browser "
        "target fails the leg for whichever pull request happened to be running"
    )


@pytest.mark.parametrize("driver", DRIVERS)
def test_every_driver_goes_through_the_helper(driver):
    """A driver called directly is one that still fails on the first transient."""
    step = _step()
    for line in step.splitlines():
        if driver not in line:
            continue
        body = step[: step.index(line)]
        assert body.rstrip().endswith("\\") or line.strip().startswith("run_driver"), (
            f"{driver} is invoked without run_driver, so it gets no retry while the "
            f"other drivers in the same loop do"
        )
        break
    else:
        raise AssertionError(f"{driver} is not invoked by the step at all")


@pytest.mark.parametrize("driver", DRIVERS)
def test_every_driver_is_still_spelled_as_a_python_invocation(driver):
    """tests/studio/test_playwright_suites_run_in_ci.py reads this text for
    `python <driver>`, so passing the command through the helper rather than naming it
    inside is what keeps that guard able to see these three."""
    assert f"python tests/studio/{driver}" in _step(), (
        f"{driver} is no longer spelled as a python invocation in the workflow, so the "
        f"suites-run-in-CI guard can no longer tell that it runs"
    )


STUBS = r"""
python() {
  local driver n
  driver=$(basename "$1")
  if [ "$driver" = _shared_smoke_server.py ]; then echo server >> "$CALLS"; return 0; fi
  echo "$driver ${PW_CHANNEL:-$PW_ENGINE} ${BASE_URL:-own} ${PW_BASE_URL:-own}" >> "$CALLS"
  [ "$driver ${PW_CHANNEL:-$PW_ENGINE}" = "$FAILING_DRIVER webkit" ] || return 0
  n=$(cat "$COUNT" 2> /dev/null || echo 0)
  echo $((n + 1)) > "$COUNT"
  [ "$n" -ge "$FAILURES" ]
}
env() { (while [ "$1" = -u ]; do unset "$2"; shift 2; done; "$@"); }
"""


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason = "runs the step under bash")
@pytest.mark.parametrize("failures", (0, 1, 2))
@pytest.mark.parametrize("driver", DRIVERS)
def test_a_second_failure_still_fails_the_leg(tmp_path, driver, failures):
    """The retry is a second chance, not an amnesty: the step's own script, with stub drivers."""
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", STUBS + _step()],
        cwd = tmp_path,
        env = {
            **os.environ,
            "CALLS": str(tmp_path / "calls"),
            "COUNT": str(tmp_path / "count"),
            "FAILING_DRIVER": driver,
            "FAILURES": str(failures),
        },
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert result.returncode == (1 if failures == 2 else 0), result.stdout + result.stderr
    calls = (tmp_path / "calls").read_text(encoding = "utf-8").splitlines()
    assert calls.count("server") == 1
    ran = [line.split() for line in calls if line != "server"]
    # Every browser runs every driver on the shared server; only the retry boots its own.
    first = sorted(c[:2] for c in ran if "own" not in c)
    browsers = ("chromium", "firefox", "webkit", "chrome", "msedge")
    assert first == sorted([name, browser] for name in DRIVERS for browser in browsers)
    retries = [c for c in ran if "own" in c]
    assert retries == [[driver, "webkit", "own", "own"]] * min(failures, 1)


def test_the_drivers_run_one_at_a_time():
    """One limits the frame time of a drag, and three browsers at once made WebKit miss a 30 s wait."""
    lines = [line.strip() for line in _step().splitlines()]
    commands = [line for line in lines if line.startswith("python tests/studio/playwright_")]
    assert len(commands) == len(DRIVERS)
    assert all(line.endswith("|| status=1") for line in commands), commands


def test_the_retry_is_bounded_at_one():
    """A loop here would turn a real regression into a slow green."""
    step = _step()
    helper = step[step.index("run_driver()") : step.index("for browser in")]
    attempts = helper.count('"$@"')
    assert attempts == 2, (
        f"run_driver runs the command {attempts} times; it must be exactly twice, once "
        f"and one retry, or a genuinely broken driver is only a slower green"
    )
    for looping in ("while", "until", "for attempt", "seq "):
        assert (
            looping not in helper
        ), f"run_driver contains `{looping}`: the retry has to stay bounded at one"


def test_the_retry_records_the_browser_process():
    """Only the retry sets DEBUG=pw:browser; its TargetClosedError logs launch, stderr, exit."""
    step = _step()
    helper = step[step.index("run_driver()") : step.index("for browser in")]
    first, second = [line.strip() for line in helper.splitlines() if '"$@"' in line]
    assert "DEBUG=" not in first, "the first attempt should run exactly as before"
    assert second.startswith("if DEBUG=pw:browser ") and '"$@"' in second, (
        "the retry no longer records the browser process, so a twice-closed target "
        "leaves no reason in the artifact"
    )


def test_a_red_typing_gate_does_not_hide_the_browser_simulations():
    """A step without a status function in its `if:` is skipped once any earlier step failed."""
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["composer"]["steps"]
    names = [step.get("name") for step in steps]
    gate = names.index("Browser gate for long-chat typing cost")
    for name in (
        "Create isolated test environment",
        "Install browser engines",
        "Browser simulations",
        "Native Safari simulations",
    ):
        assert names.index(name) > gate
        assert "!cancelled()" in str(steps[names.index(name)].get("if")), name
