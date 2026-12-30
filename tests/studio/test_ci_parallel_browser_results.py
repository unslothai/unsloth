# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

import pytest
import yaml


WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/studio-frontend-ci.yml"


def _workflow_bash():
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if not git:
        return None
    candidate = Path(git).resolve().parent.parent / "bin" / "bash.exe"
    return str(candidate) if candidate.is_file() else None


BASH = _workflow_bash()
pytestmark = pytest.mark.skipif(not BASH, reason = "requires the workflow's bash shell")


@pytest.mark.parametrize("failing", ["", "chromium", "firefox"])
def test_browser_children_are_isolated_and_both_results_gate(tmp_path, failing):
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["windows"]["steps"]
    script = next(
        s["run"]
        for s in steps
        if s.get("name") == "Data settings deletion choices in Chromium and Firefox"
    )
    stub = r"""
python() {
  printf '%s %s %s %s\n' "$PW_ENGINE" "$PW_PORT" "$PW_OUT" "$VITE_TEST_CACHE_DIR"
  touch "$PW_ENGINE.ready"
  for attempt in $(seq 1 100); do
    [ -e chromium.ready ] && [ -e firefox.ready ] && break
    sleep 0.02
  done
  [ -e chromium.ready ] && [ -e firefox.ready ] || return 9
  [ "$PW_ENGINE" != "$FAIL_ENGINE" ] || return 7
}
"""
    result = subprocess.run(
        [BASH, "-e", "-o", "pipefail", "-c", stub + script],
        cwd = tmp_path,
        env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "FAIL_ENGINE": failing},
        text = True,
        capture_output = True,
        timeout = 15,
    )
    assert result.returncode == bool(failing), result.stdout + result.stderr
    assert "chromium 5420 logs/data_settings_report.json" in result.stdout
    assert "firefox 5421 logs/data_settings_firefox_report.json" in result.stdout
    assert f"{tmp_path}/vite-data-chromium" in result.stdout
    assert f"{tmp_path}/vite-data-firefox" in result.stdout
    assert (tmp_path / "chromium.ready").exists()
    assert (tmp_path / "firefox.ready").exists()


def _linux_script():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["build"]["steps"]
    return next(
        s["run"]
        for s in steps
        if s.get("name") == "Browser smoke groups for data settings and frontend controls"
    )


CHECKS = [
    "data_settings",
    "settings_tabs",
    "settings_tabs_blocked",
    "find_in_page",
    "slide_tables",
    "keyboard_shortcuts",
    "strip_ansi_smoke",
    "slide_text",
    "composer_icons",
    "research_review",
    "tool_activity",
    "thread_window",
]
CONTROLS = CHECKS[1:10]


def _run_tree(
    script,
    cwd,
    env,
    timeout = 15,
):
    """A timeout kills every process group and harness the script started."""
    process = subprocess.Popen(
        [BASH, "-e", "-o", "pipefail", "-c", script],
        cwd = cwd,
        env = env,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        text = True,
        start_new_session = True,
    )
    try:
        stdout, stderr = process.communicate(timeout = timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate(timeout = 5)
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)


def _linux_stubs(tmp_path):
    stub = r"""
import json
import os
from pathlib import Path
import signal
import sys
import time

name = Path(sys.argv[1]).stem.removeprefix("playwright_")
if os.environ.get("PW_CHUNK_FAIL"):
    name += "_blocked"
record = {"args": sys.argv[1:], "env": {key: value for key, value in os.environ.items()
          if key.startswith(("PW_", "VITE_", "SMOKE_"))}, "pid": os.getpid()}

def cancel(signum, frame):
    time.sleep(float(os.environ.get("TEARDOWN_S", "0")))     # a harness stopping its Vite server
    Path(f"{name}.stopped").touch()
    sys.exit(128 + signum)

signal.signal(signal.SIGTERM, cancel)
Path(f"{name}.tmp").write_text(json.dumps(record))
Path(f"{name}.tmp").replace(f"{name}.json")
if name in {"data_settings", "settings_tabs"}:
    deadline = time.monotonic() + 5
    while not all(Path(f"{other}.json").exists() for other in ("data_settings", "settings_tabs")):
        if time.monotonic() > deadline:
            sys.exit(9)
        time.sleep(0.01)
if os.environ.get("CANCEL_TEST"):
    time.sleep(60)
with open("order.log", "a") as out:
    out.write(name + "\n")
print(name)
sys.exit(7 if name == os.environ.get("FAIL_CHECK") else 0)
"""
    (tmp_path / "stub_python.py").write_text(stub, encoding = "utf-8")
    python = tmp_path / "python3"
    # A wrapper, since a shebang cannot carry an interpreter path with spaces.
    python.write_text(
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(tmp_path / "stub_python.py"))} "$@"\n',
        encoding = "utf-8",
    )
    python.chmod(0o755)
    timeout = tmp_path / "timeout"
    timeout.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> timeout.args\nshift 2\nexec "$@"\n',
        encoding = "utf-8",
    )
    timeout.chmod(0o755)
    # Workflow smoke controls must not leak in from the calling shell.
    inherited = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PW_", "VITE_", "SMOKE_"))
        and k not in ("FAIL_CHECK", "CANCEL_TEST", "TEARDOWN_S")
    }
    return {
        **inherited,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(tmp_path),
    }


@pytest.mark.skipif(os.name == "nt", reason = "Linux workflow uses POSIX tools")
@pytest.mark.parametrize("failing", ["", *CHECKS])
def test_linux_groups_overlap_and_collect_every_result(tmp_path, failing):
    env = {**_linux_stubs(tmp_path), "FAIL_CHECK": failing}
    # Reusing logs and cache paths covers a repeated local run.
    for _ in range(2 if not failing else 1):
        for record in tmp_path.glob("*.json"):
            record.unlink()
        (tmp_path / "order.log").unlink(missing_ok = True)
        (tmp_path / "timeout.args").unlink(missing_ok = True)
        result = _run_tree(_linux_script(), tmp_path, env)
        assert result.returncode == bool(failing), result.stdout + result.stderr
        label = failing.removesuffix("_smoke")
        assert (f"::error title=Browser smoke {label}::" in result.stdout) == bool(
            failing
        ), result.stdout
        records = {name: json.loads((tmp_path / f"{name}.json").read_text()) for name in CHECKS}
        order = (tmp_path / "order.log").read_text().splitlines()
        assert sorted(order) == sorted(CHECKS)
        assert [name for name in order if name in CONTROLS] == CONTROLS
        assert order.index("data_settings") < order.index("tool_activity")
        for name, record in records.items():
            group = "controls" if name in CONTROLS else "data"
            cache = None if name == "thread_window" else str(tmp_path / f"vite-frontend-{group}")
            assert record["env"].get("VITE_TEST_CACHE_DIR") == cache, name
            label = "strip_ansi" if name == "strip_ansi_smoke" else name
            assert f"{label}: exit {7 if name == failing else 0}" in result.stdout
        blocked = records["settings_tabs_blocked"]["env"]
        assert (blocked["PW_CHUNK_FAIL"], blocked["PW_PORT"], blocked["PW_OUT"]) == (
            "data",
            "5400",
            "logs/settings_tabs_blocked_report.json",
        )
        assert "PW_CHUNK_FAIL" not in records["settings_tabs"]["env"]
        assert records["strip_ansi_smoke"]["env"]["PW_BROWSER"] == "chromium"
        assert records["composer_icons"]["args"][-1] == "chromium"
        # Beside the long-thread window check, whose default port is the same.
        assert records["tool_activity"]["env"]["SMOKE_PORT"] == "5221"
        assert "SMOKE_PORT" not in records["thread_window"]["env"]
        assert sorted((tmp_path / "timeout.args").read_text().splitlines()) == [
            "--kill-after=30s 10m env PW_ENGINE=chromium SMOKE_PORT=5221 "
            "python3 tests/studio/playwright_tool_activity.py --json",
            "--kill-after=30s 10m python3 tests/studio/playwright_thread_window.py",
            "--kill-after=30s 180s python3 tests/studio/playwright_composer_icons.py chromium",
        ]
        assert (tmp_path / "logs/playwright-frontend-data.log").is_file()
        assert (tmp_path / "logs/playwright-frontend-thread.log").is_file()
        assert (tmp_path / "logs/playwright-frontend-controls.log").is_file()


@pytest.mark.skipif(os.name == "nt", reason = "Linux cancellation uses POSIX signals")
def test_linux_cancel_stops_both_active_harnesses(tmp_path):
    env = {**_linux_stubs(tmp_path), "CANCEL_TEST": "1"}
    process = subprocess.Popen(
        [BASH, "-e", "-o", "pipefail", "-c", _linux_script()],
        cwd = tmp_path,
        env = env,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        text = True,
        start_new_session = True,
    )
    records = []
    try:
        deadline = time.monotonic() + 10
        while not all((tmp_path / f"{name}.json").exists() for name in CHECKS[:2]):
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        records = [json.loads((tmp_path / f"{name}.json").read_text()) for name in CHECKS[:2]]
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout = 10)
        assert process.returncode == 143, stdout + stderr
        # Groups write to files, so a cancelled step still prints what both ran.
        assert "::group::data_settings" in stdout and "::group::settings_tabs" in stdout, (
            stdout + stderr
        )
        for name, record in zip(CHECKS[:2], records):
            assert (tmp_path / f"{name}.stopped").exists()
            with pytest.raises(ProcessLookupError):
                os.kill(record["pid"], 0)
        assert not (tmp_path / "settings_tabs_blocked.json").exists()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout = 5)
        for record_path in tmp_path.glob("*.json"):
            record = json.loads(record_path.read_text())
            try:
                os.kill(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_linux_groups_step_bound_leaves_the_job_room_for_setup():
    """A job timeout skips the failure-only log upload, so the step's bound must be smaller."""
    job = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["build"]
    step = next(
        s
        for s in job["steps"]
        if s.get("name") == "Browser smoke groups for data settings and frontend controls"
    )
    assert 0 < step["timeout-minutes"] and step["timeout-minutes"] + 20 <= job["timeout-minutes"]


@pytest.mark.skipif(os.name == "nt", reason = "Linux cancellation uses POSIX signals")
def test_linux_cancel_keeps_the_logs_through_a_second_signal(tmp_path):
    """The runner cancels with SIGINT, then SIGTERM, possibly while a harness is still stopping."""
    env = {**_linux_stubs(tmp_path), "CANCEL_TEST": "1", "TEARDOWN_S": "2"}
    process = subprocess.Popen(
        [BASH, "-e", "-o", "pipefail", "-c", _linux_script()],
        cwd = tmp_path,
        env = env,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
        text = True,
        start_new_session = True,
    )
    records = []
    try:
        deadline = time.monotonic() + 10
        while not all((tmp_path / f"{name}.json").exists() for name in CHECKS[:2]):
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        records = [json.loads((tmp_path / f"{name}.json").read_text()) for name in CHECKS[:2]]
        process.send_signal(signal.SIGINT)
        time.sleep(0.5)
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout = 15)
        assert "::group::data_settings" in stdout and "::group::settings_tabs" in stdout, (
            stdout + stderr
        )
        for name, record in zip(CHECKS[:2], records):
            assert (tmp_path / f"{name}.stopped").exists(), name  # teardown finished, not cut off
            with pytest.raises(ProcessLookupError):
                os.kill(record["pid"], 0)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout = 5)
        for record in records:
            try:
                os.kill(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_linux_long_thread_window_runs_after_the_background_lanes():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["build"]["steps"]
    started = next(i for i, s in enumerate(steps) if s.get("id") == "lanes")
    collected = next(
        i for i, s in enumerate(steps) if s.get("name", "").startswith("Collect the background")
    )
    window = [i for i, s in enumerate(steps) if "playwright_thread_window.py" in s.get("run", "")]
    assert started < collected and len(window) == 1
    assert window[0] > collected, "beside the unit tests it can use up its whole time limit"


POINTER = ["tooltip_switch", "nonmodal_menus", "message_timing_card", "probe_dismiss_guard"]


@pytest.mark.skipif(os.name == "nt", reason = "Linux workflow uses POSIX tools")
@pytest.mark.parametrize("failing", ["", *POINTER])
def test_linux_pointer_checks_all_run_and_each_gates(tmp_path, failing):
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["build"]["steps"]
    (script,) = [s["run"] for s in steps if "playwright_tooltip_switch.py" in s.get("run", "")]
    env = {**_linux_stubs(tmp_path), "FAIL_CHECK": failing}
    result = _run_tree(script, tmp_path, env)
    assert result.returncode == bool(failing), result.stdout + result.stderr
    order = (tmp_path / "order.log").read_text().splitlines()
    assert sorted(order) == sorted(POINTER)
    assert [name for name in order if name in POINTER[:2]] == POINTER[:2]
    assert [name for name in order if name in POINTER[2:]] == POINTER[2:]
    for name in POINTER:
        label = name.removeprefix("probe_")
        assert f"{label}: exit {7 if name == failing else 0}" in result.stdout
        assert (f"::error title=Browser check {label}::" in result.stdout) == (name == failing)
        cache = json.loads((tmp_path / f"{name}.json").read_text())["env"].get(
            "VITE_TEST_CACHE_DIR"
        )
        assert cache == (str(tmp_path / "vite-frontend-render") if name in POINTER[:2] else None)


def test_windows_unit_tests_are_the_npm_test_ones():
    steps = yaml.safe_load(WORKFLOW.read_text(encoding = "utf-8"))["jobs"]["windows"]["steps"]
    (run,) = [s["run"].strip() for s in steps if s.get("name") == "Unit tests"]
    package = WORKFLOW.parents[2] / "studio/frontend/package.json"
    script = json.loads(package.read_text(encoding = "utf-8"))["scripts"]["test"]
    assert run == script.replace(" --test ", " --test --test-concurrency=5 ")
