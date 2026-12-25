# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A live MXC check that ends without an answer must not switch the sandbox off until a restart."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from core.inference import mxc_probe, os_sandbox, sandbox_windows_mxc, tools

DLL_INIT_FAILED = 0xC0000142


@pytest.fixture(autouse = True)
def _fresh():
    mxc_probe.invalidate_cache()
    yield
    mxc_probe.invalidate_cache()


@pytest.fixture
def host(monkeypatch):
    """A clock that moves on request, and a scripted live check: one (available, reason) per call."""
    state = SimpleNamespace(now = 1000.0, answers = [], calls = 0)
    monkeypatch.setattr(
        mxc_probe, "time", SimpleNamespace(monotonic = lambda: state.now, sleep = time.sleep)
    )
    monkeypatch.setattr(mxc_probe.mxc_runtime, "installation_identity", lambda: "runtime-a")

    def live(*_args, **_kwargs):
        state.calls += 1
        return state.answers.pop(0)

    monkeypatch.setattr(mxc_probe, "_probe", live)
    return state


OK = (True, "passed")


def test_an_unclean_check_is_asked_again_after_a_minute(host, tmp_path):
    python = str(tmp_path / "python.exe")
    host.answers = [(False, mxc_probe._unclean("crashed")), OK]
    assert mxc_probe.probe(python) == (False, "crashed")
    host.now += 59
    assert mxc_probe.probe(python) == (False, "crashed") and host.calls == 1
    host.now += 2
    assert mxc_probe.probe(python) == OK and host.calls == 2
    host.now += 10**6  # a verdict stays
    assert mxc_probe.probe(python) == OK and host.calls == 2


def test_a_check_that_never_answers_is_asked_less_and_less(host, tmp_path):
    python = str(tmp_path / "python.exe")
    host.answers = [(False, mxc_probe._unclean("crashed")) for _ in range(20)]
    for _ in range(3600):  # one hour of calls, one a second
        mxc_probe.probe(python)
        host.now += 1
    assert host.calls == 7  # 0, 60, 180, 480, 1380, 2280 and 3180 s


def test_a_verdict_of_the_controls_is_never_asked_again(host, tmp_path):
    python = str(tmp_path / "python.exe")
    failed = (False, "the live MXC positive/negative controls failed: ['outside_read_denied']")
    host.answers = [failed]
    for _ in range(5):
        assert mxc_probe.probe(python) == failed
        host.now += 86400
    assert host.calls == 1


def test_nobody_waits_twice_for_the_whole_time_limit(host, tmp_path, monkeypatch):
    python = str(tmp_path / "python.exe")
    host.answers = [(False, mxc_probe._unclean("no answer", slow = True))]
    mxc_probe.probe(python)
    host.now += 61
    entered, release = threading.Event(), threading.Event()

    def slow(*_args, **_kwargs):
        host.calls += 1
        entered.set()
        release.wait(10)
        return OK

    monkeypatch.setattr(mxc_probe, "_probe", slow)
    for _ in range(3):  # the old answer at once, one check in the background
        assert mxc_probe.probe(python) == (False, "no answer")
    assert entered.wait(10) and host.calls == 2
    release.set()
    deadline = time.monotonic() + 10
    while mxc_probe.probe(python) != OK and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mxc_probe.probe(python) == OK and host.calls == 2


def test_a_chat_is_told_the_shell_that_runs_after_a_later_check(host, tmp_path, monkeypatch):
    """Git Bash cannot start in the sandbox; cmd can, but its first check got no answer."""
    bash, cmd = str(tmp_path / "bash.exe"), str(tmp_path / "cmd.exe")
    monkeypatch.setattr(tools.sys, "platform", "win32")
    monkeypatch.delenv("UNSLOTH_MXC_TERMINAL_CMD", raising = False)
    monkeypatch.setattr(tools, "_windows_bash", lambda: bash)
    monkeypatch.setattr(tools, "_windows_system_cmd", lambda: cmd)
    monkeypatch.setattr(tools, "_request_profile", [None, 0.0])

    def capability(*, execution_kind, selected_executable):
        available, reason = mxc_probe.probe(selected_executable, execution_kind = execution_kind)
        return SimpleNamespace(available = available, reason = reason)

    monkeypatch.setattr(tools.os_sandbox, "capability_snapshot", capability)
    host.answers = [
        (False, mxc_probe.MSYS_NAMESPACE_REASON),
        (False, mxc_probe._unclean("crashed")),
        OK,
    ]
    assert tools._profile_for_request() == tools._terminal_profile() == "bash"
    host.now += 61
    assert tools._terminal_profile() == "cmd_isolated"  # a tool call asks again
    assert tools._profile_for_request() == "cmd_isolated" and host.calls == 3


def test_the_settings_page_asks_again_too(monkeypatch):
    """An unclean answer has no host key, so the next read starts a check instead of showing it for good."""
    os_sandbox.forget_tool_isolation()
    os_sandbox.note_tool_isolation("python", False, reason = mxc_probe._unclean("crashed"))
    try:
        assert os_sandbox._tool_isolation["python"][3] == ""
        os_sandbox.note_tool_isolation("python", False, reason = "a verdict")
        assert os_sandbox._tool_isolation["python"][3] == os_sandbox._host_key()
    finally:
        os_sandbox.forget_tool_isolation()


def _live(
    monkeypatch,
    tmp_path,
    *,
    seconds,
    exit_code,
    output = "last words\n",
):
    clock = [0.0]

    class Finished:
        returncode = exit_code

        def poll(self):
            return exit_code

        def communicate(self, timeout = None):
            clock[0] += seconds
            return output, None

    monkeypatch.setattr(
        mxc_probe, "time", SimpleNamespace(monotonic = lambda: clock[0], sleep = time.sleep)
    )
    seen = {}
    monkeypatch.setattr(mxc_probe.sys, "platform", "win32")
    monkeypatch.setattr(
        mxc_probe.sys, "getwindowsversion", lambda: SimpleNamespace(build = 26200), raising = False
    )
    monkeypatch.setattr(mxc_probe.mxc_runtime, "wxc_path", lambda: tmp_path / "wxc-exec.exe")
    monkeypatch.setattr(
        mxc_probe.mxc_policy, "build_launch_request", lambda plan: seen.update(plan = plan) or {}
    )
    monkeypatch.setattr(mxc_probe.mxc_adapter, "spawn", lambda *_a, **_k: Finished())
    monkeypatch.setattr(mxc_probe.mxc_adapter, "abort", lambda _proc: None)
    monkeypatch.setattr(mxc_probe.mxc_adapter, "release_runtime", lambda _proc: None)
    monkeypatch.setattr(
        mxc_probe.mxc_adapter,
        "completion_result",
        lambda _proc: {"exitCode": exit_code, "cleanup": "complete"},
    )
    monkeypatch.setattr(mxc_probe.subprocess, "CREATE_NO_WINDOW", 0, raising = False)
    result = mxc_probe._probe(str(tmp_path / "python.exe"), "python")
    return result, seen["plan"]


def test_a_new_python_gets_a_minute_to_start(monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_MXC_ALLOW_DACL_FALLBACK", raising = False)
    _result, plan = _live(monkeypatch, tmp_path, seconds = 0.3, exit_code = 1)
    assert plan.timeout_seconds + mxc_probe.mxc_policy._CLOCK_MARGIN_S == 60


def test_the_reason_names_the_exit_code_and_the_seconds(monkeypatch, tmp_path, caplog):
    with caplog.at_level("WARNING", logger = mxc_probe.logger.name):
        (available, reason), _plan = _live(monkeypatch, tmp_path, seconds = 0.3, exit_code = 7)
    assert available is False and isinstance(reason, mxc_probe.UncleanProbe) and not reason.slow
    assert reason == "the live MXC probe did not complete cleanly (exit code 0x00000007, 0.3 s)"
    assert "last words" in caplog.text


def test_a_container_stopped_by_its_time_limit_says_so(monkeypatch, tmp_path):
    (available, reason), _plan = _live(monkeypatch, tmp_path, seconds = 60.2, exit_code = 1)
    assert available is False and reason.slow
    assert "stopped after 60 s without an answer" in reason


@pytest.mark.parametrize("desktop", [True, False])
def test_a_service_without_a_desktop_is_named(monkeypatch, tmp_path, desktop):
    monkeypatch.setattr(mxc_probe, "_has_desktop", lambda: desktop)
    (available, reason), _plan = _live(
        monkeypatch, tmp_path, seconds = 0.2, exit_code = DLL_INIT_FAILED
    )
    assert available is False
    assert (reason == mxc_probe.NO_DESKTOP_REASON) is not desktop
    assert isinstance(reason, mxc_probe.UncleanProbe) is desktop


def test_the_advice_without_a_desktop_is_not_another_install(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setattr(
        sandbox_windows_mxc.mxc_probe,
        "probe",
        lambda *_a, **_k: (False, mxc_probe.NO_DESKTOP_REASON),
    )
    monkeypatch.setattr(sandbox_windows_mxc.mxc_read_grants, "revoke_recorded", lambda: None)
    capability = sandbox_windows_mxc.capability_snapshot(
        execution_kind = "python", selected_executable = str(tmp_path / "python.exe")
    )
    assert capability.reason.startswith("Start Unsloth in a signed-in Windows session")
    assert "signed-in Windows session" in capability.remediation
    assert "Install the pinned" not in capability.remediation
