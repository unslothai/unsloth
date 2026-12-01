# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool commands must not end Studio itself (#20495: `taskkill //F //IM python.exe` killed the backend)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from core.inference import self_kill_guard as guard
from core.inference import tools

_SERVER_PID = 4242
_LAUNCHER_PID = 4100
_WINDOWS = guard.Protected(
    pids = frozenset({_SERVER_PID, _LAUNCHER_PID, 900}),
    pgid = None,
    names = ("python.exe", "unsloth.exe"),
    cmdlines = (
        r"C:\Users\u\.unsloth\studio\unsloth_studio\Scripts\python.exe -m studio.backend.run",
    ),
)
_POSIX = guard.Protected(
    pids = frozenset({_SERVER_PID, _LAUNCHER_PID}),
    pgid = 4000,
    names = ("python", "python3.12", "unsloth"),
    cmdlines = (
        "/home/u/.unsloth/studio/unsloth_studio/bin/python /home/u/.local/bin/unsloth studio",
    ),
)

_KILLS_WINDOWS = (
    "taskkill //F //IM python.exe",  # the reported command, from Git Bash
    "taskkill /F /IM python.exe && python harvest.py",
    "taskkill /im PYTHON.EXE /t /f",
    "taskkill /F /IM py*",
    "taskkill /F /IM unsloth.exe",
    f"taskkill /F /PID {_SERVER_PID}",
    f"taskkill /F /T /PID {_LAUNCHER_PID}",
    'taskkill /F /FI "IMAGENAME eq python.exe"',
    'taskkill /F /FI "IMAGENAME ne explorer.exe"',
    "tskill python",
    'cmd /c "taskkill /F /IM python.exe"',
    'powershell -Command "Stop-Process -Name python -Force"',
    "Stop-Process -Name python,node -Force",
    f"Stop-Process -Id {_SERVER_PID}",
    "Get-Process python | Stop-Process -Force",
    "wmic process where \"name='python.exe'\" delete",
    "wmic process where \"commandline like '%studio.backend%'\" call terminate",
    "taskkill ^/F ^/IM python.exe",
)
_KILLS_POSIX = (
    "pkill python",
    "pkill -f unsloth",
    "pkill -9 -f 'unsloth studio'",
    "killall python",
    "killall -9 unsloth",
    f"kill {_SERVER_PID}",
    f"kill -9 {_LAUNCHER_PID}",
    "kill -9 -1",
    "kill -- -4000",
    "kill $(pgrep python)",
    "pgrep -f unsloth | xargs kill -9",
    "kill `pidof python`",
    "ps aux | grep python | awk '{print $2}' | xargs kill",
    "bash -c 'pkill python'",
    "sleep 1; pkill -f studio",
)
_ALLOWED_WINDOWS = (
    "taskkill /F /PID 1234",
    "taskkill /F /IM node.exe",
    "taskkill /F /IM llama-server.exe",
    'taskkill /F /FI "WINDOWTITLE eq harvest"',
    "wmic process where \"commandline like '%harvest.py%'\" call terminate",
    'tasklist /FI "IMAGENAME eq python.exe"',
    "Stop-Process -Id 1234",
    "Get-Process python",
    "python harvest.py",
)
_ALLOWED_POSIX = (
    "pkill -f harvest.py",
    "pkill -f 'python harvest.py'",
    "killall node",
    "kill 1234",
    "kill -9 1234",
    "kill %1",
    "kill -l",
    "pgrep python",
    "ps aux | grep python",
    "ps aux | grep python | grep harvest | awk '{print $2}' | xargs kill",
    "echo skill issue",
    "python -m pytest tests/test_kill_switch.py",
)


@pytest.mark.parametrize("command", _KILLS_WINDOWS)
def test_windows_self_kills_are_detected(command):
    assert guard.kills_studio(command, _WINDOWS)


@pytest.mark.parametrize("command", _KILLS_POSIX)
def test_posix_self_kills_are_detected(command):
    assert guard.kills_studio(command, _POSIX)


@pytest.mark.parametrize("command", _ALLOWED_WINDOWS)
def test_windows_targeted_commands_pass(command):
    assert not guard.kills_studio(command, _WINDOWS)


@pytest.mark.parametrize("command", _ALLOWED_POSIX)
def test_posix_targeted_commands_pass(command):
    assert not guard.kills_studio(command, _POSIX)


@pytest.mark.parametrize(
    "code, hit",
    [
        ('import os\nos.system("taskkill /F /IM python.exe")', True),
        ('import subprocess\nsubprocess.run(["taskkill", "/F", "/IM", "python.exe"])', True),
        ('import subprocess\nsubprocess.run(["taskkill", "/F", "/PID", "1234"])', False),
        ('import subprocess\nsubprocess.run(["pkill", "-f", "harvest.py"])', False),
        ("print('kill python')", False),
    ],
)
def test_python_code_is_screened(code, hit):
    assert guard.python_kills_studio(code, _WINDOWS) is hit


def test_the_real_identity_covers_this_process():
    prot = guard._discover()
    assert os.getpid() in prot.pids
    assert os.path.basename(sys.executable).lower() in prot.names
    assert guard.kills_studio(f"kill -9 {os.getpid()}", prot)
    assert guard.kills_studio(f"taskkill /F /IM {os.path.basename(sys.executable)}", prot)


@pytest.fixture
def _no_spawn(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("a refused command reached the subprocess layer")

    monkeypatch.setattr(tools.subprocess, "Popen", _boom)
    monkeypatch.setattr(guard, "_protected_cache", _WINDOWS)


@pytest.mark.parametrize("disable_sandbox", [False, True])
def test_terminal_refuses_in_every_mode(_no_spawn, disable_sandbox):
    out = tools._bash_exec(
        "taskkill //F //IM python.exe", None, 30, "self-kill", disable_sandbox = disable_sandbox
    )
    assert out.startswith("Blocked: this command would also stop Unsloth Studio itself")
    assert f"PID {os.getpid()}" in out


@pytest.mark.parametrize("disable_sandbox", [False, True])
def test_python_tool_refuses_in_every_mode(_no_spawn, disable_sandbox):
    code = 'import subprocess\nsubprocess.run(["taskkill", "/F", "/IM", "python.exe"])'
    out = tools._python_exec(code, None, 30, "self-kill", disable_sandbox = disable_sandbox)
    assert out.startswith("Blocked: this command would also stop Unsloth Studio itself")


def test_full_access_terminal_no_longer_kills_the_server(tmp_path):
    """End to end: a stand-in server runs the reported kill in the Full access Terminal and must survive.
    Windows runs a renamed interpreter copy, so `taskkill /IM` reaches only the stand-in."""
    interpreter, marker = sys.executable, f"unsloth-self-kill-probe-{os.getpid()}"
    if sys.platform == "win32":
        base = getattr(sys, "_base_executable", sys.executable)
        interpreter = os.path.join(os.path.dirname(base), f"{marker}.exe")
        shutil.copyfile(base, interpreter)
        command = f"taskkill //F //IM {marker}.exe"
    else:
        command = f"pkill -f {marker}"
    script = tmp_path / "server.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os
            os.environ["UNSLOTH_STUDIO_HOME"] = {str(tmp_path / "home")!r}
            from core.inference import tools
            out = tools._bash_exec({command!r}, None, 60, "probe", disable_sandbox = True)
            print("SURVIVED", out.splitlines()[0])
            """
        ),
        encoding = "utf-8",
    )
    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        result = subprocess.run(
            [interpreter, str(script), marker],
            cwd = backend,
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([backend, *sys.path])},
            capture_output = True,
            text = True,
            timeout = 300,
        )
    finally:
        if interpreter != sys.executable:
            os.unlink(interpreter)
    assert result.returncode == 0, (result.returncode, result.stdout[-2000:], result.stderr[-2000:])
    assert "SURVIVED Blocked: this command would also stop Unsloth Studio itself" in result.stdout
