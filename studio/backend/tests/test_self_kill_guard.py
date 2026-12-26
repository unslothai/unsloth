# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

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
    "taskkill //F //IM python.exe",
    "taskkill /F /IM python.exe && python harvest.py",
    "taskkill /im PYTHON.EXE /t /f",
    "taskkill /F /IM py*",
    "taskkill /F /IM unsloth.exe",
    f"taskkill /F /PID {_SERVER_PID}",
    f"taskkill /F /T /PID {_LAUNCHER_PID}",
    'taskkill /F /FI "IMAGENAME eq python.exe"',
    'taskkill /F /FI "IMAGENAME ne explorer.exe"',
    'taskkill /F /IM python.exe /FI "MEMUSAGE gt 100000"',
    f'taskkill /F /IM python.exe /FI "PID eq {_SERVER_PID}"',
    "tskill python",
    'cmd /c "taskkill /F /IM python.exe"',
    'cmd //c "taskkill /F /IM python.exe"',
    'powershell "Stop-Process -Name python"',
    'powershell -Command "Stop-Process -Name python -Force"',
    "Stop-Process -Name python,node -Force",
    "start /b taskkill /F /IM python.exe",
    "cmd /c taskkill /F /IM python.exe",
    "powershell -ExecutionPolicy Bypass -Command Stop-Process -Name python",
    "echo off & taskkill /F /IM python.exe",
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
    f"kill -s KILL {_SERVER_PID}",
    f"pkill -P {_SERVER_PID} python",
    "kill -- -4000",
    "kill $(pgrep python)",
    "pgrep -f unsloth | xargs kill -9",
    "pgrep -af python | grep studio | awk '{print $1}' | xargs kill",
    "kill `pidof python`",
    "ps aux | grep python | awk '{print $2}' | xargs kill",
    "bash -c 'pkill python'",
    "sleep 1; pkill -f studio",
    "# stop the old worker\npkill python",
    "ls # tidy up\nkillall python",
    "sudo -u u pkill python",
    "timeout 5 killall python",
    "pkill studio -f",
    "pkill -f 'python.*unsloth studio'",
    "pkill --euid u python",
    "pkill --older 60 python",
    "pkill -O 60 -f unsloth",
    "pkill -r S python",
    "pkill --runstates S python",
    "pkill -q 1 python",
    "pkill --uid 1000 -f unsloth",
    "ps aux | grep python | grep -v grep | awk '{print $2}' | xargs kill",
    "xargs -n 1 -I {} kill {} < pids.txt; pgrep python | xargs -r kill",
    "nice -n 10 pkill python",
    "env -u X pkill python",
    "X=1 pkill python",
    "if true; then pkill python; fi",
    "sh -lc 'sleep 1; pkill python'",
    "eval 'pkill python'",
    "python -c \"import os; os.system('pkill python')\"",
)
_ALLOWED_WINDOWS = (
    "taskkill /F /PID 1234",
    "taskkill /F /IM node.exe",
    "taskkill /F /IM llama-server.exe",
    'taskkill /F /FI "WINDOWTITLE eq harvest"',
    'taskkill /F /IM python.exe /FI "PID eq 1234"',
    'taskkill /F /PID 1234 /FI "IMAGENAME eq python.exe"',
    'taskkill /F /IM python.exe /FI "WINDOWTITLE eq harvest*"',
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
    f"kill -0 {_SERVER_PID}",
    f"kill -s 0 {_SERVER_PID}",
    "pkill -P 1234 python",
    "kill -0 $(pgrep python)",
    "pgrep python | xargs kill -0",
    "pgrep python | xargs kill -s 0",
    "rg -c 'pkill python' .",
    "pkill -0 python",
    "pkill --signal 0 python",
    "pkill -fx python",
    "ps aux | grep python | grep -v unsloth | awk '{print $2}' | xargs kill",
    "pgrep python | xargs echo kill",
    "timeout 5 echo kill 4242",
    "pgrep python",
    "ps aux | grep python",
    "ps aux | grep python | grep harvest | awk '{print $2}' | xargs kill",
    "echo skill issue",
    "echo 'pkill python'",
    "echo pkill python",
    "printf '%s\\n' pkill python",
    "rg 'pkill python' .",
    "git commit -m 'stop using taskkill /IM python.exe'",
    "pgrep python; kill 1234",
    "pgrep -af python | grep harvest.py | awk '{print $1}' | xargs kill",
    "kill 1234 && ps aux | grep python",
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
        ("print('pkill python')", False),
        ('import subprocess\nsubprocess.run(["cat"], input = "pkill python", text = True)', False),
        ('import subprocess\nsubprocess.run(args = ["pkill", "python"])', True),
        ('import os\nos.execvp("pkill", ["pkill", "python"])', True),
        ('import asyncio\nasyncio.create_subprocess_exec("pkill", "python")', True),
        ('import os\nos.spawnlp(os.P_WAIT, "pkill", "pkill", "python")', True),
        ('import asyncio\nasyncio.create_subprocess_exec("echo", "pkill", "python")', False),
        ('script = "taskkill /F /IM python.exe"\nprint(script)', False),
        ('import subprocess\nsubprocess.run(["bash", "-c", "pkill python"])', True),
        (
            'import subprocess\nsubprocess.Popen(args = "taskkill /F /IM python.exe", shell = True)',
            True,
        ),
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
