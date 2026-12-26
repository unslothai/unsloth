# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Every engine Studio starts without a window is taken out of Windows power throttling right after its start."""

import ast
import subprocess
import sys
import time
from pathlib import Path

import pytest
from utils import windows_power, windows_power_children

CORE = Path(__file__).resolve().parents[1] / "core"
ENGINES = {
    "inference/sd_cpp_server.py": 1,
    "inference/sd_cpp_engine.py": 1,
    "inference/stt_mtmd_sidecar.py": 1,
    "inference/flux3_prompt_upsampler.py": 1,
    "rag/embed_llama_server.py": 1,
    "inference/audio_cpp_server.py": 1,
    "systemone/native_worker.py": 1,
    "inference/tools.py": 2,
}


def _called(node):
    return isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", ""))


@pytest.mark.parametrize("name, starts", ENGINES.items())
def test_each_start_is_followed_by_the_call(name, starts):
    tree = ast.parse((CORE / name).read_text(encoding = "utf-8"))
    found = 0
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        calls = [n for n in ast.walk(function) if _called(n) == "full_speed_without_window"]
        inner = [f for f in ast.walk(function) if isinstance(f, ast.FunctionDef) and f != function]
        calls = [c for c in calls if not any(c in ast.walk(f) for f in inner)]
        for call in calls:
            found += 1
            process = ast.unparse(call.args[0])
            assigned = [
                n.lineno
                for n in ast.walk(function)
                if isinstance(n, ast.Assign)
                and any(ast.unparse(t) == process for t in n.targets)
                and any(_called(c) in ("Popen", "spawn_prepared_launch") for c in ast.walk(n.value))
            ]
            assert assigned and max(assigned) < call.lineno, (name, call.lineno)
            # Nothing waits for the process in between.
            between = [
                _called(n)
                for n in ast.walk(function)
                if isinstance(n, ast.Call) and max(assigned) < n.lineno < call.lineno
            ]
            assert not {"communicate", "wait", "_wait_for_server"} & set(between), between
    assert found == starts


@pytest.mark.parametrize("run", ["_python_exec", "_bash_exec"])
def test_a_tool_process_runs_at_full_speed(monkeypatch, run):
    from core.inference import tools

    seen = []

    def call(process):
        seen.append((process, windows_power.full_speed_without_window(process)))
        return seen[-1][1]

    monkeypatch.delenv(windows_power.SWITCH, raising = False)
    monkeypatch.setattr(tools, "full_speed_without_window", call)
    code = "print(6 * 7)" if run == "_python_exec" else "echo 42"
    assert "42" in getattr(tools, run)(code, disable_sandbox = True)
    ((process, mask),) = seen
    assert isinstance(process.pid, int)
    if sys.platform != "win32":
        assert mask == 0
    elif not windows_power.saving_power():
        assert mask in (5, 1)


def test_sd_cli_runs_at_full_speed(monkeypatch, tmp_path):
    from core.inference import sd_cpp_engine

    seen = []
    monkeypatch.setattr(sd_cpp_engine, "full_speed_without_window", seen.append)
    out = tmp_path / "picture.png"
    engine = sd_cpp_engine.SdCppEngine(sys.executable)
    code = "import sys; open(sys.argv[1], 'wb').write(b'x')"
    engine._run(
        [sys.executable, "-c", code, str(out)],
        output_path = str(out),
        timeout = 60,
        env = None,
        on_log = None,
    )
    assert [type(p) for p in seen] == [subprocess.Popen]


def test_no_thread_on_other_systems_or_when_switched_off(monkeypatch):
    monkeypatch.setattr(
        windows_power_children.threading, "Thread", lambda **k: pytest.fail("a thread was started")
    )
    monkeypatch.setenv(windows_power.SWITCH, "0")
    windows_power_children.follow_children(None)
    if sys.platform != "win32":
        monkeypatch.delenv(windows_power.SWITCH)
        windows_power_children.follow_children(None)


def test_each_program_is_switched_once_and_the_thread_ends(monkeypatch):
    from utils import process_lifetime

    rounds = iter([[(5, "a")], [(5, "a"), (6, "b")], [(5, "c")]])
    monkeypatch.setattr(process_lifetime, "collect_descendants", lambda pid: next(rounds))
    monkeypatch.setattr(windows_power_children, "_FIRST_LOOK_S", 0)
    monkeypatch.setattr(windows_power_children, "_LOOK_EVERY_S", 0)
    seen = []
    monkeypatch.setattr(windows_power_children, "full_speed_without_window", seen.append)
    left = [True, True, True, False]
    windows_power_children._follow(1, lambda: left.pop(0))
    assert seen == [5, 6, 5] and left == []


def _mask(pid):
    import ctypes

    state = (ctypes.c_uint32 * 3)(1, 0, 0)

    def read(dll, handle):
        return 1 if dll.GetProcessInformation(handle, 4, state, 12) else 0

    return state[1] if windows_power._with_handle(pid, read) else None


@pytest.mark.skipif(sys.platform != "win32", reason = "real processes and the Windows API")
def test_a_program_behind_a_shell_is_covered_on_windows(monkeypatch, tmp_path):
    monkeypatch.delenv(windows_power.SWITCH, raising = False)
    monkeypatch.setattr(windows_power, "saving_power", lambda: False)
    note = tmp_path / "pid"
    code = f"import os, time; open(r'{note}', 'w').write(str(os.getpid())); time.sleep(20)"
    command = subprocess.list2cmdline([sys.executable, "-c", code])

    def covered():
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if note.exists() and note.read_text():
                mask = _mask(int(note.read_text()))
                if mask and mask & 1:
                    return True
            time.sleep(0.1)
        return False

    process = subprocess.Popen(command, shell = True, creationflags = 0x08000000)
    try:
        windows_power_children.follow_children(process)
        assert covered()
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output = True)
        process.wait(10)
