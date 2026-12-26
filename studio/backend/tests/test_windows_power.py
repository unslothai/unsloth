# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Power throttling off for processes without a window: the rules on every system, the real calls on Windows."""

import multiprocessing
import subprocess
import sys
import types

import pytest
import utils.windows_power as P

windows = pytest.mark.skipif(sys.platform != "win32", reason = "calls the Windows API")


@pytest.fixture
def fake(monkeypatch):
    """A Windows 11 PC on mains power: `pc.states` holds what each handle was set to."""
    pc = types.SimpleNamespace(states = {}, saving = False, refuses = (), closed = [])

    class Dll:
        def GetCurrentProcess(self):
            return 7

        def OpenProcess(self, access, inherit, pid):
            return 1000 + pid if pid > 0 else 0

        def CloseHandle(self, handle):
            pc.closed.append(handle)

    def put(dll, handle, control):
        if control in pc.refuses:
            return False
        pc.states[handle] = control
        return True

    monkeypatch.setattr(P.sys, "platform", "win32")
    monkeypatch.delenv(P.SWITCH, raising = False)
    monkeypatch.setattr(P, "_kernel32", Dll)
    monkeypatch.setattr(P, "_set", put)
    monkeypatch.setattr(P, "_controlled", lambda dll, handle: bool(pc.states.get(handle, 0) & 1))
    monkeypatch.setattr(P, "saving_power", lambda: pc.saving)
    return pc


def test_which_process(fake):
    assert P.full_speed_without_window() == 5
    assert P.full_speed_without_window(types.SimpleNamespace(_handle = 30)) == 5
    started = types.SimpleNamespace(_popen = types.SimpleNamespace(_handle = 40))
    assert P.full_speed_without_window(started) == 5
    assert P.full_speed_without_window(12) == 5 and fake.closed == [1012]
    assert fake.states == {7: 5, 30: 5, 40: 5, 1012: 5}
    assert P.full_speed_without_window(types.SimpleNamespace(_popen = None)) == 0  # not started yet
    assert P.full_speed_without_window(0) == 0  # no such process


def test_what_leaves_windows_choice(fake, monkeypatch):
    fake.saving = True
    assert P.full_speed_without_window() == 0 and fake.states == {}
    assert P.full_speed_without_window(also_on_battery = True) == 5
    fake.saving = False
    assert P.full_speed_without_window() == 0  # decided before
    assert P.leave_speed_to_windows() is True and fake.states == {7: 0}
    fake.refuses = (5,)  # Windows 10
    assert P.full_speed_without_window() == 1
    fake.refuses = (5, 1)
    assert P.full_speed_without_window(12) == 0
    monkeypatch.setenv(P.SWITCH, "0")
    assert P.full_speed_without_window(13) == 0 and 1013 not in fake.states
    monkeypatch.delenv(P.SWITCH)
    monkeypatch.setattr(P.sys, "platform", "linux")
    assert P.full_speed_without_window(13) == 0


def test_an_error_is_never_raised(fake, monkeypatch):
    monkeypatch.setattr(P, "_kernel32", lambda: 1 / 0)
    assert P.full_speed_without_window() == 0 and P.leave_speed_to_windows() is False


def _mask_of(process = None):
    import ctypes

    state = (ctypes.c_uint32 * 3)(1, 0, 0)

    def work(dll, handle):
        assert dll.GetProcessInformation(handle, 4, state, 12), ctypes.get_last_error()
        return 1

    assert P._with_handle(process, work) == 1
    return state[1], state[2]


@windows
def test_windows_takes_and_gives_back(monkeypatch):
    monkeypatch.delenv(P.SWITCH, raising = False)
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin = subprocess.PIPE)
    worker = multiprocessing.get_context("spawn").Process(target = input)
    try:
        for process in (None, child, child.pid):
            assert _mask_of(process)[0] & 1 == 0
            mask = P.full_speed_without_window(process, also_on_battery = True)
            assert mask in (5, 1) and _mask_of(process) == (mask, 0)
            assert P.full_speed_without_window(process, also_on_battery = True) == 0  # decided
            assert P.leave_speed_to_windows(process) and _mask_of(process)[0] & 1 == 0
        worker.start()
        assert P.full_speed_without_window(worker, also_on_battery = True) in (5, 1)
    finally:
        child.communicate(b"\n")
        if worker.pid:
            worker.kill()
            worker.join()
    assert P.full_speed_without_window(0xFFFFFFF0) == 0  # no such process
    assert P.saving_power() in (True, False)


def test_loads_without_heavy_modules():
    code = f"import sys; sys.path.insert(0, {str(P.__file__.rsplit('utils', 1)[0])!r}); from utils import windows_power; print([m for m in ('torch', 'unsloth', 'numpy') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, check = True)
    assert out.stdout.strip() == "[]"
