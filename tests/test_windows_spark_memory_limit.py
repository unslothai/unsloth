# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import platform as platform_module
import signal
import subprocess
import sys
import threading
import time
import types

import pytest
import torch

GB = 1 << 30
SOURCE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "_windows_commit.py"
)


@pytest.fixture
def pc(monkeypatch):
    def build(
        platform = "win32",
        integrated = 1,
        hip = None,
    ):
        ns = {"__name__": "windows_commit"}
        with open(SOURCE, encoding = "utf-8") as file:
            exec(compile(file.read(), SOURCE, "exec"), ns)
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(platform_module, "release", lambda: "6.8.0-generic")
        monkeypatch.setattr(torch.version, "hip", hip, raising = False)
        props = types.SimpleNamespace(is_integrated = integrated)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 30 * GB)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: 32 * GB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 24 * GB)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        ns["_windows_can_allocate"] = lambda device = None, fresh = False: 59 * GB
        return ns["spare_gpu_bytes"]

    return build


@pytest.mark.parametrize(
    "device", [0, None, "cuda:0", torch.device("cuda", 0), torch.device("cuda")]
)
def test_the_smaller_of_both_counts(pc, device):
    spare = pc()
    assert spare(112 * GB, device) == 55 * GB
    assert spare(10 * GB, device) == 10 * GB
    # Plus torch's 6 GB of unused cached blocks.
    assert spare(118 * GB, device, cached = True) == 61 * GB


@pytest.mark.parametrize(
    "where", [dict(platform = "linux"), dict(integrated = 0), dict(hip = "7.2")], ids = str
)
def test_other_cards_and_systems_are_as_before(pc, where):
    assert pc(**where)(112 * GB, 0) == 112 * GB


def test_the_switch(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_COMMIT_LIMIT", "0")
    assert pc()(112 * GB, 0) == 112 * GB


def test_an_error_keeps_the_count_of_cuda(pc):
    spare = pc()

    def fail(device = None, fresh = False):
        raise OSError("GlobalMemoryStatusEx failed")

    spare.__globals__["_windows_can_allocate"] = fail
    assert spare(112 * GB, 0) == 112 * GB


@pytest.mark.parametrize(
    "left, allocated, where, returned",
    [
        (15 * GB, 24 * GB, {}, True),
        (17 * GB, 24 * GB, {}, False),
        (15 * GB, 30 * GB, {}, False),
        (15 * GB, 24 * GB, dict(platform = "linux"), False),
        (15 * GB, 24 * GB, dict(integrated = 0), False),
        (15 * GB, 24 * GB, dict(hip = "7.2"), False),
    ],
    ids = str,
)
def test_unused_blocks_go_back_when_windows_runs_short(
    pc, monkeypatch, left, allocated, where, returned
):
    calls = []
    ns = pc(**where).__globals__
    ns["_windows_can_allocate"] = lambda device = None: left
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    assert ns["return_cached_memory"]() is returned
    assert len(calls) == returned


@pytest.mark.parametrize("peak, returned", [(48, False), (60, True)])
def test_a_larger_step_needs_more_room(pc, monkeypatch, peak, returned):
    """19 GB left: enough after steps of 24 GB, not after steps of 36 GB."""
    calls, ns = [], pc().__globals__
    ns["_windows_can_allocate"] = lambda device = None: 19 * GB
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device = None: peak * GB)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    assert ns["return_cached_memory"]() is returned
    assert len(calls) == returned


def test_the_switch_also_stops_giving_blocks_back(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_COMMIT_LIMIT", "0")
    ns = pc().__globals__
    ns["_windows_can_allocate"] = lambda device = None: GB
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("switched off"))
    assert ns["return_cached_memory"]() is False


def test_every_training_batch_asks_on_windows_only(monkeypatch):
    pytest.importorskip("transformers")
    from transformers import Trainer
    from unsloth.models import _utils

    _utils.patch_gradient_accumulation_fix(Trainer)
    windows = sys.platform == "win32" or "microsoft" in platform_module.release().lower()
    assert Trainer.__dict__.get("_unsloth_returns_cached_memory", False) is windows
    if windows:
        calls = []
        monkeypatch.setattr(_utils, "return_cached_memory", lambda: calls.append(1))
        with pytest.raises(Exception):
            Trainer.training_step(
                types.SimpleNamespace(model = None), None, {}
            )  # stops after the question
        assert calls == [1]


@pytest.mark.skipif(sys.platform != "win32", reason = "asks Windows")
def test_windows_answers():
    ns = {"__name__": "windows_commit"}
    with open(SOURCE, encoding = "utf-8") as file:
        exec(compile(file.read(), SOURCE, "exec"), ns)
    assert ns["_windows_can_allocate"]() > 1 << 20


class _WSL:
    """A PC with 64 GB of RAM: CUDA counts 110 GB, Windows can give `windows`, the VM has touched `vm`."""

    def __init__(
        self,
        monkeypatch,
        integrated = 1,
        answer = None,
    ):
        self.windows, self.vm, self.held, self.used = 50 * GB, 10 * GB, 6 * GB, 5 * GB
        self.asked, self.ns = 0, {"__name__": "windows_commit"}
        with open(SOURCE, encoding = "utf-8") as file:
            exec(compile(file.read(), SOURCE, "exec"), self.ns)
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(platform_module, "release", lambda: "6.18.58.1-microsoft-standard-WSL2")
        monkeypatch.setattr(torch.version, "hip", None, raising = False)
        props = types.SimpleNamespace(is_integrated = integrated)
        cuda = dict(
            get_device_properties = lambda device = None: props,
            memory_reserved = lambda device = None: self.held,
            memory_allocated = lambda device = None: self.used,
            max_memory_allocated = lambda device = None: 25 * GB,
            current_device = lambda: 0,
            mem_get_info = lambda device = None: (110 * GB - self.held, 110 * GB),
        )
        for name, value in cuda.items():
            monkeypatch.setattr(torch.cuda, name, value)
        self.ns["_vm_used_bytes"] = lambda: self.vm
        self.tracker = self.ns["_FROM_WSL"]
        monkeypatch.setattr(
            self.tracker,
            "_ask",
            lambda meanwhile: (meanwhile(), self.ask(answer))[1],
            raising = False,
        )

    def ask(self, answer):
        self.asked += 1
        return self.windows if answer is None else answer()

    def spare(self, **more):
        return self.ns["spare_gpu_bytes"](110 * GB - self.held, 0, **more)


def test_wsl_asks_windows_once_and_counts_on(monkeypatch):
    pc = _WSL(monkeypatch)
    assert pc.spare() == 46 * GB
    assert pc.spare(cached = True) == 47 * GB
    pc.held += 20 * GB
    assert pc.spare() == 26 * GB
    pc.vm += 8 * GB
    assert pc.spare() == 18 * GB
    # The VM keeps what it has touched; blocks torch gives back go to Windows.
    pc.vm -= 9 * GB
    pc.held -= 20 * GB
    assert pc.spare() == 46 * GB
    assert pc.asked == 1


def test_wsl_asks_again_later_without_waiting(monkeypatch):
    pc = _WSL(monkeypatch)
    assert pc.spare() == 46 * GB
    pc.windows = 30 * GB
    pc.tracker.asked -= pc.tracker.REFRESH + 1
    pc.spare()
    for _ in range(200):
        if pc.spare() == 26 * GB:
            break
        time.sleep(0.01)
    assert pc.spare() == 26 * GB
    assert pc.asked == 2


def test_a_plan_waits_for_a_new_answer(monkeypatch):
    """The VM took 8 GB and freed them, but Windows has not got them back."""
    pc = _WSL(monkeypatch)
    assert pc.spare() == 46 * GB
    pc.windows = 42 * GB
    assert pc.spare() == 46 * GB
    pc.tracker.asked -= pc.tracker.FRESH + 1
    assert pc.spare() == 46 * GB
    assert pc.asked == 1
    assert pc.spare(cached = True) == 39 * GB  # plus 1 GB of unused blocks
    assert pc.spare() == 38 * GB
    assert pc.asked == 2


def test_wsl_returns_unused_blocks_when_windows_runs_short(monkeypatch):
    pc, calls = _WSL(monkeypatch), []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    assert pc.ns["return_cached_memory"]() is False
    pc.held += 35 * GB
    assert pc.ns["return_cached_memory"]() is True
    assert calls == [1]


def _refused():
    raise FileNotFoundError("powershell.exe")


def test_a_wsl_that_cannot_ask_takes_a_careful_share(monkeypatch):
    pc = _WSL(monkeypatch, answer = _refused)
    # 40% of what CUDA counts, less torch's 6 GB, the VM's 10 GB and the 4 GB for other programs.
    assert pc.spare() == pytest.approx(24 * GB, abs = 2)
    pc.held += 30 * GB
    assert pc.spare() == 0
    pc.tracker.asked -= pc.tracker.REFRESH + 1
    pc.spare()
    assert pc.asked == 1


@pytest.mark.parametrize("windows, left", [(50, 24), (20, 16)])
def test_after_a_failed_refresh_the_smaller_count_holds(monkeypatch, windows, left):
    """What other programs took since the last answer is unknown."""
    pc = _WSL(monkeypatch)
    pc.windows = windows * GB
    assert pc.spare() == (windows - 4) * GB
    pc.tracker.asked -= pc.tracker.REFRESH + 1
    monkeypatch.setattr(pc, "ask", lambda answer: _refused())
    for cached in (1, 0):  # plus 1 GB of unused blocks for a plan, which also waits for the answer
        assert pc.spare(cached = bool(cached)) == pytest.approx((left + cached) * GB, abs = 2)


def test_a_windows_that_never_answers_does_not_stop_the_run(monkeypatch):
    release = threading.Event()
    pc = _WSL(monkeypatch, answer = lambda: release.wait(30) and 50 * GB)
    pc.tracker.WAIT = 0.2
    start = time.monotonic()
    assert pc.spare() == pytest.approx(24 * GB, abs = 2)
    assert pc.spare() == pytest.approx(24 * GB, abs = 2)
    assert time.monotonic() - start < 5
    release.set()  # a late answer still counts
    for _ in range(200):
        if pc.spare() == 46 * GB:
            break
        time.sleep(0.01)
    assert pc.spare() == 46 * GB


@pytest.mark.parametrize("why", ["card of its own", "switched off"])
def test_other_wsl_pcs_never_ask(monkeypatch, why):
    if why == "switched off":
        monkeypatch.setenv("UNSLOTH_WINDOWS_COMMIT_LIMIT", "0")
    pc = _WSL(monkeypatch, integrated = int(why == "switched off"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("nothing to give back"))
    pc.ns["ask_windows_early"]()
    assert pc.spare(cached = True) == 104 * GB
    assert pc.ns["return_cached_memory"]() is False
    assert pc.asked == 0 and pc.tracker.asked is None


class _Program:
    def __init__(
        self,
        text,
        polls = 3,
    ):
        self.text, self.polls, self.killed = text, polls, False

    def communicate(self, timeout):
        self.polls -= 1
        if self.polls >= 0:
            raise subprocess.TimeoutExpired("powershell.exe", timeout)
        return self.text, None

    def kill(self):
        self.killed = True


@pytest.mark.parametrize(
    "text, expected", [(b"51234567\r\n", 51234567 << 10), (b"\r\n", None), (b"Fehler", None)]
)
def test_the_question_to_windows(monkeypatch, text, expected):
    pc, seen = _WSL(monkeypatch), []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command, **more: seen.append((command, more)) or _Program(text)
    )
    ask, looks = type(pc.tracker)._ask, []
    if expected is None:
        with pytest.raises((IndexError, ValueError)):
            ask(pc.tracker, lambda: looks.append(1))
    else:
        assert ask(pc.tracker, lambda: looks.append(1)) == expected
    assert len(looks) == 5
    command, options = seen[0]
    assert command[0].endswith("powershell.exe")
    # It would hide the user's own terminal.
    assert "-WindowStyle" not in command
    # A terminal's input must stay with the training script.
    assert options["stdin"] is subprocess.DEVNULL


def test_memory_given_back_during_the_question_counts_once(monkeypatch):
    """Windows answered 50 GB after torch had given back 20 of its 26 GB, then torch took them again."""
    pc = _WSL(monkeypatch)
    held = iter((26 * GB, 6 * GB, 26 * GB))

    def ask(meanwhile):
        for pc.held in held:
            meanwhile()
        return 50 * GB

    monkeypatch.setattr(pc.tracker, "_ask", ask, raising = False)
    assert pc.spare() == 26 * GB


@pytest.mark.skipif(not os.path.exists("/proc/meminfo"), reason = "Linux")
def test_the_memory_of_the_vm_is_read():
    ns = {"__name__": "windows_commit"}
    with open(SOURCE, encoding = "utf-8") as file:
        exec(compile(file.read(), SOURCE, "exec"), ns)
    assert ns["_vm_used_bytes"]() > 1 << 20


def test_a_failed_question_is_never_repeated_and_never_waited_for(monkeypatch):
    pc = _WSL(monkeypatch, answer = _refused)
    pc.spare()
    pc.tracker.asked -= 10 * pc.tracker.REFRESH
    start = time.monotonic()
    for _ in range(50):
        pc.spare()
    assert time.monotonic() - start < 1
    assert pc.asked == 1 and not pc.tracker.asking


@pytest.mark.parametrize("kind", ["forked", "multiprocessing.process", "multiprocess.process"])
def test_workers_never_ask(monkeypatch, kind):
    pc = _WSL(monkeypatch)
    if kind == "forked":
        pc.ns["_PROCESS"] = os.getpid() + 1
    else:
        worker = types.SimpleNamespace(name = "SpawnPoolWorker-1")
        module = types.SimpleNamespace(current_process = lambda: worker)
        monkeypatch.setitem(sys.modules, kind, module)
    pc.ns["ask_windows_early"]()
    assert pc.spare() == pytest.approx(24 * GB, abs = 2)
    assert pc.asked == 0


_PROCESSES = """
import multiprocessing, runpy, sys
commit = runpy.run_path(sys.argv[1], run_name = "windows_commit")

def say(who):
    print(who, commit["_is_worker"](), flush = True)

class Rows:
    def __len__(self):
        return 1

    def __getitem__(self, index):
        say("loader")
        return index

if __name__ == "__mp_main__":
    say("import")
if __name__ == "__main__":
    say("main")
    spawn = multiprocessing.get_context("spawn")
    training = spawn.Process(target = say, args = ("training",), daemon = True)
    training.start()
    training.join()
    with spawn.Pool(1) as pool:
        pool.map(say, ["pool"])
    from torch.utils.data import DataLoader
    list(DataLoader(Rows(), num_workers = 1, multiprocessing_context = "spawn"))
"""


def test_a_spawned_training_asks_and_real_workers_do_not(tmp_path):
    """Studio trains in a spawned daemon process, which also has a parent."""
    script = tmp_path / "script.py"
    script.write_text(_PROCESSES, encoding = "utf-8")
    done = subprocess.run(
        [sys.executable, str(script), SOURCE], capture_output = True, text = True, timeout = 300
    )
    assert done.returncode == 0, done.stderr
    assert set(done.stdout.splitlines()) == {
        "main False",
        "import True",
        "training False",
        "pool True",
        "loader True",
    }


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "needs fork")
def test_a_fork_never_touches_a_lock_it_copied(monkeypatch):
    pc = _WSL(monkeypatch)
    with pc.tracker.lock, pc.tracker.answered._cond:
        child = os.fork()
        if child == 0:
            signal.alarm(20)
            os._exit(0 if pc.spare() == pytest.approx(24 * GB, abs = 2) and pc.asked == 0 else 1)
    assert os.waitpid(child, 0)[1] == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "needs fork")
def test_a_fork_keeps_the_answer_it_was_given(monkeypatch):
    pc = _WSL(monkeypatch)
    assert pc.spare() == 46 * GB
    pc.tracker.asked -= pc.tracker.REFRESH + 1
    child = os.fork()
    if child == 0:
        os._exit(0 if pc.spare() == 46 * GB and pc.asked == 1 else 1)
    assert os.waitpid(child, 0)[1] == 0


@pytest.mark.skipif(sys.platform == "win32", reason = "a shell script stands in for powershell.exe")
def test_a_program_that_hangs_is_ended(monkeypatch, tmp_path):
    program = tmp_path / "powershell.exe"
    program.write_text("#!/bin/sh\nexec sleep 60\n")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    pc = _WSL(monkeypatch)
    pc.tracker.TIMEOUT = 0.3
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        type(pc.tracker)._ask(pc.tracker, lambda: None)
    assert time.monotonic() - start < 10
