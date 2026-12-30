# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""While a model trains, its main and backward threads ask Linux for the full processor clock."""

import importlib.util
import inspect
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_full_clock", ROOT / "unsloth" / "_full_clock.py")
clock = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clock)


def own():
    return next(clock._training_threads())


@pytest.fixture
def supported(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FULL_CLOCK", "1")
    if not clock._wanted():
        pytest.skip("Linux on x86-64 or ARM only")
    before = clock._clamp(own())
    if before is None or not clock._set_clamp(own(), before):
        pytest.skip("this kernel has no utilization clamping")
    return before


def test_only_inside_and_put_back(supported):
    with clock.full_clock() as changed:
        assert clock._clamp(own()) == 1024 and own() in changed
        # The backward thread starts with the first backward pass, from this thread.
        seen = []
        thread = threading.Thread(target = lambda: seen.append(clock._clamp(own())))
        thread.start()
        thread.join()
        assert seen == [1024]
    assert clock._clamp(own()) == supported


def test_put_back_after_an_error(supported):
    with pytest.raises(ValueError):
        with clock.full_clock():
            raise ValueError
    assert clock._clamp(own()) == supported


def test_a_backward_thread_that_runs_already(supported):
    ready, end = threading.Event(), threading.Event()
    tid = []

    def work():
        tid.append(own())
        Path(f"/proc/self/task/{tid[0]}/comm").write_text("pt_autograd_0")
        ready.set()
        end.wait()

    thread = threading.Thread(target = work)
    thread.start()
    ready.wait()
    try:
        with clock.full_clock():
            assert clock._clamp(tid[0]) == 1024
        assert clock._clamp(tid[0]) == supported
    finally:
        end.set()
        thread.join()


def test_other_threads_started_meanwhile_are_put_back(supported):
    end, tid = threading.Event(), []
    ready = threading.Event()

    def work():
        tid.append(own())
        ready.set()
        end.wait()

    thread = threading.Thread(target = work)
    try:
        with clock.full_clock():
            thread.start()
            ready.wait()
            assert clock._clamp(tid[0]) == 1024
        assert clock._clamp(tid[0]) == supported
    finally:
        end.set()
        thread.join()


def test_inner_run_leaves_the_outer_one_alone(supported):
    with clock.full_clock():
        with clock.full_clock() as changed:
            assert not changed
        assert clock._clamp(own()) == 1024
    assert clock._clamp(own()) == supported


def test_kernel_or_container_without_the_setting(monkeypatch):
    monkeypatch.setattr(clock, "_wanted", lambda: True)
    monkeypatch.setattr(clock, "_training_threads", lambda: iter([1]))
    monkeypatch.setattr(clock, "_threads", lambda: [1])
    monkeypatch.setattr(clock, "_clamp", lambda tid: None)
    monkeypatch.setattr(clock, "_set_clamp", lambda tid, value: pytest.fail("nothing to set"))
    with clock.full_clock() as changed:
        assert not changed


class Trainer:
    def train(
        self,
        resume = None,
        *,
        trial = None,
    ):
        """Train."""
        return self, resume, trial


def test_train_stays_the_same(monkeypatch):
    monkeypatch.setattr(clock, "_wanted", lambda: True)
    before = Trainer.train
    monkeypatch.setattr(Trainer, "train", before)
    monkeypatch.setattr(clock, "_set_clamp", lambda tid, value: False)
    monkeypatch.setattr(clock, "_training_threads", lambda: iter([0]))
    clock.install_full_clock(Trainer)
    wrapped = Trainer.train
    clock.install_full_clock(Trainer)
    assert Trainer.train is wrapped is not before
    assert inspect.signature(wrapped) == inspect.signature(before) and wrapped.__doc__ == "Train."
    trainer = Trainer()
    assert trainer.train("x", trial = 2) == (trainer, "x", 2)


@pytest.mark.parametrize("value", [None, "", "0", "false", "off"])
def test_off_unless_asked(monkeypatch, value):
    monkeypatch.delenv("UNSLOTH_FULL_CLOCK", raising = False)
    if value is not None:
        monkeypatch.setenv("UNSLOTH_FULL_CLOCK", value)
    monkeypatch.setattr(clock.ctypes, "CDLL", lambda name: pytest.fail("no system call when off"))
    before = Trainer.train
    clock.install_full_clock(Trainer)
    assert Trainer.train is before
    with clock.full_clock() as changed:
        assert not changed


@pytest.mark.parametrize("system", ["win32", "darwin", "amd"])
def test_nothing_on_other_systems(monkeypatch, system):
    monkeypatch.setenv("UNSLOTH_FULL_CLOCK", "1")
    monkeypatch.setattr(clock.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(clock.sys, "platform", "linux")
    monkeypatch.setattr(clock, "_amd_gpu", lambda: False)
    assert clock._wanted()
    if system == "amd":
        monkeypatch.setattr(clock, "_amd_gpu", lambda: True)
    else:
        monkeypatch.setattr(clock.sys, "platform", system)
    assert not clock._wanted()
