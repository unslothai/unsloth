# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Training runs with all its Python frames in one block: no call depth makes thousands of calls slow."""

import importlib.util
import inspect
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_frame_block", ROOT / "unsloth" / "_frame_block.py")
frame_block = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame_block)

CALLS = 2000
AFFECTED = sys.implementation.name == "cpython" and frame_block._python_frees_each_block()


def leaf(a):
    return a


def faults_of_calls():
    import resource

    before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    for _ in range(CALLS):
        leaf(1)
    return resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before


def at_depth(depth, function):
    return function() if depth == 0 else at_depth(depth - 1, function)


def worst():
    return max(at_depth(depth, faults_of_calls) for depth in range(400))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "counts page faults on Linux")
def test_no_depth_maps_a_block_per_call(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FRAME_BLOCK", raising = False)
    if AFFECTED:
        assert worst() >= CALLS  # else this test shows nothing
    assert frame_block.in_one_block(worst)() < CALLS // 10


@pytest.mark.parametrize(
    "version, wanted",
    [
        ((3, 10, 22), False),
        ((3, 11, 0), True),
        ((3, 12, 16), True),
        ((3, 13, 12), True),
        ((3, 13, 13), False),
        ((3, 14, 3), True),
        ((3, 14, 4), False),
        ((3, 15, 0), False),
    ],
)
def test_only_on_the_pythons_that_free_each_block(version, wanted):
    assert frame_block._python_frees_each_block(version) is wanted


class Trainer:
    def train(
        self,
        resume = None,
        *,
        trial = None,
    ):
        """Train."""
        if resume == "fail":
            raise ValueError("as before")
        return self, resume, trial

    def evaluate(self):
        return "evaluated"


class Child(Trainer):
    def train(self, *args, **kwargs):
        return super().train(*args, **kwargs)


def test_trainer_methods_stay_the_same(monkeypatch):
    monkeypatch.setattr(frame_block, "_wanted", lambda: True)
    before = inspect.signature(Trainer.train)
    monkeypatch.setattr(Trainer, "train", Trainer.train)
    monkeypatch.setattr(Trainer, "evaluate", Trainer.evaluate)
    frame_block.install_frame_block(Trainer)
    wrapped = Trainer.train
    assert wrapped.__code__.co_stacksize == frame_block._SLOTS
    frame_block.install_frame_block(Trainer)
    assert Trainer.train is wrapped
    assert inspect.signature(Trainer.train) == before and Trainer.train.__doc__ == "Train."
    child = Child()
    assert child.train("x", trial = 2) == (child, "x", 2)
    assert child.evaluate() == "evaluated"
    assert not hasattr(Trainer, "predict")
    with pytest.raises(ValueError, match = "as before"):
        child.train("fail")


def test_off_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FRAME_BLOCK", "0")
    assert frame_block.in_one_block(leaf) is leaf
