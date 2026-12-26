# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Unsloth wraps methods of transformers.Trainer after its trainers are built: at the end of the import, when a model is
loaded, when training starts. A wrapper on GRPOTrainer, SFTTrainer ... must call those too, not the method it found."""

import os
import subprocess
import sys

from method_to_wrap_by_path import method_to_wrap

HERE = os.path.dirname(os.path.abspath(__file__))


class _Base:
    def train(self, steps = 1):
        """Train."""
        return ["base", steps]


class _Child(_Base):
    def predict(self):
        return "own"


def test_an_inherited_method_is_looked_up_when_it_is_called():
    kept = method_to_wrap(_Child, "train")
    assert kept(_Child(), steps = 2) == ["base", 2]
    assert kept.__name__ == "train" and kept.__doc__ == "Train."
    first = _Base.train
    try:
        _Base.train = lambda self, steps = 1: ["later", *first(self, steps)]
        assert kept(_Child(), 3) == ["later", "base", 3]
        # Bound to no class: UnslothTrainer.create_optimizer is called for trainers that are no UnslothTrainer.
        assert kept(object(), 3) == ["later", "base", 3]
    finally:
        _Base.train = first


def test_an_own_or_a_missing_method_is_returned_as_it_is():
    assert method_to_wrap(_Child, "predict") is vars(_Child)["predict"]
    assert method_to_wrap(_Child, "evaluate") is None


# On the GPU import path, which a machine without a GPU does not take otherwise.
_EVERY_TRAINER = """
import sys, types
sys.path.insert(0, sys.argv[1])
import _zoo_aggressive_cuda_spoof as spoof
spoof.apply()
import unsloth, trl, trl.trainer
from transformers import Trainer

def called(function):
    # Everything the function reaches by value: what its closure and its defaults hold, and theirs.
    found, left = {}, [function]
    while left:
        one = left.pop()
        one = getattr(one, "__func__", one)
        if not isinstance(one, types.FunctionType) or id(one) in found:
            continue
        found[id(one)] = one
        left += [cell.cell_contents for cell in one.__closure__ or ()]
        left += [*(one.__defaults__ or ()), *(one.__kwdefaults__ or {}).values()]
    return found

classes = {}
for module in list(sys.modules.values()):
    if not getattr(module, "__name__", "").startswith(("trl.", "unsloth")):
        continue
    for name in dir(module):
        if name.endswith("Trainer"):
            try:
                c = getattr(module, name)
            except Exception:
                continue  # an optional trainer whose package is missing or too new
            if isinstance(c, type):
                classes[id(c)] = c
classes = [c for c in classes.values() if issubclass(c, Trainer) and c is not Trainer]
bases = {name: set(called(f)) for name, f in vars(Trainer).items() if isinstance(f, types.FunctionType)}
kept = set()
for c in classes:
    for name, function in vars(c).items():
        if name != "__init__" and bases.get(name, set()) & set(called(function)):
            kept.add(c.__name__ + "." + name)
assert not kept, sorted(kept)

reached = []
for name in ("train", "predict"):
    setattr(Trainer, name, lambda self, *args, _name = name, **kwargs: reached.append((type(self).__name__, _name)))
missing = []
for c in classes:
    if not c.__name__.startswith("Unsloth") or c.__name__ == "UnslothPPOTrainer":
        continue  # PPO has a train() of its own
    for name in ("train", "predict"):
        trainer = c.__new__(c)
        trainer.args, trainer.model = types.SimpleNamespace(), None
        getattr(trainer, name)(*([] if name == "train" else [None]))
        if (c.__name__, name) not in reached:
            missing.append(c.__name__ + "." + name)
assert not missing, sorted(missing)
assert {("UnslothSFTTrainer", "train"), ("UnslothGRPOTrainer", "train"), ("UnslothGRPOTrainer", "predict")} <= set(reached)
"""


def test_every_trainer_calls_what_unsloth_puts_on_the_trainer_later():
    env = dict(os.environ, UNSLOTH_ALLOW_CPU = "0", CUDA_VISIBLE_DEVICES = "", TORCHDYNAMO_DISABLE = "1")
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(HERE), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", _EVERY_TRAINER, HERE],
        env = env,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 600,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
