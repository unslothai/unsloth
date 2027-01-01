# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import gc
import importlib.util
import os
import sys
import weakref

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCOPE_PATH = os.path.join(_ROOT, "unsloth", "models", "_gc_train_scope.py")
_UTILS_PATH = os.path.join(_ROOT, "unsloth", "models", "_utils.py")

# Python 3.12 counts its ~375 immortal objects as frozen after every full collection, and one can run at any time.
_IMMORTAL = 2048 if sys.version_info[:2] == (3, 12) else 0


def _heap_frozen():
    return gc.get_freeze_count() > _IMMORTAL


def _load_scope():
    spec = importlib.util.spec_from_file_location("unsloth_gc_train_scope_under_test", _SCOPE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GC_FREEZE", raising = False)
    was_frozen = _heap_frozen()
    gc.unfreeze()
    module = _load_scope()
    yield module
    gc.unfreeze()
    if was_frozen:
        gc.freeze()
    assert module._depth == 0


class _Cycle:
    def __init__(self):
        self.me = self


def _make_trainer(scope, body = None):
    class FakeTrainer:
        def train(self, *args, **kwargs):
            self.seen = gc.get_freeze_count()
            if body is not None:
                return body(self, *args, **kwargs)
            return "done"

    assert scope.patch_trainer_train_gc_scope(FakeTrainer) is True
    return FakeTrainer


def test_frozen_during_train_unfrozen_after(scope):
    Trainer = _make_trainer(scope)
    t = Trainer()
    assert t.train() == "done"
    assert t.seen > _IMMORTAL
    assert not _heap_frozen()


def test_frozen_after_an_earlier_collection(scope):
    # Python 3.12 counts its own immortal objects as frozen: not a caller's freeze.
    gc.collect()
    Trainer = _make_trainer(scope)
    t = Trainer()
    t.train()
    assert t.seen > 2048
    assert not _heap_frozen()


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_unfrozen_after_exception(scope, exc_type):
    def body(self):
        assert _heap_frozen()
        raise exc_type("boom")

    Trainer = _make_trainer(scope, body)
    with pytest.raises(exc_type):
        Trainer().train()
    assert not _heap_frozen()
    assert scope._depth == 0


def test_nested_train_freezes_once(scope, monkeypatch):
    calls = {"freeze": 0, "unfreeze": 0}
    real_freeze, real_unfreeze = gc.freeze, gc.unfreeze

    def freeze():
        calls["freeze"] += 1
        real_freeze()

    def unfreeze():
        calls["unfreeze"] += 1
        real_unfreeze()

    monkeypatch.setattr(scope.gc, "freeze", freeze)
    monkeypatch.setattr(scope.gc, "unfreeze", unfreeze)

    inner_after = {}

    def body(self, depth = 0):
        if depth < 2:
            type(self).train(self, depth + 1)
            inner_after[depth] = gc.get_freeze_count()
        return depth

    Trainer = _make_trainer(scope, body)
    Trainer().train()
    assert calls == {"freeze": 1, "unfreeze": 1}
    assert inner_after[0] > _IMMORTAL and inner_after[1] > _IMMORTAL
    assert not _heap_frozen()


def test_wrapper_captured_after_install_freezes_once(scope, monkeypatch):
    calls = {"freeze": 0}
    real_freeze = gc.freeze

    def freeze():
        calls["freeze"] += 1
        real_freeze()

    monkeypatch.setattr(scope.gc, "freeze", freeze)
    Base = _make_trainer(scope)

    class Sub(Base):
        pass

    original = Sub.train  # what rl.py's resume guard captures

    def guarded(self, *args, **kwargs):
        with scope.unsloth_gc_train_scope():
            return original(self, *args, **kwargs)

    Sub.train = guarded
    t = Sub()
    t.train()
    assert t.seen > _IMMORTAL
    assert calls["freeze"] == 1
    assert not _heap_frozen()


def test_external_freeze_is_left_alone(scope, monkeypatch):
    gc.collect()
    gc.freeze()
    assert _heap_frozen()
    calls = {"collect": 0, "freeze": 0, "unfreeze": 0}
    for name in calls:

        def spy(
            *args,
            _real = getattr(gc, name),
            _name = name,
            **kwargs,
        ):
            calls[_name] += 1
            return _real(*args, **kwargs)

        monkeypatch.setattr(scope.gc, name, spy)
    Trainer = _make_trainer(scope)
    t = Trainer()
    t.train()
    # A frozen object freed by refcount lowers the count, so it is not compared.
    assert calls == {"collect": 0, "freeze": 0, "unfreeze": 0}
    assert t.seen > _IMMORTAL
    assert _heap_frozen()


def test_freeze_count_falls_when_a_frozen_object_is_freed():
    was_frozen = _heap_frozen()
    gc.unfreeze()
    try:
        gc.collect()
        held = [[] for _ in range(8)]
        gc.freeze()
        before = gc.get_freeze_count()
        del held
        assert gc.get_freeze_count() < before
    finally:
        gc.unfreeze()
        if was_frozen:
            gc.freeze()


def test_gc_enabled_state_preserved(scope):
    was = gc.isenabled()
    try:
        gc.disable()
        Trainer = _make_trainer(scope)
        t = Trainer()
        t.train()
        assert t.seen > _IMMORTAL
        assert not gc.isenabled()
    finally:
        if was:
            gc.enable()
    Trainer().train()
    assert gc.isenabled() == was


@pytest.mark.parametrize("value", ["0", "false", "OFF"])
def test_opt_out(scope, monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_GC_FREEZE", value)
    Trainer = _make_trainer(scope)
    t = Trainer()
    t.train()
    assert t.seen <= _IMMORTAL


def test_install_is_idempotent(scope):
    Trainer = _make_trainer(scope)
    wrapped = Trainer.train
    assert scope.patch_trainer_train_gc_scope(Trainer) is False
    assert Trainer.train is wrapped

    class Sub(Trainer):
        pass

    assert scope.patch_trainer_train_gc_scope(Sub) is False
    assert "train" not in Sub.__dict__


def test_cycle_dropped_after_train_is_collected(scope):
    obj = _Cycle()
    ref = weakref.ref(obj)

    def body(self):
        # While frozen, a dropped pre-existing cycle is not collectable.
        holder = self.holder
        self.holder = None
        del holder
        gc.collect()
        self.alive_while_frozen = ref() is not None

    Trainer = _make_trainer(scope, body)
    t = Trainer()
    t.holder = obj
    del obj
    t.train()
    assert t.alive_while_frozen
    gc.collect()
    assert ref() is None


def test_utils_installs_on_transformers_trainer_at_import():
    with open(_UTILS_PATH, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    # Must be module-level, to run before llama.py's PatchFastRL captures `train`.
    found = False
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id == "_patch_trainer_train_gc_scope":
                found = ast.unparse(node.value.args[0]) == "transformers.trainer.Trainer"
    assert found


def _callback_trainer_class():
    class CallbackTrainer:
        def __init__(self, steps = 3):
            self.callbacks = []
            self.steps = steps
            self.freeze_counts = []

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def remove_callback(self, callback):
            self.callbacks.remove(callback)

        def train(self):
            self.freeze_at_start = gc.get_freeze_count()
            for _ in range(self.steps):
                self.junk = [_Cycle() for _ in range(1000)]
                for callback in self.callbacks:
                    callback.on_step_end(None, None, None)
                self.freeze_counts.append(gc.get_freeze_count())
            return "done"

    return CallbackTrainer


def test_heap_refrozen_after_first_step(scope):
    pytest.importorskip("transformers")
    Trainer = _callback_trainer_class()
    assert scope.patch_trainer_train_gc_scope(Trainer) is True
    t = Trainer()
    assert t.train() == "done"
    first, second, third = t.freeze_counts
    assert first >= t.freeze_at_start + 1000
    # Refcount frees shrink the frozen count.
    assert third <= second <= first
    assert not _heap_frozen()
    assert t.callbacks == []


def test_after_step_opt_out(scope, monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.setenv("UNSLOTH_GC_FREEZE_AFTER_STEP", "0")
    Trainer = _callback_trainer_class()
    assert scope.patch_trainer_train_gc_scope(Trainer) is True
    t = Trainer()
    t.train()
    assert max(t.freeze_counts) <= t.freeze_at_start
    assert not _heap_frozen()


def test_after_step_needs_an_owned_freeze(scope):
    assert scope.freeze_after_first_step() is False
    gc.freeze()
    try:
        Trainer = _callback_trainer_class()
        scope.patch_trainer_train_gc_scope(Trainer)
        t = Trainer()
        t.train()
        assert t.callbacks == [] and max(t.freeze_counts) <= t.freeze_at_start
    finally:
        gc.unfreeze()


def _model_init_trainer(scope, scoped_forward = None):
    pytest.importorskip("transformers")

    class Trainer:
        def __init__(self, model_init = None):
            self.model_init, self.model, self.callbacks = model_init, _Cycle(), []
            self.first = weakref.ref(self.model)
            self._unsloth_running_stat_norms = (self.model, [])
            self._unsloth_flops_params = (self.model, None, 1)

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def remove_callback(self, callback):
            self.callbacks.remove(callback)

        def train(self):
            self.frozen_at_entry = _heap_frozen()
            if self.model_init is not None:
                self.model = self.model_init()
            for event in ("on_train_begin", "on_step_end"):
                for callback in self.callbacks:
                    getattr(callback, event)(None, None, None)
                self.frozen = _heap_frozen()
                self.first_is_gone = self.first() is None

    if scoped_forward is not None:
        Trainer.train = scoped_forward(Trainer.train)
    assert scope.patch_trainer_train_gc_scope(Trainer) is True
    return Trainer


def _amp_scope(method):
    path = os.path.join(_ROOT, "unsloth", "_accelerate_amp_scope.py")
    spec = importlib.util.spec_from_file_location("unsloth_amp_scope_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._scoped(method)


@pytest.mark.parametrize("scoped_forward", [None, _amp_scope])
def test_the_first_model_of_model_init_is_freed_before_the_steps(scope, scoped_forward):
    trainer = _model_init_trainer(scope, scoped_forward)(_Cycle)
    for _ in range(2):
        trainer.train()
        assert trainer.first_is_gone and trainer.frozen and not trainer.frozen_at_entry
        assert not _heap_frozen() and trainer.callbacks == []
        trainer.first = weakref.ref(trainer.model)
        trainer._unsloth_running_stat_norms = (trainer.model, [])
        trainer._unsloth_flops_params = (trainer.model, None, 1)


def test_without_model_init_the_heap_is_frozen_at_the_start(scope):
    trainer = _model_init_trainer(scope)()
    trainer.train()
    assert trainer.frozen_at_entry and trainer.frozen and not trainer.first_is_gone
    assert trainer._unsloth_flops_params[0] is trainer.model


def test_model_init_leaves_a_freeze_of_the_caller_alone(scope):
    gc.freeze()
    before = gc.get_freeze_count()
    trainer = _model_init_trainer(scope)(_Cycle)
    trainer.train()
    assert _heap_frozen() and gc.get_freeze_count() <= before
