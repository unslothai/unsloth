# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import gc
import importlib.util
import os
import weakref

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCOPE_PATH = os.path.join(_ROOT, "unsloth", "models", "_gc_train_scope.py")
_UTILS_PATH = os.path.join(_ROOT, "unsloth", "models", "_utils.py")


def _load_scope():
    spec = importlib.util.spec_from_file_location("unsloth_gc_train_scope_under_test", _SCOPE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GC_FREEZE", raising = False)
    was_frozen = gc.get_freeze_count() != 0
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
    assert t.seen > 0
    assert gc.get_freeze_count() == 0


def test_frozen_after_an_earlier_collection(scope):
    # Python 3.12 counts its own immortal objects as frozen: not a caller's freeze.
    gc.collect()
    Trainer = _make_trainer(scope)
    t = Trainer()
    t.train()
    assert t.seen > 2048
    assert gc.get_freeze_count() == 0


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_unfrozen_after_exception(scope, exc_type):
    def body(self):
        assert gc.get_freeze_count() > 0
        raise exc_type("boom")

    Trainer = _make_trainer(scope, body)
    with pytest.raises(exc_type):
        Trainer().train()
    assert gc.get_freeze_count() == 0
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
    assert inner_after[0] > 0 and inner_after[1] > 0
    assert gc.get_freeze_count() == 0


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
    assert t.seen > 0
    assert calls["freeze"] == 1
    assert gc.get_freeze_count() == 0


def test_external_freeze_is_left_alone(scope, monkeypatch):
    gc.collect()
    gc.freeze()
    assert gc.get_freeze_count() > 0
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
    assert t.seen > 0
    assert gc.get_freeze_count() > 0


def test_freeze_count_falls_when_a_frozen_object_is_freed():
    was_frozen = gc.get_freeze_count() != 0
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
        assert t.seen > 0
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
    assert t.seen == 0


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
    assert gc.get_freeze_count() == 0
    assert t.callbacks == []


def test_after_step_opt_out(scope, monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.setenv("UNSLOTH_GC_FREEZE_AFTER_STEP", "0")
    Trainer = _callback_trainer_class()
    assert scope.patch_trainer_train_gc_scope(Trainer) is True
    t = Trainer()
    t.train()
    assert max(t.freeze_counts) <= t.freeze_at_start
    assert gc.get_freeze_count() == 0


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


def _step_by_step(
    scope,
    monkeypatch,
    body,
    steps = 12,
    incremental = False,
    old = 20_000,
):
    """Runs `body(step)` as training steps; returns the steps after which the heap was frozen again."""
    pytest.importorskip("transformers")
    monkeypatch.setattr(scope, "_REFREEZE_OBJECTS", old)
    monkeypatch.setattr(scope, "_INCREMENTAL", incremental)
    refrozen, real = [], scope.refreeze_grown_heap

    class Trainer:
        def add_callback(self, callback):
            self.callback = callback

        def remove_callback(self, callback):
            self.callback = None

        def train(self):
            for self.step in range(1, steps + 1):
                body(self.step)
                self.callback.on_step_end(None, None, None)

    trainer = Trainer()

    def refreeze():
        done = real()
        if done:
            refrozen.append(trainer.step)
        return done

    monkeypatch.setattr(scope, "refreeze_grown_heap", refreeze)
    assert scope.patch_trainer_train_gc_scope(Trainer) is True
    trainer.train()
    assert gc.get_freeze_count() <= scope._PERMANENT_FLOOR
    return refrozen


def test_heap_frozen_again_after_a_later_compile(scope, monkeypatch):
    kept, counts = [], {}

    def body(step):
        if step == 3:
            kept.append([[i] for i in range(50_000)])  # What a compile for a new row length leaves.
        if step in (5, 7, 9):
            gc.collect()
        counts[step] = gc.get_freeze_count()

    refrozen = _step_by_step(scope, monkeypatch, body)
    assert len(refrozen) == 1 and 3 <= refrozen[0] <= 5
    assert counts[6] >= counts[3] + 50_000


def test_heap_not_frozen_again_without_new_objects(scope, monkeypatch):
    assert _step_by_step(scope, monkeypatch, lambda step: gc.collect()) == []


def test_number_of_freezes_is_limited(scope, monkeypatch):
    kept = []

    def body(step):
        kept.append([[i] for i in range(50_000)])
        gc.collect()

    assert len(_step_by_step(scope, monkeypatch, body, steps = 14)) == scope._MOST_REFREEZES


def test_python_with_partial_collections_looks_at_steps_2_4_8(scope, monkeypatch):
    kept = []

    def body(step):
        if step == 3:
            kept.append([[i] for i in range(50_000)])
            gc.collect()

    assert _step_by_step(scope, monkeypatch, body, steps = 20, incremental = True) == [4]


@pytest.mark.parametrize("compiles", [False, True])
def test_a_cycle_per_step_is_still_collected(scope, monkeypatch, compiles):
    refs, kept, alive = [], [], []

    def body(step):
        cycle = _Cycle()
        refs.append(weakref.ref(cycle))
        if compiles and step % 4 == 0:
            kept.append([[i] for i in range(50_000)])
        del cycle
        gc.collect()
        alive.append(sum(ref() is not None for ref in refs))

    refrozen = _step_by_step(scope, monkeypatch, body, steps = 24)
    assert bool(refrozen) is compiles
    assert max(alive) <= 1 + len(refrozen)
    gc.collect()
    assert not any(ref() is not None for ref in refs)


def test_refreeze_needs_an_owned_freeze(scope, monkeypatch):
    monkeypatch.setattr(scope, "_REFREEZE_OBJECTS", 0)
    assert scope.refreeze_grown_heap() is False
    assert gc.get_freeze_count() <= scope._PERMANENT_FLOOR


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, RuntimeError])
def test_a_step_stopped_after_a_second_freeze_is_released(scope, monkeypatch, exc_type):
    kept, refs = [], []

    def body(step):
        cycle = _Cycle()  # Stands for the tensors of the step.
        refs.append(weakref.ref(cycle))
        if step == 3:
            kept.append([[i] for i in range(50_000)])
            gc.collect()
        if step == 6:
            assert gc.get_freeze_count() > 50_000
            raise exc_type("stop")

    with pytest.raises(exc_type):
        _step_by_step(scope, monkeypatch, body)
    assert gc.get_freeze_count() <= scope._PERMANENT_FLOOR and scope._depth == 0
    gc.collect()
    assert len(refs) == 6 and not any(ref() is not None for ref in refs)


def test_a_stop_inside_the_second_freeze_still_unfreezes(scope, monkeypatch):
    kept, real, in_step = [], gc.collect, [0]

    def collect():
        if in_step[0] > 1:
            raise KeyboardInterrupt
        return real()

    def body(step):
        in_step[0] = step
        kept.append([[i] for i in range(50_000)])
        real()

    monkeypatch.setattr(scope.gc, "collect", collect)
    with pytest.raises(KeyboardInterrupt):
        _step_by_step(scope, monkeypatch, body)
    assert gc.get_freeze_count() <= scope._PERMANENT_FLOOR and scope._depth == 0
    assert scope._lock.acquire(blocking = False)
    scope._lock.release()


def test_garbage_among_the_old_objects_is_not_frozen(scope, monkeypatch):
    kept, refs, alive = [], [], []

    def body(step):
        alive.append(sum(ref() is not None for ref in refs))
        if step == 3:
            kept.append([[i] for i in range(50_000)])
            cycle = _Cycle()
            refs.append(weakref.ref(cycle))
            gc.collect()  # The cycle is in use and becomes an old object, then it is dropped.

    assert _step_by_step(scope, monkeypatch, body) != []
    assert alive[3:] == [0] * 9
