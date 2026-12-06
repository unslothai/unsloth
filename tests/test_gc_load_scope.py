# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""gc.freeze() scope around from_pretrained: CPU only, the module is loaded by path (no unsloth import)."""

import ast
import gc
import importlib.util
import os
import threading

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCOPE_PATH = os.path.join(_ROOT, "unsloth", "models", "_gc_load_scope.py")
_LOADER_PATH = os.path.join(_ROOT, "unsloth", "models", "loader.py")


def _load_scope():
    spec = importlib.util.spec_from_file_location("unsloth_gc_load_scope_under_test", _SCOPE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GC_FREEZE_LOAD", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_FREEZE", raising = False)
    was_frozen = gc.get_freeze_count() != 0
    gc.unfreeze()
    module = _load_scope()
    yield module
    gc.unfreeze()
    if was_frozen:
        gc.freeze()
    assert module._depth == 0


def test_frozen_during_load_unfrozen_after(scope):
    threshold, enabled = gc.get_threshold(), gc.isenabled()
    seen = {}

    @scope.gc_freeze_during_load
    def load(x):
        seen["count"] = gc.get_freeze_count()
        return x + 1

    assert load(1) == 2
    assert seen["count"] > 0
    assert gc.get_freeze_count() == 0
    assert gc.get_threshold() == threshold and gc.isenabled() == enabled


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_unfrozen_after_exception(scope, exc_type):
    @scope.gc_freeze_during_load
    def load():
        assert gc.get_freeze_count() > 0
        raise exc_type("boom")

    with pytest.raises(exc_type):
        load()
    assert gc.get_freeze_count() == 0
    assert scope._depth == 0
    assert scope._frozen_count is None


def test_nested_loads_freeze_once(scope, monkeypatch):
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
    after_inner = {}

    @scope.gc_freeze_during_load
    def load(depth = 0):
        # FastLanguageModel.from_pretrained dispatching to FastModel.from_pretrained.
        if depth < 2:
            load(depth + 1)
            after_inner[depth] = gc.get_freeze_count()
        return depth

    assert load() == 0
    assert calls == {"freeze": 1, "unfreeze": 1}
    assert after_inner[0] > 0 and after_inner[1] > 0
    assert gc.get_freeze_count() == 0


def test_caller_frozen_heap_left_alone(scope):
    gc.freeze()
    before = gc.get_freeze_count()
    with scope.unsloth_gc_load_scope():
        pass
    assert gc.get_freeze_count() >= before > 0


def test_freeze_inside_load_is_kept(scope):
    # The vLLM engine freezes its heap after start-up; unfreezing would undo that too.
    keep = []
    with scope.unsloth_gc_load_scope():
        keep.extend([object()] for _ in range(1000))
        gc.freeze()
        inner = gc.get_freeze_count()
    assert inner > 0 and gc.get_freeze_count() > inner // 2


def test_objects_dying_while_frozen_still_unfreeze(scope):
    with scope.unsloth_gc_load_scope():
        pass
    keep = [[object()] for _ in range(1000)]
    with scope.unsloth_gc_load_scope():
        del keep[:]  # frozen objects freed by refcount lower the count
    assert gc.get_freeze_count() == 0


@pytest.mark.parametrize("name", ["UNSLOTH_GC_FREEZE_LOAD", "UNSLOTH_GC_FREEZE"])
@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_kill_switch(scope, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with scope.unsloth_gc_load_scope():
        assert gc.get_freeze_count() == 0
    assert gc.get_freeze_count() == 0


def test_garbage_made_during_load_is_collected(scope):
    class Cycle:
        def __init__(self):
            self.me = self

    with scope.unsloth_gc_load_scope():
        Cycle()
        assert gc.collect() >= 1


def test_threads_share_one_freeze(scope):
    inside, release = threading.Barrier(3), threading.Event()

    def load():
        with scope.unsloth_gc_load_scope():
            inside.wait()
            release.wait()

    threads = [threading.Thread(target = load) for _ in range(2)]
    for t in threads:
        t.start()
    inside.wait()
    assert gc.get_freeze_count() > 0 and scope._depth == 2
    release.set()
    for t in threads:
        t.join()
    assert gc.get_freeze_count() == 0 and scope._depth == 0


def _decorators(tree, class_name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "from_pretrained":
                    return [
                        d.id if isinstance(d, ast.Name) else ast.unparse(d)
                        for d in item.decorator_list
                    ]
    raise AssertionError(f"{class_name}.from_pretrained not found")


@pytest.mark.parametrize("class_name", ["FastLanguageModel", "FastModel"])
def test_from_pretrained_runs_inside_scope(class_name):
    with open(_LOADER_PATH) as f:
        tree = ast.parse(f.read())
    decorators = _decorators(tree, class_name)
    # Outermost after staticmethod, so every other load wrapper runs on the frozen heap.
    assert decorators[:2] == ["staticmethod", "gc_freeze_during_load"], decorators
