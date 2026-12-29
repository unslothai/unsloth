# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import ast
import gc
import importlib.util
import os
import threading

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCOPE_PATH = os.path.join(_ROOT, "unsloth", "models", "_gc_load_scope.py")
_LOADER_PATH = os.path.join(_ROOT, "unsloth", "models", "loader.py")


def _load_scope(path = _SCOPE_PATH):
    name = f"unsloth{os.path.basename(path)[:-3]}_under_test"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scope(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GC_FREEZE_LOAD", raising = False)
    monkeypatch.delenv("UNSLOTH_GC_FREEZE", raising = False)
    module = _load_scope()
    was_frozen = module._heap_frozen()
    gc.unfreeze()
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
    assert seen["count"] > scope._PERMANENT_FLOOR
    assert not scope._heap_frozen()
    assert gc.get_threshold() == threshold and gc.isenabled() == enabled


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_unfrozen_after_exception(scope, exc_type):
    @scope.gc_freeze_during_load
    def load():
        assert scope._heap_frozen()
        raise exc_type("boom")

    with pytest.raises(exc_type):
        load()
    assert not scope._heap_frozen()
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
        if depth < 2:
            load(depth + 1)
            after_inner[depth] = gc.get_freeze_count()
        return depth

    assert load() == 0
    assert calls == {"freeze": 1, "unfreeze": 1}
    assert after_inner[0] > 0 and after_inner[1] > 0
    assert not scope._heap_frozen()


def test_collected_heap_still_freezes(scope):
    # Python 3.12 moves static immortal objects to the permanent generation on each collection.
    gc.collect()
    with scope.unsloth_gc_load_scope():
        assert scope._frozen_count is not None and scope._heap_frozen()
    assert not scope._heap_frozen()


def test_caller_frozen_heap_left_alone(scope):
    gc.freeze()
    assert scope._heap_frozen()
    # Frozen objects can die mid-scope, so check the calls, not the count.
    calls, freeze, unfreeze = [], gc.freeze, gc.unfreeze
    gc.freeze, gc.unfreeze = (lambda: calls.append("freeze")), (lambda: calls.append("unfreeze"))
    try:
        with scope.unsloth_gc_load_scope():
            assert scope._frozen_count is None
    finally:
        gc.freeze, gc.unfreeze = freeze, unfreeze
    assert calls == [] and scope._heap_frozen()


def test_freeze_inside_load_is_kept(scope):
    # The vLLM engine freezes its heap after start-up; unfreezing would undo that.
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
    assert not scope._heap_frozen()


@pytest.mark.parametrize("name", ["UNSLOTH_GC_FREEZE_LOAD", "UNSLOTH_GC_FREEZE"])
@pytest.mark.parametrize("value", ["0", "false", "off"])
def test_kill_switch(scope, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with scope.unsloth_gc_load_scope():
        assert not scope._heap_frozen()
    assert not scope._heap_frozen()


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
    assert scope._heap_frozen() and scope._depth == 2
    release.set()
    for t in threads:
        t.join()
    assert not scope._heap_frozen() and scope._depth == 0


def test_thaw_inside_load_still_unfreezes(scope):
    keep = []
    with scope.unsloth_gc_load_scope():
        keep.extend([object()] for _ in range(1000))
        with scope.gc_thawed():
            assert not scope._heap_frozen()
        assert scope._heap_frozen()
    assert not scope._heap_frozen()


def test_thaw_keeps_a_freeze_made_during_load(scope):
    keep = []
    with scope.unsloth_gc_load_scope():
        keep.extend([object()] for _ in range(1000))
        gc.freeze()
        with scope.gc_thawed():
            pass
    assert scope._heap_frozen()


class _Layer:
    pass


def _fake_walker(found):
    def _install_lora_forward_variant():
        found.extend(obj for obj in gc.get_objects() if type(obj) is _Layer)

    return _install_lora_forward_variant


def test_zoo_heap_walk_sees_layers_loaded_before(scope, monkeypatch):
    # A second load under another UNSLOTH_FORCE_FLOAT32 restamps live LoRA layers.
    import sys
    import types

    found = []
    compiler = types.ModuleType("unsloth_zoo.compiler")
    compiler._install_lora_forward_variant = _fake_walker(found)
    package = types.ModuleType("unsloth_zoo")
    package.compiler = compiler
    monkeypatch.setitem(sys.modules, "unsloth_zoo", package)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.compiler", compiler)
    scope.patch_heap_walkers()
    scope.patch_heap_walkers()
    walker = compiler._install_lora_forward_variant
    assert (
        walker._unsloth_gc_thawed and walker.__wrapped__.__name__ == "_install_lora_forward_variant"
    )
    assert not hasattr(walker.__wrapped__, "_unsloth_gc_thawed")
    layer = _Layer()
    with scope.unsloth_gc_load_scope():
        assert scope._heap_frozen()
        compiler._install_lora_forward_variant()
        assert scope._heap_frozen()
    assert any(obj is layer for obj in found)
    assert not scope._heap_frozen()


def test_real_zoo_walker_restamps_frozen_layers(scope, monkeypatch):
    monkeypatch.setenv("UNSLOTH_IS_PRESENT", "1")
    compiler = pytest.importorskip("unsloth_zoo.compiler")
    if not hasattr(compiler, "_install_lora_forward_variant"):
        pytest.skip("unsloth_zoo without LoRA forward variants")
    import torch

    monkeypatch.setattr(
        compiler, "_install_lora_forward_variant", compiler._install_lora_forward_variant
    )
    scope.patch_heap_walkers()

    class LoraLinear(torch.nn.Module):
        def forward(self, x):
            return x

    def make_forward(flag):
        def forward(self, x, *args, **kwargs):
            return flag

        forward._unsloth_force_float32 = flag
        return forward

    previous = make_forward("1")
    LoraLinear.forward = previous
    layer = LoraLinear()
    with scope.unsloth_gc_load_scope():
        compiler._install_lora_forward_variant(LoraLinear, previous, make_forward("0"))
    assert layer.__dict__.get("_unsloth_force_float32") == "1"
    assert layer(None) == "1"


def test_deleted_model_freed_before_freeze(scope, monkeypatch):
    import weakref

    class Model:
        def __init__(self):
            self.me = self

    model = Model()
    alive = weakref.ref(model)
    gc.collect()
    del model
    monkeypatch.setattr(scope, "_accelerator_memory_in_use", lambda: True)
    with scope.unsloth_gc_load_scope():
        assert alive() is None


def test_no_collect_before_freeze_without_device_memory(scope, monkeypatch):
    calls = []
    monkeypatch.setattr(scope, "_accelerator_memory_in_use", lambda: False)
    monkeypatch.setattr(scope.gc, "collect", lambda *a: calls.append(a) or 0)
    with scope.unsloth_gc_load_scope():
        pass
    assert calls == []


@pytest.mark.parametrize(
    "allocated, expected",
    [((0, 0), False), ((1, 0), True), ((0, 1), True), (RuntimeError, True)],
)
def test_accelerator_memory_probe(scope, monkeypatch, allocated, expected):
    # Tuple is (current device, another device).
    import sys
    import types

    def memory_allocated(index = 0):
        if allocated is RuntimeError:
            raise RuntimeError("probe failed")
        return allocated[index]

    cuda = types.SimpleNamespace(
        is_available = lambda: True,
        is_initialized = lambda: True,
        device_count = lambda: 2,
        memory_allocated = memory_allocated,
    )
    fake = types.SimpleNamespace(cuda = cuda, backends = types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert scope._accelerator_memory_in_use() is expected


def test_accelerator_memory_probe_without_torch(scope, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "torch", None)
    assert scope._accelerator_memory_in_use() is False


def test_fla_routing_inside_load_leaves_heap_unfrozen(scope, monkeypatch):
    # _route_fla_kernel thaws for gc.get_referrers; its refreeze must not outlive the load.
    pytest.importorskip("torch")
    import sys
    import types

    package = types.ModuleType("_ugc_load_pkg")
    package.__path__ = [os.path.dirname(_SCOPE_PATH)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, package.__name__ + "._gc_load_scope", scope)
    spec = importlib.util.spec_from_file_location(
        package.__name__ + "._block_compile",
        os.path.join(os.path.dirname(_SCOPE_PATH), "_block_compile.py"),
    )
    block = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, block)
    spec.loader.exec_module(block)

    chunk = types.ModuleType("fake_load.fla.ops.gated_delta_rule.chunk")
    chunk.chunk_gated_delta_rule = lambda *a, **kw: ("fla", None)
    monkeypatch.setitem(sys.modules, chunk.__name__, chunk)
    kernel = chunk.chunk_gated_delta_rule

    def torch_chunk_gated_delta_rule(*args, **kwargs):
        return kernel(*args, **kwargs)

    modeling = types.ModuleType("fake_load_modeling")
    modeling.torch_chunk_gated_delta_rule = torch_chunk_gated_delta_rule
    monkeypatch.setitem(sys.modules, modeling.__name__, modeling)
    with scope.unsloth_gc_load_scope():
        assert block._route_fla_kernel() >= 1
        assert scope._heap_frozen()
    assert not scope._heap_frozen()


def _decorators(
    tree,
    class_name,
    method = "from_pretrained",
):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return [
                        d.id if isinstance(d, ast.Name) else ast.unparse(d)
                        for d in item.decorator_list
                    ]
    raise AssertionError(f"{class_name}.{method} not found")


@pytest.mark.parametrize("class_name", ["FastLanguageModel", "FastModel"])
def test_from_pretrained_runs_inside_scope(class_name):
    with open(_LOADER_PATH, encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    decorators = _decorators(tree, class_name)
    # Outermost of the wrappers that load; the network check around it only decides how to start a load.
    around = [d for d in decorators if not d.startswith("loads_without_network(")]
    assert around[:2] == ["staticmethod", "gc_freeze_during_load"], decorators


def test_both_attempts_of_a_load_without_network_run_frozen(scope, monkeypatch):
    network = _load_scope(os.path.join(_ROOT, "unsloth", "_no_network.py"))
    monkeypatch.delenv("UNSLOTH_NO_NETWORK_CHECK", raising = False)
    monkeypatch.setattr(network, "_user_asked", lambda _kwargs: False)
    monkeypatch.setattr(network, "_no_network_but_on_disk", lambda *_args: True)
    monkeypatch.setattr(network, "_set_offline", lambda: None)
    frozen = []

    @network.loads_without_network
    @scope.gc_freeze_during_load
    def load():
        frozen.append(scope._heap_frozen())
        if len(frozen) == 1:
            raise OSError("a file is missing")
        return "loaded"

    assert load() == "loaded"
    assert frozen == [True, True] and not scope._heap_frozen()


@pytest.mark.parametrize(
    "file_name, class_name", [("llama.py", "FastLlamaModel"), ("vision.py", "FastBaseModel")]
)
def test_adapter_setup_runs_inside_scope(file_name, class_name):
    with open(os.path.join(os.path.dirname(_SCOPE_PATH), file_name), encoding = "utf-8") as f:
        tree = ast.parse(f.read())
    decorators = _decorators(tree, class_name, "get_peft_model")
    assert decorators[:2] == ["staticmethod", "gc_freeze_during_peft"], decorators
