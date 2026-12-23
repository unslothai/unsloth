# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Routing fla's gated delta net kernel to the op walks the heap a few times, not once per closure cell: each walk
passes over every Python object, and about 100 of them took 9 seconds of a cached Qwen3.5 start."""

import gc
import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_block_compile.py",
)


def _load():
    spec = importlib.util.spec_from_file_location("_block_compile_heap_walks", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hub_wrapper(implementation):
    """transformers' `use_kernel_func_from_hub_with_fallback`: the kernel sits in a closure."""

    def torch_chunk_gated_delta_rule(*args, **kwargs):
        return implementation(*args, **kwargs)

    return torch_chunk_gated_delta_rule


def _create_func_module(func):
    """kernels' function module: only its class' forward holds the function."""

    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func


class _CountingGC:
    """The gc module, counting the calls that pass over the whole heap."""

    def __init__(self):
        self.walks = 0

    def __getattr__(self, name):
        return getattr(gc, name)

    def get_referrers(self, *objects):
        self.walks += 1
        return gc.get_referrers(*objects)

    def get_objects(self, *args):
        self.walks += 1
        return gc.get_objects(*args)


@pytest.fixture
def modeling(monkeypatch):
    """A kernel module and `files` modeling modules that hold it in every way the routing knows."""

    def build(files):
        chunk = types.ModuleType("fake_walks.fla.ops.gated_delta_rule.chunk")

        def chunk_gated_delta_rule(*args, **kwargs):
            return "fla", None

        chunk.chunk_gated_delta_rule = chunk_gated_delta_rule
        monkeypatch.setitem(sys.modules, chunk.__name__, chunk)
        out = []
        for index in range(files):
            module = types.ModuleType(f"fake_walks_modeling_{index}")
            module.chunk_gated_delta_rule = chunk_gated_delta_rule
            module.torch_chunk_gated_delta_rule = _hub_wrapper(chunk_gated_delta_rule)
            module.unrelated_name = chunk_gated_delta_rule
            module.Func = _create_func_module(_hub_wrapper(chunk_gated_delta_rule))
            module.probe = dict(_name = "chunk_gated_delta_rule", _fn = chunk_gated_delta_rule)
            module.other = dict(_name = "other", _fn = chunk_gated_delta_rule)
            out.append(module)
        return chunk, out

    return build


def _is_adapter(fn):
    return getattr(fn, "_unsloth_block_adapter", False)


def test_the_number_of_heap_walks_does_not_grow_with_the_callers(modeling):
    block = _load()
    _chunk, files = modeling(6)
    counting = _CountingGC()
    assert block._route_fla_callers(counting) >= 4 * len(files)
    assert counting.walks <= 3, counting.walks


def test_every_reference_is_routed(modeling):
    block = _load()
    chunk, files = modeling(3)
    raw = chunk.chunk_gated_delta_rule
    routed = block._route_fla_callers(gc)
    assert _is_adapter(chunk.chunk_gated_delta_rule)
    for module in files:
        assert _is_adapter(module.chunk_gated_delta_rule)
        assert _is_adapter(module.torch_chunk_gated_delta_rule)
        assert module.torch_chunk_gated_delta_rule is not module.chunk_gated_delta_rule
        # The kernels function module has no name to repoint: its closure cell takes the adapter.
        assert _is_adapter(module.Func.forward.__closure__[0].cell_contents)
        assert _is_adapter(module.probe["_fn"])
        # References under other names, and other probes, keep the raw kernel.
        assert module.unrelated_name is raw
        assert module.other["_fn"] is raw
    assert routed == 1 + 4 * len(files)


def test_routing_twice_changes_nothing(modeling):
    block = _load()
    _chunk, files = modeling(2)
    block._route_fla_callers(gc)
    held = [
        (m.chunk_gated_delta_rule, m.torch_chunk_gated_delta_rule, m.probe["_fn"]) for m in files
    ]
    assert block._route_fla_callers(gc) == 0
    assert held == [
        (m.chunk_gated_delta_rule, m.torch_chunk_gated_delta_rule, m.probe["_fn"]) for m in files
    ]


def test_without_the_kernel_the_heap_is_not_walked(monkeypatch):
    block = _load()
    for name in list(sys.modules):
        if name.endswith("fla.ops.gated_delta_rule.chunk"):
            monkeypatch.delitem(sys.modules, name)
    counting = _CountingGC()
    assert block._route_fla_callers(counting) == 0
    assert counting.walks == 0
