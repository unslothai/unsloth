# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os
import sys
import types
import weakref

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _rl_source import SOURCE_PATH  # noqa: E402
from test_grpo_park_optimizer_during_rollout import _load  # noqa: E402


class _Packed(torch.Tensor):
    @staticmethod
    def __new__(cls, codes, scale):
        return torch.Tensor._make_wrapper_subclass(
            cls, codes.shape, device = codes.device, dtype = torch.float32
        )

    def __init__(self, codes, scale):
        self.codes = codes
        self.scale = scale

    def __tensor_flatten__(self):
        return ["codes", "scale"], None

    @classmethod
    def __tensor_unflatten__(cls, inner, context, size, stride):
        return cls(inner["codes"], inner["scale"])

    @classmethod
    def __torch_dispatch__(
        cls,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        raise NotImplementedError(f"_Packed dispatch: attempting to run {func}")


def _fake_state(shape):
    codes = torch.randint(0, 256, shape, dtype = torch.uint8)
    return _Packed(codes, torch.rand(shape[0]))


def _torchao_state(kind, shape):
    pytest.importorskip("torchao")
    if kind == "8bit":
        from torchao.optim.subclass_8bit import OptimState8bit as cls
    elif kind == "4bit":
        from torchao.optim.subclass_4bit import OptimState4bit as cls
    else:
        from torchao.optim.subclass_fp8 import OptimStateFp8 as cls
    state = cls.zeros(shape)
    for name in state.__tensor_flatten__()[0]:
        inner = getattr(state, name)
        if name == "qmap":
            continue
        if inner.dtype == torch.uint8:
            inner.copy_(torch.randint(0, 256, inner.shape, dtype = torch.uint8))
        else:
            inner.copy_(torch.rand(inner.shape).to(inner.dtype))
    return state


def _components(tensor):
    names, _ = tensor.__tensor_flatten__()
    return {name: getattr(tensor, name) for name in names}


def _make_state(kind, shape):
    return _fake_state(shape) if kind == "fake" else _torchao_state(kind, shape)


KINDS = ("fake", "8bit", "4bit", "fp8")


def test_source_is_this_tree():
    assert str(SOURCE_PATH.resolve()).startswith(os.path.realpath(os.getcwd()) + os.sep)


@pytest.mark.parametrize("kind", KINDS)
def test_packed_state_parks_and_restores_bitwise(kind):
    torch.manual_seed(0)
    fns, cuda = _load()
    params = [torch.nn.Parameter(torch.randn(256, 256)) for _ in range(2)]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    for p in params:
        p.grad = torch.randn_like(p)
        optimizer.state[p] = {
            "step": torch.tensor(3.0),
            "exp_avg": _make_state(kind, (256, 256)),
            "exp_avg_sq": _make_state(kind, (256, 256)),
            "plain": torch.randn(256, 256),
        }
    before = {
        (id(p), k): (
            type(v),
            {n: t.clone() for n, t in _components(v).items()}
            if hasattr(v, "__tensor_flatten__")
            else v.clone(),
        )
        for p, s in optimizer.state.items()
        for k, v in s.items()
    }
    originals = [v for s in optimizer.state.values() for v in s.values()]
    original_ptrs = {
        t.data_ptr()
        for v in originals
        for t in (_components(v).values() if hasattr(v, "__tensor_flatten__") else (v,))
    }
    refs = [weakref.ref(v) for v in originals]
    del originals
    alive = []
    cuda.empty_cache = lambda: alive.append(sum(r() is not None for r in refs))
    trainer = types.SimpleNamespace(optimizer = optimizer)

    record = fns["_park_optimizer_to_host"](trainer)
    assert record is not None
    # Originals (packed subclass included) must be freed before empty_cache.
    assert alive == [0]
    for s in optimizer.state.values():
        for v in s.values():
            parts = _components(v).values() if hasattr(v, "__tensor_flatten__") else (v,)
            assert all(t.data_ptr() not in original_ptrs for t in parts)
    assert all(p.grad is None for p in params)

    fns["_restore_optimizer_from_host"](record)
    for p, s in optimizer.state.items():
        for k, v in s.items():
            cls, value = before[(id(p), k)]
            assert type(v) is cls
            if isinstance(value, dict):
                got = _components(v)
                assert got.keys() == value.keys()
                for name in value:
                    assert got[name].dtype == value[name].dtype
                    assert torch.equal(got[name], value[name]), (kind, k, name)
            else:
                assert torch.equal(v, value)

    record = fns["_park_optimizer_to_host"](trainer)
    fns["_restore_optimizer_from_host"](record)
    for p, s in optimizer.state.items():
        _, value = before[(id(p), "exp_avg")]
        got = _components(s["exp_avg"])
        assert all(torch.equal(got[n], value[n]) for n in value)


@pytest.mark.parametrize("kind", ("8bit", "4bit", "fp8"))
def test_torchao_state_dequantizes_identically_after_restore(kind):
    torch.manual_seed(1)
    fns, _ = _load()
    param = torch.nn.Parameter(torch.randn(256, 256))
    optimizer = torch.optim.SGD([param], lr = 0.1)
    state = _torchao_state(kind, (256, 256))
    optimizer.state[param] = {"exp_avg": state}
    dense = state.dequantize().clone()
    del state
    record = fns["_park_optimizer_to_host"](types.SimpleNamespace(optimizer = optimizer))
    fns["_restore_optimizer_from_host"](record)
    assert torch.equal(optimizer.state[param]["exp_avg"].dequantize(), dense)


def test_shared_inner_tensor_stays_shared():
    fns, _ = _load()
    params = [torch.nn.Parameter(torch.zeros(4, 4)) for _ in range(2)]
    optimizer = torch.optim.SGD(params, lr = 0.1)
    scale = torch.rand(4)
    for p in params:
        optimizer.state[p] = {"exp_avg": _Packed(torch.zeros(4, 4, dtype = torch.uint8), scale)}
    record = fns["_park_optimizer_to_host"](types.SimpleNamespace(optimizer = optimizer))
    a, b = (optimizer.state[p]["exp_avg"].scale for p in params)
    assert a is b
    fns["_restore_optimizer_from_host"](record)
    a, b = (optimizer.state[p]["exp_avg"].scale for p in params)
    assert a is b and torch.equal(a, scale)


class _WithMesh(_Packed):
    """Like DTensor: a non-tensor (its DeviceMesh) is listed among the flatten names."""

    @staticmethod
    def __new__(
        cls,
        codes,
        scale,
        mesh = None,
    ):
        return _Packed.__new__(cls, codes, scale)

    def __init__(
        self,
        codes,
        scale,
        mesh = None,
    ):
        super().__init__(codes, scale)
        self.mesh = mesh if mesh is not None else object()

    def __tensor_flatten__(self):
        return ["codes", "scale", "mesh"], None

    @classmethod
    def __tensor_unflatten__(cls, inner, context, size, stride):
        return cls(inner["codes"], inner["scale"], inner["mesh"])


def test_non_tensor_inner_passes_through():
    fns, _ = _load()
    param = torch.nn.Parameter(torch.zeros(4, 4))
    optimizer = torch.optim.SGD([param], lr = 0.1)
    codes = torch.randint(0, 256, (4, 4), dtype = torch.uint8)
    state = _WithMesh(codes.clone(), torch.rand(4))
    mesh, scale = state.mesh, state.scale.clone()
    optimizer.state[param] = {"exp_avg": state}
    del state
    record = fns["_park_optimizer_to_host"](types.SimpleNamespace(optimizer = optimizer))
    assert optimizer.state[param]["exp_avg"].mesh is mesh
    fns["_restore_optimizer_from_host"](record)
    got = optimizer.state[param]["exp_avg"]
    assert got.mesh is mesh
    assert torch.equal(got.codes, codes) and torch.equal(got.scale, scale)
