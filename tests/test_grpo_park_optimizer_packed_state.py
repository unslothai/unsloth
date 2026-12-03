# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARK_OPTIMIZER_DURING_ROLLOUT=1 with packed optimizer state (torchao 4-bit / 8-bit / fp8
OptimState, or any tensor subclass with __tensor_flatten__): such subclasses implement no empty_like,
so parking used to raise NotImplementedError at the first rollout after an optimizer step. The packed
state is now parked component by component and comes back bitwise. CPU only, via the same ast shim.
"""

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
    """Minimal packed state: uint8 codes + fp32 scale, every aten op unimplemented (like torchao)."""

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
    # Every original state tensor (packed subclass included) is released before empty_cache.
    assert alive == [0]
    # Parked state is a fresh host copy: same subclass, new storage for every component.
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

    # A second park reuses the host buffers and stays bitwise.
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
