# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GatedDeltaNet causal conv behind a kernels function module is routed to the block adapter."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models")
_PKG = "_ugdn_convop"


def _load():
    # By file path: importing the unsloth package needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        f"{_PKG}._block_compile", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.__package__ = _PKG
    return mod


def _create_func_module(func):
    # The shape of kernels' layer._create_func_module (0.17 - 0.19).
    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func


_MODELING = """
import torch
def causal_conv1d_fn(hidden_states, weight, bias = None, activation = None, **kwargs):
    SEEN.append("zoo")
    return hidden_states
def _causal_conv1d_forward(conv1d, hidden_states, cache, layer_idx, activation = None, **kwargs):
    return causal_conv1d_fn(hidden_states, conv1d.weight.squeeze(1), conv1d.bias, activation = activation, **kwargs)
causal_conv1d_forward = CREATE(_causal_conv1d_forward)()
"""

# Compiled copy imports only the function module; the partial stands in for wrappers the walk skips.
_COMPILED = """
import functools
import torch
def _gdn_forward(self, x):
    return causal_conv1d_forward(self.conv1d, x, None, 0, activation = "silu")
GDN_FORWARD = functools.partial(_gdn_forward)
class GatedDeltaNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = torch.nn.Conv1d(8, 8, 4, groups = 8, bias = False, padding = 3)
    def forward(self, x):
        return GDN_FORWARD(self, x)
"""


def _install(monkeypatch, tag, seen, op_ready):
    gdn_op = types.ModuleType(f"{_PKG}._gdn_op")
    gdn_op._causal_depthwise_conv = lambda x, w: seen.append("shifted") or x
    gdn_op.conv_op_ready = lambda x, weight, bias, activation: op_ready
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = []
    modeling = types.ModuleType(f"_ugdn_convop_modeling_{tag}")
    modeling.SEEN, modeling.CREATE = seen, _create_func_module
    exec(compile(_MODELING, f"<{modeling.__name__}>", "exec"), modeling.__dict__)
    compiled = types.ModuleType(f"_ugdn_convop_compiled_{tag}")
    compiled.causal_conv1d_forward = modeling.causal_conv1d_forward
    exec(compile(_COMPILED, f"<{compiled.__name__}>", "exec"), compiled.__dict__)
    for name, module in ((_PKG, pkg), (gdn_op.__name__, gdn_op), (modeling.__name__, modeling)):
        monkeypatch.setitem(sys.modules, name, module)
    return modeling, compiled


def _fake_block_trace(monkeypatch, M, seen):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(M, "_IN_BLOCK", [1])
    monkeypatch.setattr(
        torch.ops,
        "unsloth",
        types.SimpleNamespace(
            gdn_causal_conv1d = lambda x, w, silu: seen.append(("op", tuple(x.shape), silu)) or x
        ),
        raising = False,
    )


@pytest.mark.parametrize("op_ready", [True, False])
def test_conv_behind_kernels_function_module_is_routed(monkeypatch, op_ready):
    M = _load()
    seen = []
    modeling, compiled = _install(monkeypatch, f"r{int(op_ready)}", seen, op_ready)
    gdn = compiled.GatedDeltaNet()
    x = torch.zeros(1, 8, 5)

    M._route_causal_conv(gdn)
    assert getattr(
        modeling.causal_conv1d_fn, "_unsloth_block_adapter", False
    ), "the modeling module's causal_conv1d_fn behind the kernels function module stayed raw"
    gdn(x)
    assert seen == ["zoo"]
    seen.clear()
    _fake_block_trace(monkeypatch, M, seen)
    gdn(x)
    stats = M.get_gdn_stats()
    if op_ready:
        assert seen == [("op", (1, 5, 8), True)], seen
        assert stats["conv_op"] == 1 and stats["conv_torch"] == 0, stats
    else:
        assert seen == ["shifted"], seen
        assert stats["conv_op"] == 0 and stats["conv_torch"] == 1, stats
    before = modeling.causal_conv1d_fn
    M._route_causal_conv(gdn)
    assert modeling.causal_conv1d_fn is before


def test_conv_op_declines_unsupported_calls():
    spec = importlib.util.spec_from_file_location(
        "_ugdn_convop_op", os.path.join(_DIR, "_gdn_op.py")
    )
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    x = torch.zeros(2, 8, 16)
    w = torch.zeros(8, 4)
    G._CONV_OP[0] = False
    assert not G.conv_op_ready(x, w, None, "silu")
    G._CONV_OP[0] = True
    assert not G.conv_op_ready(x, w, None, "silu")
    cuda_like = types.SimpleNamespace(
        is_cuda = True, dim = lambda: 3, dtype = torch.bfloat16, shape = (2, 8, 16)
    )
    weight = types.SimpleNamespace(
        dim = lambda: 2, dtype = torch.bfloat16, shape = (8, 4), is_contiguous = lambda: True
    )
    assert G.conv_op_ready(cuda_like, weight, None, "silu")
    assert G.conv_op_ready(cuda_like, weight, None, None)
    assert not G.conv_op_ready(cuda_like, weight, torch.zeros(8), "silu")
    assert not G.conv_op_ready(cuda_like, weight, None, "gelu")
    wide = types.SimpleNamespace(**{**vars(weight), "shape": (8, 9)})
    assert not G.conv_op_ready(cuda_like, wide, None, "silu")
    os.environ["UNSLOTH_BLOCK_GDN_CONV"] = "torch"
    try:
        assert G._conv_self_check(torch.device("cpu"), torch.float32) is False
    finally:
        del os.environ["UNSLOTH_BLOCK_GDN_CONV"]


def test_conv_self_check_isolated_from_checkpoint_hooks(monkeypatch):
    # First GDN forward inside a non-reentrant checkpoint: the check's own autograd.grad must not
    # unpack through the checkpoint's hooks (that raised and silently kept the slow conv).
    from torch.utils.checkpoint import checkpoint

    spec = importlib.util.spec_from_file_location(
        "_ugdn_convop_op2", os.path.join(_DIR, "_gdn_op.py")
    )
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)

    def fake_check(device, dtype):
        x = torch.randn(4, 4, requires_grad = True)
        torch.autograd.grad((x * x).sin().sum(), x)
        return True

    monkeypatch.setattr(G, "_conv_self_check", fake_check)
    G._CONV_OP[0] = None

    def layer(h):
        G.conv_self_check(torch.device("cpu"), torch.float32)
        return (h * 2).exp()

    h = torch.randn(3, requires_grad = True)
    checkpoint(layer, h, use_reentrant = False).sum().backward()
    assert G._CONV_OP[0] is True
    assert h.grad is not None
