# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models")
_PKG = "_ugdn_convop"


def _load():
    # Load by path: importing unsloth needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        f"{_PKG}._block_compile", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.__package__ = _PKG
    return mod


def _create_func_module(func):
    # Mirrors kernels' layer._create_func_module (0.17-0.19).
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

# Compiled copy imports only the function module; the partial is a wrapper the walk skips.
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


def _load_op(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, "_gdn_op.py"))
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G


def test_conv_op_declines_unsupported_calls(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setenv("UNSLOTH_IS_PRESENT", "1")
    zoo = pytest.importorskip("unsloth_zoo.temporary_patches.gdn_causal_conv1d")
    G = _load_op("_ugdn_convop_op")
    x = torch.zeros(2, 8, 16)
    w = torch.zeros(8, 4)
    assert not G.conv_op_ready(x, w, None, "silu")
    G._ZOO_CONV[0] = zoo
    G._CONV_OK[(torch.device("cpu"), torch.float32)] = True
    assert not G.conv_op_ready(x, w, None, "silu")
    with FakeTensorMode():
        cuda0 = torch.device("cuda", 0)
        x = torch.empty(2, 8, 16, dtype = torch.bfloat16, device = cuda0)
        w = torch.empty(8, 4, dtype = torch.bfloat16, device = cuda0)
        assert not G.conv_op_ready(x, w, None, "silu")
        G._CONV_OK[(cuda0, torch.bfloat16)] = True
        assert G.conv_op_ready(x, w, None, "silu")
        assert G.conv_op_ready(x, w, None, None)
        assert not G.conv_op_ready(x, w, torch.empty(8, dtype = torch.bfloat16, device = cuda0), "silu")
        assert not G.conv_op_ready(x, w, None, "gelu")
        assert not G.conv_op_ready(x, torch.empty(8, 9, dtype = w.dtype, device = cuda0), None, "silu")
        half = lambda *shape: torch.empty(*shape, dtype = torch.float16, device = cuda0)
        assert not G.conv_op_ready(half(2, 8, 16), half(8, 4), None, "silu")
        empty = torch.empty(2, 8, 0, dtype = w.dtype, device = cuda0)
        assert not G.conv_op_ready(empty, w, None, "silu")
        assert not G.conv_op_ready(
            x, torch.empty(8, 4, dtype = w.dtype, device = "cuda:1"), None, "silu"
        )
        assert not G.conv_op_ready(x, torch.empty(8, 4, dtype = w.dtype), None, "silu")
        edge = torch.empty(1, 8, 65535 * 32, dtype = w.dtype, device = cuda0)
        assert G.conv_op_ready(edge, w, None, "silu")
        long = torch.empty(1, 8, 65535 * 32 + 1, dtype = w.dtype, device = cuda0)
        assert not G.conv_op_ready(long, w, None, "silu")
        G._ZOO_CONV[0] = types.SimpleNamespace(_eligible = lambda *a: False)
        assert not G.conv_op_ready(x, w, None, "silu")


def test_conv_kill_switch_keeps_the_callers_setting(monkeypatch):
    G = _load_op("_ugdn_convop_op_env")
    ran = []

    def triton_causal_conv1d(*args):
        ran.append(True)
        raise RuntimeError("the self-check ran")

    zoo = types.SimpleNamespace(
        _launch_fwd = None,
        _launch_bwd = None,
        _eligible = None,
        _disabled = lambda: False,
        triton_causal_conv1d = triton_causal_conv1d,
    )
    monkeypatch.setattr(G, "_zoo_conv", lambda: zoo)
    monkeypatch.setattr(G, "_conv", lambda *args: None)
    monkeypatch.setenv("UNSLOTH_BLOCK_GDN_CONV", "torch")
    assert G._conv_self_check(torch.device("cpu"), torch.float32) is False
    assert ran == [] and os.environ["UNSLOTH_BLOCK_GDN_CONV"] == "torch"
    monkeypatch.setenv("UNSLOTH_BLOCK_GDN_CONV", "triton")
    with pytest.raises(RuntimeError, match = "the self-check ran"):
        G._conv_self_check(torch.device("cpu"), torch.float32)


def test_conv_self_check_is_per_device_and_dtype(monkeypatch):
    for order in (("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
        G = _load_op(f"_ugdn_convop_op_dev_{order[0][-1]}")
        seen = []

        def probe(device, dtype):
            seen.append((str(device), dtype))
            return str(device) == "cuda:0" and dtype == torch.bfloat16

        monkeypatch.setattr(G, "_conv_self_check", probe)
        got = {d: G.conv_self_check(torch.device(d), torch.bfloat16) for d in order}
        assert got == {"cuda:0": True, "cuda:1": False}, (order, got)
        assert G.conv_self_check(torch.device("cuda:0"), torch.float16) is False
        assert G.conv_self_check(torch.device("cuda:0"), torch.bfloat16) is True
        assert sorted(seen, key = str) == sorted(
            [(d, torch.bfloat16) for d in order] + [("cuda:0", torch.float16)], key = str
        )


def test_conv_self_check_isolated_from_checkpoint_hooks(monkeypatch):
    # Regression: checkpoint hooks made this check raise, silently keeping the slow conv.
    from torch.utils.checkpoint import checkpoint

    G = _load_op("_ugdn_convop_op2")

    def fake_check(device, dtype):
        x = torch.randn(4, 4, requires_grad = True)
        torch.autograd.grad((x * x).sin().sum(), x)
        return True

    monkeypatch.setattr(G, "_conv_self_check", fake_check)
    G._CONV_OK.clear()

    def layer(h):
        G.conv_self_check(torch.device("cpu"), torch.float32)
        return (h * 2).exp()

    h = torch.randn(3, requires_grad = True)
    checkpoint(layer, h, use_reentrant = False).sum().backward()
    assert G._CONV_OK == {(torch.device("cpu"), torch.float32): True}
    assert h.grad is not None


def _adapter_in_block(monkeypatch, original):
    M = _load()
    G = _load_op("_ugdn_convop_op_adapter")
    gdn_op = types.ModuleType(f"{_PKG}._gdn_op")
    gdn_op.conv_op_ready = lambda x, weight, bias, activation: False
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, _PKG, pkg)
    monkeypatch.setitem(sys.modules, gdn_op.__name__, gdn_op)
    fn = M._causal_conv1d_adapter(original, G._causal_depthwise_conv)
    _fake_block_trace(monkeypatch, M, [])
    return fn


def _upstream(
    hidden_states,
    weight,
    bias = None,
    activation = None,
    **kwargs,
):
    raise AssertionError("the in-block call must not reach the original")


def _native_formula(x, w, b, act, out_dtype):
    T, W = x.shape[-1], w.shape[-1]
    xp = torch.nn.functional.pad(x.float(), (W - 1, 0))
    acc = xp[:, :, 0:T] * w.float()[:, 0, None]
    for j in range(1, W):
        acc = acc + xp[:, :, j : j + T] * w.float()[:, j, None]
    if b is not None:
        acc = acc + b.float()[:, None]
    if act:
        acc = torch.nn.functional.silu(acc)
    return acc.to(out_dtype)


def test_in_block_torch_conv_applies_silu_to_the_fp32_accumulator(monkeypatch):
    fn = _adapter_in_block(monkeypatch, _upstream)
    x = torch.full((1, 8, 16), -40000.0, dtype = torch.float16, requires_grad = True)
    w = torch.zeros(8, 4, dtype = torch.float16)
    w[:, -1] = 2.0
    w.requires_grad_(True)
    y = fn(x, w, None, activation = "silu")
    y.float().sum().backward()
    for t in (y, x.grad, w.grad):
        assert torch.isfinite(t).all(), t
    assert (y == 0).all()
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(2, 8, 33, generator = gen) * 3).half()
    w = torch.randn(8, 4, generator = gen).half()
    b = torch.randn(8, generator = gen).half()
    assert torch.equal(fn(x, w, b, activation = "silu"), _native_formula(x, w, b, True, x.dtype))


def test_in_block_torch_conv_keeps_operands_in_their_own_dtype(monkeypatch):
    fn = _adapter_in_block(monkeypatch, _upstream)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, 16, 40, generator = gen).bfloat16()
    w = torch.randn(16, 4, generator = gen)
    b = torch.randn(16, generator = gen)
    with torch.autocast("cpu", dtype = torch.bfloat16):
        got = fn(x, w, b, activation = "silu")
    assert got.dtype == x.dtype
    assert torch.equal(got, _native_formula(x, w, b, True, x.dtype))


def _dilated_reference(x, w, b, dilation):
    # transformers 5.26 Qwen4 PLE short conv (causal_conv1d_fn torch path), fp32.
    T, D = x.shape[-1], x.shape[1]
    out = torch.nn.functional.conv1d(
        x.float(),
        w.float().unsqueeze(1),
        b.float() if b is not None else None,
        padding = (w.shape[-1] - 1) * dilation,
        groups = D,
        dilation = dilation,
    )[:, :, :T]
    return torch.nn.functional.silu(out)


@pytest.mark.parametrize("op_ready", [True, False])
@pytest.mark.parametrize("dilation", [2, 3])
def test_in_block_dilated_conv_is_dilated(monkeypatch, op_ready, dilation):
    # Qwen4 PLE: causal_conv1d_fn(x, w, bias, activation = "silu", dilation = ngram_size) inside a block.
    M = _load()
    G = _load_op("_ugdn_convop_op_dilated")
    gdn_op = types.ModuleType(f"{_PKG}._gdn_op")
    gdn_op.conv_op_ready = lambda x, weight, bias, activation: op_ready
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, _PKG, pkg)
    monkeypatch.setitem(sys.modules, gdn_op.__name__, gdn_op)
    fn = M._causal_conv1d_adapter(_upstream, G._causal_depthwise_conv)
    seen = []
    _fake_block_trace(monkeypatch, M, seen)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(2, 8, 29, generator = gen)
    w = torch.randn(8, 4, generator = gen) * 0.5
    b = torch.randn(8, generator = gen) * 0.1
    got = fn(x, w, b, activation = "silu", dilation = dilation)
    assert seen == []
    torch.testing.assert_close(got, _dilated_reference(x, w, b, dilation), rtol = 1e-5, atol = 1e-5)


def test_in_block_undilated_conv_unchanged(monkeypatch):
    fn = _adapter_in_block(monkeypatch, _upstream)
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(2, 8, 29, generator = gen)
    w = torch.randn(8, 4, generator = gen)
    b = torch.randn(8, generator = gen)
    for kwargs in ({}, {"dilation": 1}, {"dilation": None}):
        assert torch.equal(
            fn(x, w, b, activation = "silu", **kwargs), _native_formula(x, w, b, True, x.dtype)
        )
