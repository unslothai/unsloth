# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
from gdn_op_fake_surface import (
    fake_surface_gaps,
)  # tests/_shared, on sys.path via tests/conftest.py

torch = pytest.importorskip("torch")

_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models")
_PKG = "_ugdn_kfunc"


def _load():
    spec = importlib.util.spec_from_file_location(
        f"{_PKG}._block_compile", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.__package__ = _PKG
    return mod


def _create_func_module(func):
    class Func(torch.nn.Module):
        def forward(self, *args, **kwargs):
            return func(*args, **kwargs)

    return Func


def _hub_wrapper(implementation, applicable_params):
    def torch_chunk_gated_delta_rule(*args, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k in applicable_params}
        return implementation(*args, **kwargs)

    return torch_chunk_gated_delta_rule


_SOURCE = """
import torch
class GatedDeltaNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_v_heads, self.head_k_dim, self.head_v_dim = 2, 4, 4
        # kernels.use_kernelized_func: a private per-instance copy of each kernel function module
        self.__dict__["_kernel_funcs"] = {"torch_chunk_gated_delta_rule": type(torch_chunk_gated_delta_rule)()}
    def forward(self, q, g):
        return torch_chunk_gated_delta_rule(
            q, q, q, g = g, beta = g, initial_state = None, output_final_state = False,
            use_qk_l2norm_in_kernel = True, cu_seqlens = None, num_items_in_batch = 8,
        )[0]
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_attn = GatedDeltaNet()
"""


def _install(
    monkeypatch,
    tag,
    seen,
    global_fn = None,
):
    gdn_op = types.ModuleType(f"{_PKG}._gdn_op")
    gdn_op._causal_depthwise_conv = lambda x, w: x
    # The real `_gdn_op` surface _prepare_gdn imports: the packed layout is checked first and the
    # dense check reports done (dense_ok True, nothing pending), as after a dense first batch.
    gdn_op._fla_ops = lambda make_inputs, packed = False: True
    gdn_op.varlen_ok = lambda: False
    gdn_op.dense_ok = lambda make_inputs = None: True
    gdn_op.dense_pending = lambda: False
    # A fake behind the real surface makes _prepare_gdn's catch-all turn routing off; say which name instead.
    assert not fake_surface_gaps(gdn_op), fake_surface_gaps(gdn_op)
    pkg = types.ModuleType(_PKG)
    pkg.__path__ = []
    fla = types.ModuleType(f"_ugdn_kfunc_{tag}.fla.ops.gated_delta_rule.chunk")

    def chunk_gated_delta_rule(
        q,
        k,
        v,
        g = None,
        beta = None,
        **kwargs,
    ):
        seen.append("fla")
        return q, None

    chunk_gated_delta_rule.__module__ = fla.__name__
    fla.chunk_gated_delta_rule = chunk_gated_delta_rule
    params = ("q", "k", "v", "g", "beta", "scale", "initial_state", "output_final_state")
    params += ("use_qk_l2norm_in_kernel", "cu_seqlens")
    modeling = types.ModuleType(f"_ugdn_kfunc_modeling_{tag}")
    if global_fn is None:
        wrapped = _hub_wrapper(chunk_gated_delta_rule, params)
        global_fn = _create_func_module(wrapped)()
    else:
        global_fn = global_fn(chunk_gated_delta_rule)
    modeling.torch_chunk_gated_delta_rule = global_fn
    exec(compile(_SOURCE, f"<{modeling.__name__}>", "exec"), modeling.__dict__)
    for name, module in (
        (_PKG, pkg),
        (gdn_op.__name__, gdn_op),
        (fla.__name__, fla),
        (modeling.__name__, modeling),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return modeling


def _fake_compile(monkeypatch, M, seen):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(
        torch.ops,
        "unsloth",
        types.SimpleNamespace(qwen3_5_gdn_chunk_v2 = lambda *a: seen.append("op") or (a[0],)),
        raising = False,
    )


def test_kernels_function_module_routes_to_the_op(monkeypatch):
    M = _load()
    monkeypatch.setattr(M, "_GDN_OP", [None])
    monkeypatch.setattr(M, "_route_sm_count", lambda: None)
    seen = []
    modeling = _install(monkeypatch, "routed", seen)
    layer = modeling.Layer()
    gdn = layer.linear_attn
    q, g = torch.zeros(1, 4, 2, 4), torch.zeros(1, 4, 2)

    M._prepare_gdn(layer, torch.zeros(1, 4, 8))
    assert M._GDN_OP[0] is True

    gdn(q, g)
    assert seen == ["fla"]
    seen.clear()
    _fake_compile(monkeypatch, M, seen)
    gdn(q, g)
    gdn.__dict__["_kernel_funcs"]["torch_chunk_gated_delta_rule"](
        q, q, q, g = g, beta = g, use_qk_l2norm_in_kernel = True
    )
    assert seen == ["op", "op"], seen
    assert M._gdn_routed(gdn)
    stats = M.get_gdn_stats()
    assert stats["self_check"] is True and stats["unrouted"] == 0, stats
    assert stats["op"] == 2 and stats["fallback"] == 0, stats
    before = type(modeling.torch_chunk_gated_delta_rule).forward.__closure__[0].cell_contents
    M._route_fla_kernel()
    after = type(modeling.torch_chunk_gated_delta_rule).forward.__closure__[0].cell_contents
    assert before is after


class _Opaque:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def test_unreachable_call_path_is_counted_and_warned(monkeypatch, capsys):
    M = _load()
    monkeypatch.setattr(M, "_GDN_OP", [None])
    monkeypatch.setattr(M, "_route_sm_count", lambda: None)
    seen = []
    modeling = _install(monkeypatch, "opaque", seen, global_fn = _Opaque)
    layer = modeling.Layer.__new__(modeling.Layer)
    torch.nn.Module.__init__(layer)
    gdn = modeling.GatedDeltaNet.__new__(modeling.GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim = 2, 4, 4
    layer.linear_attn = gdn

    M._prepare_gdn(layer, torch.zeros(1, 4, 8))
    assert M._GDN_OP[0] is True
    assert not M._gdn_routed(gdn)
    assert M.get_gdn_stats()["unrouted"] == 1
    assert "could not route" in capsys.readouterr().out
    _fake_compile(monkeypatch, M, seen)
    gdn(torch.zeros(1, 4, 2, 4), torch.zeros(1, 4, 2))
    assert seen == ["fla"]


def test_real_kernels_and_transformers_decorators_route(monkeypatch):
    pytest.importorskip("kernels")
    hub = pytest.importorskip("transformers.integrations.hub_kernels")
    decorator = getattr(hub, "use_kernel_func_from_hub_with_fallback", None)
    if decorator is None or not hub.is_kernels_available():
        pytest.skip("no use_kernel_func_from_hub_with_fallback / compatible kernels")
    seen = []

    def chunk_gated_delta_rule(
        q,
        k,
        v,
        g = None,
        beta = None,
        scale = None,
        initial_state = None,
        output_final_state = False,
        use_qk_l2norm_in_kernel = False,
        cu_seqlens = None,
    ):
        seen.append("fla")
        return q, None

    names = ("fla", "fla.ops", "fla.ops.gated_delta_rule", "fla.ops.gated_delta_rule.chunk")
    mods = {name: types.ModuleType(name) for name in names}
    for name, mod in mods.items():
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
    mods["fla"].ops = mods["fla.ops"]
    mods["fla.ops"].gated_delta_rule = mods["fla.ops.gated_delta_rule"]
    chunk_gated_delta_rule.__module__ = "fla.ops.gated_delta_rule.chunk"
    for name in names[2:]:
        mods[name].chunk_gated_delta_rule = chunk_gated_delta_rule

    def torch_chunk_gated_delta_rule(q, k, v, g, beta, **kwargs):
        seen.append("torch")
        return q, None

    real = decorator("chunk_gated_delta_rule", "fla")(torch_chunk_gated_delta_rule)
    M = _load()
    monkeypatch.setattr(M, "_GDN_OP", [None])
    monkeypatch.setattr(M, "_route_sm_count", lambda: None)
    modeling = _install(monkeypatch, "real", [], global_fn = lambda fla: real)
    monkeypatch.delitem(sys.modules, "_ugdn_kfunc_real.fla.ops.gated_delta_rule.chunk")
    layer = modeling.Layer()
    M._prepare_gdn(layer, torch.zeros(1, 4, 8))
    _fake_compile(monkeypatch, M, seen)
    layer.linear_attn(torch.zeros(1, 4, 2, 4), torch.zeros(1, 4, 2))
    assert seen == ["op"], (seen, type(real))
    assert M._gdn_routed(layer.linear_attn)
    assert M.get_gdn_stats()["unrouted"] == 0


def test_engagement_counter_adds_no_recompile():
    M = _load()
    from torch._dynamo.utils import counters

    def block(x):
        M._count_at_trace(M._count_gdn_op)
        return x * 2

    torch._dynamo.reset()
    counters.clear()
    compiled = torch.compile(block, backend = "eager")
    for _ in range(4):
        compiled(torch.randn(4))
    assert counters["stats"]["unique_graphs"] == 1, dict(counters["stats"])
    assert M.get_gdn_stats()["op"] == 1
    torch._dynamo.reset()


_HUB_PARAMS = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "scale",
    "initial_state",
    "output_final_state",
    "use_qk_l2norm_in_kernel",
    "cu_seqlens",
)


def _packing_probe(namespace, name = "torch_chunk_gated_delta_rule"):
    """Mirrors unsloth.utils.packing._install_kwargs_probes: the kernel is held as the `_fn` default."""
    fn = namespace[name]

    def probe(
        *args,
        _fn = fn,
        _name = name,
        _param = "cu_seqlens",
        **kwargs,
    ):
        return _fn(*args, **kwargs)

    probe._unsloth_varlen_probe_of = fn
    namespace[name] = probe


@pytest.mark.parametrize("probe_first", [True, False])
def test_packing_namespace_probe_counts_as_routed(monkeypatch, capsys, probe_first):
    # Kwargs mixers (transformers >= 5.16): the routed kernel lives in packing's probe `_fn` default.
    M = _load()
    monkeypatch.setattr(M, "_GDN_OP", [None])
    monkeypatch.setattr(M, "_route_sm_count", lambda: None)
    seen = []
    modeling = _install(
        monkeypatch,
        f"probe_{probe_first}",
        seen,
        global_fn = lambda kernel: _hub_wrapper(kernel, _HUB_PARAMS),
    )
    layer = modeling.Layer.__new__(modeling.Layer)
    torch.nn.Module.__init__(layer)
    gdn = modeling.GatedDeltaNet.__new__(modeling.GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim = 2, 4, 4
    layer.linear_attn = gdn
    if probe_first:
        _packing_probe(modeling.__dict__)
    M._prepare_gdn(layer, torch.zeros(1, 4, 8))
    if not probe_first:
        _packing_probe(modeling.__dict__)
        gdn.__dict__["_unsloth_gdn_routed"] = False
        M._prepare_gdn(layer, torch.zeros(1, 4, 8))

    assert M._GDN_OP[0] is True
    assert M._gdn_routed(gdn)
    assert M.get_gdn_stats()["unrouted"] == 0
    assert "could not route" not in capsys.readouterr().out
    _fake_compile(monkeypatch, M, seen)
    gdn(torch.zeros(1, 4, 2, 4), torch.zeros(1, 4, 2))
    assert seen == ["op"], seen


def _grpo_tree_wrapper(namespace, name = "torch_chunk_gated_delta_rule"):
    """What GRPO's PrefixGrouper does to the module that calls the kernel, with rl.py's own function."""
    import ast

    path = os.path.join(_DIR, "rl.py")
    with open(path, encoding = "utf-8") as file:
        tree = ast.parse(file.read())
    body = [n for n in tree.body if getattr(n, "name", None) == "_patch_tree_recurrent_namespace"]
    space = dict(
        torch = torch,
        record_tree_namespace_patch = lambda *args: None,
        _ASYNC_GRPO_TREE_RECURRENT_COUNTS = {name: 0},
    )
    exec(compile(ast.Module(body, []), path, "exec"), space)
    tree_op = lambda op, *args, **kwargs: op(*args, **kwargs)
    assert space["_patch_tree_recurrent_namespace"](namespace, {name: tree_op})


@pytest.mark.parametrize("kernels", [True, False])
def test_grpo_tree_wrapper_over_a_routed_kernel_is_not_reported(monkeypatch, capsys, kernels):
    """GRPO wraps the module global after the kernel was routed: the op still runs, so nothing may warn of graph breaks."""
    M = _load()
    monkeypatch.setattr(M, "_GDN_OP", [None])
    monkeypatch.setattr(M, "_route_sm_count", lambda: None)
    seen = []
    modeling = _install(
        monkeypatch,
        f"tree_note_{kernels}",
        seen,
        global_fn = None if kernels else lambda kernel: _hub_wrapper(kernel, _HUB_PARAMS),
    )

    def layer():
        out = modeling.Layer.__new__(modeling.Layer)
        torch.nn.Module.__init__(out)
        gdn = modeling.GatedDeltaNet.__new__(modeling.GatedDeltaNet)
        torch.nn.Module.__init__(gdn)
        gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim = 2, 4, 4
        out.linear_attn = gdn
        return out

    M._prepare_gdn(layer(), torch.zeros(1, 4, 8))
    assert M._GDN_OP[0] is True
    _grpo_tree_wrapper(modeling.__dict__)
    second = layer()
    M._prepare_gdn(second, torch.zeros(1, 4, 8))
    _fake_compile(monkeypatch, M, seen)
    second.linear_attn(torch.zeros(1, 4, 2, 4), torch.zeros(1, 4, 2))
    assert seen == ["op"], seen
    assert M.get_gdn_stats()["unrouted"] == 0
    assert "could not route" not in capsys.readouterr().out


def test_grpo_tree_wrapper_over_an_unrouted_kernel_is_still_reported():
    """The wrapper itself proves nothing: what it holds decides."""
    M = _load()
    space = {"torch_chunk_gated_delta_rule": lambda query, key, value, g, beta: None}
    _grpo_tree_wrapper(space)
    assert M._gdn_call_target(space["torch_chunk_gated_delta_rule"]) is None


def test_the_fake_surface_check_names_a_stale_fake():
    """Not vacuous: the pre-#22868 fake (no dense_ok, a one-argument _fla_ops) is reported by name."""
    from gdn_op_fake_surface import routing_imports

    assert {"_fla_ops", "dense_ok", "varlen_ok"} <= routing_imports()
    stale = types.SimpleNamespace(
        _causal_depthwise_conv = lambda x, w: x,
        _fla_ops = lambda make_inputs: True,
        varlen_ok = lambda: False,
        dense_pending = lambda: False,
    )
    gaps = fake_surface_gaps(stale)
    assert any(g.startswith("dense_ok: missing") for g in gaps), gaps
    assert any(g.startswith("_fla_ops") for g in gaps), gaps
