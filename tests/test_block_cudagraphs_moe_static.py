# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""MoE blocks under CUDA graphs, CPU only: routing op, non-reentrant frames, packed rows with the router aux loss."""

import importlib.util
import os
import sys
import types

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "unsloth", *path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load("_ublock_compile_cg_moe_static", "models", "_block_compile.py")
router_aux = _load("_moe_router_aux_static", "models", "moe_router_aux.py")


needs_hooks_stack = pytest.mark.skipif(
    not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"),
    reason = "torch < 2.8 cannot tell a non-reentrant checkpoint",
)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_BLOCK_CUDAGRAPHS"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())


def _tagged_compile(seen):
    def compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def inner(*args, **kw):
            seen.append((tag, kw.get("attention_mask", "absent")))
            return fn(*args, **kw)

        return inner

    return compile


@pytest.mark.parametrize("why", ["kept", "replayed", "dense", "kill switch"])
def test_routing_op_is_left_out_only_where_nothing_replays(monkeypatch, why):
    zoo = types.SimpleNamespace(
        MOE_ROUTING_OP_UNUSED = [False], moe_routing_op_unused = lambda: why != "replayed"
    )
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo)
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: why != "dense")
    monkeypatch.setattr(bc, "_MOE_ONE_GRAPH", why != "kill switch")
    with pytest.raises(ValueError), bc._moe_routing_op_left_out(torch.nn.Linear(1, 1)):
        assert zoo.MOE_ROUTING_OP_UNUSED == [why == "kept"]
        raise ValueError
    assert zoo.MOE_ROUTING_OP_UNUSED == [False]


def test_payback_counts_the_extra_graph_of_replayed_moe_blocks(monkeypatch):
    layer = torch.nn.Linear(1, 1).train()
    monkeypatch.setattr(bc, "_moe_layer", lambda m: False)
    assert bc._graphs_per_block(layer) == 2
    monkeypatch.setattr(bc, "_moe_layer", lambda m: True)
    zoo = types.SimpleNamespace(moe_routing_op_unused = lambda: True)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", zoo)
    assert bc._graphs_per_block(layer) == 2
    layer.gradient_checkpointing = True
    assert bc._graphs_per_block(layer) == 3
    layer.gradient_checkpointing = False
    del zoo.moe_routing_op_unused  # older unsloth_zoo: the routing op is always traced
    assert bc._graphs_per_block(layer) == 3


@pytest.mark.parametrize(
    "mode, moe, want",
    [
        # forward graphed, recompute plain (the first call also runs one plain trial)
        ("auto", True, ["plain", "graphs", "plain"]),
        ("auto", False, ["plain", "plain", "plain"]),
        ("0", True, ["plain", "plain", "plain"]),
        ("1", False, ["plain", "graphs", "plain"]),
    ],
)
def test_nonreentrant_forward_takes_graphs_and_the_recompute_stays_plain(
    monkeypatch, mode, moe, want
):
    if not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"):
        pytest.skip("torch < 2.8 cannot read the saved tensor hooks stack")
    from torch.utils.checkpoint import checkpoint

    seen, clones = [], []
    monkeypatch.setattr(torch, "compile", _tagged_compile(seen))
    monkeypatch.setattr(bc, "_NONREENTRANT_GRAPHS", mode)
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: moe)
    monkeypatch.setattr(bc, "_moe_graphs_static_reason", lambda layer: None)
    clone = bc._clone_grad
    monkeypatch.setattr(
        bc, "_clone_grad", lambda x, clone = True, _c = clone: clones.append(clone) or _c(x, clone)
    )

    class CkptDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states).tanh()

    bc._wrap(CkptDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    layers = [CkptDecoderLayer().train() for _ in range(2)]
    leaf = torch.randn(2, 16, 8, requires_grad = True)
    for step in range(2):
        seen.clear()
        h = leaf * 1.0
        for layer in layers:
            h = checkpoint(layer, h, use_reentrant = False)
        h.sum().backward()
        tags = [tag for tag, _ in seen]
        if step == 0:
            assert tags == (want[:2] * 2 + want[2:] * 2)
        else:
            assert tags == want[1:2] * 2 + want[2:] * 2
    # The input gradient leaves the pool: the previous layer recomputes before reading it.
    assert all(clones) and len(clones) == (4 if "graphs" in want else 0)
    grad = leaf.grad.clone()
    leaf.grad = None
    h = leaf * 1.0
    for layer in layers:
        h = layer.proj(h).tanh()
    h.sum().backward()
    torch.testing.assert_close(grad, 2 * leaf.grad)


class _Model(torch.nn.Module):
    class config:
        pad_token_id = 7
        output_router_logits = True


def _batch():
    lengths = (60, 40)
    ids = torch.randint(10, 50, (1, 100))
    return {
        "input_ids": ids,
        "labels": ids.clone(),
        "position_ids": torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0),
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
    }


@pytest.mark.parametrize("why", ["on", "no hooks", "kill switch", "mask off", "context parallel"])
def test_aux_loss_rows_are_bucketed_only_when_the_loss_skips_the_pad_document(monkeypatch, why):
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", True)
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: True)
    monkeypatch.setattr(bc, "_MOE_AUX_BUCKETS", why != "kill switch")
    monkeypatch.setitem(sys.modules, "unsloth.models.moe_router_aux", router_aux)
    monkeypatch.setenv("UNSLOTH_MOE_AUX_PACKED_MASK", "0" if why == "mask off" else "1")
    monkeypatch.setattr(router_aux, "_cp_active", lambda: why == "context parallel")

    class _Wrapped(torch.nn.Module):
        pass

    bc._WRAPPED_CLASSES.add(_Wrapped)
    model = _Model().train()
    if why != "no hooks":
        model.__dict__["_unsloth_packed_rows_hook"] = True
    out = bc.bucket_training_inputs(model, _batch())
    if why == "on":
        assert out["input_ids"].shape == (1, 112)
        assert out[router_aux.ROUTER_REAL_KEY] == 100
        assert out["packed_seq_lengths"].tolist() == [60, 40, 12]
    else:
        assert out["input_ids"].shape == (1, 100) and router_aux.ROUTER_REAL_KEY not in out


def test_the_real_token_count_reaches_the_loss_and_never_the_model():
    rows = {}
    kwargs = {
        "input_ids": torch.zeros(1, 112, dtype = torch.long),
        "packed_seq_lengths": torch.tensor([60, 40, 12]),
        "output_router_logits": True,
        router_aux.ROUTER_REAL_KEY: 100,
    }
    owner = torch.nn.Module()
    router_aux._enter_packed_scope(owner, owner, (), kwargs)
    try:
        assert router_aux.ROUTER_REAL_KEY not in kwargs
        rows["value"] = router_aux._PACKED_ROWS.value
    finally:
        router_aux._exit_packed_scope()
    assert rows["value"] == (100, 112)


@pytest.mark.parametrize(
    "experts, env, want", [(True, None, True), (False, None, False), (True, "0", False)]
)
def test_moe_sdpa_blocks_take_the_static_packed_layout(monkeypatch, experts, env, want):
    from unsloth.utils import hf_packed_attention as hpa

    monkeypatch.delenv("UNSLOTH_HF_PACKED_STATIC", raising = False)
    monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_PACKED", raising = False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS_MOE_PACKED", env)
    layer, attention = torch.nn.Module(), torch.nn.Module()
    layer.self_attn, layer.mlp = attention, torch.nn.Module()
    if experts:
        layer.mlp.experts = torch.nn.Module()
    moe = hpa._moe_block_static(layer, attention)
    assert moe is experts
    assert hpa._static_enabled("sdpa", moe) is want
    if experts:
        # A dense block follows the MoE blocks of its model.
        dense, dense_attention = torch.nn.Module(), torch.nn.Module()
        monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
        assert not hpa._moe_block_static(dense, torch.nn.Module())
        bc._set_block_peers([dense, layer])
        assert hpa._moe_block_static(dense, dense_attention)
    monkeypatch.setenv("UNSLOTH_HF_PACKED_STATIC", "0")
    assert not hpa._static_enabled("sdpa", moe)


@pytest.mark.skipif(
    not getattr(bc, "_ISOLATE_RECOMPILES", False), reason = "block CUDA graphs need torch 2.13"
)
def test_only_parameters_are_static_inputs_of_a_backward_after_a_plain_recompute(
    monkeypatch, tmp_path
):
    # Recomputed activations move each step: a replay would record again.
    import torch._inductor.compile_fx as compile_fx

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up, self.down = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)

        def forward(self, hidden_states, cos):
            return hidden_states + self.down(torch.sigmoid(self.up(hidden_states)) * cos)

    static = []
    real = compile_fx.compile_fx_inner

    def spy(gm, example_inputs, **kwargs):
        inputs = [n for n in gm.graph.nodes if n.op == "placeholder"]
        picked = [inputs[i].meta["val"].shape for i in kwargs["static_input_idxs"]]
        static.append((kwargs.get("is_backward", False), len(inputs), picked))
        return real(gm, example_inputs, **kwargs)

    block = Block()
    x = torch.randn(3, 8, requires_grad = True)
    cos = torch.randn(3, 8)
    want = torch.autograd.grad(block(x, cos).square().sum(), x)[0]

    def compiled_grad(recomputed):
        fn = torch.compile(block, backend = bc._block_backend({}, recomputed = recomputed))
        return torch.autograd.grad(fn(x, cos).square().sum(), x)[0]

    # An ordinary region fills the disk cache first: its backward must not be loaded below.
    torch.testing.assert_close(compiled_grad(False), want)
    torch._dynamo.reset()
    monkeypatch.setattr(compile_fx, "compile_fx_inner", spy)
    torch.testing.assert_close(compiled_grad(True), want)
    (_, _, forward), (is_backward, inputs, backward) = static
    assert len(forward) == 4 and is_backward
    assert 0 < len(backward) < inputs - 1
    assert all(shape == (8, 8) for shape in backward)


@needs_hooks_stack
def test_checkpointed_calls_get_their_own_graphed_region(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    built = []
    monkeypatch.setattr(
        bc, "_block_backend", lambda options, recomputed = False: built.append(recomputed)
    )
    monkeypatch.setattr(torch, "compile", _tagged_compile([]))
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: True)
    monkeypatch.setattr(bc, "_graphs_unsafe_moe", lambda layer: False)
    monkeypatch.setattr(
        bc, "_graphed_call", lambda fn, device, *args, **kwargs: fn(*args, **kwargs)
    )
    monkeypatch.setattr(bc, "_graph_memory_ok", lambda device: True)

    class CkptDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    cls = CkptDecoderLayer
    bc._wrap(cls, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    layer = cls().train()
    for _ in range(2):
        x = torch.randn(2, 4, 8, requires_grad = True)
        checkpoint(layer, x, use_reentrant = False).sum().backward()
        layer(torch.randn(2, 4, 8, requires_grad = True)).sum().backward()
    assert built == [False, True]


def test_auto_mode_drops_graphs_that_are_recorded_again_each_step(monkeypatch):
    monkeypatch.setattr(bc, "_GRAPH_COSTS", {**bc._GRAPH_COSTS, "graphs": 500})
    monkeypatch.setattr(bc, "_graphs_per_block", lambda layer: 3)
    layers = [torch.nn.Linear(1, 1) for _ in range(4)]
    bc._CUDAGRAPH_STATE["plan"]["layers"].update(layers)
    shapes, again = set(), lambda: bc._recorded_again(layers[0], shapes)
    assert not again()
    shapes.add("a")
    assert not again()
    bc._GRAPH_COSTS["graphs"] += 24
    assert not again()
    shapes.add("b")  # a second batch shape needs its own graphs
    bc._GRAPH_COSTS["graphs"] += 24
    assert not again()
    bc._GRAPH_COSTS["graphs"] += 1
    assert again()
    bc._GRAPH_COSTS["graphs"] += 1
    monkeypatch.setattr(bc, "_RERECORD_LIMIT", 0.0)
    assert not again()


@pytest.mark.parametrize("moe", [True, False])
def test_only_moe_models_lose_graphs_to_the_capture_count(monkeypatch, moe):
    # A dense block with graph breaks records more graphs than _graphs_per_block says, once.
    seen = []
    monkeypatch.setattr(torch, "compile", _tagged_compile(seen))
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_recorded_again", lambda layer, shapes: True)
    monkeypatch.setattr(bc, "_graphed_call", lambda fn, device, *args, **kw: fn(*args, **kw))

    class CountDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    bc._wrap(CountDecoderLayer, dict(bc._COMPILE_OPTIONS))
    bc._CUDAGRAPH_STATE["auto"].update(phase = "on", moe = moe)
    CountDecoderLayer().train()(torch.randn(2, 4, 8, requires_grad = True))
    assert bc._CUDAGRAPH_STATE["off"] == ("recorded again" if moe else None)
    assert seen[-1][0] == ("plain" if moe else "graphs")
