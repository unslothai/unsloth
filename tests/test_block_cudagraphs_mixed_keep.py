# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import os
import sys
import types

import pytest
import torch

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_mixed_keep", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CUDAGRAPHS",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_release_graph_pool", lambda: None)


def _harness(
    monkeypatch,
    forced = False,
    n = 4,
):
    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
    # Launch-bound: auto would turn graphs on.
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), 3e-3, 1e-3))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 * 2**30, 80 * 2**30))

    class KeepDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.gradient_checkpointing = True

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    options = dict(bc._COMPILE_OPTIONS)
    if forced:
        monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
        options["triton.cudagraphs"] = True
    bc._wrap(KeepDecoderLayer, options)
    layers = torch.nn.ModuleList([KeepDecoderLayer() for _ in range(n)]).train()
    return layers, calls


def _keep(layer):
    layer.gradient_checkpointing = False
    layer.__dict__["_unsloth_skip_checkpoint"] = True


def _step(layers, calls):
    calls.clear()
    x = torch.randn(2, 16, 8, requires_grad = True)
    h = x
    for layer in layers:
        h = layer(h)
    h.sum().backward()
    return list(calls)


def _kinds(layers):
    return ["kept" if l.__dict__.get("_unsloth_skip_checkpoint") else "recompute" for l in layers]


@pytest.mark.parametrize("policy", ["kept", "recompute"])
def test_auto_graphs_only_one_kind_once_some_layers_keep_activations(monkeypatch, policy):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", policy)
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)
    _keep(layers[1])
    _keep(layers[3])
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert bc._CUDAGRAPH_STATE["off"] is None
    want = ["graphs" if k == policy else "plain" for k in _kinds(layers)]
    assert out == want


@pytest.mark.parametrize("policy", ["kept", "recompute"])
def test_forced_graphs_only_one_kind_once_the_keep_is_partial(monkeypatch, policy):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", policy)
    layers, calls = _harness(monkeypatch, forced = True)
    assert _step(layers, calls) == ["graphs"] * len(layers)
    _keep(layers[2])
    want = ["graphs" if k == policy else "plain" for k in _kinds(layers)]
    for _ in range(3):
        assert _step(layers, calls) == want
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_policy_off_keeps_auto_graphs_off_once_some_layers_keep_activations(monkeypatch):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "off")
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)
    _keep(layers[1])
    _keep(layers[3])
    for _ in range(8):
        assert set(_step(layers, calls)) == {"plain"}
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "off" and "keep activations" in auto["why"]


def test_policy_off_turns_forced_graphs_off_once_the_keep_is_partial(monkeypatch):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "off")
    layers, calls = _harness(monkeypatch, forced = True)
    assert _step(layers, calls) == ["graphs"] * len(layers)
    _keep(layers[2])
    _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["off"] == "mixed keep"
    assert set(_step(layers, calls)) == {"plain"}


def test_auto_still_turns_graphs_on_when_every_layer_keeps(monkeypatch):
    layers, calls = _harness(monkeypatch)
    _step(layers, calls)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert out == ["graphs"] * len(layers)


def test_auto_still_turns_graphs_on_when_every_layer_recomputes(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for _ in range(6):
        out = _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert out == ["graphs"] * len(layers)


def test_forced_graphs_stay_on_when_every_layer_keeps(monkeypatch):
    layers, calls = _harness(monkeypatch, forced = True)
    _step(layers, calls)
    for layer in layers:
        _keep(layer)
    for _ in range(3):
        assert _step(layers, calls) == ["graphs"] * len(layers)
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_eval_mode_layers_are_not_counted(monkeypatch):
    layers, calls = _harness(monkeypatch)
    _keep(layers[0])
    layers[1:].eval()
    assert not bc._checkpoint_keep_mixed(layers[0])
    assert not bc._checkpoint_keep_mixed(layers[1])
    layers.train()
    assert bc._checkpoint_keep_mixed(layers[1])


@pytest.mark.parametrize(
    "value, policy",
    [
        (None, "recompute"),
        ("kept", "kept"),
        ("recompute", "recompute"),
        ("off", "off"),
        ("bogus", "recompute"),
    ],
)
def test_policy_from_environment(monkeypatch, value, policy):
    try:
        if value is None:
            monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", value)
        assert _load()._MIXED_GRAPHS == policy
    finally:
        monkeypatch.delenv("UNSLOTH_BLOCK_CUDAGRAPHS_MIXED_KEEP", raising = False)


def _first_graph_step(layers, calls):
    for _ in range(10):
        out = _step(layers, calls)
        if "graphs" in out:
            return out
    raise AssertionError("graphs never turned on")


@pytest.mark.parametrize("forced", [True, False])
@pytest.mark.parametrize("policy", ["kept", "recompute"])
def test_keep_plan_applied_before_the_first_forward_routes_right_away(monkeypatch, forced, policy):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", policy)
    layers, calls = _harness(monkeypatch, forced = forced)
    bc._set_block_peers(list(layers))
    for i in (0, 1, 3):
        _keep(layers[i])
    want = ["graphs" if k == policy else "plain" for k in _kinds(layers)]
    assert _first_graph_step(layers, calls) == want
    assert _step(layers, calls) == want


def test_kept_layers_see_a_recomputed_peer_the_moe_guard_rejects(monkeypatch):
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "recompute")
    layers, calls = _harness(monkeypatch, forced = True)
    bc._set_block_peers(list(layers))
    for i in (0, 1, 3):
        _keep(layers[i])
    moe = layers[2]
    monkeypatch.setattr(bc, "_graphs_unsafe_moe", lambda layer, note = True: layer is moe)
    for _ in range(3):
        assert _step(layers, calls) == ["plain"] * len(layers)


def test_every_n_layers_skips_count_as_kept(monkeypatch):
    modeling_layers = pytest.importorskip("transformers.modeling_layers")
    spec = importlib.util.spec_from_file_location(
        "_ugc_kwargs_cg_mixed_keep",
        os.path.join(os.path.dirname(_DIR), "_gc_kwargs.py"),
    )
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)
    from functools import partial
    from torch.utils.checkpoint import checkpoint

    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(layer, *args, **kw):
            if not bc._IN_TRIAL[0] and torch._C._current_graph_task_id() == -1:
                calls.append(tag)
            return fn(layer, *args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_MIXED_GRAPHS", "recompute")
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")

    class EveryNDecoderLayer(modeling_layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = partial(checkpoint, use_reentrant = True)

        def forward(self, hidden_states, **kwargs):
            return hidden_states + self.proj(hidden_states).tanh()

    bc._wrap(EveryNDecoderLayer, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": True})
    layers = torch.nn.ModuleList([EveryNDecoderLayer() for _ in range(4)]).train()
    bc._set_block_peers(list(layers))
    assert gc._apply_every_n_layers(layers, 2) == [1, 3]
    assert [bc._gc_kind(l) for l in layers] == ["recompute", "kept", "recompute", "kept"]
    for _ in range(2):
        assert _step(layers, calls) == ["graphs", "plain", "graphs", "plain"]


def _pass(layers, calls, length):
    calls.clear()
    h = torch.randn(2, length, 8, requires_grad = True)
    for layer in layers:
        h = layer(h)
    h.sum().backward()
    return set(calls)


def _room(monkeypatch, tokens):
    room, planner = [tokens], types.ModuleType("unsloth.models._utils")
    planner.graph_pool_room = lambda layer: room[0]
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", planner)
    return room


@pytest.mark.parametrize("room", [None, float("inf")])
def test_with_room_for_the_longest_batch_every_length_is_recorded_in_every_layer(monkeypatch, room):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        _pass(layers, calls, 16)
    assert bc._CUDAGRAPH_STATE["auto"]["worth"] < 192
    _room(monkeypatch, room)
    for length in (96, 128, 16, 96):
        _pass(layers, calls, length)
        assert calls == ["graphs"] * len(layers)


def test_kept_layers_planned_without_the_pool_get_it_freed_when_a_batch_does_not_fit(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        _pass(layers, calls, 16)
    gib, plan = 1 << 30, bc._CUDAGRAPH_STATE["plan"]
    plan["saved_per_token"] = gib / 32
    plan["kept_layers"].update(layers)
    monkeypatch.setattr(bc, "_graph_memory_ok", lambda device, growth = 0: growth < 2 * gib)
    assert _pass(layers, calls, 48) == {"plain"} and bc._CUDAGRAPH_STATE["off"] == "memory"


def test_a_kept_batch_whose_replay_saves_nothing_stays_out_of_the_pool(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        _pass(layers, calls, 16)
    _room(monkeypatch, 1000)
    state = bc._CUDAGRAPH_STATE
    assert state["auto"]["worth"] == pytest.approx(1.5 * 32 * 3 / bc._auto_ratio(None))
    assert _pass(layers, calls, 48) == {"graphs"}
    shapes = set(state["shapes"])
    assert _pass(layers, calls, 96) == {"plain"}
    assert state["off"] is None and state["shapes"] == shapes
    assert _pass(layers, calls, 16) == {"graphs"}
    for layer in layers:
        layer.__dict__.pop("_unsloth_skip_checkpoint")
        layer.gradient_checkpointing = True
    assert _pass(layers, calls, 96) == {"graphs"}


def test_a_kept_batch_leaves_the_longest_one_its_memory(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        _pass(layers, calls, 16)
    room = _room(monkeypatch, 40)
    assert _pass(layers, calls, 16) == {"graphs"}
    assert _pass(layers, calls, 24) == {"plain"} and bc._CUDAGRAPH_STATE["off"] is None
    room[0] = 48
    assert _pass(layers, calls, 24) == {"graphs"}


def test_out_of_memory_frees_the_pool_although_a_backward_is_missing(monkeypatch):
    state = bc._CUDAGRAPH_STATE
    assert not bc.drop_graphs_after_oom()
    manager = types.SimpleNamespace(running_forwards_with_pending_backwards = True)
    state["managers"][0] = manager
    seen = []
    monkeypatch.setattr(
        bc,
        "_release_graph_pool",
        lambda: seen.append(manager.running_forwards_with_pending_backwards)
        or state.__setitem__("release", "done"),
    )
    assert bc.drop_graphs_after_oom() and seen == [False] and state["off"] == "memory"
    assert not bc.drop_graphs_after_oom()


def test_idle_memory_leaves_out_the_pool(monkeypatch):
    gib, state = 1 << 30, bc._CUDAGRAPH_STATE
    state["managers"][0] = types.SimpleNamespace(cuda_graphs_thread_pool = (0, 7))
    segments = [
        dict(device = 0, segment_pool_id = (0, 7), total_size = 5 * gib),
        dict(device = 0, segment_pool_id = (0, 0), total_size = 4 * gib),
        dict(device = 1, segment_pool_id = (0, 7), total_size = gib),
    ]
    moved, reads = dict(allocated = 3 * gib, freed = 0), []
    cuda = dict(
        is_available = lambda: True,
        current_device = lambda: 0,
        memory_snapshot = lambda: reads.append(1) or segments,
        memory_stats_as_nested_dict = lambda card: {
            "segment": {"all": dict(allocated = 1, freed = 0)},  # expandable segments grow in place
            "reserved_bytes": {"all": dict(moved)},
        },
        mem_get_info = lambda device = None: (gib, 12 * gib),
        memory_reserved = lambda device = None: 9 * gib,
        memory_allocated = lambda device = None: 7 * gib // 2,
    )
    for name, value in cuda.items():
        monkeypatch.setattr(torch.cuda, name, value)
    assert [bc.graph_pool_bytes(d) for d in (None, 0, torch.device("cuda", 1))] == [
        5 * gib,
        5 * gib,
        gib,
    ]
    assert not bc._graph_memory_ok(torch.device("cuda", 0))
    path = os.path.join(os.path.dirname(_DIR), "_graph_pool.py")
    spec = importlib.util.spec_from_file_location("_graph_pool_alone", path)
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)

    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    assert pool.idle_reserved_bytes(0, 9 * gib, 7 * gib // 2) == gib // 2
    segments[0]["total_size"] = 0
    assert bc.graph_pool_bytes(0) == 5 * gib
    bc._GRAPH_COSTS["graphs"] += 1
    assert bc.graph_pool_bytes(0) == 5 * gib and len(reads) == 1  # no memory came or went
    bc._GRAPH_COSTS["graphs"] += 1
    moved["freed"] += 5 * gib
    assert bc.graph_pool_bytes(0) == 0 == bc.graph_driver_bytes(0) and len(reads) == 2
    state["outside"] = {0: gib // 2, 1: gib // 2}
    segments[0]["total_size"] = 5 * gib
    moved["allocated"] += 5 * gib
    bc._GRAPH_COSTS["graphs"] += 1
    assert (bc.graph_pool_bytes(0), bc.graph_driver_bytes(0)) == (5 * gib, 3 * gib // 2)


def test_a_batch_that_finds_no_room_in_the_pool_runs_plain_and_the_graphs_stay(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        layer.gradient_checkpointing = True
    for _ in range(6):
        _pass(layers, calls, 16)
    gib, state, plan = 1 << 30, bc._CUDAGRAPH_STATE, bc._CUDAGRAPH_STATE["plan"]
    assert state["shapes"]
    monkeypatch.setattr(bc, "_shape_cap", lambda shape: 9)
    plan["saved_per_token"] = gib / 32
    plan["kept_layers"].update(layers)
    asked, free = [], [5 * gib]
    monkeypatch.setattr(
        bc,
        "_graph_memory_ok",
        lambda device, growth = 0: asked.append(growth) or growth < free[0],
    )
    monkeypatch.setattr(bc, "graph_pool_bytes", lambda device = None: gib)
    assert _pass(layers, calls, 32) == {"graphs"}
    assert asked[1] == pytest.approx(1.25 * 2 * gib - gib, rel = 0.01)
    for layer in layers:
        _keep(layer)
    room = _room(monkeypatch, 1000)
    assert _pass(layers, calls, 48) == {"plain"} and state["off"] is None
    seen = len(asked)
    assert _pass(layers, calls, 48) == {"plain"} and len(asked) == seen
    assert _pass(layers, calls, 16) == {"graphs"}
    free[0] = 0
    assert _pass(layers, calls, 56) == {"plain"} and state["off"] is None
    assert _pass(layers, calls, 16) == {"graphs"}
    room[0] = None
    assert _pass(layers, calls, 60) == {"plain"} and state["off"] == "memory"


def test_a_batch_no_longer_than_a_recorded_one_needs_no_room(monkeypatch):
    layers, calls = _harness(monkeypatch)
    for layer in layers:
        _keep(layer)
    for _ in range(6):
        _pass(layers, calls, 16)
    state = bc._CUDAGRAPH_STATE
    assert state["kept_tokens"] == 32
    assert bc.kept_layers_replay(32, 10) and not bc.kept_layers_replay(33, 10)
