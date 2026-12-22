# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Auto block CUDA graphs go on only when the run is long enough to win the recording time back, and a capture looks
up its tensors by data pointer. Compile, timing and memory are stubbed: runs on CPU."""

import importlib.util
import os
import sys
import types

import pytest
import torch

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_block_compile.py",
)
_SPEC = importlib.util.spec_from_file_location("_ublock_compile_cg_payback", _PATH)
bc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bc
_SPEC.loader.exec_module(bc)


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BLOCK_COMPILE", raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    # raising = False: on a tree without the verdict the tests fail on what auto mode does, not on a missing name.
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 1.5, raising = False)
    monkeypatch.setattr(bc, "_TRAINER", [None], raising = False)
    costs = {"compile": 0.0, "started": None, "graphs": 0, "seconds": 0.0}
    monkeypatch.setattr(bc, "_GRAPH_COSTS", costs, raising = False)


def _blocks(
    monkeypatch,
    n = 2,
    host = 2e-3,
    gpu = 1e-3,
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
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), host, gpu))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 << 30, 80 << 30))

    class PaybackDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    bc._wrap(PaybackDecoderLayer, dict(bc._COMPILE_OPTIONS))
    return torch.nn.ModuleList([PaybackDecoderLayer() for _ in range(n)]).train(), calls


def _step(
    layers,
    calls,
    length = 128,
    checkpoint = False,
):
    calls.clear()
    h = torch.randn(2, length, 8, requires_grad = True)
    for layer in layers:
        if checkpoint:
            h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = True)
        else:
            h = layer(h)
    h.sum().backward()
    return set(calls)


def _trainer(
    monkeypatch,
    steps,
    ga = 1,
):
    trainer = types.SimpleNamespace(
        state = types.SimpleNamespace(max_steps = steps, global_step = 0),
        args = types.SimpleNamespace(gradient_accumulation_steps = ga),
    )
    monkeypatch.setattr(bc, "_TRAINER", [lambda: trainer], raising = False)
    return trainer


@pytest.mark.parametrize("checkpoint", [False, True])
def test_long_run_records_and_short_run_stays_plain(monkeypatch, checkpoint):
    # 2 blocks x 2 graphs x 12 ms = 0.05 s to record; a pass saves 2 x 1.2 ms: pays past ~22 passes.
    for steps, expected in ((400, "on"), (15, "off")):
        monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
        trainer = _trainer(monkeypatch, steps)
        layers, calls = _blocks(monkeypatch)
        for _ in range(8):
            out = _step(layers, calls, checkpoint = checkpoint)
            trainer.state.global_step += 1
        auto = bc._CUDAGRAPH_STATE["auto"]
        assert auto["phase"] == expected, auto
        assert out == ({"graphs"} if expected == "on" else {"plain"})
    assert auto["why"] == bc._SHORT_RUN_WHY
    assert not bc.graph_buckets_wanted()  # no more padding either


def test_compile_time_counts_against_a_short_run(monkeypatch):
    _trainer(monkeypatch, 400)
    bc._GRAPH_COSTS["compile"] = 5.0
    layers, calls = _blocks(monkeypatch)
    for _ in range(5):
        _step(layers, calls)
    assert bc._CUDAGRAPH_STATE["auto"]["why"] == bc._SHORT_RUN_WHY


def test_every_shape_is_recorded_once_graphs_are_on(monkeypatch):
    # A shape left without graphs would need plain memory next to the graph pool.
    trainer = _trainer(monkeypatch, 600)
    layers, calls = _blocks(monkeypatch)
    for i in range(80):
        out = _step(layers, calls, 192 if i in (50, 70) else 128)
        if i >= 40:
            assert out == {"graphs"}
        trainer.state.global_step += 1
    assert bc._CUDAGRAPH_STATE["off"] is None


def test_shapes_seen_once_count_as_cost(monkeypatch):
    plan, auto = bc._CUDAGRAPH_STATE["plan"], bc._CUDAGRAPH_STATE["auto"]
    auto["saving"] = 1e-3
    # 240 passes left: the common shape gains about 0.4 s, each shape costs 1.5 x 0.048 s.
    plan.update(blocks = 2, seen = 20, uses = {(2, 128, 8): 18, (2, 192, 8): 1, (2, 160, 8): 1})
    assert bc._run_pays_for_graphs()
    plan["uses"].update({(2, 224 + 32 * i, 8): 1 for i in range(6)})
    assert not bc._run_pays_for_graphs()


def test_payback_zero_records_every_shape(monkeypatch):
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 0.0)
    _trainer(monkeypatch, 5)
    layers, calls = _blocks(monkeypatch)
    for _ in range(6):
        out = _step(layers, calls)
    assert out == {"graphs"}


def test_measured_capture_time_replaces_the_prior(monkeypatch):
    plan = bc._CUDAGRAPH_STATE["plan"]
    plan.update(blocks = 2, seen = 10, uses = {(2, 128, 8): 10})
    bc._CUDAGRAPH_STATE["auto"]["saving"] = 1e-3
    prior = bc._GRAPH_SECONDS[bc._FAST_RECORD]
    assert bc._shape_gain((2, 128, 8)) == pytest.approx((238 * 2e-3, 4 * prior))
    bc._GRAPH_COSTS.update(graphs = 10, seconds = 0.5)
    assert bc._shape_gain((2, 128, 8))[1] == pytest.approx(4 * 0.05)
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    assert bc._shape_gain((2, 128, 8))[1] == pytest.approx(
        4 * 0.05
    )  # one shape: ranks record together
    plan["uses"][(2, 192, 8)] = 1
    assert bc._shape_gain((2, 128, 8))[1] == pytest.approx(2 * 4 * 0.05)
    assert bc._shape_gain((2, 192, 8))[0] == 0  # seen once: may never come back


def test_compile_seconds_come_from_dynamo_callbacks(monkeypatch):
    from torch._dynamo.callback import CallbackTrigger, callback_handler

    clock = [0.0]
    monkeypatch.setattr(bc.time, "perf_counter", lambda: clock[0])
    bc._watch_compile_time()
    for trigger, seconds in (
        (CallbackTrigger.DYNAMO, 2.0),
        (CallbackTrigger.CUDAGRAPH_RECORDING, 9.0),
    ):
        with callback_handler.install_callbacks(trigger, "0"):
            clock[0] += seconds
    assert bc._GRAPH_COSTS["compile"] == 2.0


def test_path_lookups_match_torch():
    trees = pytest.importorskip("torch._inductor.cudagraph_trees")
    node_type, wrapper = trees.CUDAGraphNode, trees.StorageWeakRefWrapper
    assert bc._same_path_lookups(node_type, wrapper)
    # Outputs added to the node while it is recorded are found too.
    a, b = torch.empty(8), torch.empty(8)
    node = object.__new__(node_type)
    node.path_weakrefs = [[wrapper(a)], []]
    assert bc._live_recorded_alias(node, b) is None and not bc._is_recorded_tensor(node, b)
    node.path_weakrefs[-1].append(wrapper(b))
    assert bc._live_recorded_alias(node, b) == (1, 0) and bc._is_recorded_tensor(node, b)
    # An output that died after the first lookup.
    assert bc._live_recorded_alias(node, a) == (0, 0)
    probe = types.SimpleNamespace(
        untyped_storage = lambda p = a.data_ptr(): types.SimpleNamespace(data_ptr = lambda: p)
    )
    del a
    assert bc._live_recorded_alias(node, probe) is None and bc._is_recorded_tensor(node, probe)
    # Another node starts from its own path.
    other = object.__new__(node_type)
    other.path_weakrefs = [[], []]
    assert not bc._is_recorded_tensor(other, b)


@pytest.mark.parametrize(
    "fast, same, swapped", [(True, True, True), (True, False, False), (False, True, False)]
)
def test_path_lookups_install_only_when_they_agree(monkeypatch, fast, same, swapped):
    trees = pytest.importorskip("torch._inductor.cudagraph_trees")
    node_type = trees.CUDAGraphNode
    for name in ("_is_cuda_graph_recorded_tensor", "_is_alias_of_live_recorded_tensor"):
        monkeypatch.setattr(node_type, name, lambda self, t: None)
    before = node_type._is_cuda_graph_recorded_tensor
    monkeypatch.setattr(bc, "_FAST_RECORD", fast)
    monkeypatch.setattr(bc, "_same_path_lookups", lambda *args: same)
    bc._install_fast_path_lookups()
    assert (node_type._is_cuda_graph_recorded_tensor is not before) is swapped


def test_verdict_waits_for_several_shapes_to_repeat(monkeypatch):
    trainer = _trainer(monkeypatch, 2000)
    bc._GRAPH_COSTS["compile"] = 2.0
    layers, calls = _blocks(monkeypatch)
    phases = []
    for i in range(40):
        _step(layers, calls, (128, 160, 192, 224)[i % 4])
        phases.append(bc._CUDAGRAPH_STATE["auto"]["phase"])
        trainer.state.global_step += 1
    assert phases[3] == "probe" and phases[-1] == "on"


def test_several_shapes_in_a_short_run_stay_plain(monkeypatch):
    trainer = _trainer(monkeypatch, 60)
    layers, calls = _blocks(monkeypatch)
    for i in range(40):
        assert _step(layers, calls, (128, 160, 192, 224)[i % 4]) == {"plain"}
        trainer.state.global_step += 1
    assert bc._CUDAGRAPH_STATE["auto"]["why"] == bc._SHORT_RUN_WHY
