# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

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
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_CUDAGRAPHS",
    ):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    # raising = False: without the verdict, tests fail on behaviour, not on a missing name.
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 1.3, raising = False)
    monkeypatch.setattr(bc, "_TRAINER", [None], raising = False)
    costs = {"compile": 0.0, "earlier": 0.0, "started": None, "graphs": 0, "seconds": 0.0}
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
    # 2 blocks x 2 graphs x 12 ms to record; a pass saves 2 x 1.2 ms: pays past ~22 passes.
    for steps, expected in ((400, "on"), (15, "off")):
        monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
        trainer = _trainer(monkeypatch, steps)
        layers, calls = _blocks(monkeypatch)
        for _ in range(12):
            out = _step(layers, calls, checkpoint = checkpoint)
            trainer.state.global_step += 1
        auto = bc._CUDAGRAPH_STATE["auto"]
        assert auto["phase"] == expected, auto
        assert out == ({"graphs"} if expected == "on" else {"plain"})
    assert auto["why"] == bc._SHORT_RUN_WHY
    assert not bc.graph_buckets_wanted()


def test_compile_time_counts_against_a_short_run(monkeypatch):
    trainer = _trainer(monkeypatch, 400)
    bc._GRAPH_COSTS["compile"] = 5.0
    layers, calls = _blocks(monkeypatch)
    for _ in range(12):
        _step(layers, calls)
        trainer.state.global_step += 1
    assert bc._CUDAGRAPH_STATE["auto"]["why"] == bc._SHORT_RUN_WHY


def test_a_warm_compile_cache_does_not_hide_the_cost_of_another_region(monkeypatch):
    # 2 blocks save 2.4 ms a pass: 1.9 s over 800, less than the 2000 launches of 2 ms a new region takes.
    for steps, expected in ((800, "off"), (4000, "on")):
        monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
        trainer = _trainer(monkeypatch, steps)
        bc._GRAPH_COSTS["compile"] = 0.5
        layers, calls = _blocks(monkeypatch)
        for _ in range(12):
            _step(layers, calls)
            trainer.state.global_step += 1
        assert bc._CUDAGRAPH_STATE["auto"]["phase"] == expected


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


def _plan(
    monkeypatch,
    uses,
    blocks,
    saving,
    passes_left,
    compile_s = 0.0,
    moe = False,
):
    layers = [torch.nn.Linear(1, 1) for _ in range(blocks)]
    plan = bc._CUDAGRAPH_STATE["plan"]
    plan["layers"].update(layers)
    plan.update(seen = sum(uses.values()), uses = dict(uses))
    plan["first"] = {shape: (lambda: layers[0]) for shape in uses}
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: moe)
    monkeypatch.setattr(bc, "_forwards_left", lambda: passes_left)
    bc._GRAPH_COSTS["compile"] = compile_s
    bc._CUDAGRAPH_STATE["auto"].update(saving = saving, device = torch.device("cuda:0"))
    return plan, layers


def test_shapes_seen_once_count_as_cost(monkeypatch):
    # 240 passes left: the common shape gains about 0.4 s, each shape costs 1.3 x 0.048 s.
    uses = {(2, 128, 8): 18, (2, 192, 8): 1, (2, 160, 8): 1}
    _plan(monkeypatch, uses, 2, 1e-3, 240)
    assert bc._run_pays_for_graphs()
    _plan(monkeypatch, {**uses, **{(2, 224 + 32 * i, 8): 1 for i in range(8)}}, 2, 1e-3, 240)
    assert not bc._run_pays_for_graphs()


_DENSE = dict(blocks = 28, saving = 1.4e-3, compile_s = 11.4)
_MOE = dict(blocks = 24, saving = 1.2 * 5.1e-3, compile_s = 40.7, moe = True)


@pytest.mark.parametrize(
    "uses, run",
    [
        ([7, 6, 5, 4, 3, 3, 2, 1, 1], _DENSE),
        ([121, 56, 37, 17, 8], _MOE),
        ([36, 32, 29, 26, 25, 17, 17, 13, 13, 11, 9, 8, 4], _MOE),
    ],
)
@pytest.mark.parametrize("steps, on", [(60, False), (400, True)])
def test_one_rule_decides_dense_and_moe_runs_as_measured(monkeypatch, uses, run, steps, on):
    shapes = {(1, 64 * (i + 1), 1024, 5): n for i, n in enumerate(uses)}
    _plan(monkeypatch, shapes, passes_left = 4 * (steps - 3), **run)
    assert bc._run_pays_for_graphs() is on


def test_only_the_recording_cost_carries_the_margin(monkeypatch):
    # The payback margin is on recording cost only, not on compiling.
    uses = {(2, 64 * (i + 1), 1024): n for i, n in enumerate([7, 6, 4, 4, 3, 3, 2, 1, 1, 1])}
    run = dict(blocks = 28, saving = 1.221e-3, compile_s = 29.5)
    for steps, on in ((120, False), (270, True)):
        _plan(monkeypatch, uses, passes_left = 4 * steps - 32, **run)
        assert bc._run_pays_for_graphs() is on


@pytest.mark.parametrize("moe", [False, True])
def test_graphs_need_room_for_the_pool_and_the_margin(monkeypatch, moe):
    gb = 2**30
    small, large = (1, 512, 1024, 5), (1, 1024, 1024, 5)
    plan, layers = _plan(monkeypatch, {small: 9, large: 9}, 24, 1.0, 10000, moe = moe)
    plan["saved_per_token"] = 60_000
    plan["kept_layers"].update(layers)
    pool = bc._graph_pool_bytes({small, large})
    assert pool == bc._graph_pool_bytes({large}) == 2 * bc._graph_pool_bytes({small})
    assert 1.2 * gb < pool < 2.2 * gb
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 0)
    auto = bc._CUDAGRAPH_STATE["auto"]
    for free, phase in (
        (3, "off"),
        (8, "probe"),
    ):  # the margin is 2.4 GiB: 3 GiB cover it only without the pool
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free * gb, 24 * gb))
        auto.update(phase = "probe", why = None, decision = None, detail = "")
        bc._auto_settle(auto)
        assert auto["phase"] == phase
        assert auto["decision"] == (None if phase == "off" else "on")
    plan["kept_layers"].clear()  # every layer checkpointed: one layer's saved tensors at a time
    assert bc._graph_pool_bytes({large}) < pool / 5


def test_saved_bytes_are_measured_on_plain_grad_calls_only(monkeypatch):
    allocated = [0]
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated[0])
    plan, layer = bc._CUDAGRAPH_STATE["plan"], torch.nn.Linear(1, 1)
    x = types.SimpleNamespace(
        is_cuda = True, device = torch.device("cuda:0"), shape = (2, 8, 4), dim = lambda: 3
    )

    def call():
        allocated[0] += 1600

    with torch.no_grad():
        bc._measure_saved(layer, x, call)
    assert plan["saved_per_token"] == 0
    bc._measure_saved(layer, x, call)
    assert plan["saved_per_token"] == 100 and layer in plan["kept_layers"]


def test_the_allocator_is_read_once_per_block(monkeypatch):
    reads = []
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: reads.append(1) or 0)
    layers = [torch.nn.Linear(1, 1) for _ in range(4)]

    def row(tokens):
        return types.SimpleNamespace(
            is_cuda = True,
            device = torch.device("cuda:0"),
            shape = (1, tokens, 4),
            dim = lambda: 3,
        )

    ran = []
    for tokens in (300, 300, 500, 200, 200):
        for layer in layers:
            bc._measure_saved(layer, row(tokens), lambda: ran.append(1))
    # Every block once, and the first block again for the shorter row: two reads each.
    assert len(ran) == 20 and len(reads) == 2 * (4 + 1)
    assert set(bc._CUDAGRAPH_STATE["plan"]["kept_layers"]) == set(layers)


def test_blocks_are_counted_as_layers_when_a_shape_starts_at_the_last_layer():
    layers = [torch.nn.Linear(1, 1) for _ in range(4)]
    # Kept layers are planned from the end: at first only the last layer runs outside a checkpoint.
    bc._note_shape_use(layers[-1], "a")
    for shape in ("b", "a", "a", "b"):
        for layer in layers:
            bc._note_shape_use(layer, shape)
    assert len(bc._CUDAGRAPH_STATE["plan"]["layers"]) == 4


def test_payback_zero_records_every_shape(monkeypatch):
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 0.0)
    trainer = _trainer(monkeypatch, 5)
    layers, calls = _blocks(monkeypatch)
    for _ in range(12):
        out = _step(layers, calls)
        trainer.state.global_step += 1
    assert out == {"graphs"}


def test_a_freed_block_does_not_break_the_estimate(monkeypatch):
    shape = (2, 128, 8)
    plan, _ = _plan(monkeypatch, {shape: 10}, 2, 1e-3, 240, moe = True)
    plan["first"][shape] = lambda: None
    assert bc._shape_gain(shape)[1] == pytest.approx(4 * bc._GRAPH_SECONDS[bc._FAST_RECORD])


def test_measured_capture_time_replaces_the_prior(monkeypatch):
    shape, other = (2, 128, 8), (2, 192, 8)
    _plan(monkeypatch, {shape: 10}, 2, 1e-3, 240)
    prior = bc._GRAPH_SECONDS[bc._FAST_RECORD]
    assert bc._shape_gain(shape) == pytest.approx((238 * 2e-3, 4 * prior))
    bc._GRAPH_COSTS.update(graphs = 10, seconds = 0.5)
    assert bc._shape_gain(shape)[1] == pytest.approx(4 * 0.05)
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    assert bc._shape_gain(shape)[1] == pytest.approx(4 * 0.05)  # one shape: ranks record together
    layers = _plan(monkeypatch, {shape: 10, other: 1}, 2, 1e-3, 240)[1]
    assert bc._shape_gain(shape)[1] == pytest.approx(2 * 4 * 0.05)
    assert bc._shape_gain(other)[0] == 0  # seen once: may never come back
    monkeypatch.setattr(bc, "_moe_layer", lambda layer: True)
    layers[0].gradient_checkpointing = True  # a recomputed MoE block takes three graphs
    assert bc._shape_gain(shape)[1] == pytest.approx(2 * 6 * 0.05)


def test_compile_seconds_come_from_dynamo_callbacks(monkeypatch):
    callback = pytest.importorskip("torch._dynamo.callback")
    if not hasattr(callback, "CallbackTrigger"):
        pytest.skip("this torch does not say what triggered a compile")
    CallbackTrigger, callback_handler = callback.CallbackTrigger, callback.callback_handler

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


@pytest.mark.skipif(
    not hasattr(torch._C, "_storage_Use_Count"), reason = "this torch has no storage use count"
)
def test_path_lookups_match_torch():
    trees = pytest.importorskip("torch._inductor.cudagraph_trees")
    node_type, wrapper = trees.CUDAGraphNode, trees.StorageWeakRefWrapper
    assert bc._same_path_lookups(node_type, wrapper)
    a, b = torch.empty(8), torch.empty(8)
    node = object.__new__(node_type)
    node.path_weakrefs = [[wrapper(a)], []]
    assert bc._live_recorded_alias(node, b) is None and not bc._is_recorded_tensor(node, b)
    node.path_weakrefs[-1].append(wrapper(b))
    assert bc._live_recorded_alias(node, b) == (1, 0) and bc._is_recorded_tensor(node, b)
    assert bc._live_recorded_alias(node, a) == (0, 0)
    probe = types.SimpleNamespace(
        untyped_storage = lambda p = a.data_ptr(): types.SimpleNamespace(data_ptr = lambda: p)
    )
    del a
    assert bc._live_recorded_alias(node, probe) is None and bc._is_recorded_tensor(node, probe)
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
    trainer = _trainer(monkeypatch, 3000)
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


def test_the_pool_holds_a_blocks_decoded_4bit_experts(monkeypatch):
    shape = (1, 512, 1024, 5)
    plan, layers = _plan(monkeypatch, {shape: 9}, 4, 1.0, 10000, moe = True)
    plan["saved_per_token"] = 60_000
    plain = bc._graph_pool_bytes({shape})
    monkeypatch.setattr(bc, "_moe_expert_kind", lambda layer: "nf4")
    for layer in layers:
        layer.weight._original_shape = (32, 5760, 2880)
    monkeypatch.setattr(bc, "_nf4_expert_stack", lambda t: hasattr(t, "_original_shape"))
    want = bc._POOL_MARGIN * 2 * 32 * 5760 * 2880
    assert bc._graph_pool_bytes({shape}) - plain == pytest.approx(want)


@pytest.mark.parametrize("moe, phase", [(True, "off"), (False, "probe")])
def test_moe_blocks_of_unknown_size_stay_without_graphs(monkeypatch, moe, phase):
    plan, layers = _plan(monkeypatch, {(1, 512, 1024, 5): 9}, 24, 1.0, 10000, moe = moe)
    monkeypatch.setattr(bc, "_graph_memory_ok", lambda device, growth = 0: True)
    auto = bc._CUDAGRAPH_STATE["auto"]
    auto["detail"] = ""
    bc._auto_settle(auto)
    assert auto["phase"] == phase


class _Trainer:
    data_collator = None

    def __init__(self, steps):
        self.state = types.SimpleNamespace(max_steps = steps, global_step = 0)
        self.args = types.SimpleNamespace(gradient_accumulation_steps = 1)


def _train(layers, calls, steps):
    trainer = _Trainer(steps)
    bc.install_bucket_collator(trainer)
    for _ in range(12):
        out = _step(layers, calls)
        trainer.state.global_step += 1
    return out


def test_a_short_run_does_not_keep_graphs_off_in_the_next_one(monkeypatch):
    layers, calls = _blocks(monkeypatch)
    assert _train(layers, calls, 15) == {"plain"}
    assert bc._CUDAGRAPH_STATE["auto"]["why"] == bc._SHORT_RUN_WHY
    assert _train(layers, calls, 400) == {"graphs"}


def test_other_refusals_stay_for_the_next_run(monkeypatch):
    layers, calls = _blocks(monkeypatch, host = 1e-3, gpu = 2e-3)
    for _ in range(2):
        assert _train(layers, calls, 400) == {"plain"}
        assert "GPU-bound" in bc._CUDAGRAPH_STATE["auto"]["why"]


def _run(
    layers,
    calls,
    lengths,
    steps = 400,
):
    trainer = _Trainer(steps)
    bc.install_bucket_collator(trainer)
    out = []
    for length in lengths:
        out.append(_step(layers, calls, length))
        trainer.state.global_step += 1
    return out


def _tree_manager():
    return types.SimpleNamespace(
        id_to_compile_id = {},
        running_forwards_with_pending_backwards = False,
        live_cudagraph_pool_storages_in_curr_execution = list,
    )


def _fake_pool(monkeypatch):
    """A graph tree that holds only our graphs; returns the number of resets."""
    from torch._inductor import cudagraph_trees as trees

    containers, resets = {0: types.SimpleNamespace(tree_manager = _tree_manager())}, []
    monkeypatch.setattr(trees, "get_obj", lambda local, name: containers)
    monkeypatch.setattr(trees, "reset_cudagraph_trees", lambda: resets.append(1))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return resets


def test_lengths_that_change_bind_one_run(monkeypatch):
    layers, calls = _blocks(monkeypatch)
    assert _run(layers, calls, [100, 90, 80, 70, 60, 50, 101, 91] * 2)[-1] == {"plain"}
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "off"
    assert _run(layers, calls, [128] * 12)[-1] == {"graphs"}


def test_a_launch_verdict_is_measured_again(monkeypatch):
    layers, calls = _blocks(monkeypatch, host = 1e-3, gpu = 2e-3)
    assert _run(layers, calls, [128] * 12)[-1] == {"plain"}
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), 2e-3, 1e-3))
    assert _run(layers, calls, [128] * 12)[-1] == {"graphs"}


@pytest.mark.parametrize("why", ["memory", "packed", "mixed keep", "shapes", "recorded again"])
def test_graphs_turned_off_for_good_come_back_in_the_next_run(monkeypatch, why):
    layers, calls = _blocks(monkeypatch)
    resets = _fake_pool(monkeypatch)
    assert _run(layers, calls, [128] * 12)[-1] == {"graphs"}
    bc._graphs_off(why, "off")
    assert _step(layers, calls) == {"plain"}
    assert resets == [1]
    built = []
    compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda *a, **k: built.append(1) or compile(*a, **k))
    seen = _run(layers, calls, [128] * 40)
    first = seen.index({"graphs"})
    # A run that paid for recordings in vain is followed by a longer look.
    assert first >= bc._SHORT_RUN_PASSES if why in ("shapes", "recorded again") else first < 12
    assert seen[-1] == {"graphs"}
    assert built, "the region of the released pool was called again"


@pytest.mark.parametrize("why", ["graph error", "graph compile"])
def test_a_failed_graph_stays_off(monkeypatch, why):
    layers, calls = _blocks(monkeypatch)
    _fake_pool(monkeypatch)
    _run(layers, calls, [128] * 12)
    bc._graphs_off(why, "off")
    assert _run(layers, calls, [128] * 12)[-1] == {"plain"}


@pytest.mark.parametrize(
    "blocks, first_step, later, verdict",
    [
        # Milliseconds (launch, GPU) per layer on an RTX 3080 Ti, 60 steps of 4 micro-batches.
        (36, (11.45, 2.53), (2.43, 2.53), "off"),  # Qwen3 4B Instruct
        (24, (12.41, 3.09), (12.41, 3.09), "on"),  # Qwen3.5 2B Vision
    ],
)
def test_launches_beside_the_compiler_do_not_turn_graphs_on(
    monkeypatch, blocks, first_step, later, verdict
):
    layers, calls = _blocks(monkeypatch, n = blocks)
    trainer = _Trainer(60)
    trainer.args.gradient_accumulation_steps = 4
    bc.install_bucket_collator(trainer)
    now = lambda: later if trainer.state.global_step else first_step
    monkeypatch.setattr(
        bc, "_auto_time", lambda call, device: (call(), now()[0] / 1e3, now()[1] / 1e3)
    )
    for _ in range(3):
        for _ in range(4):
            _step(layers, calls)
        trainer.state.global_step += 1
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == verdict


def _timed_run(
    monkeypatch,
    times,
    steps,
    compiles = lambda step: False,
    watch = 12,
    blocks = 36,
    ga = 4,
):
    """First step whose layers replay graphs (None: none of `watch`); times: (launch, GPU) ms of each timed call."""
    layers, calls = _blocks(monkeypatch, n = blocks)
    trainer, times = _Trainer(steps), iter(times)
    trainer.args.gradient_accumulation_steps = ga
    bc.install_bucket_collator(trainer)

    def timed(call, device):
        host, gpu = next(times)
        return call(), host / 1e3, gpu / 1e3

    monkeypatch.setattr(bc, "_auto_time", timed)
    for step in range(watch):
        for _ in range(ga):
            if compiles(step):
                bc._GRAPH_COSTS["compile"] += 1e-3
            if "graphs" in _step(layers, calls):
                return step
        trainer.state.global_step += 1
    return None


@pytest.mark.parametrize("until, on", [(6, 6), (99, None)])
def test_no_pass_that_compiles_is_timed(monkeypatch, until, on):
    timed = []

    def times():
        while True:
            timed.append(1)
            yield 11.45, 2.53

    # Every step has another row length, and the layers compile for it.
    at = _timed_run(monkeypatch, times(), 400, compiles = lambda step: step < until)
    assert at == on and len(timed) == (4 if on else 0)
    if on is None:
        auto = bc._CUDAGRAPH_STATE["auto"]
        assert auto["phase"] == "off" and "compiled" in auto["why"]


@pytest.mark.parametrize("slow", range(4))
def test_one_slow_sample_on_a_busy_host_does_not_decide(monkeypatch, slow):
    times = [(40.0 if i == slow else 2.43, 2.53) for i in range(4)]
    assert _timed_run(monkeypatch, times, 400) is None
    assert bc._CUDAGRAPH_STATE["auto"]["why"].startswith("GPU-bound")


@pytest.mark.parametrize("ga, steps, latest", [(4, 400, 1), (1, 400, 5), (64, 400, 0)])
def test_graphs_that_pay_come_a_few_steps_in(monkeypatch, ga, steps, latest):
    times = [(4.11, 1.26)] * 4  # Llama 3.2 3B on an RTX 3080 Ti
    at = _timed_run(monkeypatch, times, steps, blocks = 28, ga = ga)
    assert at is not None and at <= latest


def test_the_same_shape_twice_starts_with_graphs(monkeypatch):
    layers, calls = _blocks(monkeypatch)
    _run(layers, calls, [128] * 12)
    built = []
    monkeypatch.setattr(torch, "compile", lambda *a, **k: built.append(1))
    assert _run(layers, calls, [128] * 2) == [{"graphs"}] * 2
    assert not built


def test_each_run_may_have_its_own_length(monkeypatch):
    layers, calls = _blocks(monkeypatch)
    for length in (100, 101, 102, 103):
        assert _run(layers, calls, [length] * 12)[-1] == {"graphs"}, length
    assert bc._CUDAGRAPH_STATE["off"] is None


@pytest.mark.parametrize("isolate", [True, False])
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("next_run", ["graphs off", "next model"])
def test_no_compiled_block_outlives_its_pool(monkeypatch, next_run, checkpoint, isolate):
    """Real Dynamo: torch < 2.13 (isolate False) finds compiled code by an equal backend."""
    # Not monkeypatch.undo(): it would also give back the UNSLOTH_COMPILE_DISABLE that _clean removed.
    with pytest.MonkeyPatch.context() as stand_ins:
        layers, calls = _blocks(stand_ins, n = 4)
    if isolate and not bc._ISOLATE_RECOMPILES:
        pytest.skip("this torch has no isolate_recompiles")
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 0)
    monkeypatch.setattr(bc, "_ISOLATE_RECOMPILES", isolate)
    monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), 2e-3, 1e-3))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 << 30, 80 << 30))
    resets, stale = _fake_pool(monkeypatch), []

    def backend(self, gm, example_inputs, **kwargs):
        tag = "graphs" if self.config.get("triton.cudagraphs") else "plain"
        born = len(resets)

        def call(*args):
            calls.append(tag)
            if tag == "graphs" and born != len(resets):
                stale.append(born)
            return gm(*args)

        return call

    monkeypatch.setattr(torch._TorchCompileInductorWrapper, "__call__", backend)

    class RealDecoderLayer(type(layers[0])):
        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    # Every case shares this code object: drop what the case before compiled for it.
    torch._dynamo.eval_frame.remove_from_cache(RealDecoderLayer.forward)
    bc._wrap(RealDecoderLayer, dict(bc._COMPILE_OPTIONS))
    layers = torch.nn.ModuleList([RealDecoderLayer() for _ in range(4)]).train()
    name = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else None
    limit = name and getattr(torch._dynamo.config, name)
    try:
        for run in range(12):
            trainer = _Trainer(400)
            if next_run == "next model":
                layers = trainer.model = torch.nn.ModuleList(
                    [RealDecoderLayer() for _ in range(4)]
                ).train()
            bc.install_bucket_collator(trainer)
            if next_run == "next model":
                assert len(resets) == run
            for _ in range(8):
                _step(layers, calls, checkpoint = checkpoint)
                trainer.state.global_step += 1
            # Forward (and recompute) of every layer in the chain.
            assert calls == ["graphs"] * (4 + 4 * checkpoint), run
            if next_run == "graphs off":
                bc._graphs_off("memory", "off")
                bc._after_graphs_off(layers[0])
                assert len(resets) == run + 1
    finally:
        if name:
            setattr(torch._dynamo.config, name, limit)
    assert not stale


def test_lengths_of_many_runs_do_not_pile_up_in_the_pool(monkeypatch):
    layers, calls = _blocks(monkeypatch, n = 4)
    resets = _fake_pool(monkeypatch)
    for length in range(100, 112):
        assert _run(layers, calls, [length] * 12)[-1] == {"graphs"}, length
        assert calls == ["graphs"] * 4
        assert len(bc._CUDAGRAPH_STATE["shapes"]) <= bc._CUDAGRAPH_MAX_SHAPES + 1
    assert resets == [1] * 3


@pytest.mark.parametrize("mode", ["auto", "on"])
@pytest.mark.parametrize("first_model, free_gb", [("deleted", 60), ("held", 12), ("held", 60)])
def test_the_pool_of_another_model_makes_room(monkeypatch, first_model, free_gb, mode):
    """A notebook cell that runs again: the old trainer, or what compiled the blocks, still holds the first model."""
    if mode == "on":
        monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
        monkeypatch.setitem(bc._COMPILE_OPTIONS, "triton.cudagraphs", True)
    layers, calls = _blocks(monkeypatch)
    resets = _fake_pool(monkeypatch)
    monkeypatch.setattr(bc, "graph_pool_bytes", lambda device = None: 10 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 12 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 2 << 30)
    assert _run(layers, calls, [128] * 12)[-1] == {"graphs"}
    bc._CUDAGRAPH_STATE["managers"][0] = _tree_manager()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda card = None: (free_gb << 30, 80 << 30))
    trainer = _Trainer(400)
    trainer.model = layers
    bc.install_bucket_collator(trainer)
    _step(layers, calls)
    assert (
        calls == ["graphs"] * len(layers) and not resets
    )  # the same model replays what it recorded
    second = torch.nn.ModuleList([type(layers[0])() for _ in layers]).train()
    first = (trainer, layers) if first_model == "held" else None
    del layers, trainer
    trainer = _Trainer(400)
    trainer.model = second
    bc.install_bucket_collator(trainer)
    assert resets == ([] if first and free_gb == 60 else [1])
    assert bc._CUDAGRAPH_STATE["off"] is None
    for _ in range(12):
        _step(second, calls)
        trainer.state.global_step += 1
    assert calls == ["graphs"] * len(second)
    if first:
        _step(first[1], calls)
        assert calls == ["graphs"] * len(second)  # recorded anew where its pool was given up


def test_forced_graphs_keep_one_limit_for_the_process(monkeypatch):
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    monkeypatch.setitem(bc._COMPILE_OPTIONS, "triton.cudagraphs", True)
    layers, calls = _blocks(monkeypatch)
    seen = [_run(layers, calls, [length] * 2)[-1] for length in (100, 101, 102, 100)]
    assert seen == [{"graphs"}, {"graphs"}, {"plain"}, {"plain"}]
    assert bc._CUDAGRAPH_STATE["off"] == "shapes"


@pytest.mark.parametrize("session", [None, {"kind": "DDP"}])
def test_several_ranks_keep_their_verdict(monkeypatch, session):
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    state = bc._CUDAGRAPH_STATE
    state["auto"].update(ddp = session, phase = "off", why = "GPU-bound")
    bc.install_bucket_collator(_Trainer(400))
    assert (state["auto"]["phase"], state["run"]) == ("off", 0)
    state["off"] = "memory"
    bc.install_bucket_collator(_Trainer(400))
    assert (state["off"], state["auto"]["phase"], state["run"]) == ("memory", "off", 0)


def test_a_new_model_starts_with_its_own_plan(monkeypatch):
    layers, calls = _blocks(monkeypatch)
    _train(layers, calls, 15)
    bc._GRAPH_COSTS["compile"] = 100.0
    plan = bc._CUDAGRAPH_STATE["plan"]
    assert plan["seen"] and len(plan["layers"]) == 2
    monkeypatch.setattr(bc, "_enabled", lambda: True)
    monkeypatch.setattr(bc, "_torch_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 9))
    monkeypatch.setattr(bc, "_watch_hidden_states", lambda model: None)

    class NextDecoderLayer(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([NextDecoderLayer() for _ in range(2)])
    assert bc.patch_block_compile(model) == ["NextDecoderLayer"]
    plan = bc._CUDAGRAPH_STATE["plan"]
    assert not plan["seen"] and not plan["uses"] and not len(plan["layers"])
    assert bc._GRAPH_COSTS["compile"] == bc._GRAPH_COSTS["earlier"] == 0.0
    # The first model's compile seconds are an estimate, never a sum over models.
    for seconds in (10.0, 4.0, 0.0):
        bc._GRAPH_COSTS["compile"] = seconds
        bc.patch_block_compile(model)
        assert (bc._GRAPH_COSTS["compile"], bc._GRAPH_COSTS["earlier"]) == (0.0, 10.0)


def test_a_probe_restarted_for_a_process_group_forgets_the_first_one(monkeypatch):
    shape = (2, 128, 8)
    _plan(monkeypatch, {shape: 3}, 2, 1e-3, 10000)
    auto = bc._CUDAGRAPH_STATE["auto"]
    auto.update(detail = "one process", passes = 3, first = lambda: None)
    auto["host"].append(1.0)
    bc._auto_restart_probe(auto)
    assert "detail" not in auto and not auto["passes"] and not auto["host"]
    assert not bc._CUDAGRAPH_STATE["plan"]["uses"]


def test_forced_graphs_record_fast_too(monkeypatch):
    watched = []
    monkeypatch.setattr(bc, "_watch_graph_captures", lambda: watched.append(1))
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    for on in (False, True):
        cls = type(
            "ForcedDecoderLayer",
            (torch.nn.Linear,),
            {"forward": lambda self, hidden_states: hidden_states},
        )
        bc._wrap(cls, {**bc._COMPILE_OPTIONS, "triton.cudagraphs": on})
        assert bool(watched) is on


def _clocked_run(
    monkeypatch,
    lengths,
    seconds,
    launch = (2e-3, 1e-3),
    steps = 400,
    compile_s = 0.0,
    blocks = 28,
    layers = None,
):
    """What each training pass ran, and how many times the GPU was marked; seconds(tokens, graphs) is a pass's time."""
    if layers is None:
        layers = _blocks(monkeypatch, n = blocks, host = launch[0], gpu = launch[1])
    now, marks = [0.0], []
    monkeypatch.setattr(bc, "_gpu_mark", lambda device: marks.append(now[0]) or now[0])
    monkeypatch.setattr(bc, "_gpu_seconds", lambda start, end: end - start)
    trainer = _Trainer(steps)
    bc.install_bucket_collator(trainer)
    bc._GRAPH_COSTS["compile"] = compile_s
    out = []
    for length in lengths:
        out.append(_step(*layers, length))
        now[0] += seconds(2 * length, out[-1] == {"graphs"})
        bc.training_pass_ended()
        trainer.state.global_step += 1
    return out, marks, layers


@pytest.mark.parametrize(
    "with_graphs, stays", [(0.7, True), (0.94, True), (0.97, False), (1.1, False)]
)
@pytest.mark.parametrize("lengths", [[128] * 80, [128, 192, 256, 320] * 20])
def test_graphs_stay_only_if_the_steps_get_faster(monkeypatch, with_graphs, stays, lengths):
    resets = _fake_pool(monkeypatch)
    busy = iter([0.1 if i % 9 == 8 else 0.0 for i in range(80)])  # the host slows some passes down
    out, marks, layers = _clocked_run(
        monkeypatch,
        lengths,
        lambda tokens, graphs: (0.1 + tokens * 1e-6) * (with_graphs if graphs else 1) + next(busy),
        steps = 4000,
    )
    assert {"graphs"} in out
    assert out[-1] == ({"graphs"} if stays else {"plain"})
    assert bc._CUDAGRAPH_STATE["off"] == (None if stays else "no gain")
    assert resets == ([] if stays else [1])
    settled = len(marks)
    _step(*layers)
    bc.training_pass_ended()
    assert len(marks) == settled  # nothing is measured any more


@pytest.mark.parametrize(
    "kept, with_graphs, beside, stays",
    [
        (28, 0.7, 1.0, True),
        (28, 0.97, 1.0, False),
        (28, 0.7, 1.2, False),  # the pool costs the long batches more than the short ones gain
        (14, 0.7, 1.0, True),  # some layers recompute: they replay graphs in every batch
    ],
)
def test_batches_too_long_for_graphs_do_not_count_as_passes_with_them(
    monkeypatch, kept, with_graphs, beside, stays
):
    """The kept layers of a batch beyond the planned room run without graphs."""
    _fake_pool(monkeypatch)
    layers, calls = _blocks(monkeypatch, n = 28)
    for i, layer in enumerate(layers):
        layer._unsloth_skip_checkpoint = i < kept
        layer.gradient_checkpointing = i >= kept
    monkeypatch.setattr(bc, "_planned_room", lambda layer: 300)
    recorded = []

    def seconds(tokens, _):
        recorded.append("graphs" in calls)
        share = with_graphs if recorded[-1] else beside if any(recorded) else 1
        return (0.1 + tokens * 1e-6) * share

    lengths = [128, 384, 320, 448, 256] * 16
    _clocked_run(monkeypatch, lengths, seconds, steps = 4000, layers = (layers, calls))
    clock = bc._CUDAGRAPH_STATE["auto"]["clock"]
    assert clock["done"] and bc._CUDAGRAPH_STATE["off"] == (None if stays else "no gain")
    assert all(round(share, 6) == with_graphs for share in clock["graphs"])
    if kept < 28:
        assert not clock["more"]["beside"] and len(clock["graphs"]) == bc._GAIN_PASSES
        return
    assert sum(map(len, clock["more"]["beside"].values())) > len(clock["graphs"]) > 2
    for shape, more in clock["more"]["beside"].items():
        before = 0.1 + shape[0] * shape[1] * 1e-6
        assert all(round(seconds / before, 6) == round(beside - 1, 6) for seconds in more)


@pytest.mark.parametrize(
    "room, beside, stays, said",
    [
        (300, 1.0, True, "take 99%"),
        (300, 1.05, False, "took 104%"),  # 5% of a long batch is more than 30% of a short one
        (10, 1.0, False, "took 100%"),  # no batch replays graphs
        (10, 1.02, False, "took 102%"),
    ],
)
def test_what_the_long_batches_lose_counts_in_seconds(monkeypatch, room, beside, stays, said):
    resets, notes = _fake_pool(monkeypatch), []
    layers, calls = _blocks(monkeypatch, n = 28)
    for layer in layers:
        layer._unsloth_skip_checkpoint, layer.gradient_checkpointing = True, False
    monkeypatch.setattr(bc, "_planned_room", lambda layer: room)
    monkeypatch.setattr(bc, "_rank0_note", lambda key, message: notes.append(message))
    monkeypatch.setattr(bc, "_auto_note", lambda message, *_: notes.append(message))

    def seconds(tokens, _):
        on = bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
        return (0.02 + tokens * 1e-4) * (0.7 if "graphs" in calls else beside if on else 1)

    lengths = [128, 1280, 1024, 1536, 1280] * 20
    _clocked_run(monkeypatch, lengths, seconds, steps = 4000, layers = (layers, calls))
    clock = bc._CUDAGRAPH_STATE["auto"]["clock"]
    assert clock["done"] and bc._CUDAGRAPH_STATE["off"] == (None if stays else "no gain")
    assert bool(clock["graphs"]) is (room == 300)
    assert [said in note for note in notes if "of their time" in note] == [True]
    assert resets == ([] if stays else [1])
    _step(layers, calls, 128)
    assert calls == ["graphs" if stays else "plain"] * 28


def _judge(clock, passes):
    clock["marks"].extend((shape, kind, 0.0, seconds) for shape, kind, seconds in passes)
    clock["open"] = ("unseen", True, 0.0, bc._GRAPH_COSTS["compile"], bc._GRAPH_COSTS["graphs"])
    bc.training_pass_ended()


@pytest.mark.parametrize("slower, stays", [(1.0, True), (1.02, False)])
@pytest.mark.parametrize("replays, same, longest", [(12, 12, 12), (2, 42, 4)])
def test_only_the_longest_batches_lose_kept_layers(
    monkeypatch, replays, same, longest, slower, stays
):
    _fake_pool(monkeypatch)
    monkeypatch.setattr(bc, "_gpu_mark", lambda device: 0.0)
    monkeypatch.setattr(bc, "_gpu_seconds", lambda start, end: end - start)
    clock = bc._CUDAGRAPH_STATE["auto"]["clock"]
    clock["plain"] = {"short": [0.1], "middle": [0.2], "long": [2.0]}
    passes = [("middle", "beside", 0.2)] * same + [("long", "beside", 2 * slower)] * longest
    _judge(clock, passes + [("short", "graphs", 0.07)] * replays)
    assert clock["done"] and bc._CUDAGRAPH_STATE["off"] == (None if stays else "no gain")


@pytest.mark.parametrize(
    "short, middle, beside, slower, stays",
    [
        (6, 6, 0, 1.0, True),  # every batch replays graphs: the mean of the shares
        (6, 6, 36, 1.005, False),
        (10, 2, 12, 1.05, False),
        (10, 2, 12, 1.0, True),
    ],
)
def test_savings_count_in_seconds_beside_losses(monkeypatch, short, middle, beside, slower, stays):
    _fake_pool(monkeypatch)
    monkeypatch.setattr(bc, "_gpu_mark", lambda device: 0.0)
    monkeypatch.setattr(bc, "_gpu_seconds", lambda start, end: end - start)
    clock = bc._CUDAGRAPH_STATE["auto"]["clock"]
    clock["plain"] = {"short": [0.1], "middle": [1.0], "long": [2.0]}
    passes = [("short", "graphs", 0.05)] * short + [("middle", "graphs", 1.0)] * middle
    _judge(clock, passes + [("long", "beside", 2 * slower)] * beside)
    assert clock["done"] and bc._CUDAGRAPH_STATE["off"] == (None if stays else "no gain")


def test_the_run_after_one_without_a_gain_watches_longer(monkeypatch):
    _fake_pool(monkeypatch)
    slow = lambda tokens, graphs: 0.1
    _, _, layers = _clocked_run(monkeypatch, [128] * 40, slow)
    assert bc._CUDAGRAPH_STATE["off"] == "no gain"
    fast = lambda tokens, graphs: 0.05 if graphs else 0.1
    out, _, _ = _clocked_run(monkeypatch, [128] * 60, fast, layers = layers)
    assert out.index({"graphs"}) >= bc._SHORT_RUN_PASSES and out[-1] == {"graphs"}


_ROWS = [128, 256, 64, 512, 192, 128, 320, 256, 128, 64, 384, 192, 512, 128, 256, 640]


@pytest.mark.parametrize("steps", [60, 200, 1000])
def test_launches_timed_on_a_busy_host_do_not_outweigh_the_passes(monkeypatch, steps):
    # Qwen3 4B on an RTX 3080 Ti: launches looked 4 times as long as in the passes, whose time grows with their rows.
    out, _, _ = _clocked_run(
        monkeypatch,
        _ROWS * 3,
        lambda tokens, graphs: 0.02 + tokens * 1e-3,
        launch = (11.45e-3, 2.53e-3),
        steps = 4 * steps,
        compile_s = 40.0,
        blocks = 36,
    )
    assert {"graphs"} not in out
    assert bc._CUDAGRAPH_STATE["auto"]["why"] == bc._SHORT_RUN_WHY


@pytest.mark.parametrize(
    "launch, compile_s, seconds",
    [
        # Qwen3 0.6B on two hosts with an RTX 3090: a layer's launch and GPU time, a pass's time.
        ((1.51e-3, 0.33e-3), 11.4, 0.102),
        ((1.27e-3, 0.65e-3), 8.6, 0.072),
        ((2.10e-3, 0.36e-3), 37.4, 0.135),
        ((1.72e-3, 0.70e-3), 33.0, 0.101),
    ],
)
def test_long_runs_that_gained_keep_their_graphs(monkeypatch, launch, compile_s, seconds):
    """400 steps of 4 batches took 25 to 43% less time with graphs; 60 steps took longer."""
    for steps, on in ((60, False), (400, True)):
        monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
        out, _, _ = _clocked_run(
            monkeypatch,
            _ROWS * 2,
            lambda tokens, graphs: seconds * (0.5 if graphs else 1) + tokens * 1e-6,
            launch = launch,
            steps = 4 * steps,
            compile_s = compile_s,
        )
        assert ({"graphs"} in out) is on
        assert not on or out.index({"graphs"}) <= bc._LENGTHS_PASSES + 4


def test_a_pass_is_timed_from_its_last_forward(monkeypatch):
    """GRPO scores the rows without gradients first, and waits for its rollouts before that."""
    layers, calls = _blocks(monkeypatch)
    now = [0.0]
    monkeypatch.setattr(bc, "_gpu_mark", lambda device: now[0])
    monkeypatch.setattr(bc, "_gpu_seconds", lambda start, end: end - start)
    trainer = _Trainer(400)
    bc.install_bucket_collator(trainer)
    for _ in range(4):
        with torch.no_grad():
            layers[1](layers[0](torch.randn(2, 128, 8)))
        now[0] += 5.0
        _step(layers, calls)
        now[0] += 0.1
        bc.training_pass_ended()
        trainer.state.global_step += 1
    times = bc._CUDAGRAPH_STATE["auto"]["clock"]["plain"]
    assert [round(s, 3) for shape in times.values() for s in shape] == [0.1] * len(
        times[(2, 128, 8)]
    )


@pytest.mark.parametrize(
    "lengths",
    [
        [128, 256, 384, 512],
        [512, 512, 512, 256, 512, 512, 512, 128],  # most rows are cut at one length
        [512] * 15 + [128],
        [512] * 12 + [384],
    ],
)
@pytest.mark.parametrize("gpu", [0.0, 0.3])
def test_launch_bound_passes_get_graphs_whatever_their_lengths(monkeypatch, lengths, gpu):
    """A pass takes 0.1 s whatever its length, or the GPU needs more than that for the long rows."""
    out, _, _ = _clocked_run(
        monkeypatch,
        lengths * 5,
        lambda tokens, graphs: max(0.05 if graphs else 0.1, tokens * gpu * 1e-3) + tokens * 1e-6,
        launch = (1.5e-3, 0.33e-3),
        steps = 1600,
        compile_s = 11.0,
    )
    if gpu:
        assert out[-1] == {"plain"}
    else:
        assert out.index({"graphs"}) <= bc._LENGTHS_PASSES + 4 and out[-1] == {"graphs"}


def test_a_region_that_shares_the_tree_keeps_a_forced_pool(monkeypatch, capsys):
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    monkeypatch.setitem(bc._COMPILE_OPTIONS, "triton.cudagraphs", True)
    layers, calls = _blocks(monkeypatch)
    resets = _fake_pool(monkeypatch)
    _run(layers, calls, [128] * 4)
    manager = _tree_manager()
    manager.id_to_compile_id[0] = object()  # not recorded by the blocks
    bc._CUDAGRAPH_STATE["managers"][0] = manager
    monkeypatch.setattr(bc, "graph_pool_bytes", lambda device = None: 10 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 12 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 2 << 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda card = None: (12 << 30, 80 << 30))
    trainer = _Trainer(400)
    trainer.model = torch.nn.ModuleList([type(layers[0])() for _ in layers]).train()
    capsys.readouterr()
    bc.install_bucket_collator(trainer)
    assert bc._CUDAGRAPH_STATE["off"] is None and bc._CUDAGRAPH_STATE["release"] is None
    assert not resets and "graphs are off" not in "".join(capsys.readouterr())
