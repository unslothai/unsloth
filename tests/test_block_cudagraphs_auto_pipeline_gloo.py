# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import multiprocessing
import os
import sys
import types
import weakref

import pytest

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_block_cudagraphs_auto_fsdp2_gloo import _free_port, _load, _Stack, _stub  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available() or not dist.is_gloo_available(),
    reason = "two gloo ranks over TCP localhost",
)


class _Stage:
    spec, num_stages = None, 2

    def __init__(self, model):
        self.model, self.group = model, dist.distributed_c10d._get_default_group()
        self.device = torch.device("cpu")


def _scenario(
    bc,
    name,
    steps = 12,
    host = 3e-3,
    gpu = 1e-3,
    lengths = None,
    micro_batches = 1,
    why = None,
    reference = False,
    checkpointed = (),
    free = lambda step: 40,
    window = 1,
    evaluate_after = (),
    odd = None,
):
    bc._CUDAGRAPH_STATE = bc._new_cudagraph_state()
    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    torch.compile = fake_compile
    bc._release_graph_pool = lambda: bc._CUDAGRAPH_STATE.update(release = "done")
    # A pass that only reads launches less than one that trains.
    bc._auto_time = lambda call, device: (
        call(),
        gpu / 2 if reads[0] else host,
        gpu,
    )
    step, reads = [0], [False]
    # A range: the plan that keeps the activations comes after these steps.
    bc._keep_plan_unsettled = lambda: isinstance(checkpointed, range) and step[0] in checkpointed
    torch.cuda.mem_get_info = lambda device = None: (free(step[0]) * 2**30, 80 * 2**30)

    def local_reason(layers, device):
        if odd == "error":
            raise RuntimeError("this stage cannot tell")
        return why if layers else "no compiled blocks in this stage"

    bc._pipeline_local_reason = local_reason

    class AutoDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8).requires_grad_(False)
            self.lora_A = torch.nn.Linear(8, 1, bias = False)
            self.lora_B = torch.nn.Linear(1, 8, bias = False)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states) + self.lora_B(self.lora_A(hidden_states))

    AutoDecoderLayer.__name__ = f"{name}_AutoDecoderLayer"
    bc._wrap(AutoDecoderLayer, dict(bc._COMPILE_OPTIONS))
    plain = type(
        "PlainLayer",
        (torch.nn.Linear,),
        {"__init__": lambda self: super(plain, self).__init__(8, 8)},
    )
    stage = _Stage(_Stack(plain if odd == "no blocks" else AutoDecoderLayer).train())
    others = _Stack(AutoDecoderLayer).train()
    bc._set_block_peers([*stage.model.layers, *others.layers])
    for layer in stage.model.layers:
        layer.__dict__["_unsloth_skip_checkpoint"] = True
    for layer in others.layers:
        layer.gradient_checkpointing = True
    tags, rows = [], []
    for i in range(steps):
        calls.clear()
        step[0] = i
        for _ in range(window):
            bc.pipeline_step_begins(stage)
        length = bc.pipeline_row_length(lengths[i] if lengths else 100)
        rows.append(length)
        count = micro_batches[i] if isinstance(micro_batches, list) else micro_batches
        if reference:
            reads[0] = True
            with contextlib.suppress(MemoryError), torch.no_grad():
                with bc.pipeline_schedule_step(stage, 1, trains = False):
                    stage.model(torch.randn(1, length, 8))
                    if reference == "raises":
                        raise MemoryError
            reads[0] = False
        with bc.pipeline_schedule_step(stage, count):
            hidden = [torch.randn(1, length, 8, requires_grad = True) for _ in range(count)]
            recomputes = checkpointed is True or i in checkpointed
            for h in hidden if recomputes else ():
                for layer in stage.model.layers:
                    h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant = True)
                h.sum().backward()
            for out in [] if recomputes else [stage.model(h) for h in hidden]:
                out.sum().backward()
        tags.append(sorted(set(calls)))
        if i in evaluate_after:
            calls.clear()
            with torch.no_grad():
                stage.model.eval()(torch.randn(1, 37, 8))
            stage.model.train()
            assert "graphs" not in calls, calls
    auto = bc._CUDAGRAPH_STATE["auto"]
    trainer = type("Trainer", (), {})()
    later = []
    for trainer._unsloth_pipeline_parallel in (None, stage):
        bc._TRAINER[0] = weakref.ref(trainer)
        later.append(bc.pipeline_row_length(100))
    trainer._unsloth_compile_from_steps = 150
    votes = session["count"] if (session := auto["ddp"]) else None
    bc.pipeline_step_begins(stage, trainer)
    later.append(bc.pipeline_row_length(100))
    with bc.pipeline_schedule_step(stage, 1):
        assert not session["active"] and session["count"] == votes
    bc._TRAINER[0] = None
    return dict(steps = tags, rows = rows, phase = auto["phase"], why = auto["why"], later = later)


def _worker(rank, port, out):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = 2)
    bc, res = _stub(_load("_ublock_compile_cg_auto_pp")), {}
    bc._sft_rows = lambda: True
    res["agree"] = _scenario(bc, "agree")
    res["lengths"] = _scenario(
        bc, "lengths", steps = 14, lengths = [100, 110, 120, 125, 127, 101, 128] * 2
    )
    res["one_gpu_bound"] = _scenario(bc, "one_gpu_bound", host = 6e-3 if rank else 3e-3, gpu = 2e-3)
    res["micro_batches"] = _scenario(bc, "micro_batches", micro_batches = 4)
    res["mostly_split"] = _scenario(
        bc, "mostly_split", steps = 30, micro_batches = [1, 2, 2, 2, 1, 2, 2, 2, 2, 2] * 3
    )
    res["half_split"] = _scenario(bc, "half_split", steps = 30, micro_batches = [2, 1] * 15)
    res["one_reason"] = _scenario(bc, "one_reason", why = "torch < 2.7" if rank else None)
    # DPO: a reference pass comes before each one that trains, and a lower ratio pays.
    res["sft_low"] = _scenario(bc, "sft_low", host = 2.2e-3)
    res["sft_checkpointed"] = _scenario(bc, "sft_checkpointed", checkpointed = True)
    bc._sft_rows, bc._pair_rows = lambda: False, lambda: True
    res["pairs"] = _scenario(bc, "pairs", host = 2.2e-3, reference = True)
    res["pairs_split"] = _scenario(
        bc,
        "pairs_split",
        steps = 30,
        micro_batches = [1, 2, 2, 2, 1, 2, 2, 2, 2, 2] * 3,
        reference = True,
    )
    res["pairs_low"] = _scenario(bc, "pairs_low", host = 1.4e-3, reference = True)
    bc._sft_rows, bc._pair_rows = lambda: True, lambda: False
    res["no_blocks"] = _scenario(bc, "no_blocks", odd = "no blocks" if rank else None)
    res["error"] = _scenario(bc, "error", odd = "error" if rank else None)
    res["near_limit"] = _scenario(bc, "near_limit", free = lambda i: 1 if rank and i else 40)
    res["window"] = _scenario(bc, "window", window = 16)
    res["evaluation"] = _scenario(bc, "evaluation", steps = 14, evaluate_after = (0, 3, 8))
    bc._sft_rows, bc._pair_rows = lambda: False, lambda: True
    res["pairs_checkpointed"] = _scenario(
        bc, "pairs_checkpointed", host = 2.2e-3, reference = True, checkpointed = True
    )
    res["pairs_raise"] = _scenario(bc, "pairs_raise", host = 2.2e-3, reference = "raises")
    for name, recomputed in (
        ("pairs_kept_later", range(4)),
        ("pairs_one_kept_later", range(4 if rank else 0)),
        ("pairs_one_large_batch", (2,)),  # holds more rows than planned: that step keeps nothing
    ):
        res[name] = _scenario(
            bc, name, steps = 16, host = 2.2e-3, reference = True, checkpointed = recomputed
        )
    bc._sft_rows, bc._pair_rows = lambda: True, lambda: False
    # One stage gives its graphs up late: the other one goes on padding with it until both have voted.
    room, recheck = bc._graph_memory_ok, bc._AUTO_DDP_RECHECK
    bc._AUTO_DDP_RECHECK = 4
    bc._graph_memory_ok = lambda device, growth = 0: rank == 0 or not bc._CUDAGRAPH_STATE["shapes"]
    res["late"] = _scenario(bc, "late", steps = 24, lengths = [100] * 9 + [300] * 15)
    bc._graph_memory_ok, bc._AUTO_DDP_RECHECK = room, recheck
    torch.save(res, f"{out}/{rank}.pt")
    dist.barrier()
    dist.destroy_process_group()


@pytest.fixture(scope = "module")
def ranks(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("pp_graphs"))
    torch.multiprocessing.spawn(_worker, args = (_free_port(), out), nprocs = 2)
    return [torch.load(f"{out}/{rank}.pt") for rank in range(2)]


@pytest.mark.parametrize("name", ["agree", "lengths", "window", "evaluation"])
def test_launch_bound_stages_replay_graphs_together(ranks, name):
    first = []
    for res in ranks:
        steps = res[name]["steps"]
        assert res[name]["phase"] == "on", res[name]
        first.append(next(i for i, tags in enumerate(steps) if "graphs" in tags))
        assert all(tags == ["graphs"] for tags in steps[first[-1] :]), steps
        assert set(res[name]["rows"][1:]) == ({112, 128} if name == "lengths" else {112})
    assert first[0] == first[1] > 0
    assert ranks[0][name]["rows"] == ranks[1][name]["rows"]


def test_a_trainer_with_another_layout_does_not_pad(ranks):
    for res in ranks:
        assert res["agree"]["later"] == [100, 112, 100]


@pytest.mark.parametrize(
    "name", ["one_gpu_bound", "one_reason", "no_blocks", "error", "near_limit"]
)
def test_one_stage_that_must_not_keeps_graphs_off_everywhere(ranks, name):
    for res in ranks:
        assert res[name]["phase"] == "off", res[name]
        assert not any("graphs" in tags for tags in res[name]["steps"]), res[name]
        assert res[name]["rows"][-1] == 100
        if name != "one_gpu_bound":
            assert res[name]["rows"] == [100] * 12
    assert ranks[0][name]["rows"] == ranks[1][name]["rows"]


def test_pairs_replay_graphs_by_the_pass_that_trains(ranks):
    for res in ranks:
        steps = res["pairs"]["steps"]
        assert res["pairs"]["phase"] == "on" and ["graphs"] in steps, res
        assert all(tags == ["graphs"] for tags in steps[steps.index(["graphs"]) :]), steps
        for name in ("pairs_low", "sft_low"):
            assert res[name]["phase"] == "off", res[name]
            assert all(tags == ["plain"] for tags in res[name]["steps"]), res[name]
    assert ranks[0]["pairs"]["steps"] == ranks[1]["pairs"]["steps"]


def test_layers_that_reentrant_checkpointing_runs_without_gradients_still_decide(ranks):
    for res in ranks:
        assert res["sft_checkpointed"]["phase"] == "on", res["sft_checkpointed"]
        assert res["sft_checkpointed"]["steps"][-1] == ["graphs"], res["sft_checkpointed"]


def test_checkpointed_pairs_are_not_padded_for_graphs_that_never_come(ranks):
    for res in ranks:
        pairs = res["pairs_checkpointed"]
        assert pairs["phase"] == "off" and "checkpointed" in pairs["why"], pairs
        assert pairs["rows"] == [100, 112] + [100] * 10, pairs


@pytest.mark.parametrize(
    "name", ["pairs_kept_later", "pairs_one_kept_later", "pairs_one_large_batch", "pairs_raise"]
)
def test_pairs_that_recompute_in_a_few_steps_only_replay_graphs(ranks, name):
    for res in ranks:
        steps = res[name]["steps"]
        assert res[name]["phase"] == "on" and ["graphs"] in steps, res[name]
        assert all(tags == ["graphs"] for tags in steps[steps.index(["graphs"]) :]), steps
        assert set(res[name]["rows"][1:]) == {112}, res[name]
    assert ranks[0][name]["steps"] == ranks[1][name]["steps"]
    if name == "pairs_raise":
        assert ranks[0][name]["steps"] == ranks[0]["pairs"]["steps"]


def _trainer(name):
    return type(name, (type(name.removeprefix("Unsloth"), (), {}),), {})()


def test_only_trainers_of_pairs_take_the_route_of_pairs(monkeypatch):
    bc = _load("_ublock_compile_cg_pp_pairs")
    monkeypatch.setattr(bc, "_auto_world", lambda: 2)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "graph_buckets_wanted", lambda: True)
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: True)
    monkeypatch.setattr(bc, "_AUTO_RATIO", None)
    stage = _Stage.__new__(_Stage)
    session = {"kind": "PP", "owner": weakref.ref(stage), "why": None}
    bc._CUDAGRAPH_STATE["auto"]["ddp"] = session
    found = {}
    for name in (
        "UnslothDPOTrainer",
        "KTOTrainer",
        "ORPOTrainer",
        "CPOTrainer",
        "UnslothGRPOTrainer",
        "OnlineDPOTrainer",
        "UnslothSFTTrainer",
    ):
        trainer = _trainer(name)
        trainer._unsloth_pipeline_parallel = stage
        bc._TRAINER[0] = weakref.ref(trainer)
        refused = bc._dist_packed_refusal() is not None
        found[name] = bc._auto_ratio(0), bc.packed_row_bucket()(100), refused
    bc._TRAINER[0] = None
    found[None] = bc._auto_ratio(0), bc.packed_row_bucket()(100)
    pairs, other = (2.0, 112, False), (2.5, 100, True)
    assert found == {
        "UnslothDPOTrainer": pairs,
        "KTOTrainer": pairs,
        "ORPOTrainer": pairs,
        "CPOTrainer": pairs,
        "UnslothGRPOTrainer": other,
        "OnlineDPOTrainer": other,
        "UnslothSFTTrainer": (2.5, 100, False),
        None: (2.5, 100),
    }


def test_a_resumed_run_counts_the_steps_that_are_left():
    bc = _load("_ublock_compile_cg_pp_left")
    trainer = type("SFTTrainer", (), {})()
    trainer.state = types.SimpleNamespace(max_steps = 100, global_step = 40)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = 4)
    bc._TRAINER[0] = weakref.ref(trainer)
    assert bc._forwards_left() == 240
    stage = trainer._unsloth_pipeline_parallel = _Stage.__new__(_Stage)
    bc._CUDAGRAPH_STATE["auto"]["ddp"] = {"kind": "PP", "owner": weakref.ref(stage)}
    assert bc._forwards_left() == 60


def test_several_micro_batches_run_without_graphs(ranks):
    for res in ranks:
        assert res["micro_batches"]["steps"] == [["plain"]] * 12, res["micro_batches"]


def test_stages_that_mostly_split_their_steps_soon_stop_padding(ranks):
    for res in ranks:
        for split in (res["mostly_split"], res["pairs_split"]):
            assert split["phase"] == "off" and "several micro-batches" in split["why"], split
            assert split["rows"] == [100] + [112] * 16 + [100] * 13, split["rows"]
        half = res["half_split"]
        assert half["phase"] == "on" and half["rows"][-1] == 112, half
        assert half["steps"][-2:] == [["plain"], ["graphs"]], half["steps"]


def test_the_stages_make_the_same_rows_when_one_gives_up_late(ranks):
    assert ranks[0]["late"]["rows"] == ranks[1]["late"]["rows"]
    assert ranks[0]["late"]["rows"][-1] == 300 and 320 in ranks[0]["late"]["rows"]
    for res in ranks:
        assert ["graphs"] in res["late"]["steps"] and res["late"]["steps"][-1] == ["plain"], res[
            "late"
        ]


def test_memory_that_is_only_cached_does_not_refuse(monkeypatch):
    bc, gib = _load("_ublock_compile_cg_pp_room"), 2**30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 * gib, 12 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 10 * gib)
    for peak, room in ((5, True), (9.5, False)):
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: peak * gib)
        assert (bc._pipeline_low_memory(torch.device("cuda", 0)) is None) == room
