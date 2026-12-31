# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The stages of a pipeline agree on CUDA graphs, and on the length that they pad their rows to."""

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
    """What the graphs read of a PipelineParallel."""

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
        host if torch.is_grad_enabled() else gpu / 2,
        gpu,
    )
    torch.cuda.mem_get_info = lambda device = None: (40 * 2**30, 80 * 2**30)
    bc._pipeline_local_reason = lambda layers, device: why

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
    stage = _Stage(_Stack(AutoDecoderLayer).train())
    # Before the split the block peers were the layers of all stages: these keep their activations, the others do not.
    others = _Stack(AutoDecoderLayer).train()
    bc._set_block_peers([*stage.model.layers, *others.layers])
    for layer in stage.model.layers:
        layer.__dict__["_unsloth_skip_checkpoint"] = True
    for layer in others.layers:
        layer.gradient_checkpointing = True
    tags, rows = [], []
    for i in range(steps):
        calls.clear()
        bc.pipeline_step_begins(stage)
        length = bc.pipeline_row_length(lengths[i] if lengths else 100)
        rows.append(length)
        if reference:
            with torch.no_grad(), bc.pipeline_schedule_step(stage, 1):
                stage.model(torch.randn(1, length, 8))
        with bc.pipeline_schedule_step(stage, micro_batches):
            hidden = [torch.randn(1, length, 8, requires_grad = True) for _ in range(micro_batches)]
            for out in [stage.model(h) for h in hidden]:
                out.sum().backward()
        tags.append(sorted(set(calls)))
    auto = bc._CUDAGRAPH_STATE["auto"]
    return dict(steps = tags, rows = rows, phase = auto["phase"], why = auto["why"])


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
    res["one_reason"] = _scenario(bc, "one_reason", why = "torch < 2.7" if rank else None)
    # DPO: a reference pass comes before each one that trains, and a lower ratio pays.
    res["sft_low"] = _scenario(bc, "sft_low", host = 2.2e-3)
    bc._sft_rows = lambda: False
    res["pairs"] = _scenario(bc, "pairs", host = 2.2e-3, reference = True)
    res["pairs_low"] = _scenario(bc, "pairs_low", host = 1.4e-3, reference = True)
    bc._sft_rows = lambda: True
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


@pytest.mark.parametrize("name", ["agree", "lengths"])
def test_launch_bound_stages_replay_graphs_together(ranks, name):
    first = []
    for res in ranks:
        steps = res[name]["steps"]
        assert res[name]["phase"] == "on", res[name]
        first.append(next(i for i, tags in enumerate(steps) if "graphs" in tags))
        assert all(tags == ["graphs"] for tags in steps[first[-1] :]), steps
        assert set(res[name]["rows"]) == {112, 128} - ({128} if name == "agree" else set())
    assert first[0] == first[1] > 0


@pytest.mark.parametrize("name", ["one_gpu_bound", "one_reason"])
def test_one_stage_that_must_not_keeps_graphs_off_everywhere(ranks, name):
    for res in ranks:
        assert res[name]["phase"] == "off" and res[name]["steps"] == [["plain"]] * 12, res[name]
        assert res[name]["rows"][-1] == 100
    assert ranks[0][name]["rows"] == ranks[1][name]["rows"]


def test_pairs_replay_graphs_by_the_pass_that_trains(ranks):
    for res in ranks:
        assert res["pairs"]["phase"] == "on" and res["pairs"]["steps"][-1] == ["graphs"], res
        for name in ("pairs_low", "sft_low"):
            assert res[name]["phase"] == "off", res[name]
            assert all(tags == ["plain"] for tags in res[name]["steps"]), res[name]
    assert ranks[0]["pairs"]["steps"] == ranks[1]["pairs"]["steps"]


def test_a_resumed_run_counts_the_steps_that_are_left():
    bc = _load("_ublock_compile_cg_pp_left")
    trainer = type("SFTTrainer", (), {})()
    trainer.state = types.SimpleNamespace(max_steps = 100, global_step = 40)
    trainer.args = types.SimpleNamespace(gradient_accumulation_steps = 4)
    bc._TRAINER[0] = weakref.ref(trainer)
    assert bc._forwards_left() == 240
    bc._CUDAGRAPH_STATE["auto"]["ddp"] = {"kind": "PP"}
    assert bc._forwards_left() == 60


def test_several_micro_batches_run_without_graphs(ranks):
    for res in ranks:
        assert res["micro_batches"]["steps"] == [["plain"]] * 12, res["micro_batches"]


def test_the_stages_make_the_same_rows_when_one_gives_up_late(ranks):
    assert ranks[0]["late"]["rows"] == ranks[1]["late"]["rows"]
    assert ranks[0]["late"]["rows"][-1] == 300 and 320 in ranks[0]["late"]["rows"]
    for res in ranks:
        assert ["graphs"] in res["late"]["steps"] and res["late"]["steps"][-1] == ["plain"], res[
            "late"
        ]
