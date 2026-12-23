# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Block CUDA graphs auto mode under a DeepSpeed engine built by accelerate (gloo, world 2, CPU). The engine
is enrolled when Accelerator._prepare_deepspeed returns, so ZeRO-0/1/2 ranks agree like DDP ranks (one
all_reduce in a training forward of the engine) and graphs go on in the same forward on every rank or on none.
ZeRO-3, optimizer offload, model / sequence parallel and UNSLOTH_BLOCK_CUDAGRAPHS_DEEPSPEED=0 keep them off.
DeepSpeed itself is not needed: the engine is a stand-in with the attributes Unsloth reads. Compile, timing
and the CUDA checks are stubbed as in test_block_cudagraphs_auto_ddp_gloo.py."""

import multiprocessing
import os
import sys

import pytest

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib.util  # noqa: E402
import types  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not dist.is_available() or not dist.is_gloo_available(),
    reason = "two gloo ranks over TCP localhost",
)

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)
_STEPS = 8
_ALL_REDUCE = dist.all_reduce


class _LooksCuda:
    is_cuda = True


class DeepSpeedEngine(torch.nn.Module):
    """Stand-in for deepspeed.runtime.engine.DeepSpeedEngine (forward = self.module(...))."""

    def __init__(
        self,
        module,
        stage = 2,
        offload = None,
        mp = 1,
        sp = 1,
    ):
        super().__init__()
        self.module = module
        self._stage = stage
        self._offload = offload
        self.mp_world_size = mp
        self.sequence_parallel_size = sp
        self.data_parallel_group = dist.group.WORLD
        self.seq_data_parallel_group = dist.group.WORLD

    def zero_optimization_stage(self):
        return self._stage

    def zero_offload_optimizer(self):
        return self._offload

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_DIR, "_block_compile.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stub(bc):
    bc._CUDAGRAPH_MODE = "auto"
    bc._auto_platform_reason = lambda: None
    bc._auto_is_cuda = lambda hs: True
    static = bc._auto_static_reason
    bc._auto_static_reason = lambda layer, hs: static(layer, _LooksCuda())
    bc._AUTO_DDP_RECHECK = 1
    return bc


def _fake_accelerate():
    """accelerate.Accelerator with a _prepare_deepspeed that builds the stand-in engine (installed before the
    module under test loads, as accelerate is in a real run)."""
    accelerate = types.ModuleType("accelerate")

    class Accelerator:
        def _prepare_deepspeed(self, model, **engine_kwargs):
            engine = DeepSpeedEngine(model, **engine_kwargs)
            self.deepspeed_engine_wrapped = types.SimpleNamespace(engine = engine)
            return (engine,)

    accelerate.Accelerator = Accelerator
    sys.modules["accelerate"] = accelerate
    return Accelerator


def _scenario(
    bc,
    accelerator_cls,
    rank,
    name,
    host = 3e-3,
    gpu = 1e-3,
    **engine_kwargs,
):
    bc._CUDAGRAPH_STATE = bc._new_cudagraph_state()
    calls = []
    votes = [0]

    def all_reduce_spy(*args, **kwargs):
        if sys._getframe(1).f_globals.get("__name__") == bc.__name__:
            votes[0] += 1
        return _ALL_REDUCE(*args, **kwargs)

    dist.all_reduce = all_reduce_spy
    bc._release_graph_pool = lambda: bc._CUDAGRAPH_STATE.update(release = "done")

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    torch.compile = fake_compile
    bc._auto_time = lambda call, device: (call(), host, gpu)
    torch.cuda.mem_get_info = lambda device = None: (40 * 2**30, 80 * 2**30)

    class AutoDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8).requires_grad_(False)
            self.lora_A = torch.nn.Linear(8, 1, bias = False)
            self.lora_B = torch.nn.Linear(1, 8, bias = False)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states) + self.lora_B(self.lora_A(hidden_states))

    AutoDecoderLayer.__name__ = f"AutoDecoderLayer_ds_{name}"
    bc._wrap(AutoDecoderLayer, dict(bc._COMPILE_OPTIONS))
    torch.manual_seed(0)
    stack = torch.nn.Sequential(AutoDecoderLayer(), AutoDecoderLayer()).train()
    accelerator = accelerator_cls()
    (engine,) = accelerator._prepare_deepspeed(stack, **engine_kwargs)
    engine.train()
    votes[0] = 0
    steps = []
    for _ in range(_STEPS):
        calls.clear()
        engine(torch.randn(2, 16, 8, requires_grad = True)).sum().backward()
        steps.append(list(calls))
    auto = bc._CUDAGRAPH_STATE["auto"]
    return {
        "steps": steps,
        "phase": auto["phase"],
        "why": auto["why"],
        "votes": votes[0],
        "hooks": len(engine._forward_pre_hooks),
    }


def _worker(rank, world, port, out):
    for key in [k for k in os.environ if k.startswith("UNSLOTH_")]:
        os.environ.pop(key)
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "auto"
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    import datetime

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 20)
    )
    try:
        res = {}
        accelerator_cls = _fake_accelerate()
        prepare = accelerator_cls._prepare_deepspeed
        os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_DEEPSPEED"] = "0"
        bc = _stub(_load("_ublock_compile_cg_auto_ds_off"))
        os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_DEEPSPEED")
        res["kill_switch"] = _scenario(bc, accelerator_cls, rank, "kill_switch")
        res["kill_switch"]["wrapped"] = accelerator_cls._prepare_deepspeed is not prepare
        bc = _stub(_load("_ublock_compile_cg_auto_ds"))
        res["zero2"] = _scenario(bc, accelerator_cls, rank, "zero2")
        res["zero1"] = _scenario(bc, accelerator_cls, rank, "zero1", stage = 1)
        res["zero3"] = _scenario(bc, accelerator_cls, rank, "zero3", stage = 3)
        res["offload"] = _scenario(
            bc,
            accelerator_cls,
            rank,
            "offload",
            offload = types.SimpleNamespace(device = "cpu"),
        )
        res["model_parallel"] = _scenario(bc, accelerator_cls, rank, "mp", mp = 2)
        res["one_gpu_bound"] = _scenario(
            bc,
            accelerator_cls,
            rank,
            "one_gpu_bound",
            host = 3e-3 if rank == 0 else 1e-3,
            gpu = 1e-3 if rank == 0 else 2e-3,
        )
        dist.barrier()
        out.put({"rank": rank, **res})
    except Exception as e:  # pragma: no cover - reported to the parent
        import traceback
        out.put({"rank": rank, "error": f"{e!r}\n{traceback.format_exc()}"})
    finally:
        dist.destroy_process_group()


_RESULTS = {}


def _results():
    if not _RESULTS:
        import torch.multiprocessing as mp
        from tests._rendezvous_port import free_port

        out = mp.get_context("spawn").Queue()
        mp.start_processes(
            _worker, args = (2, free_port(), out), nprocs = 2, join = True, start_method = "spawn"
        )
        for _ in range(2):
            r = out.get(timeout = 30)
            _RESULTS[r["rank"]] = r
    errors = {rank: r["error"] for rank, r in _RESULTS.items() if "error" in r}
    assert not errors, errors
    assert sorted(_RESULTS) == [0, 1]
    return _RESULTS


def _graphs_from(s):
    return next((i for i, step in enumerate(s["steps"]) if "graphs" in step), None)


def _all_plain(s):
    return all("graphs" not in step for step in s["steps"])


@pytest.mark.parametrize("name", ["zero2", "zero1"])
def test_deepspeed_ranks_turn_graphs_on_together(name):
    results = _results()
    starts = {rank: _graphs_from(r[name]) for rank, r in results.items()}
    for r in results.values():
        s = r[name]
        assert s["phase"] == "on" and s["why"] is None, s
        assert s["votes"] > 0 and s["hooks"] == 1, s
    assert starts[0] is not None and starts[0] == starts[1], starts


@pytest.mark.parametrize(
    "name, why",
    [
        ("zero3", "DeepSpeed ZeRO-3"),
        ("offload", "DeepSpeed optimizer offload"),
        ("model_parallel", "DeepSpeed model parallel"),
    ],
)
def test_unmeasured_deepspeed_layouts_keep_graphs_off(name, why):
    for r in _results().values():
        s = r[name]
        assert _all_plain(s) and s["phase"] == "off" and why in (s["why"] or ""), s


def test_one_gpu_bound_rank_keeps_graphs_off_on_every_deepspeed_rank():
    for r in _results().values():
        s = r["one_gpu_bound"]
        assert _all_plain(s) and s["phase"] == "off", s


def test_kill_switch_keeps_deepspeed_off_without_any_vote():
    for r in _results().values():
        s = r["kill_switch"]
        assert not s["wrapped"] and s["hooks"] == 0 and s["votes"] == 0, s
        assert _all_plain(s) and s["phase"] == "off" and s["why"] == "distributed, not DDP", s
