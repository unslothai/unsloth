# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy  # noqa: E402
import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

# Saved after SAVE_AT steps, then one more step: resumed runs must give the uninterrupted weights bit for bit.
SAVE_AT = 3
# 8-bit per shard: 256-aligned 2-D rows and expert stacks; float32: (40, 100); AdamW: the vector.
SHAPES = {
    "a": (48, 256),
    "b": (7, 512),
    "c": (4, 16, 24),
    "d": (3, 8, 40),
    "e": (40, 100),
    "norm": (48,),
}


def _load():
    name, folder = "_muon_fsdp2_8bit_ckpt_pkg", os.path.join(ROOT, "unsloth", "optimizers")
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [folder]
        sys.modules[name] = pkg
    for mod in ("muon_8bit", "muon"):
        spec = importlib.util.spec_from_file_location(
            f"{name}.{mod}", os.path.join(folder, f"{mod}.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


class Net(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        for k, w in weights.items():
            self.register_parameter(k, torch.nn.Parameter(w.clone()))

    def forward(self, x):
        return x


_NAMES = list(SHAPES)


def _initial():
    g = torch.Generator().manual_seed(0)
    return {k: torch.randn(s, generator = g) * 0.1 for k, s in SHAPES.items()}


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return {k: torch.randn(s, generator = g) for k, s in SHAPES.items()}


def _setup(M, world, weights):
    from torch.distributed.fsdp import fully_shard

    model = Net({k: w for k, w in weights.items() if k in _NAMES})
    if world > 1:
        fully_shard(model)
    params = dict(model.named_parameters())
    groups = [
        {"params": [params[k] for k in _NAMES if k != "norm"], "use_muon": True},
        {"params": [params["norm"]], "use_muon": False},
    ]
    opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, momentum_8bit = True)
    return model, opt


def _step(M, model, opt, step):
    from torch.distributed.tensor import distribute_tensor

    for k, p in model.named_parameters():
        g = _grads(step)[k]
        p.grad = distribute_tensor(g, p.device_mesh, p.placements) if M._is_dtensor(p) else g
    opt.step()
    opt.zero_grad(set_to_none = True)


def _full(M, model):
    return {
        k: (p.full_tensor() if M._is_dtensor(p) else p).detach().clone()
        for k, p in model.named_parameters()
    }


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        # The CPU fallback draws its stochastic rounding per call: round to nearest for a bitwise comparison.
        os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_optimizer_state_dict,
            set_optimizer_state_dict,
        )

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        M = _load()
        _NAMES[:] = case["names"]
        ckpt = case["ckpt"]
        if case["phase"] == "save":
            model, opt = _setup(M, world, _initial())
            for step in range(SAVE_AT):
                _step(M, model, opt, step)
            sharded = get_optimizer_state_dict(model, opt)
            dcp.save({"optimizer": sharded}, checkpoint_id = os.path.join(ckpt, "dcp"))
            # The same state, per rank (accelerate's use_dcp=False) and gathered (FULL_STATE_DICT).
            torch.save(sharded, os.path.join(ckpt, f"rank{rank}.pt"))
            full = get_optimizer_state_dict(
                model, opt, options = StateDictOptions(full_state_dict = True, cpu_offload = True)
            )
            weights = _full(M, model)
            if rank == 0:
                torch.save(full, os.path.join(ckpt, "full.pt"))
                torch.save(weights, os.path.join(ckpt, "weights.pt"))
            dist.barrier()
            _step(M, model, opt, SAVE_AT)
            result = _full(M, model)
            kinds = {k: sorted(opt.state[p]) for k, p in model.named_parameters() if p in opt.state}
        else:
            model, opt = _setup(M, world, torch.load(os.path.join(ckpt, "weights.pt")))
            route = case["route"]
            if route == "dcp":
                state = {"optimizer": get_optimizer_state_dict(model, opt)}
                dcp.load(state, checkpoint_id = os.path.join(ckpt, "dcp"))
                set_optimizer_state_dict(model, opt, state["optimizer"])
            elif route == "per_rank":
                state = torch.load(os.path.join(ckpt, f"rank{rank}.pt"), weights_only = False)
                set_optimizer_state_dict(model, opt, state)
            elif route == "legacy_native":
                # One GPU's state from before row-blocked absmax (one absmax row per weight), resumed sharded.
                native = _load_native_with_optimizers()
                setattr(model, native._NATIVE_FLAG, True)
                full = _legacy_layout(torch.load(os.path.join(ckpt, "full.pt")))
                native.native_load_optimizer(model, opt, full)
            else:
                full = torch.load(os.path.join(ckpt, "full.pt")) if rank == 0 else {}
                set_optimizer_state_dict(
                    model, opt, full,
                    options = StateDictOptions(full_state_dict = True, broadcast_from_rank0 = True),
                )  # fmt: skip
            _step(M, model, opt, SAVE_AT)
            result = _full(M, model)
            kinds = {k: sorted(opt.state[p]) for k, p in model.named_parameters() if p in opt.state}
        torch.save({"weights": result, "kinds": kinds}, os.path.join(out, f"r{rank}.pt"))
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _legacy_layout(state):
    # The absmax layout of 2-D weights whose rows are whole 256-value blocks before row-blocked absmax: one row.
    state = dict(state)
    state["state"] = {
        k: (
            {**e, "momentum_absmax": e["momentum_absmax"].reshape(1, -1)}
            if isinstance(e, dict) and "momentum_absmax" in e and e["momentum_q"].ndim == 2
            else e
        )
        for k, e in state["state"].items()
    }
    return state


def _load_native_with_optimizers():
    from test_fsdp2_native_units import _load_native

    native = _load_native()
    if "unsloth.optimizers" not in sys.modules:
        pkg = types.ModuleType("unsloth.optimizers")
        pkg.__path__ = [os.path.join(ROOT, "unsloth", "optimizers")]
        sys.modules["unsloth.optimizers"] = pkg
    return native


def _launch(world, case):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, case)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        errors = [Path(tmp, f"r{r}.err") for r in range(world)]
        assert not any(e.exists() for e in errors), "\n".join(
            e.read_text() for e in errors if e.exists()
        )
        assert [p.exitcode for p in procs] == [0] * world
        return [torch.load(os.path.join(tmp, f"r{r}.pt")) for r in range(world)]


@pytest.fixture(scope = "module")
def saved():
    # "e" keeps float32 momentum when sharded but takes 8-bit in one process (its rows are not whole 256-value
    # blocks), so its state keys differ there: one-process resumes use a checkpoint without it.
    out = {}
    with tempfile.TemporaryDirectory() as root:
        for label, names in (("all", list(SHAPES)), ("aligned", [k for k in SHAPES if k != "e"])):
            ckpt = os.path.join(root, label)
            os.makedirs(ckpt)
            results = _launch(2, dict(phase = "save", ckpt = ckpt, names = names))
            out[label] = (ckpt, names, results[0])
        yield out


@pytest.mark.parametrize(
    "world, route, label",
    [
        (2, "dcp", "all"),
        (4, "dcp", "all"),
        (2, "per_rank", "all"),
        (2, "full", "all"),
        (4, "full", "all"),
        (1, "dcp", "aligned"),
        (1, "full", "aligned"),
        (2, "legacy_native", "all"),
    ],
)
def test_sharded_8bit_state_resumes_bit_for_bit(saved, world, route, label):
    ckpt, names, uninterrupted = saved[label]
    kinds = uninterrupted["kinds"]
    assert {k for k, v in kinds.items() if "momentum_q" in v} == {"a", "b", "c", "d"}
    if "e" in names:
        assert "momentum_buffer" in kinds["e"]
    results = _launch(world, dict(phase = "load", ckpt = ckpt, route = route, names = names))
    for r in results:
        assert r["kinds"] == kinds
        for k, w in uninterrupted["weights"].items():
            assert torch.equal(r["weights"][k], w), k


def test_one_process_resume_lays_out_legacy_absmax_by_row():
    # A one-process checkpoint from before row-blocked absmax holds one absmax row per 2-D weight; loading it lays
    # it out one row per weight row (the layout FSDP2 shards tile), and the next step matches the uninterrupted one.
    os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
    os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
    try:
        M = _load()
        _NAMES[:] = [k for k in SHAPES if k != "e"]
        model, opt = _setup(M, 1, _initial())
        for step in range(SAVE_AT):
            _step(M, model, opt, step)
        legacy = _legacy_layout(
            copy.deepcopy(opt.state_dict())
        )  # load_state_dict may alias saved tensors
        assert legacy["state"][0]["momentum_absmax"].shape == (1, 48)
        resumed, opt2 = _setup(M, 1, _full(M, model))
        opt2.load_state_dict(legacy)
        absmax = opt2.state[dict(resumed.named_parameters())["a"]]["momentum_absmax"]
        assert tuple(absmax.shape) == (48, 1)
        _step(M, model, opt, SAVE_AT)
        _step(M, resumed, opt2, SAVE_AT)
        for k, w in _full(M, model).items():
            assert torch.equal(_full(M, resumed)[k], w), k
    finally:
        _NAMES[:] = list(SHAPES)
        os.environ.pop("UNSLOTH_MUON_8BIT_MIN_NUMEL", None)
        os.environ.pop("UNSLOTH_MUON_8BIT_SR", None)
