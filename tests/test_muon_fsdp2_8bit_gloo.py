# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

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

STEPS = 3
# 2-D rows a multiple of 256 wide and expert stacks take 8-bit momentum per shard; (40, 100) is not
# 256-aligned and keeps float32 momentum.
SHAPES = [(48, 256), (7, 512), (64, 256), (40, 100), (4, 16, 24), (3, 8, 40), (5, 256)]
EIGHT = [True, True, True, False, True, True, True]


def _load():
    # A bare package around the optimizers folder: muon imports its 8-bit sibling relatively.
    name, folder = "_muon_fsdp2_8bit_pkg", os.path.join(ROOT, "unsloth", "optimizers")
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


def _params():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(s, generator = g) * 0.1 for s in SHAPES]


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator = g) for s in SHAPES]


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        os.environ["UNSLOTH_MUON_8BIT_MIN_NUMEL"] = "0"
        # The CPU fallback draws its stochastic rounding per call: round to nearest for a bitwise comparison.
        os.environ["UNSLOTH_MUON_8BIT_SR"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        M = _load()
        if case.get("planner"):
            _price_shard1(M, rank, world, out)
            dist.destroy_process_group()
            return
        if case.get("hsdp"):
            mesh = init_device_mesh("cpu", (2, world // 2))
            placements = [Replicate(), Shard(0)]
        else:
            mesh = init_device_mesh("cpu", (world,))
            placements = [Shard(0)]
        whole = [torch.nn.Parameter(p.clone()) for p in _params()]
        shards = [
            torch.nn.Parameter(distribute_tensor(p.clone(), mesh, placements)) for p in _params()
        ]
        kwargs = dict(
            lr = 0.02, weight_decay = 0.1, momentum = 0.95, nesterov = case["nesterov"],
            momentum_8bit = True,
        )  # fmt: skip
        if case.get("fused"):
            # A rank boundary cuts through the second projection. Split only after gathering.
            spec = (0, [slice(0, 16), slice(16, 48)])
            kwargs["fused_blocks"] = {id(p): spec for p in (whole[0], shards[0])}
        reference = M.UnslothMuon([{"params": whole, "use_muon": True}], **kwargs)
        # The weight that keeps float32 momentum when sharded is compared with a float32 one-process step.
        whole32 = [torch.nn.Parameter(p.clone()) for p in _params()]
        reference32 = M.UnslothMuon(
            [{"params": whole32, "use_muon": True}], **dict(kwargs, momentum_8bit = False)
        )
        sharded = M.UnslothMuon([{"params": shards, "use_muon": True}], **kwargs)
        # A compiled step runs the sharded 8-bit momentum eagerly (tracing skips the row-shard path).
        step_sharded = (
            torch.compile(sharded.step, backend = "eager") if case.get("compiled") else sharded.step
        )
        for step in range(STEPS):
            for p, w, g in zip(shards, whole, _grads(step)):
                w.grad = g.clone()
                p.grad = distribute_tensor(g.clone(), mesh, placements)
            for w, g in zip(whole32, _grads(step)):
                w.grad = g.clone()
            reference32.step()
            reference.step()
            step_sharded()
        states = []
        for p, w in zip(shards, whole):
            s, r = sharded.state[p], reference.state[w]
            if "momentum_q" in s:
                states.append(
                    dict(
                        codes = s["momentum_q"].full_tensor(), ref_codes = r["momentum_q"],
                        absmax = s["momentum_absmax"].full_tensor().flatten(),
                        ref_absmax = r["momentum_absmax"].flatten(),
                        dtensor = all(M._is_dtensor(s[k]) for k in ("momentum_q", "momentum_absmax")),
                    )
                )  # fmt: skip
            else:
                states.append(dict(full = s["momentum_buffer"].full_tensor()))
        torch.save(
            {
                "whole": [
                    (w if eight else w32).detach().clone()
                    for w, w32, eight in zip(whole, whole32, EIGHT)
                ],
                "sharded": [p.detach().full_tensor() for p in shards],
                "states": states,
                "calls": dict(M._SHARDED_CALLS),
            },
            os.path.join(out, f"r{rank}.pt"),
        )
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


def _price_shard1(M, rank, world, out):
    # A custom placement (Shard(1)) keeps float32 momentum at runtime; the planner prices that, not 8-bit.
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    spec = importlib.util.spec_from_file_location(
        "_muon_fsdp2_8bit_pkg.state_size",
        os.path.join(ROOT, "unsloth", "optimizers", "state_size.py"),
    )
    size = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = size
    spec.loader.exec_module(size)
    mesh = init_device_mesh("cpu", (world,))
    priced, actual = [], []
    for placement in (Shard(0), Shard(1)):
        p = torch.nn.Parameter(distribute_tensor(torch.randn(8, 256), mesh, [placement]))
        opt = M.UnslothMuon([{"params": [p], "use_muon": True}], momentum_8bit = True)
        p.grad = distribute_tensor(torch.ones(8, 256), mesh, [placement])
        opt.step()
        fn = size.state_bytes_fn("muon", world = world, options = {"momentum_8bit": True})
        priced.append(fn(p) // world)
        actual.append(
            sum(
                M._local_of(v).nbytes
                for v in opt.state[p].values()
                if torch.is_tensor(v) and v.ndim
            )
        )
    torch.save({"priced": priced, "actual": actual}, os.path.join(out, f"r{rank}.pt"))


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


@pytest.mark.parametrize(
    "world, case",
    [
        (2, dict(nesterov = True)),
        (2, dict(nesterov = False)),
        (3, dict(nesterov = True)),
        # 4 ranks: the 3-expert stack leaves rank 3 without experts, (5, 256) leaves it without rows.
        (4, dict(nesterov = True)),
        (4, dict(nesterov = True, hsdp = True)),
        (2, dict(nesterov = True, compiled = True)),
        pytest.param(2, dict(nesterov = True, fused = True), id = "fused-rows"),
    ],
)
def test_sharded_8bit_momentum_matches_one_process(world, case):
    results = _launch(world, case)
    for r in results:
        for shape, eight, whole, sharded in zip(SHAPES, EIGHT, r["whole"], r["sharded"]):
            if case.get("compiled") and not eight:
                # Traced float32 DTensor Newton-Schulz, not the owner gather: same math, other rounding.
                torch.testing.assert_close(sharded, whole, rtol = 1e-4, atol = 1e-5)
                continue
            assert torch.equal(whole, sharded), shape
        for shape, eight, st in zip(SHAPES, EIGHT, r["states"]):
            assert ("codes" in st) == eight, shape
            if eight:
                assert st["dtensor"] and st["codes"].dtype == torch.int8
                assert torch.equal(st["codes"], st["ref_codes"]), shape
                assert torch.equal(st["absmax"], st["ref_absmax"]), shape
    assert results[0]["calls"]["owner_matrices"] > 0 and results[0]["calls"]["local_stacks"] > 0
    if case.get("compiled"):
        assert all(r["calls"]["deferred_replies"] == STEPS for r in results), results[0]["calls"]
        return
    # 8-bit shards keep the owner reply in flight while the local stacks step, as float32 ones do: each step has a
    # float32 call (the unaligned weight) and an 8-bit call, both deferring their reply.
    assert all(r["calls"]["deferred_replies"] == 2 * STEPS for r in results), results[0]["calls"]


def test_planner_prices_non_row_shards_at_full_momentum():
    for r in _launch(2, dict(planner = True)):
        # Shard(0): 4 rows of codes + one absmax each; Shard(1): float32 momentum of the local 8 x 128 columns.
        assert r["actual"] == [4 * 256 + 4 * 4, 8 * 128 * 4], r
        assert r["priced"] == r["actual"], r
