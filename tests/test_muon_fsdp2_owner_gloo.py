# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UnslothMuon on FSDP2 / HSDP row shards (Shard(0) DTensors): each 2-D weight's Newton-Schulz runs once, on an
owner rank, with two all_to_alls per round instead of DTensor collectives inside every iteration. Expert stacks
hold whole matrices per rank and step locally. The result must equal one process stepping whole matrices."""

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
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

STEPS = 3
# Uneven rows (49, 7), a weight with fewer rows than ranks (1 x 40), tall and wide, expert stacks with uneven
# expert counts, and an AdamW vector.
SHAPES = [
    (49, 32),
    (48, 48),
    (64, 16),
    (16, 48),
    (7, 24),
    (1, 40),
    (4, 16, 24),
    (3, 8, 8),
    (24, 40),
    (48,),
]
LR, WD, MOMENTUM = 0.02, 0.1, 0.95


def _load():
    path = os.path.join(ROOT, "unsloth", "optimizers", "muon.py")
    spec = importlib.util.spec_from_file_location("_muon_fsdp2_owner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _params():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(s, generator = g) * 0.1 for s in SHAPES]


def _grads(step):
    g = torch.Generator().manual_seed(100 + step)
    return [torch.randn(s, generator = g) for s in SHAPES]


def _groups(params):
    return [
        {"params": [p for p in params if p.ndim >= 2], "use_muon": True},
        {"params": [p for p in params if p.ndim < 2], "use_muon": False},
    ]


def _oracle(nesterov):
    """Muon in float64 on whole matrices (the reference the float32 steps must track)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    params = [p.double() for p in _params()]
    bufs = [torch.zeros_like(p) for p in params]
    for step in range(STEPS):
        for i, (p, g) in enumerate(zip(params, _grads(step))):
            if p.ndim < 2:
                continue
            g = g.double()
            bufs[i].lerp_(g, 1 - MOMENTUM)
            update = g.lerp(bufs[i], MOMENTUM) if nesterov else bufs[i].clone()
            mats = update.reshape(-1, *update.shape[-2:])
            out = []
            for X in mats:
                tall = X.size(0) > X.size(1)
                X = X.T if tall else X
                X = X / X.norm().clamp(min = 1e-7)
                for _ in range(5):
                    A = X @ X.T
                    X = a * X + (b * A + c * A @ A) @ X
                out.append(X.T if tall else X)
            update = torch.stack(out).reshape(update.shape)
            m, n = p.shape[-2:]
            p.mul_(1 - LR * WD).add_(update, alpha = -LR * 0.2 * max(m, n) ** 0.5)
    return params


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        if case.get("round_mb") is not None:
            os.environ["UNSLOTH_MUON_FSDP2_ROUND_MB"] = str(case["round_mb"])
        if case.get("off"):
            os.environ["UNSLOTH_MUON_FSDP2_OWNER"] = "0"
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor
        from torch.distributed.tensor.debug import CommDebugMode

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        M = _load()
        shapes = case.get("shapes", SHAPES)
        keep = [i for i, s in enumerate(SHAPES) if s in shapes]
        if case.get("hsdp"):
            mesh = init_device_mesh("cpu", (2, world // 2))
            placements = [Replicate(), Shard(0)]
        else:
            mesh = init_device_mesh("cpu", (world,))
            placements = [Shard(0)]
        whole = [torch.nn.Parameter(_params()[i].clone()) for i in keep]
        shards = [
            torch.nn.Parameter(distribute_tensor(_params()[i].clone(), mesh, placements))
            for i in keep
        ]
        kwargs = dict(lr = LR, weight_decay = WD, momentum = MOMENTUM, nesterov = case["nesterov"])
        reference = M.UnslothMuon(_groups(whole), **kwargs)
        sharded = M.UnslothMuon(_groups(shards), **kwargs)
        comms = []
        for step in range(STEPS):
            grads = [_grads(step)[i] for i in keep]
            for p, g in zip(whole, grads):
                p.grad = g.clone()
            for p, g in zip(shards, grads):
                p.grad = distribute_tensor(g.clone(), mesh, placements)
            reference.step()
            before = dict(M._SHARDED_CALLS)
            with CommDebugMode() as comm:
                sharded.step()
            comms.append((comm.get_total_counts(), M._SHARDED_CALLS["rounds"] - before["rounds"]))
        torch.save(
            {
                "whole": [p.detach().clone() for p in whole],
                "sharded": [p.detach().full_tensor() for p in shards],
                "comms": comms,
                "calls": dict(M._SHARDED_CALLS),
                "keep": keep,
            },
            os.path.join(out, f"r{rank}.pt"),
        )
        dist.destroy_process_group()
    except BaseException:
        Path(os.path.join(out, f"r{rank}.err")).write_text(traceback.format_exc())
        raise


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


CASES = {
    "fsdp2_w2": (2, dict(nesterov = True)),
    "fsdp2_w2_plain_momentum": (2, dict(nesterov = False)),
    "fsdp2_w2_tiny_rounds": (2, dict(nesterov = True, round_mb = 0.001)),
    "fsdp2_w3": (3, dict(nesterov = True)),
    "hsdp_2x2": (4, dict(nesterov = True, hsdp = True)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_row_shards_step_like_one_process(name):
    world, case = CASES[name]
    results = _launch(world, case)
    oracle = _oracle(case["nesterov"])
    first = results[0]
    for r in results:
        for whole, sharded in zip(first["whole"], r["sharded"]):
            # Same float32 Newton-Schulz on the same whole matrices: bit identical to one process.
            assert torch.equal(whole, sharded)
    start = _params()
    for i, (whole, ref) in enumerate(zip(first["whole"], oracle)):
        if whole.ndim < 2:
            continue
        update, expected = whole.double() - start[i].double(), ref - start[i].double()
        assert (update - expected).norm() <= 1e-4 * expected.norm(), SHAPES[i]
    for total, rounds in first["comms"]:
        # Two all_to_alls per round and no other collective; expert stacks and AdamW add none.
        assert rounds >= 1 and total == 2 * rounds, first["comms"]
    if case.get("round_mb") is not None:
        assert first["comms"][0][1] > 1
    owned = sum(r["calls"]["owner_matrices"] for r in results)
    # Each 2-D weight has one owner per shard group (HSDP: one per replica row).
    replicas = 2 if case.get("hsdp") else 1
    assert owned == STEPS * 7 * replicas, owned
    assert first["calls"]["local_stacks"] == STEPS * 2


def test_kill_switch_takes_dtensor_collectives_each_iteration():
    """UNSLOTH_MUON_FSDP2_OWNER=0: the DTensor Newton-Schulz (collectives inside every iteration) on the same 2-D
    weights. Same answer to float32 noise, many more collectives, and the owner path never runs."""
    shapes = [(49, 32), (48, 48), (64, 16), (16, 48), (24, 40)]
    on = _launch(2, dict(nesterov = True, shapes = shapes))
    off = _launch(2, dict(nesterov = True, shapes = shapes, off = True))
    assert off[0]["calls"]["owner_matrices"] == 0 and on[0]["calls"]["owner_matrices"] > 0
    per_step_on = on[0]["comms"][-1][0]
    per_step_off = off[0]["comms"][-1][0]
    assert per_step_on == 2 and per_step_off >= 10 * len(shapes), (per_step_on, per_step_off)
    for a, b in zip(on[0]["sharded"], off[0]["sharded"]):
        assert (a - b).norm() <= 1e-5 * a.norm()
