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
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

STEPS = 3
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
        if case.get("free_mb") is not None:
            os.environ["UNSLOTH_MUON_FSDP2_FREE_MB"] = str(case["free_mb"])
        if case.get("serial"):
            os.environ["UNSLOTH_MUON_FSDP2_OVERLAP"] = "0"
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
        replicated = case.get("replicated", ())
        shards = [
            torch.nn.Parameter(
                distribute_tensor(
                    _params()[i].clone(),
                    mesh,
                    [Replicate()] * len(placements) if SHAPES[i] in replicated else placements,
                )
            )
            for i in keep
        ]
        kwargs = dict(lr = LR, weight_decay = WD, momentum = MOMENTUM, nesterov = case["nesterov"])
        if "batched" in case:
            kwargs["batched"] = case["batched"]
        if case.get("distributed_ns"):
            kwargs["distributed_ns"] = True
        # Per weight: whether its Muon update is applied column-major (local rows > 1, so the layout is visible).
        layouts = {"whole": {}, "sharded": {}}
        ptrs = {p.data_ptr(): ("whole", i) for i, p in enumerate(whole) if p.ndim >= 2}
        ptrs.update(
            {M._local_of(p).data_ptr(): ("sharded", i) for i, p in enumerate(shards) if p.ndim >= 2}
        )
        foreach_add, add = torch._foreach_add_, torch.Tensor.add_

        def record(t, o):
            if torch.is_tensor(o) and t.data_ptr() in ptrs and o.ndim == 2 and o.size(0) > 1:
                side, i = ptrs[t.data_ptr()]
                layouts[side].setdefault(i, set()).add(o.stride(-1) != 1)

        def recorded_foreach(targets, other, *args, **kwargs):
            if isinstance(other, (list, tuple)):
                for t, o in zip(targets, other):
                    record(t, o)
            return foreach_add(targets, other, *args, **kwargs)

        def recorded(self, other, *args, **kwargs):
            record(self, other)
            return add(self, other, *args, **kwargs)

        torch._foreach_add_, torch.Tensor.add_ = recorded_foreach, recorded
        reference = M.UnslothMuon(_groups(whole), **kwargs)
        sharded = M.UnslothMuon(_groups(shards), **kwargs)
        comms, bumped = [], []
        for step in range(STEPS):
            grads = [_grads(step)[i] for i in keep]
            for p, g in zip(whole, grads):
                p.grad = g.clone()
            for p, g in zip(shards, grads):
                p.grad = distribute_tensor(g.clone(), mesh, p.placements)
            reference.step()
            before = dict(M._SHARDED_CALLS)
            versions = [p._version for p in shards]
            with CommDebugMode() as comm:
                sharded.step()
            bumped.append(all(p._version > v for p, v in zip(shards, versions)))
            comms.append((comm.get_total_counts(), M._SHARDED_CALLS["rounds"] - before["rounds"]))
        # 1-D params step with torch AdamW on each local shard: compare against torch AdamW on the same shard, as
        # torch's own elementwise lerp_/add_ can round a chunk differently from the whole tensor (Windows CPU).
        adamw = next((g for g in sharded.param_groups if not g.get("use_muon")), None)
        local, own = {}, {}
        for i, p in enumerate(shards):
            if p.ndim >= 2 or adamw is None:
                continue
            ref = (
                distribute_tensor(_params()[keep[i]].clone(), mesh, p.placements).to_local().clone()
            )
            ref = torch.nn.Parameter(ref)
            opt = torch.optim.AdamW(
                [ref],
                lr = adamw["lr"],
                betas = adamw["betas"],
                eps = adamw["eps"],
                weight_decay = adamw["weight_decay"],
                foreach = False,
            )
            for step in range(STEPS):
                ref.grad = distribute_tensor(
                    _grads(step)[keep[i]].clone(), mesh, p.placements
                ).to_local()
                opt.step()
            local[i], own[i] = M._local_of(p).detach().clone(), ref.detach().clone()
        # Muon weights: whether torch's momentum lerp on this rank's shard rounds exactly like on the whole tensor.
        # Where it does, the sharded weight must be bitwise equal to the single process one.
        chunk_exact = {}
        for i, p in enumerate(shards):
            if p.ndim < 2:
                continue
            buf_whole = torch.zeros(SHAPES[keep[i]])
            buf_local = torch.zeros_like(M._local_of(p))
            exact = True
            for step in range(STEPS):
                g_whole = _grads(step)[keep[i]]
                g_local = distribute_tensor(g_whole.clone(), mesh, p.placements).to_local()
                buf_whole.lerp_(g_whole, 1 - MOMENTUM)
                buf_local.lerp_(g_local, 1 - MOMENTUM)
                pairs = [(buf_whole, buf_local)]
                if case["nesterov"]:
                    pairs.append(
                        (g_whole.lerp(buf_whole, MOMENTUM), g_local.lerp(buf_local, MOMENTUM))
                    )
                for w, l in pairs:
                    exact &= torch.equal(
                        distribute_tensor(w.clone(), mesh, p.placements).to_local(), l
                    )
            chunk_exact[i] = exact
        torch.save(
            {
                "local": local,
                "own": own,
                "chunk_exact": chunk_exact,
                "whole": [p.detach().clone() for p in whole],
                "sharded": [p.detach().full_tensor() for p in shards],
                "comms": comms,
                "bumped": bumped,
                "calls": dict(M._SHARDED_CALLS),
                "keep": keep,
                "layouts": layouts,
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
    # 4 ranks: the 3-expert stack leaves rank 3 with an empty local stack.
    "fsdp2_w4": (4, dict(nesterov = True)),
    "fsdp2_w4_unbatched": (4, dict(nesterov = True, batched = False)),
    "fsdp2_w2_serial": (2, dict(nesterov = True, serial = True)),
    "fsdp2_w3_tiny_rounds_serial": (3, dict(nesterov = True, round_mb = 0.001, serial = True)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_row_shards_step_like_one_process(name):
    world, case = CASES[name]
    results = _launch(world, case)
    oracle = _oracle(case["nesterov"])
    first = results[0]
    for r in results:
        for i, (whole, sharded) in enumerate(zip(first["whole"], r["sharded"])):
            if whole.ndim < 2:
                # torch AdamW on a shard: bitwise vs torch AdamW on the same shard, close to the whole tensor step.
                assert torch.equal(r["local"][i], r["own"][i]), SHAPES[i]
                assert (whole - sharded).norm() <= 1e-6 * whole.norm(), SHAPES[i]
            elif all(q["chunk_exact"][i] for q in results):
                assert torch.equal(whole, sharded), SHAPES[i]
            else:
                # Only torch's own momentum lerp rounds the shard differently: one ulp, carried through 3 steps.
                assert (whole - sharded).norm() <= 1e-5 * whole.norm(), SHAPES[i]
    # A strided and a contiguous CPU add can round differently (Windows CPU builds), so layouts must match.
    for r in results:
        layouts = r["layouts"]
        assert layouts["sharded"] and all(
            layouts["sharded"][i] == layouts["whole"][i] for i in layouts["sharded"]
        ), layouts
    assert any(True in v for v in first["layouts"]["whole"].values()), first["layouts"]
    start = _params()
    for i, (whole, ref) in enumerate(zip(first["whole"], oracle)):
        if whole.ndim < 2:
            continue
        update, expected = whole.double() - start[i].double(), ref - start[i].double()
        assert (update - expected).norm() <= 1e-4 * expected.norm(), SHAPES[i]
    for total, rounds in first["comms"]:
        assert rounds >= 1 and total == 2 * rounds, first["comms"]
    if case.get("round_mb") is not None:
        assert first["comms"][0][1] > 1
    owned = sum(r["calls"]["owner_matrices"] for r in results)
    replicas = 2 if case.get("hsdp") else 1
    assert owned == STEPS * 7 * replicas, owned
    assert first["calls"]["local_stacks"] == STEPS * 2
    assert all(all(r["bumped"]) for r in results)


def test_kill_switch_takes_dtensor_collectives_each_iteration():
    shapes = [(49, 32), (48, 48), (64, 16), (16, 48), (24, 40)]
    on = _launch(2, dict(nesterov = True, shapes = shapes))
    off = _launch(2, dict(nesterov = True, shapes = shapes, off = True))
    assert off[0]["calls"]["owner_matrices"] == 0 and on[0]["calls"]["owner_matrices"] > 0
    per_step_on = on[0]["comms"][-1][0]
    per_step_off = off[0]["comms"][-1][0]
    assert per_step_on == 2 and per_step_off >= 10 * len(shapes), (per_step_on, per_step_off)
    for a, b in zip(on[0]["sharded"], off[0]["sharded"]):
        assert (a - b).norm() <= 1e-5 * a.norm()


@pytest.mark.parametrize(
    "world, case",
    [
        (2, dict(nesterov = True)),
        (3, dict(nesterov = True, round_mb = 0.001)),
        (4, dict(nesterov = False, hsdp = True)),
    ],
)
def test_overlapped_reply_matches_serial(world, case):
    # Local expert stacks step while the last owner reply is in flight: same weights as applying it first.
    overlapped = _launch(world, case)
    serial = _launch(world, dict(case, serial = True))
    for a, b in zip(overlapped, serial):
        assert a["calls"].pop("deferred_replies") > 0 and b["calls"].pop("deferred_replies") == 0
        assert a["calls"] == b["calls"]
        for x, y in zip(a["sharded"], b["sharded"]):
            assert torch.equal(x, y)


@pytest.mark.parametrize("free_mb, deferred", [(1e-6, False), (1e6, True)])
def test_reply_overlap_only_when_the_local_step_fits(free_mb, deferred):
    # A tight budget applies the last owner reply before the local expert stacks step (freeing it first); an
    # ample one overlaps them. Same weights either way.
    results = _launch(2, dict(nesterov = True, free_mb = free_mb))
    for r in results:
        assert r["calls"]["deferred_replies"] == (STEPS if deferred else 0), r["calls"]
        for whole, sharded in zip(results[0]["whole"], r["sharded"]):
            assert torch.equal(whole, sharded)


def test_reply_tail_guard_and_planner_price(monkeypatch):
    M = _load()
    monkeypatch.delenv("UNSLOTH_MUON_FSDP2_OVERLAP", raising = False)
    monkeypatch.setenv("UNSLOTH_MUON_FSDP2_FREE_MB", "1")
    assert M._reply_tail_fits(torch.device("cpu"), 1 << 19)
    assert not M._reply_tail_fits(torch.device("cpu"), 2 << 20)
    monkeypatch.delenv("UNSLOTH_MUON_FSDP2_FREE_MB")
    assert M._reply_tail_fits(torch.device("cpu"), 1 << 40)  # no budget on CPU: no guard
    shapes = [s for s in SHAPES if len(s) == 2]
    tail = M.owner_gather_peak_bytes(shapes, 2, "cpu", reply_tail = True)
    owners = M._assign_owners(shapes, 2)
    rounds = M._owner_rounds(shapes, owners, 2, torch.float32)
    expected = max(
        sum((M._row_spans(shapes[i][0], 2)[r][1] - M._row_spans(shapes[i][0], 2)[r][0]) * shapes[i][1]
            for o in rounds[-1] for i in o) * 4
        + sum(shapes[i][0] * shapes[i][1] for i in rounds[-1][r]) * 4
        for r in range(2)
    )  # fmt: skip
    assert tail == expected > 0
    monkeypatch.setenv("UNSLOTH_MUON_FSDP2_OVERLAP", "0")
    assert M.owner_gather_peak_bytes(shapes, 2, "cpu", reply_tail = True) == 0
    counts = {((16, 24), torch.float32): 2}
    assert M.local_stacks_peak_bytes(counts) == max(
        2 * (16 * 24 * 4 * 3 + 2 * 16 * 16 * 4), M._ns_stack_bytes(2, 16, 24, 4, 4)[0]
    )
    # One wide fp16 matrix: fp32 input, fp32 normalized copy and its fp16 cast (80 MiB), not the 68 MiB stack form.
    assert M.local_stacks_peak_bytes({((1024, 8192), torch.float16): 1}) >= 80 << 20


def test_replicated_dtensor_keeps_the_serial_reply_order():
    # A replicated DTensor leftover sends the group through the per-matrix fallback (whole stacked outputs, no
    # chunk cap): the reply is applied first even with ample memory.
    shapes = [s for s in SHAPES if len(s) != 3]
    case = dict(nesterov = True, shapes = shapes, replicated = [(48, 48)], free_mb = 1e6)
    results = _launch(2, case)
    for r in results:
        assert r["calls"]["deferred_replies"] == 0, r["calls"]
        for whole, sharded in zip(results[0]["whole"], r["sharded"]):
            assert torch.equal(whole, sharded)


def test_unbatched_keeps_the_serial_reply_order():
    # Unbatched steps stack whole expert outputs (no chunk cap): never deferred, and the planner prices no tail.
    for r in _launch(2, dict(nesterov = True, batched = False, free_mb = 1e6)):
        assert r["calls"]["deferred_replies"] == 0, r["calls"]
        for whole, sharded in zip(r["whole"], r["sharded"]):
            assert torch.equal(whole, sharded)
    M = _load()
    shapes = [s for s in SHAPES if len(s) == 2]
    assert M.owner_gather_peak_bytes(shapes, 2, "cpu", batched = False, reply_tail = True) == 0


def test_deferred_flush_runs_each_finish_once_in_order():
    # _graph_step flushes before building a CUDA graph plan; the caller's flush after the step then runs nothing.
    M = _load()
    ran = []
    deferred = M._Deferred()
    deferred.extend([lambda: ran.append("reply"), lambda: ran.append("bump")])
    deferred.flush()
    deferred.flush()
    assert ran == ["reply", "bump"] and not deferred


def test_distributed_ns_keeps_the_serial_reply_order():
    # distributed_ns gathers world-sized buffers the local estimate does not price: never deferred.
    for r in _launch(2, dict(nesterov = True, distributed_ns = True, free_mb = 1e6)):
        assert r["calls"]["deferred_replies"] == 0, r["calls"]
        for whole, sharded in zip(r["whole"], r["sharded"]):
            assert (whole - sharded).norm() <= 1e-5 * whole.norm()


def test_earlier_mesh_replies_land_before_the_next_mesh():
    # Several owner meshes (or CPU-offloaded shards): only the last reply may stay in flight.
    M = _load()

    class Shard:
        def __init__(self, device):
            self.device = device

        def to_local(self):
            return torch.empty(0, device = self.device)

    seen, deferred = [], M._Deferred()

    class Fake:
        def _owner_ns_mesh(self, group, mesh, dim, host, items, lr, sr_steps, deferred):
            seen.append(len(deferred))
            deferred.append(lambda: None)

    members = [(Shard("cpu"), None, None, (mesh, 0)) for mesh in ("a", "b", "c")]
    M.UnslothMuon._owner_ns(Fake(), {}, members, 0.1, {}, deferred)
    assert seen == [0, 0, 0] and len(deferred) == 1
