# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muon FSDP2 owner-gather rounds: the memory planners' price of the round buffers matches the allocator, and a
free-memory budget below it splits the rounds (agreed across ranks) with bit identical results."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pp_native_gloo import _free_port  # noqa: E402

STEPS = 4
# min(m, n) < 256 or aspect < 1.5: the direct Newton-Schulz form (the CPU Gram form is not what GPUs run).
SHAPES = [(320, 256), (256, 256), (512, 128), (200, 300), (96, 640), (300, 100), (255, 129)] * 3


def _load(name):
    path = os.path.join(ROOT, "unsloth", "optimizers", name + ".py")
    spec = importlib.util.spec_from_file_location("_g837_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _allocator_peak(prof):
    """Peak live CPU allocator bytes inside the profiled region (allocations minus frees, in time order)."""
    events = [
        e
        for e in prof.profiler.kineto_results.events()
        if e.name() == "[memory]" and e.device_type() == torch.autograd.DeviceType.CPU
    ]
    events.sort(key = lambda e: e.start_ns())
    live = peak = 0
    for e in events:
        live += e.nbytes()
        peak = max(peak, live)
    return peak


class _ReleasedWork:
    """Work handle whose wait() also waits until gloo's own thread has let go of the buffers. That thread drops its
    reference a moment after wait() returns; if it is the last one, it frees the buffer, the profiler (main thread
    only) misses that, and the buffer counts as live for the rest of the step."""

    def __init__(self, work, buffers, counts):
        self.work, self.buffers, self.counts = work, buffers, counts

    def wait(self):
        self.work.wait()
        self.work = None
        deadline = time.monotonic() + 60
        while any(b._use_count() > c for b, c in zip(self.buffers, self.counts)):
            assert time.monotonic() < deadline, "gloo still holds a buffer of a finished all_to_all"
            time.sleep(0.0005)


def _release_on_wait(dist):
    real = dist.all_to_all_single

    def all_to_all_single(recv, send, *args, **kwargs):
        counts = [recv._use_count(), send._use_count()]
        # Holds the buffers until the caller drops the handle, as the real one does.
        return _ReleasedWork(real(recv, send, *args, **kwargs), (recv, send), counts)

    dist.all_to_all_single = all_to_all_single


def _worker(rank, world, port, out, case):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        for key, value in case.get("env", {}).items():
            os.environ[key] = str(value)
        if case.get("free_mb") is not None:
            os.environ["UNSLOTH_MUON_FSDP2_FREE_MB"] = str(case["free_mb"][rank])
        torch.set_num_threads(1)
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        _release_on_wait(dist)
        M = _load("muon")
        if case.get("stack_bytes"):
            M._STACK_BYTES["cpu"] = case["stack_bytes"][rank]
        shapes = case.get("shapes", SHAPES)
        mesh = init_device_mesh("cpu", (world,))
        g = torch.Generator().manual_seed(0)
        start = [torch.randn(s, generator = g) * 0.1 for s in shapes]
        whole = [torch.nn.Parameter(t.clone()) for t in start]
        shards = [torch.nn.Parameter(distribute_tensor(t.clone(), mesh, [Shard(0)])) for t in start]
        kwargs = dict(
            lr = 0.02,
            weight_decay = 0.1,
            nesterov = case.get("nesterov", True),
            batched = case.get("batched", True),
        )
        reference = M.UnslothMuon([{"params": whole, "use_muon": True}], **kwargs)
        sharded = M.UnslothMuon([{"params": shards, "use_muon": True}], **kwargs)
        peaks = []
        for step in range(STEPS):
            gen = torch.Generator().manual_seed(100 + step)
            grads = [torch.randn(s, generator = gen) for s in shapes]
            for p, grad in zip(whole, grads):
                p.grad = grad.clone()
            for p, grad in zip(shards, grads):
                p.grad = distribute_tensor(grad.clone(), mesh, [Shard(0)])
            reference.step()
            with torch.profiler.profile(
                activities = [torch.profiler.ProfilerActivity.CPU], profile_memory = True
            ) as prof:
                sharded.step()
            peaks.append(_allocator_peak(prof))
        estimate = M.owner_gather_peak_bytes(
            shapes, world, "cpu", nesterov = kwargs["nesterov"], batched = kwargs["batched"]
        )
        ladder = M._round_ladder(
            shapes, M._assign_owners(shapes, world), world, torch.device("cpu"), torch.float32,
            torch.float32, 0, kwargs["batched"], None, M._round_bytes(),
        )  # fmt: skip
        S = _load("state_size")
        planned = S.muon_workspace_bytes(
            shards,
            options = {"nesterov": kwargs["nesterov"], "batched": kwargs["batched"]},
            world = world,
        )
        torch.save(
            {
                "peaks": peaks,
                "estimate": estimate,
                "planned": planned,
                "ladder": [(size, peak) for size, peak, _ in ladder],
                "whole": [p.detach().clone() for p in whole],
                "sharded": [p.detach().full_tensor() for p in shards],
                "calls": dict(M._SHARDED_CALLS),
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


def _measured(results):
    # Step 0 also allocates the momentum buffers (optimizer state, priced separately): steps 1+ only.
    return max(statistics.median(r["peaks"][1:]) for r in results)


ESTIMATE_CASES = {
    "w2": (2, {}),
    "w2_small_rounds": (2, dict(env = {"UNSLOTH_MUON_FSDP2_ROUND_MB": 0.6})),
    "w2_unbatched": (2, dict(batched = False)),
    "w4": (4, {}),
    "w4_small_rounds": (4, dict(env = {"UNSLOTH_MUON_FSDP2_ROUND_MB": 0.6})),
}


@pytest.mark.parametrize("name", list(ESTIMATE_CASES))
def test_round_estimate_matches_allocator_peak(name):
    world, case = ESTIMATE_CASES[name]
    results = _launch(world, case)
    measured, estimate = _measured(results), results[0]["estimate"]
    assert abs(estimate - measured) <= 0.10 * measured, (estimate, measured)
    # The auto-fit price of the same weights (no AdamW group here) is the owner-round peak.
    assert results[0]["planned"] == estimate
    for r in results:
        for a, b in zip(r["whole"], r["sharded"]):
            assert torch.equal(a, b)


@pytest.mark.parametrize("world", [2, 4])
def test_small_free_memory_splits_rounds_bit_identical(world):
    default = _launch(world, {})
    ladder = default[0]["ladder"]
    assert ladder[0][1] == default[0]["estimate"] and len(ladder) > 2
    # Between the finest split and the default: one rank is short of memory, the others are not, and every
    # rank must take the same split rounds.
    tight = (ladder[0][1] + ladder[-1][1]) // 2
    free = [1e6] * world
    free[world - 1] = tight / (1 << 20)
    split = _launch(world, dict(free_mb = free))
    calls = split[0]["calls"]
    assert calls["guards"] == STEPS and calls["split_steps"] == STEPS, calls
    assert all(r["calls"]["rounds"] == calls["rounds"] for r in split)
    assert calls["rounds"] > default[0]["calls"]["rounds"], (calls, default[0]["calls"])
    chosen = next(peak for _, peak in ladder if peak <= tight)
    measured = _measured(split)
    assert measured <= tight and abs(measured - chosen) <= 0.10 * measured, (
        measured,
        chosen,
        tight,
    )
    # Below even one weight per owner per round: the finest split, no error.
    floor = _launch(world, dict(free_mb = [ladder[-1][1] / 2 / (1 << 20)] * world))
    for d, s, f in zip(default, split, floor):
        for a, b, c, w in zip(d["sharded"], s["sharded"], f["sharded"], s["whole"]):
            assert torch.equal(a, b) and torch.equal(b, c) and torch.equal(c, w)


def test_ample_free_memory_keeps_rounds():
    default = _launch(2, {})
    roomy = _launch(2, dict(free_mb = [1e6, 1e6]))
    assert roomy[0]["calls"]["guards"] == STEPS and roomy[0]["calls"]["split_steps"] == 0
    assert roomy[0]["calls"]["rounds"] == default[0]["calls"]["rounds"]


def test_ranks_with_different_stack_caps_agree_on_rounds():
    # Rank 0 stacks 32 weights per Newton-Schulz call, rank 1 one: their own peaks pick 4 vs 1 rounds at 3 MB.
    case = dict(shapes = [(128, 128)] * 32, stack_bytes = [1 << 27, 1], free_mb = [3e6 / (1 << 20)] * 2)
    results = _launch(2, case)
    assert results[0]["calls"]["rounds"] == results[1]["calls"]["rounds"] == 4 * STEPS
    for r in results:
        for a, b in zip(r["whole"], r["sharded"]):
            torch.testing.assert_close(a, b)


def test_planner_prices_owner_rounds_only_under_fsdp2():
    M = _load("muon")
    assert M.owner_gather_peak_bytes(SHAPES, 1, "cpu") == 0
    os.environ["UNSLOTH_MUON_FSDP2_OWNER"] = "0"
    try:
        assert M.owner_gather_peak_bytes(SHAPES, 2, "cpu") == 0
    finally:
        del os.environ["UNSLOTH_MUON_FSDP2_OWNER"]
    owners = M._assign_owners(SHAPES, 2)
    ladder = M._round_ladder(
        SHAPES, owners, 2, torch.device("cpu"), torch.float32, torch.float32, 0, True, None, 1 << 20
    )
    peaks = [peak for _, peak, _ in ladder]
    assert len(ladder) > 1 and peaks[-1] < peaks[0]
    assert all(len(o) <= 1 for r in ladder[-1][2] for o in r)
