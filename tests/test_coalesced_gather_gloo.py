# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""coalesced_full_tensors is bitwise DTensor.full_tensor() with one all_gather per bucket, and leaves the
layouts it cannot pack to the per-tensor path. CPU only: gloo torchrun ranks."""

import json
import os
import pathlib
import subprocess
import sys
import textwrap

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_HELPER = _ROOT / "unsloth" / "models" / "coalesced_gather.py"

_WORKER = """
import importlib.util, json, os, sys
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
spec = importlib.util.spec_from_file_location("cg", sys.argv[2])
cg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cg)
dist.init_process_group("gloo")
rank, W = dist.get_rank(), dist.get_world_size()
calls = [0]
orig = dist.all_gather_into_tensor
def counted(*a, **k):
    calls[0] += 1
    return orig(*a, **k)
dist.all_gather_into_tensor = counted
def raw(t):
    return t.contiguous().view(-1).view(torch.uint8)
def same(outs, fulls):
    return all(o.dtype == f.dtype and o.shape == f.shape and torch.equal(raw(o), raw(f)) for o, f in zip(outs, fulls))
def gather(ts):
    calls[0] = 0
    out = cg.coalesced_full_tensors(ts)
    return out, calls[0]
torch.manual_seed(0)
res = {}
if W == 2:
    mesh = init_device_mesh("cpu", (W,))
    cases = [((5, 3), Shard(0), torch.bfloat16), ((4, 9), Shard(1), torch.float16), ((6, 2), Replicate(), torch.float32),
             ((3,), Shard(0), torch.float64), ((7, 3), Shard(-1), torch.float32)]
    fulls = [torch.randn(s).to(dt) for s, _, dt in cases]
    dts = [distribute_tensor(f, mesh, [pl]) for f, (_, pl, _) in zip(fulls, cases)]
    out, n = gather(dts + [torch.ones(2)])
    res["one"] = [n, same(out, fulls), out[-1].shape == (2,)]
    # A lone zero-element shard makes a zero-byte bucket.
    empty = torch.randn(0, 4)
    out, n = gather([distribute_tensor(empty, mesh, [Shard(1)])])
    res["empty"] = [n, same(out, [empty])]
    # A tensor over the bucket cap alone goes per tensor; the small ones still share one bucket.
    big = torch.randn(64, 64)
    os.environ["UNSLOTH_COALESCED_GATHER_BUCKET_MB"] = "0.01"
    out, n = gather([distribute_tensor(big, mesh, [Shard(0)])] + dts[:2])
    os.environ.pop("UNSLOTH_COALESCED_GATHER_BUCKET_MB")
    res["over_cap"] = [n, same(out, [big] + fulls[:2])]
    # A mesh axis whose rank order differs from the process group's: packing would swap the rows.
    flipped = DeviceMesh("cpu", [1, 0])
    even = [torch.randn(4, 4), torch.randn(2, 6).half()]
    out, n = gather([distribute_tensor(even[0], flipped, [Shard(0)]), distribute_tensor(even[1], flipped, [Shard(1)])])
    res["flipped"] = [n, same(out, even)]
else:
    # Rank 2 holds a DTensor on a mesh it is not part of.
    sub = DeviceMesh("cpu", [0, 1])
    t = torch.randn(5, 3)
    d = distribute_tensor(t, sub, [Shard(0)])
    out, n = gather([d])
    res["outside"] = [rank, n, same(out, [t]) if rank < 2 else tuple(out[0].shape)]
json.dump(res, open(os.path.join(sys.argv[1], "rank%d.json" % rank), "w"))
dist.barrier()  # rank 2 has nothing to gather: leaving first can cut off a joining peer
dist.destroy_process_group()
"""


def _free_port():
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from _rendezvous_port import free_port
    return free_port()


def _run(tmp_path, ranks):
    script = tmp_path / "worker.py"
    script.write_text(textwrap.dedent(_WORKER))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1")
    env.pop("UNSLOTH_COALESCED_GATHER", None)
    env.pop("UNSLOTH_COALESCED_GATHER_BUCKET_MB", None)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--nproc-per-node",
        str(ranks),
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(_free_port()),
        str(script),
        str(tmp_path),
        str(_HELPER),
    ]
    r = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 300, cwd = tmp_path)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(ranks)]


def test_coalesced_full_tensors_bitwise_and_fallbacks(tmp_path):
    for res in _run(tmp_path, 2):
        assert res["one"] == [1, True, True], res
        assert res["empty"] == [0, True], res
        assert res["over_cap"] == [1, True], res
        assert res["flipped"] == [0, True], res


def test_rank_outside_the_mesh_takes_the_per_tensor_path(tmp_path):
    out = _run(tmp_path, 3)
    assert [r["outside"] for r in out] == [[0, 1, True], [1, 1, True], [2, 0, [0]]], out
