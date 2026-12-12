# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""8-bit Muon momentum restored as dense state from a sharded checkpoint (_q8_local_dequantize): every rank's
shard decodes to exactly the slice of the whole-tensor decode, for row and expert shards (block decoder on the
saved scale blocks), legacy flat scales starting on or inside a block, column shards and empty shards."""

import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init  # noqa: E402
from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402

_LEVELS = 127.0
BLOCK = 256

# (shape, absmax layout, shard dim)
_CASES = [
    ((9, 300), "per_row", 0),  # rows 5 / 4, width not a multiple of 256
    ((9, 300), "flat", 0),  # second shard starts inside a block: index decoder
    ((8, 512), "flat", 0),  # both shards block aligned
    ((3, 4, 70), "per_row", 0),  # expert stack
    ((3, 4, 70), "flat", 0),
    ((6, 512), "per_row", 1),  # column shards: index decoder
    ((1, 640), "per_row", 0),  # second shard empty
    ((1, 640), "flat", 0),
]


def _reference(codes, absmax, layout):
    """Whole-tensor decode: scale per code from its block (per row/matrix, or over the flat tensor)."""
    k = codes.shape[0] if layout == "per_row" else 1
    flat = codes.reshape(k, -1).float()
    idx = torch.arange(flat.shape[1]) // BLOCK
    return (flat * (absmax[:, idx] / _LEVELS)).reshape(codes.shape)


def _case(rank, world):
    native = _load_native()
    _load_adamw_4bit()  # also stubs the unsloth.optimizers package the decoder imports from
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    mesh = init_device_mesh("cpu", (world,))
    bad = []
    for i, (shape, layout, dim) in enumerate(_CASES):
        g = torch.Generator().manual_seed(i)
        full = torch.randint(-127, 128, shape, dtype = torch.int8, generator = g)
        k = shape[0] if layout == "per_row" else 1
        n = full.numel() // k
        absmax = torch.rand(k, -(-n // BLOCK), generator = g) + 0.1
        codes = distribute_tensor(full, mesh, [Shard(dim)])
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            got = native._q8_local_dequantize(codes, absmax, dtype)
            want = distribute_tensor(
                _reference(full, absmax, layout).to(dtype), mesh, [Shard(dim)]
            ).to_local()
            if got.shape != want.shape or got.dtype != dtype or not torch.equal(got, want):
                bad.append((i, str(dtype)))
    return {"bad": bad}


def _worker(rank, world, port, out):
    dist = _init(rank, world, port, timeout = 120)
    try:
        out.put((rank, _case(rank, world)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_resumed_8bit_muon_momentum_decodes_exactly():
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, 2, port, out)) for r in range(2)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = 300)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == [0, 1], results
    for rank, r in results.items():
        assert "crash" not in r, r["crash"]
        assert r["bad"] == [], (rank, r)
