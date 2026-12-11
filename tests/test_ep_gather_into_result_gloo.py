# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""EP expert gather on gloo (2 ranks): a one-group, leading-axis stack is received straight into the result
tensor (no per-rank receive tensors beside a concatenated copy), bitwise equal to the 1-GPU tensor for float32
and e8m0, padded or not, to rank 0, to rank 1 and on every rank. A grouped dim-1 stack keeps the reorder."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402

import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

EP, PER, COLS, E_PAD = 2, 2, 3, 4
_DTYPES = ["float32"] + (["float8_e8m0fnu"] if hasattr(torch, "float8_e8m0fnu") else [])


def _bytes_of(t):
    return t.view(torch.uint8) if t.dtype == getattr(torch, "float8_e8m0fnu", None) else t


def _watch(dist, seen):
    """Record the storages the gathers receive into (the result is added by the caller)."""
    names = ("all_gather", "all_gather_into_tensor", "all_gather_single", "gather")
    real = {k: getattr(dist, k) for k in names if hasattr(dist, k)}

    def all_gather(out, *a, **k):
        seen.extend(t.untyped_storage() for t in out)
        return real["all_gather"](out, *a, **k)

    def all_gather_into_tensor(out, *a, **k):
        seen.append(out.untyped_storage())
        return real["all_gather_into_tensor"](out, *a, **k)

    def all_gather_single(out, *a, **k):
        seen.append(out.untyped_storage())
        return real["all_gather_single"](out, *a, **k)

    def gather(
        t,
        out = None,
        *a,
        **k,
    ):
        if out is not None:
            seen.extend(p.untyped_storage() for p in out)
        return real["gather"](t, out, *a, **k)

    dist.all_gather, dist.all_gather_into_tensor, dist.gather = (
        all_gather,
        all_gather_into_tensor,
        gather,
    )
    if "all_gather_single" in real:
        dist.all_gather_single = all_gather_single
    return lambda: [setattr(dist, k, v) for k, v in real.items()]


def _distinct_bytes(storages):
    return sum({s.data_ptr(): s.nbytes() for s in storages}.values())


def _case(rank, dtype_name):
    import torch.distributed as dist

    epn = load_models_module("ep_native")
    dtype = getattr(torch, dtype_name)
    out = {"module": epn.__file__, "rows": []}
    for experts in (3, 4):
        # The 1-GPU stack padded to E_PAD experts of PER rows each; this rank holds a strided copy of its rows.
        whole = torch.arange(E_PAD * PER * COLS, dtype = torch.uint8).view(E_PAD * PER, COLS) + 7
        rows = whole.shape[0] // EP
        mine = whole[rank * rows : (rank + 1) * rows].T.contiguous().T  # non-contiguous
        want = whole[: experts * PER]
        if dtype_name == "float32":
            mine, want = mine.float(), want.float()
        else:
            mine, want = mine.view(dtype), want.view(dtype)
        assert not mine.is_contiguous()
        setattr(mine, epn._EP, (0, 1, PER, experts, E_PAD, EP))
        for dst in (None, 0, 1):
            seen = []
            undo = _watch(dist, seen)
            try:
                got = epn._gather_expert(mine, None, dst = dst)
            finally:
                undo()
            receives = dst is None or dst == rank
            row = {"experts": experts, "dst": dst, "none": got is None}
            if receives and got is not None:
                seen.append(got.untyped_storage())
                row["equal"] = got.dtype == dtype and torch.equal(_bytes_of(got), _bytes_of(want))
                row["bytes"] = _distinct_bytes(seen)
                row["result_bytes"] = E_PAD * PER * COLS * want.element_size()
            out["rows"].append(row)
    # Grouped dim-1 control: (rows, groups * E_PAD) with each rank holding per group its contiguous experts.
    whole = torch.arange(COLS * 2 * E_PAD, dtype = torch.float32).view(COLS, 2 * E_PAD)
    per_rank = E_PAD // EP
    mine = torch.cat(
        [
            whole[:, g * E_PAD + rank * per_rank : g * E_PAD + (rank + 1) * per_rank]
            for g in range(2)
        ],
        1,
    )
    setattr(mine, epn._EP, (1, 2, 1, 3, E_PAD, EP))
    want = torch.cat([whole[:, g * E_PAD : g * E_PAD + 3] for g in range(2)], 1)
    got = epn._gather_expert(mine, None)
    out["grouped"] = torch.equal(got, want)
    dist.barrier()
    return out


def _worker(rank, port, tmp, dtype_name):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(EP)
    )
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = EP, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        torch.save(_case(rank, dtype_name), os.path.join(tmp, f"r{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _run(dtype_name):
    from tests._rendezvous_port import free_port
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        port = free_port()
        procs = [ctx.Process(target = _worker, args = (r, port, tmp, dtype_name)) for r in range(EP)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        assert [p.exitcode for p in procs] == [0] * EP
        return [torch.load(os.path.join(tmp, f"r{r}.pt"), weights_only = False) for r in range(EP)]


def test_ep_leading_axis_gather_lands_in_result_bitwise():
    for dtype_name in _DTYPES:
        results = _run(dtype_name)
        print("EP_GATHER_INTO_RESULT", dtype_name, results)
        for rank, r in enumerate(results):
            assert r["grouped"], r
            for row in r["rows"]:
                receives = row["dst"] is None or row["dst"] == rank
                assert row["none"] == (not receives), row
                if receives:
                    assert row["equal"], row
                    # One padded result tensor is all a receiving rank holds (was the parts plus a copy).
                    assert row["bytes"] == row["result_bytes"], row
