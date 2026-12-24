# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
from test_fsdp2_native_units import _load_native  # noqa: E402

_SHAPES = ((64, 256), (65, 259), (3, 512), (1, 1024))


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.w = torch.nn.ParameterList(torch.nn.Parameter(torch.randn(s) * 0.1) for s in _SHAPES)
        self.bias = torch.nn.Parameter(torch.zeros(16))

    def forward(self, x):
        return (
            sum((w * x[: w.shape[0], : w.shape[1]]).square().sum() for w in self.w)
            + self.bias.sum()
        )


def _gathered_bytes(fn):
    from torch.utils._python_dispatch import TorchDispatchMode

    total = [0]
    received = [0]

    def nbytes(x):
        if torch.is_tensor(x):
            return x.numel() * x.element_size()
        if isinstance(x, (list, tuple)):
            return sum(nbytes(y) for y in x)
        return 0

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            name = str(func)
            if "c10d.gather_" in name and len(args) > 1:
                total[0] += nbytes(args[1])
                received[0] += nbytes(args[0])
            elif "allgather" in name and "c10d." in name and len(args) > 1:
                total[0] += nbytes(args[1])
                received[0] += nbytes(args[0])
            elif "all_gather_into_tensor" in name:
                total[0] += nbytes(args[0])
            return func(*args, **(kwargs or {}))

    with Count():
        out = fn()
    return out, total[0], received[0]


def _case(rank, world):
    import bitsandbytes as bnb
    from torch.distributed.fsdp import fully_shard

    _load_native()
    from unsloth.models import fsdp2_bnb_optim as B

    model = _Net()
    fully_shard(model)
    opt = bnb.optim.AdamW8bit(model.parameters(), lr = 1e-2, min_8bit_size = 256)
    assert B.localize_bnb_optimizer(opt)
    x = torch.randn(80, 1024, generator = torch.Generator().manual_seed(rank))
    for _ in range(3):
        model(x).backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
    res = {"uint8": sum(st.get("state1") is not None and st["state1"].dtype == torch.uint8
                        for st in opt.state.values())}  # fmt: skip
    for writer in range(world):
        arms = {}
        for name, env in (("packed", "1"), ("dense", "0")):
            os.environ["UNSLOTH_BNB_PACKED_EXPORT"] = env
            with B.full_cpu_state_export(opt, writer_rank = writer):
                sd, sent, received = _gathered_bytes(opt.state_dict)
            arms[name] = (sd["state"], sent)
            if name == "packed":
                packed_received = received
        os.environ.pop("UNSLOTH_BNB_PACKED_EXPORT")
        (packed, sent_p), (dense, sent_d) = arms["packed"], arms["dense"]
        diff = []
        for i in dense:
            for k, v in dense[i].items():
                w = packed[i].get(k)
                same = (
                    (v is None and w is None)
                    or (
                        torch.is_tensor(v)
                        and torch.is_tensor(w)
                        and v.dtype == w.dtype
                        and torch.equal(v, w)
                    )
                    or (not torch.is_tensor(v) and v == w)
                )
                if not same:
                    diff.append((i, k))
            if set(packed[i]) != set(dense[i]):
                diff.append((i, sorted(packed[i]), sorted(dense[i])))
        res[f"writer{writer}"] = {
            "diff": diff,
            "sent_packed": sent_p,
            "sent_dense": sent_d,
            "packed_received": packed_received,
            "writer_has_float32": rank != writer
            or all(dense[i]["state1"].dtype == torch.float32 for i in dense),
        }
        # One block per decode slice: the writer decodes every shard in bounded, block-aligned slices (ragged
        # shards end mid block) into the same bytes, never a whole shard at once.
        decode, chunk, largest = B._dequantize, B._CHUNK_BLOCKS, [0]

        def bounded(*args, **kwargs):
            value = decode(*args, **kwargs)
            largest[0] = max(largest[0], value.numel())
            return value

        B._dequantize, B._CHUNK_BLOCKS = bounded, 1
        try:
            with B.full_cpu_state_export(opt, writer_rank = writer):
                sliced = opt.state_dict()["state"]
        finally:
            B._dequantize, B._CHUNK_BLOCKS = decode, chunk
        res[f"writer{writer}"]["sliced_diff"] = [
            (i, k)
            for i in dense
            for k, v in dense[i].items()
            if torch.is_tensor(v)
            and not (torch.is_tensor(sliced[i][k]) and torch.equal(v, sliced[i][k]))
        ]
        res[f"writer{writer}"]["largest_decode"] = largest[0]
    return res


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


def _run(world = 2, timeout = 300):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, world, port, out)) for r in range(world)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = timeout)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for rank, r in results.items():
        print("BNB_PACKED_EXPORT", rank, r)
        assert "crash" not in r, r["crash"]
    return results


def test_full_export_gathers_8bit_moments_packed():
    bnb = pytest.importorskip("bitsandbytes")
    probe = torch.nn.Parameter(torch.zeros(8))
    probe.grad = torch.ones(8)
    try:
        bnb.optim.AdamW8bit([probe], min_8bit_size = 0).step()
    except RuntimeError as exc:
        pytest.skip(
            reason = f"this bitsandbytes cannot step 8-bit state on the CPU ({str(exc)[:60]})"
        )
    results = _run()
    for rank, r in results.items():
        assert r["uint8"] >= 3, r
        for writer in (0, 1):
            w = r[f"writer{writer}"]
            assert w["diff"] == [] and w["writer_has_float32"], (rank, writer, w)
            assert 0 < w["sent_packed"] * 3 < w["sent_dense"], (rank, writer, w)
            assert w["sliced_diff"] == [], (rank, writer, w)
            if rank == writer:
                assert 0 < w["largest_decode"] <= 256, (rank, writer, w)
                assert w["packed_received"] > 0, (rank, writer, w)
            else:
                assert w["packed_received"] == 0, (rank, writer, w)
