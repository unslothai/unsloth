# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trailing padding rows stay home under expert parallel for fused-call per-expert Linear lists too (zoo's
load_in_4bit gpt-oss GptOssExpertsBnb4bit layout), not only for stacked experts. 2 gloo ranks vs one process."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

import test_ep_drop_padding_gloo as pad  # noqa: E402
from test_ep_expert_lists_gloo import _gpt_oss_linear_lists  # noqa: E402
from test_ep_moe_families_gloo import _modules  # noqa: E402


def _arm(epn, mesh, rows, rank, n, drop, gc):
    from torch.nn.parallel import DistributedDataParallel
    import torch.distributed as dist

    os.environ["UNSLOTH_EP_DROP_PADDING"] = "1" if drop else "0"
    model, _ = _gpt_oss_linear_lists(gc)
    epn.ep_refuse_per_expert_lists(model)
    epn.apply_expert_parallel(model, mesh)
    lists = epn._lists()
    group = epn._mesh(model).get_group()
    stats = epn.EP_PADDING_STATS
    stats.update(masked_calls = 0, pairs_sent = 0, pad_rows = 0, replayed = 0)
    ddp = DistributedDataParallel(model)
    ids, mask, labels = rows[rank]
    loss, logits = pad._loss(ddp, ids, mask, labels)
    (loss * len(rows) / n).backward()
    value = loss.detach() / n
    dist.all_reduce(value)
    mine = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and getattr(p, epn._EP, (None,))[0] == lists.LIST
    }
    parts = [None] * len(rows)
    dist.all_gather_object(parts, mine, group = group)
    grads = {
        k: p.grad.detach().clone()
        for k, p in model.named_parameters()
        if p.grad is not None and k not in mine
    }
    for part in parts:
        grads.update(part)
    return {
        "loss": float(value),
        "logits": logits.detach()[mask.bool()],
        "grads": grads,
        "masked_calls": stats["masked_calls"],
        "pairs_sent": stats["pairs_sent"],
        "pad_rows": int(stats["pad_rows"]),
        "replayed": stats["replayed"],
        "blocks": len(lists.list_blocks(model)),
    }


def _case(
    rank,
    world,
    tmp,
    gc = False,
):
    from torch.distributed.device_mesh import init_device_mesh

    if gc:
        pad._zoo_gc()
    _, tpn, epn = _modules()
    ref, why = _gpt_oss_linear_lists(gc)
    if ref is None:
        raise pad._Skip(why)
    block = tpn.moe_blocks_with_experts(ref)[0]
    assert epn._lists().fused_list_problem(block, world) is None
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    rows = [pad._rows(128, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, _, lab in rows)
    total = 0.0
    for r, (ids, mask, labels) in enumerate(rows):
        loss, logits = pad._loss(ref, ids, mask, labels)
        (loss / n).backward()
        total += float(loss.detach())
        if r == rank:
            want_logits = logits.detach()[mask.bool()]
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    return {
        "want": (total / n, want_logits, want),
        "head": _arm(epn, mesh, rows, rank, n, True, gc),
        "base": _arm(epn, mesh, rows, rank, n, False, gc),
        "pads": sum(0 if left else pad._LEN - real for real, left in pad._ROWS[rank]),
    }


def _worker(rank, world, tmp, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = _case(rank, world, tmp, **kwargs)
    except pad._Skip as exc:
        res = {"skip": str(exc)}
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(world = 2, **kwargs):
    import tempfile
    import time

    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, kwargs)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        skips = [r["skip"] for r in out if r is not None and "skip" in r]
        if skips:
            pytest.skip(skips[0])
        return out


@pytest.mark.parametrize("gc", [False, True])
def test_ep_fused_lists_padding_rows_stay_home(gc):
    pad._check(_spawn(gc = gc), dropped = pad._KNOWS_CHECKPOINT, replayed = gc)
