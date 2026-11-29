# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel with replicas (gloo CPU, 4 ranks = ep 2 x 2 replicas) on per-expert ModuleList experts (the
transformers 4.x MoE layout): an expert that no replica routed to keeps a None gradient after
ep_sync_expert_grads, so an AdamW step with weight decay leaves its weights and optimizer state untouched, as in
one process. Before, the replica sum zero-filled it and AdamW stepped it (weight decay, moments, step count)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

from test_ep_moe_families_gloo import FAMILIES, _rows, _sum_loss  # noqa: E402

DEAD = 0  # the expert no router may pick (held by ep rank 0 of each replica)


def _modules():
    from test_tp_native_oracle import build, tpn
    from unsloth_models_loader import load_models_module
    return build, tpn, load_models_module("ep_native")


def _never_route(tpn, model, expert):
    """Router logits of `expert` at -1e9 in every MoE block: top-k never picks it."""

    def hook(module, args, out):
        if isinstance(out, tuple):
            return (out[0].index_fill(-1, torch.tensor([expert]), -1e9), *out[1:])
        return out.index_fill(-1, torch.tensor([expert]), -1e9)

    for block in tpn.moe_blocks_with_experts(model):
        block.gate.register_forward_hook(hook)


def _build(build, tpn, repo):
    model = build(repo).train()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator = g) * 0.02)
    _never_route(tpn, model, DEAD)
    return model


def _adam(model):
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr = 1e-2,
        weight_decay = 0.1,
        foreach = False,
    )


def _step_report(model, opt, names):
    """Per named expert parameter: gradient None, unchanged by the step, optimizer state empty."""
    before = {k: p.detach().clone() for k, p in model.named_parameters() if k in names}
    grads = {k: p.grad is None for k, p in model.named_parameters() if k in names}
    opt.step()
    params = dict(model.named_parameters())
    return {
        k: {
            "grad_none": grads[k],
            "unchanged": torch.equal(params[k].detach(), before[k]),
            "no_state": len(opt.state.get(params[k], {})) == 0,
        }
        for k in names
    }


def _case_unused(rank, world, tmp, repo):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn.parallel import DistributedDataParallel

    build, tpn, epn = _modules()
    lists = epn._lists()
    ep = 2
    vocab_model = _build(build, tpn, repo)
    blocks = tpn.moe_blocks_with_experts(vocab_model)
    if not blocks or any(lists.list_shard_problem(b, ep) is not None for b in blocks):
        return {"skip": "no per-expert ModuleList experts here"}
    vocab = tpn._text_config(vocab_model).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, lab in rows)

    def expert_names(model, e):
        return sorted(
            k for k, p in model.named_parameters() if p.requires_grad and f".experts.{e}." in k
        )

    # One process on every rank's rows.
    ref = vocab_model
    for ids, lab in rows:
        (_sum_loss(ref, ids, lab) / n).backward()
    ref_dead, ref_live = expert_names(ref, DEAD), expert_names(ref, DEAD + 1)
    ref_out = _step_report(ref, _adam(ref), ref_dead + ref_live)

    model = _build(build, tpn, repo)
    mesh = init_device_mesh("cpu", (world // ep, ep), mesh_dim_names = ("ep_rep", "ep"))
    epn.apply_expert_parallel(model, mesh)
    opt = _adam(model)
    ddp = DistributedDataParallel(model)
    (_sum_loss(ddp, *rows[rank]) * world / n).backward()
    epn.ep_sync_expert_grads(model)
    dead, live = expert_names(model, DEAD), expert_names(model, DEAD + 1)
    out = _step_report(model, opt, dead + live)
    dist.barrier()
    return {
        "listed": len(lists.list_blocks(model)),
        "replicas": epn._replicas(model) is not None,
        "ep_rank": mesh["ep"].get_local_rank(),
        "dead": {k: out[k] for k in dead},
        "live": {k: out[k] for k in live},
        "ref_dead": {k: ref_out[k] for k in ref_dead},
        "ref_live": {k: ref_out[k] for k in ref_live},
    }


def _case_partial_mask(rank, world, tmp, repo):
    """ep_sync_expert_grads on hand-set gradients: None on every replica stays None, None on one replica only is
    summed as zeros there (both replicas reduce the same buckets)."""
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    model = build(repo).train()
    blocks = tpn.moe_blocks_with_experts(model)
    if not blocks:
        return {"skip": "no MoE block"}
    mesh = init_device_mesh("cpu", (world // 2, 2), mesh_dim_names = ("ep_rep", "ep"))
    epn.apply_expert_parallel(model, mesh)
    trained = [p for _, p in epn._ep_params(model) if p.requires_grad]
    if len(trained) < 3:
        return {"skip": f"{len(trained)} trainable expert parameters"}
    replica = mesh["ep_rep"].get_local_rank()
    for i, p in enumerate(trained):
        if i == 0 or (i == 1 and replica == 0):
            p.grad = None
        else:
            p.grad = torch.ones_like(p)
    epn.ep_sync_expert_grads(model)
    return {
        "everywhere_none": trained[0].grad is None,
        "one_replica_none": trained[1].grad is not None
        and torch.equal(trained[1].grad, torch.ones_like(trained[1])),
        "summed": all(torch.equal(q.grad, torch.full_like(q, 2.0)) for q in trained[2:]),
    }


def _worker(rank, world, tmp, case, kwargs):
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
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 4,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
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
        return out


# Families whose 4.x block skips an expert no token hit (OLMoE 4.x calls every expert, so one process gives it
# a zero gradient there).
@pytest.mark.parametrize("family", ["qwen3_moe", "mixtral"])
def test_expert_no_replica_routed_is_not_stepped(family):
    results = _spawn("_case_unused", repo = FAMILIES[family])
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    holders = [r for r in results if r["dead"]]
    assert holders and all(r["ep_rank"] == 0 for r in holders), [r["ep_rank"] for r in results]
    for r in results:
        assert r["listed"] >= 1 and r["replicas"], r
        # One process: the unrouted expert is skipped, a routed one steps.
        assert r["ref_dead"] and all(
            v == {"grad_none": True, "unchanged": True, "no_state": True}
            for v in r["ref_dead"].values()
        ), r["ref_dead"]
        assert r["ref_live"] and all(
            not v["grad_none"] and not v["unchanged"] for v in r["ref_live"].values()
        )
    for r in holders:
        for k, v in r["dead"].items():
            assert v == {"grad_none": True, "unchanged": True, "no_state": True}, (k, v)
    for r in results:
        for k, v in r["live"].items():  # the step itself ran
            assert not v["grad_none"] and not v["unchanged"] and not v["no_state"], (k, v)
    assert any(r["live"] for r in results)


def test_replica_mask_keeps_globally_unused_none_and_zero_fills_partial():
    results = _spawn("_case_partial_mask", repo = FAMILIES["olmoe"])
    assert all(r is not None and "error" not in r for r in results), results
    if any("skip" in r for r in results):
        pytest.skip(results[0]["skip"])
    for r in results:
        assert r["everywhere_none"] and r["one_replica_none"] and r["summed"], r
