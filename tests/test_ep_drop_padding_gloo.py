# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel leaves trailing attention_mask padding out of the expert dispatch (gloo CPU, 2 ranks, fp32).

Each rank trains a padded batch (right padded rows, and on rank 1 a left padded row whose last pad's logits the
loss reads). Trailing pad rows are not sent to the expert ranks, so the all-to-all moves fewer rows; left pads
are kept. The loss, the real rows' logits and every LoRA grad equal one process on the same rows.
UNSLOTH_EP_DROP_PADDING=0 sends every row. Under gradient checkpointing the replay reuses the first pass's rows
through Unsloth's routing record; with no record a grad-on checkpointed forward sends every row (its replay could
not tell pad rows apart)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

from test_ep_moe_families_gloo import FAMILIES, _build, _modules  # noqa: E402

_LEN = 8
# (real tokens, left padded) per row of each rank: 11 of 32 rows are padding, 7 of them trailing
_ROWS = {0: ((8, False), (3, False)), 1: ((4, True), (6, False))}


class _Skip(Exception):
    pass


def _rows(vocab, rank):
    g = torch.Generator().manual_seed(30 + rank)
    ids = torch.randint(1, vocab, (2, _LEN), generator = g)
    mask = torch.zeros(2, _LEN, dtype = torch.long)
    for i, (n, left) in enumerate(_ROWS[rank]):
        if left:
            mask[i, _LEN - n :] = 1
        else:
            mask[i, :n] = 1
    ids[mask == 0] = 0
    labels = ids.masked_fill(mask == 0, -100)
    return ids, mask, labels


def _loss(model, ids, mask, labels):
    logits = model(input_ids = ids, attention_mask = mask, use_cache = False).logits
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1).float(),
        labels[:, 1:].flatten(),
        ignore_index = -100,
        reduction = "sum",
    )
    return loss, logits


def _zoo_gc():
    """unsloth_zoo's gradient checkpointing (its routing record) loaded in this rank, as an Unsloth run has it."""
    import importlib
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_ep_conftest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    return importlib.import_module("unsloth_zoo.gradient_checkpointing")


def _arm(build, tpn, epn, repo, mesh, rows, rank, n, drop, checkpointing):
    from torch.nn.parallel import DistributedDataParallel
    import torch.distributed as dist

    os.environ["UNSLOTH_EP_DROP_PADDING"] = "1" if drop else "0"
    model = _build(build, repo)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs = {"use_reentrant": False})
    epn.apply_expert_parallel(model, mesh)
    group = epn._mesh(model).get_group()
    stats = epn.EP_PADDING_STATS
    stats.update(masked_calls = 0, pairs_sent = 0, pad_rows = 0, replayed = 0)
    ddp = DistributedDataParallel(model)
    ids, mask, labels = rows[rank]
    loss, logits = _loss(ddp, ids, mask, labels)
    (loss * len(rows) / n).backward()
    epn.ep_sync_expert_grads(model)
    value = loss.detach() / n
    dist.all_reduce(value)
    grads = {
        k: (epn._gather_expert(p, group, p.grad) if getattr(p, epn._EP, None) else p.grad)
        .detach()
        .clone()
        for k, p in model.named_parameters()
        if p.grad is not None
    }
    return {
        "loss": float(value),
        "logits": logits.detach()[mask.bool()],
        "grads": grads,
        "masked_calls": stats["masked_calls"],
        "pairs_sent": stats["pairs_sent"],
        "pad_rows": int(stats["pad_rows"]),
        "replayed": stats["replayed"],
        "blocks": len(tpn.moe_blocks_with_experts(model)),
    }


def _case(
    rank,
    world,
    tmp,
    repo,
    checkpointing = False,
    zoo = False,
):
    from torch.distributed.device_mesh import init_device_mesh

    if zoo:
        _zoo_gc()
    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo)
    if any(
        type(b._modules.get("experts")) is torch.nn.ModuleList
        for b in tpn.moe_blocks_with_experts(ref)
    ):
        raise _Skip(
            "per-expert ModuleList experts (transformers 4.x): their dispatch is not _ep_experts"
        )
    vocab = tpn._text_config(ref).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, _, lab in rows)
    total = 0.0
    for r, (ids, mask, labels) in enumerate(rows):
        loss, logits = _loss(ref, ids, mask, labels)
        (loss / n).backward()
        total += float(loss.detach())
        if r == rank:
            want_logits = logits.detach()[mask.bool()]
    want = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
    head = _arm(build, tpn, epn, repo, mesh, rows, rank, n, True, checkpointing)
    base = _arm(build, tpn, epn, repo, mesh, rows, rank, n, False, checkpointing)
    return {
        "want": (total / n, want_logits, want),
        "head": head,
        "base": base,
        "pads": sum(0 if left else _LEN - real for real, left in _ROWS[rank]),
        "tokens": rows[rank][1].numel(),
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
    except _Skip as exc:
        res = {"skip": str(exc)}
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 2,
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
        skips = [r["skip"] for r in out if r is not None and "skip" in r]
        if skips:
            pytest.skip(skips[0])
        return out


def _check_parity(r, arm):
    want_loss, want_logits, want = r["want"]
    got = r[arm]
    assert got["blocks"] >= 1, got
    assert got["loss"] == pytest.approx(want_loss, rel = 1e-6), (arm, got["loss"], want_loss)
    torch.testing.assert_close(got["logits"], want_logits, rtol = 1e-5, atol = 1e-5, msg = arm)
    assert set(got["grads"]) == set(want), sorted(set(got["grads"]) ^ set(want))[:6]
    assert any(".experts." in k and "lora_" in k for k in want)
    for k in want:
        torch.testing.assert_close(got["grads"][k], want[k], rtol = 1e-5, atol = 1e-6, msg = f"{arm} {k}")


def _check(
    results,
    dropped,
    replayed = False,
):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        _check_parity(r, "head")
        _check_parity(r, "base")
        head, base = r["head"], r["base"]
        assert base["masked_calls"] == 0 and base["pad_rows"] == 0, base
        if not dropped:
            assert head["masked_calls"] == 0 and head["pairs_sent"] == base["pairs_sent"], (
                head,
                base,
            )
            continue
        assert head["masked_calls"] >= head["blocks"], head
        assert head["pad_rows"] == head["masked_calls"] * r["pads"], (head, r["pads"])
        # every row goes to 1..ep ranks: fewer rows leave, by at least one per pad row per call
        assert base["pairs_sent"] - head["pairs_sent"] >= head["pad_rows"], (head, base)
        if replayed:
            assert head["replayed"] >= head["blocks"], head


# A torch without the saved-tensors hook query cannot tell whether a grad-on forward runs under a checkpoint:
# every row is sent there.
_KNOWS_CHECKPOINT = hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks")


@pytest.mark.parametrize("family", ["qwen3_moe", "olmoe"])
def test_ep_padding_rows_stay_home(family):
    _check(_spawn("_case", repo = FAMILIES[family]), dropped = _KNOWS_CHECKPOINT)


def test_ep_padding_rows_checkpoint_replay_reuses_the_first_pass_rows():
    results = _spawn("_case", repo = FAMILIES["qwen3_moe"], checkpointing = True, zoo = True)
    _check(results, dropped = _KNOWS_CHECKPOINT, replayed = True)


def test_ep_padding_rows_checkpoint_without_routing_record_sends_every_row():
    _check(_spawn("_case", repo = FAMILIES["qwen3_moe"], checkpointing = True), dropped = False)


def test_ep_only_trailing_padding_is_dropped():
    _, _, epn = _modules()
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]])
    got = epn._trailing_kept(mask).reshape(mask.shape).int()
    want = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]])
    assert torch.equal(got, want), got
