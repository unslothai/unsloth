# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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

from test_ep_moe_families_gloo import FAMILIES, _build, _modules  # noqa: E402

_LEN = 8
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
    """Import unsloth_zoo's gradient checkpointing after conftest.py preloads its device_type (CPU hosts)."""
    import importlib
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_ep_conftest", os.path.join(os.path.dirname(os.path.abspath(__file__)), "conftest.py")
    )
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    return importlib.import_module("unsloth_zoo.gradient_checkpointing")


def _expert_dropout(model, tpn):
    for block in tpn.moe_blocks_with_experts(model):
        experts = block._modules["experts"]
        forward = experts.forward

        def dropped(
            *args,
            _forward = forward,
            **kwargs,
        ):
            return torch.nn.functional.dropout(_forward(*args, **kwargs), p = 0.5, training = True)

        experts.forward = dropped


def _arm(
    build,
    tpn,
    epn,
    repo,
    mesh,
    rows,
    rank,
    n,
    drop,
    checkpointing,
    dropout = False,
):
    from torch.nn.parallel import DistributedDataParallel
    import torch.distributed as dist

    os.environ["UNSLOTH_EP_DROP_PADDING"] = "1" if drop else "0"
    model = _build(build, repo)
    if checkpointing:
        reentrant = checkpointing == "reentrant"
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs = {"use_reentrant": reentrant}
        )
        if reentrant and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()  # reentrant recompute needs an input that requires grad
    if dropout:
        _expert_dropout(model, tpn)
    epn.apply_expert_parallel(model, mesh)
    group = epn._mesh(model).get_group()
    stats = epn.EP_PADDING_STATS
    stats.update(masked_calls = 0, pairs_sent = 0, pad_rows = 0, replayed = 0)
    ddp = DistributedDataParallel(model)
    ids, mask, labels = rows[rank]
    torch.manual_seed(1000 + rank)  # the same dropout draws in every arm's first pass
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


def _case_dropout(rank, world, tmp, repo):
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo)
    if any(
        type(b._modules.get("experts")) is torch.nn.ModuleList
        for b in tpn.moe_blocks_with_experts(ref)
    ):
        raise _Skip("per-expert ModuleList experts (transformers 4.x)")
    vocab = tpn._text_config(ref).vocab_size
    rows = [_rows(vocab, r) for r in range(world)]
    n = sum(int((lab[:, 1:] != -100).sum()) for _, _, lab in rows)
    plain = _arm(build, tpn, epn, repo, mesh, rows, rank, n, True, False, dropout = True)
    reentrant = _arm(build, tpn, epn, repo, mesh, rows, rank, n, True, "reentrant", dropout = True)
    worst = max(float((reentrant["grads"][k] - g).abs().max()) for k, g in plain["grads"].items())
    return {"plain": plain, "reentrant": reentrant, "worst": worst}


def _case_two_forwards(rank, world, tmp, repo):
    # a = model(A); b = model(B); a.backward(); b.backward(): A and B have equal token counts, other padding.
    from torch.distributed.device_mesh import init_device_mesh

    build, tpn, epn = _modules()
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    ref = _build(build, repo)
    if any(
        type(b._modules.get("experts")) is torch.nn.ModuleList
        for b in tpn.moe_blocks_with_experts(ref)
    ):
        raise _Skip("per-expert ModuleList experts (transformers 4.x)")
    vocab = tpn._text_config(ref).vocab_size
    batches = [_rows(vocab, rank), _rows(vocab, 1 - rank)]
    os.environ["UNSLOTH_EP_DROP_PADDING"] = "1"
    out = {}
    for arm in ("plain", "reentrant"):
        model = _build(build, repo)
        if arm == "reentrant":
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs = {"use_reentrant": True}
            )
            model.enable_input_require_grads()
        epn.apply_expert_parallel(model, mesh)
        epn.EP_PADDING_STATS.update(masked_calls = 0, pairs_sent = 0, pad_rows = 0, replayed = 0)
        funcs = {
            n: m.__dict__.get("_gradient_checkpointing_func") for n, m in model.named_modules()
        }
        losses = [_loss(model, *b)[0] for b in batches]
        for loss in losses:
            loss.backward()
        # Checkpoint functions stay as installed: other code inspects and rebinds them (router aux switch).
        assert all(
            m.__dict__.get("_gradient_checkpointing_func") is funcs.get(n)
            for n, m in model.named_modules()
        )
        if arm == "reentrant":
            import gc

            del losses
            _loss(model, *batches[0])  # no backward: its graph and saved rows must be freed
            gc.collect()
            stale = [
                len(b.__dict__["_unsloth_tp_expert_shard"].__dict__.get(epn._PAD_PENDING, ()))
                for b in tpn.moe_blocks_with_experts(model)
            ]
            assert any(
                epn._PAD_PENDING in b.__dict__["_unsloth_tp_expert_shard"].__dict__
                for b in tpn.moe_blocks_with_experts(model)
            )
            assert stale and not any(stale), stale
        out[arm] = {
            "grads": {
                k: p.grad.detach().clone()
                for k, p in model.named_parameters()
                if p.grad is not None
            },
            "replayed": epn.EP_PADDING_STATS["replayed"],
            "blocks": len(tpn.moe_blocks_with_experts(model)),
        }
    plain, reentrant = out["plain"]["grads"], out["reentrant"]["grads"]
    worst = max(float((reentrant[k] - g).abs().max()) for k, g in plain.items())
    return dict(out, worst = worst)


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
        # each row goes to 1..ep ranks, so every dropped pad row removes at least one (token, rank) pair
        assert base["pairs_sent"] - head["pairs_sent"] >= head["pad_rows"], (head, base)
        if replayed:
            assert head["replayed"] >= head["blocks"], head


_KNOWS_CHECKPOINT = hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks")


@pytest.mark.parametrize("family", ["qwen3_moe", "olmoe"])
def test_ep_padding_rows_stay_home(family):
    _check(_spawn("_case", repo = FAMILIES[family]), dropped = _KNOWS_CHECKPOINT)


def test_ep_padding_rows_checkpoint_replay_reuses_the_first_pass_rows():
    results = _spawn("_case", repo = FAMILIES["qwen3_moe"], checkpointing = True, zoo = True)
    _check(results, dropped = _KNOWS_CHECKPOINT, replayed = True)


def test_ep_padding_rows_checkpoint_without_routing_record_sends_every_row():
    _check(_spawn("_case", repo = FAMILIES["qwen3_moe"], checkpointing = True), dropped = False)


def test_ep_padding_rows_plain_reentrant_recompute_reuses_the_first_pass_rows():
    results = _spawn("_case", repo = FAMILIES["qwen3_moe"], checkpointing = "reentrant")
    _check(results, dropped = True, replayed = True)
    for r in results:
        head = r["head"]
        # Each block masks twice (first pass, recompute); the recompute replays the first pass's rows.
        assert head["masked_calls"] == 2 * head["blocks"], head
        assert head["replayed"] == head["blocks"], head


def test_ep_expert_dropout_under_plain_reentrant_recompute_keeps_the_first_pass_gradients():
    results = _spawn("_case_dropout", repo = FAMILIES["qwen3_moe"])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["plain"]["masked_calls"] >= r["plain"]["blocks"], r["plain"]
        assert r["reentrant"]["loss"] == r["plain"]["loss"], (
            r["reentrant"]["loss"],
            r["plain"]["loss"],
        )
        assert set(r["reentrant"]["grads"]) == set(r["plain"]["grads"])
        assert r["worst"] < 1e-5, r["worst"]
        assert r["reentrant"]["replayed"] == r["reentrant"]["blocks"], r["reentrant"]["replayed"]


def test_ep_two_outstanding_reentrant_forwards_replay_their_own_rows():
    results = _spawn("_case_two_forwards", repo = FAMILIES["qwen3_moe"])
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert set(r["reentrant"]["grads"]) == set(r["plain"]["grads"])
        assert r["worst"] < 1e-5, r["worst"]
        assert r["reentrant"]["replayed"] == 2 * r["reentrant"]["blocks"], r["reentrant"]


def test_ep_only_trailing_padding_is_dropped():
    _, _, epn = _modules()
    mask = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0]])
    got = epn._trailing_kept(mask).reshape(mask.shape).int()
    want = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [0, 0, 0, 0]])
    assert torch.equal(got, want), got
