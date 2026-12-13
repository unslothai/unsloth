# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402
from test_tp_vocab_parallel_gloo import (  # noqa: E402
    _QWEN3_TP4,
    _assert_grad_close,
    _build,
    _ce_ref,
    _head,
)

_ENV = "UNSLOTH_TP_VOCAB_CE_COMPACT"
_CHUNK = 3


def _labels(kind, vocab, width, generator):
    """[2, 12] labels before the shift, which the CE applies."""
    labels = torch.randint(0, vocab, (2, 12), generator = generator)
    if kind == "none":
        labels.fill_(-100)
    elif kind == "partial":
        keep = torch.zeros(2, 12, dtype = torch.bool)
        keep[0, 3:6] = True
        keep[1, 8:11] = True
        labels[~keep] = -100
    elif kind == "boundary":
        edges = sorted({e for lo in range(0, vocab, width) for e in (lo, lo + width - 1)})
        flat = labels.reshape(-1)
        for i, e in enumerate(edges):
            flat[(2 * i) % flat.numel()] = e
        flat[1::5] = -100
    return labels


def _counting(counts):
    real_sum, real_max = tpn._all_reduce, tpn._all_reduce_max

    def counted_sum(tensor, group):
        counts["sum"] += 1
        return real_sum(tensor, group)

    def counted_max(tensor, group):
        counts["max"] += 1
        return real_max(tensor, group)

    return counted_sum, counted_max, (real_sum, real_max)


def _run(
    model,
    hidden_list,
    labels_list,
    n_items,
    compact,
    ref = False,
):
    os.environ[_ENV] = "1" if compact else "0"
    model.zero_grad(set_to_none = True)
    head = _head(model)
    losses, hidden_grads, counts = [], [], {"sum": 0, "max": 0}
    rows0 = tpn.VOCAB_PARALLEL_CALLS["rows"]
    for base, labels in zip(hidden_list, labels_list):
        hidden = base.clone().requires_grad_(True)
        if ref:
            loss = _ce_ref(head, hidden, labels, n_items, 3.0, 0.7)
        else:
            counted_sum, counted_max, real = _counting(counts)
            tpn._all_reduce, tpn._all_reduce_max = counted_sum, counted_max
            try:
                loss = tpn.vocab_parallel_cross_entropy(
                    head,
                    hidden,
                    labels,
                    n_items = n_items,
                    logit_softcapping = 3.0,
                    logit_scale_multiply = 0.7,
                    chunk_tokens = _CHUNK,
                )
            finally:
                tpn._all_reduce, tpn._all_reduce_max = real
        loss.backward()
        losses.append(loss.detach().clone())
        hidden_grads.append(hidden.grad.detach().clone())
    grads = {
        n: tpn._full(p.grad, p).detach().clone()
        for n, p in head.named_parameters()
        if p.grad is not None
    }
    rows = tpn.VOCAB_PARALLEL_CALLS["rows"] - rows0
    return {
        "losses": losses,
        "hidden": hidden_grads,
        "grads": grads,
        "counts": counts,
        "rows": rows,
    }


def _case_compact(rank, world, tmp, head, overrides):
    from torch.distributed.device_mesh import init_device_mesh

    ref, model = _build(head, overrides), _build(head, overrides)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    vocab = _head(ref).weight.shape[0]
    width = vocab // world
    hidden_size = _head(ref).weight.shape[1]
    out = {}
    for kind in ("partial", "none", "all", "boundary", "ga"):
        g = torch.Generator().manual_seed(7)
        if kind == "ga":
            # Two micro-batches, one loss normaliser (the Trainer's GA contract).
            labels_list = [
                _labels("partial", vocab, width, g),
                _labels("boundary", vocab, width, g),
            ]
        else:
            labels_list = [_labels(kind, vocab, width, g)]
        hidden_list = [torch.randn(2, 12, hidden_size, generator = g) for _ in labels_list]
        n_items = sum(int((lab[..., 1:] != -100).sum()) for lab in labels_list)
        n_items = torch.tensor(max(n_items, 1))
        out[kind] = {
            "ref": _run(ref, hidden_list, labels_list, n_items, compact = True, ref = True),
            "old": _run(model, hidden_list, labels_list, n_items, compact = False),
            "new": _run(model, hidden_list, labels_list, n_items, compact = True),
            "valid": [int((lab[..., 1:] != -100).sum()) for lab in labels_list],
        }
    return out


def _case_replay(rank, world, tmp, head, overrides):
    """Collectives in backward only: the checkpoint replay recomputes local logits, not the row reductions."""
    from torch.distributed.device_mesh import init_device_mesh

    model = _build(head, overrides)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    lm_head = _head(model)
    vocab, hidden_size = lm_head.weight.shape
    g = torch.Generator().manual_seed(11)
    labels = _labels("boundary", vocab, vocab // world, g)
    base = torch.randn(2, 12, hidden_size, generator = g)
    out = {}
    for compact in (True, False):
        os.environ[_ENV] = "1" if compact else "0"
        for chunk in (_CHUNK, 1024):
            model.zero_grad(set_to_none = True)
            hidden = base.clone().requires_grad_(True)
            loss = tpn.vocab_parallel_cross_entropy(
                lm_head, hidden, labels, logit_softcapping = 3.0, chunk_tokens = chunk
            )
            counts = {"sum": 0, "max": 0}
            counted_sum, counted_max, real = _counting(counts)
            tpn._all_reduce, tpn._all_reduce_max = counted_sum, counted_max
            try:
                loss.backward()
            finally:
                tpn._all_reduce, tpn._all_reduce_max = real
            out[(compact, chunk)] = counts
    return out


def _case_keep(rank, world, tmp, head, overrides):
    """recompute=False keeps each chunk's local logits: one projection per chunk, same loss and grads."""
    from torch.distributed.device_mesh import init_device_mesh

    model = _build(head, overrides)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    lm_head = _head(model)
    vocab, hidden_size = lm_head.weight.shape
    g = torch.Generator().manual_seed(13)
    labels = _labels("boundary", vocab, vocab // world, g)
    base = torch.randn(2, 12, hidden_size, generator = g)
    real = tpn._vocab_head_local
    out = {}
    for recompute in (True, False):
        model.zero_grad(set_to_none = True)
        hidden = base.clone().requires_grad_(True)
        calls = [0]

        def counted(*args, **kwargs):
            calls[0] += 1
            return real(*args, **kwargs)

        tpn._vocab_head_local = counted
        try:
            loss = tpn.vocab_parallel_cross_entropy(
                lm_head,
                hidden,
                labels,
                logit_softcapping = 3.0,
                logit_scale_multiply = 0.7,
                chunk_tokens = _CHUNK,
                recompute = recompute,
            )
            loss.backward()
        finally:
            tpn._vocab_head_local = real
        out[recompute] = {
            "loss": loss.detach().clone(),
            "hidden": hidden.grad.detach().clone(),
            "grads": {
                n: tpn._full(p.grad, p).detach().clone()
                for n, p in lm_head.named_parameters()
                if p.grad is not None
            },
            "projections": calls[0],
        }
    return out


def _worker(rank, world, port, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        case = kwargs.pop("case", _case_compact)
        res = case(rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(world, **kwargs):
    import tempfile

    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, tmp, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def _close(a, b, name):
    _assert_grad_close(a, b, name)


@pytest.mark.parametrize("world, head", [(2, "lora"), (2, "full"), (4, "lora")])
def test_compacted_vocab_ce_matches_the_uncompacted_path(world, head):
    results = _spawn(world, head = head, overrides = _QWEN3_TP4 if world == 4 else {})
    for rank, res in enumerate(results):
        for kind, arms in res.items():
            ref, old, new = arms["ref"], arms["old"], arms["new"]
            for i, (lo, ln, lr) in enumerate(zip(old["losses"], new["losses"], ref["losses"])):
                torch.testing.assert_close(ln, lo, rtol = 1e-6, atol = 1e-7, msg = f"{kind} loss {i}")
                torch.testing.assert_close(ln, lr, rtol = 1e-5, atol = 1e-6, msg = f"{kind} ref loss {i}")
            for i, (go, gn, gr) in enumerate(zip(old["hidden"], new["hidden"], ref["hidden"])):
                _close(gn, go, f"{kind} hidden grad {i}")
                _close(gn, gr, f"{kind} ref hidden grad {i}")
            assert set(new["grads"]) == set(old["grads"]) == set(ref["grads"]), kind
            for name in old["grads"]:
                _close(new["grads"][name], old["grads"][name], f"{kind} {name}")
                _close(new["grads"][name], ref["grads"][name], f"{kind} ref {name}")
            total_rows = 24 * len(arms["valid"])
            kept = [max(v, 1) for v in arms["valid"]]
            assert old["rows"] == total_rows, (kind, old["rows"])
            assert new["rows"] == sum(kept), (kind, new["rows"], kept)
            old_chunks = sum(-(-24 // _CHUNK) for _ in kept)
            new_chunks = sum(-(-k // _CHUNK) for k in kept)
            assert old["counts"] == {"max": old_chunks, "sum": 2 * old_chunks}, (
                kind,
                old["counts"],
            )
            assert new["counts"] == {"max": new_chunks, "sum": new_chunks}, (kind, new["counts"])
            if kind == "none":
                assert float(new["losses"][0]) == 0.0
                assert all(float(g.abs().max()) == 0.0 for g in new["grads"].values())


@pytest.mark.parametrize("head", ["lora", "full"])
def test_vocab_ce_backward_replays_no_row_reductions(head):
    """Backward replays each checkpointed chunk's projection, but no MAX or SUM per chunk: the row maxima
    are cached from forward and the SUM partials are reduced outside the checkpoint."""
    for rank, res in enumerate(_spawn(2, case = _case_replay, head = head, overrides = {})):
        for compact in (True, False):
            many, one = res[(compact, _CHUNK)], res[(compact, 1024)]
            assert many["max"] == one["max"] == 0, (rank, compact, many, one)
            assert many["sum"] == one["sum"], (rank, compact, many, one)


@pytest.mark.parametrize("head", ["lora", "full"])
def test_vocab_ce_without_recompute_projects_once_and_matches(head):
    for rank, res in enumerate(_spawn(2, case = _case_keep, head = head, overrides = {})):
        replay, keep = res[True], res[False]
        # Chunks of the kept rows: the replay path projects each one twice (forward + backward), keep once.
        assert keep["projections"] > 0 and replay["projections"] == 2 * keep["projections"], (
            rank,
            replay["projections"],
            keep["projections"],
        )
        torch.testing.assert_close(keep["loss"], replay["loss"], rtol = 1e-6, atol = 1e-7)
        _close(keep["hidden"], replay["hidden"], f"rank {rank} hidden grad")
        assert set(keep["grads"]) == set(replay["grads"]) and keep["grads"]
        for name, grad in replay["grads"].items():
            _close(keep["grads"][name], grad, f"rank {rank} {name}")


def test_compaction_kill_switch_reads_the_environment(monkeypatch):
    monkeypatch.delenv(_ENV, raising = False)
    assert tpn._vocab_ce_compact() is True
    for value in ("0", "false", "off", "no"):
        monkeypatch.setenv(_ENV, value)
        assert tpn._vocab_ce_compact() is False
    monkeypatch.setenv(_ENV, "1")
    assert tpn._vocab_ce_compact() is True
