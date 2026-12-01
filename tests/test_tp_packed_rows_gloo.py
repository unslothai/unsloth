# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed rows under TP (2 gloo CPU ranks) match one process: three documents per row, attention block-diagonal."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import QWEN3, build, tpn  # noqa: E402

_DOCS = (7, 9, 8)


def _packed(vocab):
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, vocab, (1, sum(_DOCS)), generator = g)
    position_ids = torch.cat([torch.arange(n) for n in _DOCS])[None]
    labels = ids.clone()
    labels[position_ids == 0] = -100
    return ids, position_ids, labels


def _grads(model):
    return {
        n: tpn._full(p.grad, p).detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def _step(model, **kwargs):
    out = model(use_cache = False, **kwargs)
    out.loss.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none = True)
    return out.logits.detach().clone(), float(out.loss), grads


def _case(rank, world, tmp, vocab_parallel):
    from torch.distributed.device_mesh import init_device_mesh

    overrides = {"tie_word_embeddings": False} if vocab_parallel else {}
    ref, model = (build(QWEN3, overrides, train_norms = True) for _ in range(2))
    if vocab_parallel:
        for m in (ref, model):
            tpn._unwrap(m).lm_head.weight.requires_grad_(True)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    config = tpn.TPConfig(vocab_parallel_head = vocab_parallel)
    tpn.apply_tensor_parallel(model, mesh["tp"], config = config)
    assert tpn.is_vocab_parallel_head(tpn._unwrap(model).lm_head) == vocab_parallel
    ids, position_ids, labels = _packed(tpn._text_config(ref).vocab_size)
    n_items = int((labels[:, 1:] != -100).sum())
    out = {}
    for name, kwargs in (
        ("packed", dict(input_ids = ids, labels = labels, position_ids = position_ids)),
        (
            "packed_n_items",
            dict(
                input_ids = ids, labels = labels, position_ids = position_ids, num_items_in_batch = n_items
            ),
        ),
        ("one_document", dict(input_ids = ids, labels = labels)),
    ):
        out[name] = (_step(ref, **kwargs), _step(model, **kwargs))

    total, start = 0.0, 0
    with torch.no_grad():
        for n in _DOCS:
            piece = ref(
                input_ids = ids[:, start : start + n],
                labels = labels[:, start : start + n],
                use_cache = False,
            )
            total += float(piece.loss) * int((labels[:, start + 1 : start + n] != -100).sum())
            start += n
    per_document = total / n_items
    ce = None
    if vocab_parallel:
        # Raw labels, not shifted: vocab_parallel_cross_entropy shifts them itself (ref shifts by hand).
        raw = labels
        valid = int((raw[:, 1:] != -100).sum())
        ce = {}
        for name, m in (("ref", ref), ("tp", model)):
            hidden = tpn._unwrap(m).model(input_ids = ids, position_ids = position_ids, use_cache = False)
            hidden = hidden.last_hidden_state.detach().requires_grad_(True)
            head = tpn._unwrap(m).lm_head
            if name == "ref":
                shifted = torch.full_like(raw, -100)
                shifted[:, :-1] = raw[:, 1:]
                logits = head(hidden).float()
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), shifted.reshape(-1), reduction = "sum"
                    )
                    / valid
                )
            else:
                loss = tpn.vocab_parallel_cross_entropy(
                    head, hidden, raw, n_items = valid, chunk_tokens = 5
                )
            loss.backward()
            ce[name] = (
                float(loss),
                hidden.grad.detach().clone(),
                tpn._full(head.weight.grad, head.weight).clone(),
            )
            m.zero_grad(set_to_none = True)
    return {"out": out, "ce": ce, "per_document": per_document}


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

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        torch.save(_case(rank, world, tmp, **kwargs), os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(world = 2, **kwargs):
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
        assert [p.exitcode for p in procs] == [0] * world, [p.exitcode for p in procs]
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize(
    "vocab_parallel", [False, True], ids = ["replicated_head", "vocab_parallel_head"]
)
def test_tp2_packed_rows_match_one_process(vocab_parallel):
    for res in _spawn(vocab_parallel = vocab_parallel):
        out = res["out"]
        for name, ((ref_logits, ref_loss, ref_grads), (logits, loss, grads)) in out.items():
            torch.testing.assert_close(logits, ref_logits, rtol = 1e-5, atol = 1e-5, msg = name)
            assert loss == pytest.approx(ref_loss, rel = 1e-5, abs = 1e-6), (name, loss, ref_loss)
            assert set(grads) == set(ref_grads), (name, sorted(set(grads) ^ set(ref_grads))[:6])
            for key in ref_grads:
                torch.testing.assert_close(
                    grads[key], ref_grads[key], rtol = 1e-4, atol = 1e-6, msg = f"{name} {key}"
                )
        assert out["packed"][0][1] == pytest.approx(res["per_document"], rel = 1e-5)
        assert abs(out["one_document"][0][1] - res["per_document"]) > 1e-4
        if vocab_parallel:
            (ref_loss, ref_hidden, ref_head), (loss, hidden, head) = (
                res["ce"]["ref"],
                res["ce"]["tp"],
            )
            assert loss == pytest.approx(ref_loss, rel = 1e-5), (loss, ref_loss)
            torch.testing.assert_close(hidden, ref_hidden, rtol = 1e-4, atol = 1e-6)
            torch.testing.assert_close(head, ref_head, rtol = 1e-4, atol = 1e-6)
