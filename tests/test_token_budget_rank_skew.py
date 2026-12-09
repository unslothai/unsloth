# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_TOKEN_BUDGET when DDP ranks need different chunk counts: a lighter rank cuts its batch at
exact boundaries into as many chunks as the heaviest rank, so the heavy rank still splits. Gradients
must equal the unsplit DDP step. Two CPU ranks over gloo with a real DistributedDataParallel."""

from __future__ import annotations

import importlib.util
import itertools
import multiprocessing
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")

# Only the multi-process tests need gloo and fork; the plan / chunk unit tests run everywhere.
_multi_process = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available() or sys.platform != "linux",
    reason = "needs torch.distributed with gloo and the fork start method (Linux only)",
)

_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "utils" / "token_budget.py"
_spec = importlib.util.spec_from_file_location("_unsloth_token_budget_skew", _PATH)
tb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tb
_spec.loader.exec_module(tb)

_BUDGET = 4096
_WORLD = 2


class _TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = torch.nn.Embedding(32, 8)
        self.head = torch.nn.Linear(8, 32)

    def forward(self, input_ids, labels, num_items):
        logits = self.head(self.emb(input_ids))
        return (
            torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 32),
                labels[:, 1:].reshape(-1),
                ignore_index = -100,
                reduction = "sum",
            )
            / num_items
        )


def _packed(segments, seed):
    gen = torch.Generator().manual_seed(seed)
    total = sum(segments)
    input_ids = torch.randint(1, 30, (1, total), generator = gen)
    position_ids = torch.cat([torch.arange(s) for s in segments]).unsqueeze(0)
    labels = input_ids.clone()
    labels[position_ids == 0] = -100
    return {
        "input_ids": input_ids,
        "labels": labels,
        "position_ids": position_ids,
        "packed_seq_lengths": torch.tensor(segments, dtype = torch.int32),
    }


def _rows(rows, width, seed):
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 30, (rows, width), generator = gen)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return {"input_ids": input_ids, "labels": labels, "attention_mask": torch.ones_like(input_ids)}


_CASES = {
    # rank 0 needs 2 chunks; rank 1 fits the budget but can be cut in 2 at a sequence boundary.
    "packed": ([4096, 4096], [1024, 1024, 1024]),
    # rank 0 needs 2 chunks of 2 rows; rank 1 has 2 rows that fit in one chunk.
    "rows": ((4, 2048), (2, 2048)),
    # rank 1 is one sequence and cannot be cut, so every rank runs the step whole as before.
    "uncuttable": ([4096, 4096], [3072]),
    # Both ranks fit: neither looks for cut points, every rank runs whole.
    "fits": ([2048, 2048], [1024, 1024, 1024]),
}


def _batch(case, rank):
    spec = _CASES[case][rank]
    if case == "rows":
        return _rows(*spec, seed = rank)
    return _packed(spec, seed = rank)


def _worker(rank, init_file, case, queue):
    try:
        os.environ.pop("UNSLOTH_TOKEN_BALANCE", None)
        dist.init_process_group(
            "gloo", init_method = f"file://{init_file}", rank = rank, world_size = _WORLD
        )
        torch.set_num_threads(1)
        batch = _batch(case, rank)
        local = int((batch["labels"][:, 1:] != -100).sum())
        num_items = torch.tensor(local)
        dist.all_reduce(num_items)
        num_items = int(num_items)

        atoms_calls = []
        padding_free_atoms = tb._padding_free_atoms

        def counted_atoms(*args, **kwargs):
            atoms_calls.append(1)
            return padding_free_atoms(*args, **kwargs)

        tb._padding_free_atoms = counted_atoms

        def run(budget):
            model = torch.nn.parallel.DistributedDataParallel(_TinyLM())
            seen = []

            def training_step(
                ddp,
                inputs,
                num_items_in_batch = None,
            ):
                seen.append(int(inputs["input_ids"].numel()))
                loss = ddp(inputs["input_ids"], inputs["labels"], num_items_in_batch)
                loss.backward()
                return loss.detach()

            trainer = SimpleNamespace(
                training_step = training_step,
                get_train_dataloader = lambda: None,
                accelerator = SimpleNamespace(
                    distributed_type = "DistributedType.MULTI_GPU",
                    num_processes = _WORLD,
                    device = torch.device("cpu"),
                    no_sync = lambda m: m.no_sync(),
                ),
                args = SimpleNamespace(gradient_accumulation_steps = 1),
                model_accepts_loss_kwargs = True,
                label_smoother = None,
            )
            if budget:
                os.environ["UNSLOTH_TOKEN_BUDGET"] = str(budget)
            else:
                os.environ.pop("UNSLOTH_TOKEN_BUDGET", None)
            tb.install_token_budget(trainer)
            loss = trainer.training_step(model, dict(batch), num_items)
            grads = [p.grad.clone() for p in model.parameters()]
            return float(loss), grads, seen, getattr(trainer, "_unsloth_token_budget_splits", 0)

        ref_loss, ref_grads, ref_seen, _ = run(0)
        del atoms_calls[:]
        loss, grads, seen, splits = run(_BUDGET)
        tb._padding_free_atoms = padding_free_atoms
        max_diff = max(float((a - b).abs().max()) for a, b in zip(ref_grads, grads))
        queue.put(
            (
                rank,
                {
                    "ref_loss": ref_loss,
                    "loss": loss,
                    "max_grad_diff": max_diff,
                    "ref_seen": ref_seen,
                    "seen": seen,
                    "splits": splits,
                    "atoms_calls": len(atoms_calls),
                },
            )
        )
        dist.destroy_process_group()
    except BaseException as error:
        queue.put((rank, repr(error)))
        raise


def _run(case):
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "pg")
        procs = [
            ctx.Process(target = _worker, args = (rank, init_file, case, queue))
            for rank in range(_WORLD)
        ]
        for proc in procs:
            proc.start()
        try:
            results = dict(queue.get(timeout = 120) for _ in procs)
        finally:
            for proc in procs:
                proc.join(timeout = 60)
                if proc.is_alive():
                    proc.kill()
    for rank, result in results.items():
        assert isinstance(result, dict), f"rank {rank} failed: {result}"
    return results


@_multi_process
@pytest.mark.parametrize("case", ["packed", "rows"])
def test_lighter_rank_cuts_to_the_heaviest_ranks_chunk_count(case):
    results = _run(case)
    for rank, result in results.items():
        # Unsplit reference: one forward per rank, the heaviest holding 8192 tokens.
        assert len(result["ref_seen"]) == 1
        # Split: both ranks run the same number of chunks, none over the budget.
        assert result["splits"] == 1, (rank, result)
        assert len(result["seen"]) == 2, (rank, result)
        assert max(result["seen"]) <= _BUDGET, (rank, result)
        assert sum(result["seen"]) == result["ref_seen"][0]
        # Same loss and DDP-averaged gradients as the unsplit step.
        assert result["loss"] == pytest.approx(result["ref_loss"], rel = 1e-5)
        assert result["max_grad_diff"] < 1e-6, (rank, result)


@_multi_process
def test_ranks_that_cannot_reach_the_same_count_run_whole():
    results = _run("uncuttable")
    for result in results.values():
        assert result["splits"] == 0
        assert result["seen"] == result["ref_seen"]
        assert result["max_grad_diff"] == 0.0


def test_equalize_plan_bisects_the_heaviest_chunk_at_exact_boundaries():
    batch = _packed([1024, 1024, 1024], seed = 0)
    plan = tb._budget_plan(batch, _BUDGET, whole = True)
    assert plan[3] == [3]
    chunks = tb._plan_chunks(batch, tb._equalize_plan(plan, 3))
    assert [c["input_ids"].shape[1] for c in chunks] == [1024, 1024, 1024]
    for key in ("input_ids", "labels", "position_ids"):
        assert torch.equal(torch.cat([c[key] for c in chunks], dim = 1), batch[key])
    for chunk in chunks:
        assert int(chunk["position_ids"][0, 0]) == 0
        assert chunk["packed_seq_lengths"]._unsloth_lengths_tuple == (1024,)
    # A cut is never made where it would drop a real next-token target.
    batch["labels"][0, 1024] = 7
    plan = tb._budget_plan(batch, _BUDGET, whole = True)
    assert len(plan[1]) == 2 and plan[1][0] == [1024, 1024]


@pytest.mark.parametrize("segments", [[2048, 2048, 0], [0, 2048, 2048], [2048, 0, 2048]])
def test_empty_packed_sequences_never_become_cut_points(segments):
    batch = _packed([s for s in segments if s], seed = 0)
    batch["packed_seq_lengths"] = torch.tensor(segments, dtype = torch.int32)
    plan = tb._budget_plan(batch, _BUDGET, whole = True)
    assert len(plan[1]) == 2
    chunks = tb._plan_chunks(batch, tb._equalize_plan(plan, 2))
    assert [c["input_ids"].shape[1] for c in chunks] == [2048, 2048]
    assert sum(len(c["packed_seq_lengths"]) for c in chunks) == len(segments)


def test_over_budget_packed_batch_cuts_only_at_masked_boundaries():
    batch = _packed([1024, 1024, 1024, 1024, 1024], seed = 0)
    batch["labels"][0, 2048] = 7
    chunks = tb.split_batch_by_token_budget(batch, 2048)
    sizes = [c["input_ids"].shape[1] for c in chunks]
    assert sum(sizes) == 5120 and len(chunks) > 1
    stops = list(itertools.accumulate(sizes))[:-1]
    assert 2048 not in stops
    assert all(int(batch["labels"][0, stop]) == -100 for stop in stops)


def test_per_token_label_vectors_cut_only_where_every_entry_is_masked():
    batch = _packed([2048, 2048, 2048], seed = 0)
    batch["labels"] = batch["labels"].unsqueeze(-1).expand(-1, -1, 2).clone()
    batch["labels"][0, 2048, 1] = 7
    chunks = tb.split_batch_by_token_budget(batch, 4096)
    assert [c["input_ids"].shape[1] for c in chunks] == [4096, 2048]


@_multi_process
def test_packed_batches_that_fit_on_every_rank_skip_the_cut_point_device_reads():
    # A packed batch's cut points need device reads (labels at the cuts, position_ids); when every
    # rank fits the budget nobody splits, so no rank should pay for them.
    results = _run("fits")
    for rank, result in results.items():
        assert result["splits"] == 0, (rank, result)
        assert result["seen"] == result["ref_seen"]
        assert result["atoms_calls"] == 0, (rank, result)


def test_padding_zeros_in_position_ids_are_not_sequence_starts():
    # A single padded row whose padding repeats position 0, no packed_seq_lengths: padding must not
    # become sequences, else another rank's split can cut this row into an all-padding chunk.
    real = [4, 4]
    pad = 16
    total = sum(real) + pad
    input_ids = torch.randint(1, 30, (1, total), generator = torch.Generator().manual_seed(0))
    position_ids = torch.cat([torch.arange(s) for s in real] + [torch.zeros(pad, dtype = torch.long)])
    attention_mask = torch.ones(1, total, dtype = torch.long)
    attention_mask[0, sum(real) :] = 0
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    labels[0, [0, 4]] = -100
    batch = {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "position_ids": position_ids.unsqueeze(0),
    }
    plan = tb._budget_plan(batch, _BUDGET, whole = True)
    assert len(plan[1]) == len(real)
    chunks = tb._plan_chunks(batch, tb._equalize_plan(plan, 2))
    assert [c["input_ids"].shape[1] for c in chunks] == [4, 20]
    assert all(int(c["attention_mask"].sum()) > 0 for c in chunks)
    for key in batch:
        assert torch.equal(torch.cat([c[key] for c in chunks], dim = 1), batch[key])
