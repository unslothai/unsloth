# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""eval_loss over several ranks when the last evaluation batch is not full: every rank held a part of the batch's token
mean, evaluate() keeps only the rows inside the dataset, and so a part of the last batch's loss was lost."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _rendezvous_port import free_port  # noqa: E402

pytest.importorskip("transformers")

WORKER = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
import importlib.util
# conftest's device spoof, which a subprocess does not get by itself.
spec = importlib.util.spec_from_file_location("_eval_conftest", os.path.join(sys.argv[1], "conftest.py"))
spec.loader.exec_module(importlib.util.module_from_spec(spec))
import torch
from test_eval_loss_counts_scored_tokens import _causal_model, _trainer
out, lengths, batch, metrics = sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == "1"
split = sys.argv[6] == "1"
world = int(os.environ.get("WORLD_SIZE", "1"))
rows = [{"input_ids": [5 + (7 * i + 3 * j) % 50 for j in range(n)]} for i, n in enumerate(lengths)]
for row in rows:
    row["labels"] = list(row["input_ids"])
kwargs = {"compute_metrics": lambda p: {"rows": len(p.label_ids)}} if metrics else {}
trainer = _trainer(_causal_model(), out + ".dir", **kwargs)
trainer.args.per_device_eval_batch_size = batch if split else batch // world
trainer.accelerator.dataloader_config.split_batches = split
result = trainer.evaluate(rows)
if trainer.is_world_process_zero():
    sums, counts = [], []
    with torch.no_grad():
        for row in rows:
            ids = torch.tensor([row["input_ids"]])
            logits = _causal_model().eval()(input_ids = ids).logits[0, :-1]
            sums.append(float(torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction = "sum")))
            counts.append(ids.shape[1] - 1)
    json.dump({"loss": result["eval_loss"], "rows": result.get("eval_rows"), "sums": sums, "counts": counts}, open(out, "w"))
"""


def _evaluate(
    tmp_path,
    lengths,
    world,
    batch,
    metrics = False,
    split = False,
):
    script, out = tmp_path / "worker.py", str(tmp_path / f"{world}.json")
    script.write_text(WORKER, encoding = "utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "2")
    env["PYTHONPATH"] = os.pathsep.join([str(Path(HERE).parent), env.get("PYTHONPATH", "")])
    launch = ["-m", "torch.distributed.run", "--nproc_per_node", str(world)]
    launch += ["--master_port", str(free_port())]
    flags = [HERE, out, json.dumps(lengths), str(batch), str(int(metrics)), str(int(split))]
    p = subprocess.run(
        [sys.executable, *(launch if world > 1 else []), str(script), *flags],
        env = env,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert p.returncode == 0 and os.path.exists(out), (p.stdout + p.stderr)[-4000:]
    with open(out, encoding = "utf-8") as f:
        return json.load(f)


def _token_mean(result, batch):
    # What evaluate() reports on one process: the token mean of every batch, weighted by its rows.
    sums, counts, total = result["sums"], result["counts"], 0.0
    for start in range(0, len(sums), batch):
        part = slice(start, start + batch)
        total += len(sums[part]) * sum(sums[part]) / sum(counts[part])
    return total / len(sums)


@pytest.mark.parametrize("metrics", [False, True], ids = ["loss only", "compute_metrics"])
@pytest.mark.parametrize(
    "lengths, batch",
    [([40, 40, 8], 2), ([40, 6, 11, 30, 5], 4), ([40, 6, 11, 30, 5, 21, 17], 4)],
    ids = ["one of two ranks", "one row of four", "three rows of four"],
)
def test_a_short_last_batch_counts_in_full(tmp_path, lengths, batch, metrics):
    result = _evaluate(tmp_path, lengths, world = 2, batch = batch, metrics = metrics)
    assert result["loss"] == pytest.approx(_token_mean(result, batch), rel = 1e-5)
    if metrics:
        assert result["rows"] == len(lengths)


def test_a_batch_split_between_the_ranks(tmp_path):
    # One batch only: Trainer weights a full split batch by its size on every rank, a short one by its rows.
    result = _evaluate(tmp_path, [5, 21, 17], world = 2, batch = 4, split = True)
    assert result["loss"] == pytest.approx(_token_mean(result, 4), rel = 1e-5)


def test_full_batches_equal_one_process(tmp_path):
    lengths = [40, 6, 11, 30, 5, 21, 17, 9]
    two = _evaluate(tmp_path, lengths, world = 2, batch = 4)
    one = _evaluate(tmp_path, lengths, world = 1, batch = 4)
    assert two["loss"] == pytest.approx(one["loss"], rel = 1e-5)
    assert two["loss"] == pytest.approx(_token_mean(two, 4), rel = 1e-5)


def test_only_token_targets_are_ignored():
    import torch
    from unsloth.models._utils import score_kept_eval_rows

    tokens, multi_label = torch.ones(2, 3, dtype = torch.long), torch.ones(2, 3)
    assert score_kept_eval_rows({"labels": tokens}, 1, 2)["labels"].tolist() == [
        [1] * 3,
        [-100] * 3,
    ]
    assert tokens.eq(1).all()
    assert score_kept_eval_rows({"labels": multi_label}, 1, 2)["labels"] is multi_label
