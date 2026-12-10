# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A resume that changes samples per optimizer step lands the data skip on the wrong sample.

The Trainer skips global_step x (current rows per step), so DP=1 -> DP=2 at the same per-device
batch silently drops samples. A packed streaming run shows the exact damage; the guard records the
layout in each checkpoint and reports the same count on resume."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from unsloth.models._utils import (
    _DATA_PROGRESS_NAME,
    _resume_data_skip_mismatch,
    _unsloth_resume_data_guard,
)

SEQ, SAVE_AT, STEPS = 64, 5, 12


def _packed_stream():
    datasets = pytest.importorskip("datasets")
    data_utils = pytest.importorskip("trl.data_utils")

    def gen():
        rng = np.random.default_rng(0)
        for _ in range(3000):
            n = int(rng.integers(5, 50))
            ids = rng.integers(0, 1000, n).tolist()
            yield {"input_ids": ids, "labels": [-100] * (n // 3) + ids[n // 3 :]}

    ds = datasets.IterableDataset.from_generator(gen).shuffle(seed = 7, buffer_size = 97)
    # Map batches of 33 rows straddle every checkpoint, so packing and shuffle buffers are mid-fill.
    return data_utils.pack_dataset(ds, SEQ, "bfd", {"batch_size": 33})


def _global_steps(
    world,
    per_device,
    ga,
    steps,
    skip_steps = 0,
):
    """Rows of each optimizer step across ranks, with the Trainer's skip of global_step x GA batches."""
    from accelerate.data_loader import prepare_data_loader, skip_first_batches

    loaders = [
        prepare_data_loader(
            torch.utils.data.DataLoader(_packed_stream(), batch_size = per_device, collate_fn = list),
            device = torch.device("cpu"),
            num_processes = world,
            process_index = rank,
            put_on_device = False,
            dispatch_batches = False,
        )
        for rank in range(world)
    ]
    if skip_steps:
        loaders = [skip_first_batches(dl, skip_steps * ga) for dl in loaders]
    iters = [iter(dl) for dl in loaders]
    out = []
    for _ in range(steps):
        rows = []
        for _ in range(ga):
            for it in iters:
                rows += next(it)
        out.append(
            [(tuple(r["input_ids"]), tuple(r["seq_lengths"]), tuple(r["labels"])) for r in rows]
        )
    return out


def _digest(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def test_streaming_pack_resume_across_dp_sizes():
    control = _global_steps(1, 4, 2, STEPS)
    flat = [row for step in control for row in step]
    consumed = SAVE_AT * 8

    # Same samples per step (DP=2 at half the per-device batch): every resumed step is bit-identical.
    resumed = _global_steps(2, 2, 2, STEPS - SAVE_AT, skip_steps = SAVE_AT)
    assert [_digest(s) for s in resumed] == [_digest(s) for s in control[SAVE_AT:]]
    saved = {
        "rows_per_step": 8,
        "world_size": 1,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
    }
    same = SimpleNamespace(train_batch_size = 2, gradient_accumulation_steps = 2, world_size = 2)
    assert _resume_data_skip_mismatch(saved, same, SAVE_AT) is None

    # Same per-device batch on twice the processes: the skip overshoots and samples are dropped.
    resumed = _global_steps(2, 4, 2, 1, skip_steps = SAVE_AT)
    dropped = flat.index(resumed[0][0]) - consumed
    assert dropped == consumed
    wider = SimpleNamespace(train_batch_size = 4, gradient_accumulation_steps = 2, world_size = 2)
    message = _resume_data_skip_mismatch(saved, wider, SAVE_AT)
    assert message is not None and f"skips {dropped} samples" in message

    narrower = SimpleNamespace(train_batch_size = 4, gradient_accumulation_steps = 1, world_size = 1)
    assert "replays 20 samples" in _resume_data_skip_mismatch(saved, narrower, SAVE_AT)
    # Checkpoints from before the guard carry no layout: nothing to compare.
    assert _resume_data_skip_mismatch(None, wider, SAVE_AT) is None
    assert _resume_data_skip_mismatch({}, wider, SAVE_AT) is None


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(4, 1)

    def forward(
        self,
        x,
        labels = None,
    ):
        loss = ((self.w(x).squeeze(-1) - labels) ** 2).mean()
        return {"loss": loss}


def _trainer(
    tmp_path,
    per_device,
    ignore_data_skip = False,
):
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    data = Dataset.from_dict({"x": torch.randn(64, 4).tolist(), "labels": torch.randn(64).tolist()})
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = per_device,
        gradient_accumulation_steps = 2,
        max_steps = 6,
        save_steps = 3,
        report_to = [],
        use_cpu = True,
        ignore_data_skip = ignore_data_skip,
        save_only_model = False,
    )
    return Trainer(model = _Tiny(), args = args, train_dataset = data)


def test_checkpoint_records_layout_and_resume_warns(tmp_path):
    pytest.importorskip("datasets")
    trainer = _trainer(tmp_path, 2)
    assert _unsloth_resume_data_guard(trainer, None) is None
    assert _unsloth_resume_data_guard(trainer, None) is None
    names = [type(cb).__name__ for cb in trainer.callback_handler.callbacks]
    assert names.count(_DATA_PROGRESS_NAME) == 1
    trainer.train()
    checkpoint = Path(tmp_path) / "checkpoint-3"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    attributes = state["stateful_callbacks"][_DATA_PROGRESS_NAME]["attributes"]
    assert attributes["rows_per_step"] == 4 and attributes["world_size"] == 1

    assert _unsloth_resume_data_guard(_trainer(tmp_path / "same", 2), str(checkpoint)) is None
    message = _unsloth_resume_data_guard(_trainer(tmp_path / "wide", 4), str(checkpoint))
    assert message is not None and "skips 12 samples of the 12" in message
    assert (
        _unsloth_resume_data_guard(
            _trainer(tmp_path / "off", 4, ignore_data_skip = True), str(checkpoint)
        )
        is None
    )


def test_inner_training_loop_runs_the_guard():
    source = (Path(__file__).resolve().parents[2] / "unsloth" / "models" / "llama.py").read_text()
    assert "_unsloth_resume_data_guard(self, resume_from_checkpoint)" in source
