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
    _batch_layout,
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


def _layout(world, per_device, ga):
    args = SimpleNamespace(
        train_batch_size = per_device, gradient_accumulation_steps = ga, world_size = world
    )
    return _batch_layout(args)


def _digest(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def test_streaming_pack_resume_across_dp_sizes():
    control = _global_steps(1, 4, 2, STEPS)
    flat = [row for step in control for row in step]
    consumed = SAVE_AT * 8

    # Same samples per step (DP=2 at half the per-device batch): every resumed step is bit-identical.
    resumed = _global_steps(2, 2, 2, STEPS - SAVE_AT, skip_steps = SAVE_AT)
    assert [_digest(s) for s in resumed] == [_digest(s) for s in control[SAVE_AT:]]
    saved = _layout(1, 4, 2)
    assert _resume_data_skip_mismatch(saved, _layout(2, 2, 2), SAVE_AT) is None

    # Same per-device batch on twice the processes: the skip overshoots and samples are dropped.
    resumed = _global_steps(2, 4, 2, 1, skip_steps = SAVE_AT)
    dropped = flat.index(resumed[0][0]) - consumed
    assert dropped == consumed
    wider = _layout(2, 4, 2)
    message = _resume_data_skip_mismatch(saved, wider, SAVE_AT)
    assert message is not None and f"skips {dropped} samples" in message

    narrower = _layout(1, 4, 1)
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
    ga = 2,
):
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments

    data = Dataset.from_dict({"x": torch.randn(64, 4).tolist(), "labels": torch.randn(64).tolist()})
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = per_device,
        gradient_accumulation_steps = ga,
        max_steps = 6,
        save_steps = 3,
        report_to = [],
        use_cpu = True,
        ignore_data_skip = ignore_data_skip,
        save_only_model = False,
    )
    return Trainer(model = _Tiny(), args = args, train_dataset = data)


def _guarded(trainer):
    cb = _unsloth_resume_data_guard(trainer)
    assert _unsloth_resume_data_guard(trainer) is cb
    return trainer, cb


def _live(trainer):
    # restore_callback_states_from_checkpoint swaps in a rebuilt instance.
    return next(
        cb for cb in trainer.callback_handler.callbacks if type(cb).__name__ == _DATA_PROGRESS_NAME
    )


def test_checkpoint_records_layout_and_resume_warns(tmp_path):
    pytest.importorskip("datasets")
    trainer, _ = _guarded(_trainer(tmp_path, 2))
    names = [type(cb).__name__ for cb in trainer.callback_handler.callbacks]
    assert names.count(_DATA_PROGRESS_NAME) == 1
    trainer.train()
    checkpoint = Path(tmp_path) / "checkpoint-3"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    layout = state["stateful_callbacks"][_DATA_PROGRESS_NAME]["attributes"]["layout"]
    assert layout["rows_per_step"] == 4 and layout["data_parallel_size"] == 1

    def resume(name, per_device, **kwargs):
        trainer, _ = _guarded(_trainer(tmp_path / name, per_device, **kwargs))
        trainer.train(resume_from_checkpoint = str(checkpoint))
        return trainer, _live(trainer).last_warning

    assert resume("same", 2)[1] is None
    message = resume("more_ga", 2, ga = 4)[1]
    assert message is not None and "skips 12 samples" in message
    assert "accumulation 4" in message and "accumulation 2" in message
    assert resume("off", 2, ga = 4, ignore_data_skip = True)[1] is None
    # transformers 4.x resumes with the checkpoint's per-device batch whatever args say, so only
    # the batch the Trainer really ran with may decide (5.x keeps args unless auto_find_batch_size).
    trainer, message = resume("wide", 4)
    if trainer._train_batch_size == 2:
        assert message is None
    else:
        assert message is not None and "skips 12 samples" in message


def test_resume_from_checkpoint_without_layout(tmp_path):
    # A checkpoint saved before the callback existed: resuming must still save, and starts recording.
    pytest.importorskip("datasets")
    _trainer(tmp_path / "old", 2).train()
    checkpoint = Path(tmp_path) / "old" / "checkpoint-3"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    assert _DATA_PROGRESS_NAME not in state["stateful_callbacks"]
    trainer, _ = _guarded(_trainer(tmp_path / "new", 2, ga = 4))
    trainer.train(resume_from_checkpoint = str(checkpoint))
    assert _live(trainer).last_warning is None
    state = json.loads((Path(tmp_path) / "new" / "checkpoint-6" / "trainer_state.json").read_text())
    layout = state["stateful_callbacks"][_DATA_PROGRESS_NAME]["attributes"]["layout"]
    assert layout["rows_per_step"] == 8 and layout["gradient_accumulation_steps"] == 4


def test_map_style_resume_position_counts_whole_epochs():
    # 10 rows, one rank: batch 6 and batch 8 both make 2 batches per epoch, so step 2 is the start of
    # epoch 2 for either layout and nothing is skipped.
    def layout(rows, per_epoch):
        return {
            "rows_per_step": rows,
            "per_device_train_batch_size": rows,
            "gradient_accumulation_steps": 1,
            "data_parallel_size": 1,
            "updates_per_epoch": per_epoch,
        }

    assert _resume_data_skip_mismatch(layout(6, 2), layout(8, 2), 2) is None
    message = _resume_data_skip_mismatch(layout(6, 2), layout(8, 2), 3)
    assert "skips 2 samples" in message and "epoch 2" in message
    message = _resume_data_skip_mismatch(layout(4, 5), layout(8, 3), 4)
    assert "starts at sample 8 of epoch 2" in message and "sample 16 of epoch 1" in message
    # drop_last: the same samples per step can still split the epoch differently (2 vs 1 steps).
    message = _resume_data_skip_mismatch(layout(8, 2), layout(8, 1), 1)
    assert "starts at sample 0 of epoch 2" in message and "sample 8 of epoch 1" in message


def test_layout_uses_effective_batch_and_data_parallel_ranks():
    args = SimpleNamespace(train_batch_size = 8, gradient_accumulation_steps = 2, world_size = 2)
    # auto_find_batch_size lowered the batch the Trainer actually uses.
    shrunk = SimpleNamespace(_train_batch_size = 4)
    assert _batch_layout(args, shrunk)["rows_per_step"] == 16
    # Context-parallel peers share a batch: the Trainer's total counts data-parallel ranks only.
    cp = SimpleNamespace(_train_batch_size = 8, get_total_train_batch_size = lambda args: 8 * 2 * 1)
    layout = _batch_layout(args, cp)
    assert layout["rows_per_step"] == 16 and layout["data_parallel_size"] == 1
    # split_batches: two ranks share each batch, so the samples per step match one rank.
    split = SimpleNamespace(
        _train_batch_size = 4,
        get_total_train_batch_size = lambda args: 4 * 2 * 2,
        accelerator = SimpleNamespace(split_batches = True),
    )
    layout = _batch_layout(SimpleNamespace(gradient_accumulation_steps = 2, world_size = 2), split)
    assert layout["rows_per_step"] == 8 and layout["data_parallel_size"] == 1


def test_inner_training_loop_runs_the_guard():
    source = (Path(__file__).resolve().parents[2] / "unsloth" / "models" / "llama.py").read_text()
    assert "_unsloth_resume_data_guard(self, resume_from_checkpoint)" in source
