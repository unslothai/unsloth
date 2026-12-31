# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A streamed vision dataset gives the model every pixel of its rows, for training and evaluation."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "_streamed_pictures", ROOT / "unsloth" / "models" / "_streamed_pictures.py"
)
streamed_pictures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(streamed_pictures)

ROWS, PATCHES = 12, 5


class Trainer(transformers.Trainer):
    def _get_train_sampler(self, *_):
        return None


streamed_pictures.keep_streamed_pictures_whole(Trainer)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(
        self,
        input_ids,
        pixel_values = None,
    ):
        return {"loss": (self.weight * input_ids).sum()}


class TextCollator:
    def __call__(self, rows):
        return {"input_ids": torch.tensor([[row["x"]] * 3 for row in rows])}


class DataCollatorForVisionThings(TextCollator):
    def __call__(self, rows):
        # As many patches as the picture is large, whatever the number of rows.
        patches = [float(row["x"]) for row in rows for _ in range(PATCHES + row["x"] % 2)]
        return {**super().__call__(rows), "pixel_values": torch.tensor(patches)[:, None]}


class PicksOne:
    def __init__(self):
        self.text, self.media = TextCollator(), DataCollatorForVisionThings()

    def __call__(self, rows):
        return self.media(rows)


def rows_of(streamed):
    from datasets import Dataset, IterableDataset

    rows = [{"x": i} for i in range(ROWS)]
    if streamed:
        return IterableDataset.from_generator(lambda: iter(rows))
    return Dataset.from_list(rows)


def make(
    collator,
    path,
    dispatch = None,
    streamed = True,
):
    args = transformers.TrainingArguments(
        output_dir = str(path),
        per_device_train_batch_size = 2,
        per_device_eval_batch_size = 2,
        max_steps = 6,
        report_to = "none",
        remove_unused_columns = False,
        use_cpu = True,
        accelerator_config = {"dispatch_batches": dispatch},
    )
    data = rows_of(streamed)
    return Trainer(
        model = Model(),
        args = args,
        data_collator = collator,
        train_dataset = data,
        eval_dataset = data,
    )


def read(loader):
    return [{name: value.tolist() for name, value in batch.items()} for batch in loader]


LOADERS = {
    "train": lambda trainer: trainer.get_train_dataloader(),
    "eval": lambda trainer: trainer.get_eval_dataloader(),
    "test": lambda trainer: trainer.get_test_dataloader(trainer.eval_dataset),
}


@pytest.mark.parametrize("which", LOADERS)
@pytest.mark.parametrize("collator", [DataCollatorForVisionThings, PicksOne])
def test_streamed_batches_equal_those_of_the_whole_dataset(tmp_path, which, collator):
    streamed = make(collator(), tmp_path)
    batches = read(LOADERS[which](streamed))
    assert batches == read(LOADERS[which](make(collator(), tmp_path, streamed = False)))
    assert [len(batch["pixel_values"]) for batch in batches] == [2 * PATCHES + 1] * (ROWS // 2)
    assert streamed.accelerator.dataloader_config.dispatch_batches is None


def test_asking_for_dispatch_is_refused_with_a_message(tmp_path, caplog):
    trainer = make(DataCollatorForVisionThings(), tmp_path, dispatch = True)
    with caplog.at_level("WARNING", logger = "unsloth"):
        batches = read(trainer.get_train_dataloader())
    assert len(batches[0]["pixel_values"]) == 2 * PATCHES + 1
    assert "dispatch_batches" in caplog.text
    assert trainer.accelerator.dataloader_config.dispatch_batches is True


def test_text_is_dispatched_as_before(tmp_path):
    loader = make(TextCollator(), tmp_path).get_train_dataloader()
    assert type(loader).__name__ == "DataLoaderDispatcher"
    assert len(read(loader)) == ROWS // 2


def test_two_processes_share_the_rows(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    ranks = []
    for rank in "01":
        env = dict(
            os.environ,
            RANK = rank,
            LOCAL_RANK = rank,
            WORLD_SIZE = "2",
            MASTER_ADDR = "127.0.0.1",
            MASTER_PORT = port,
            USE_LIBUV = "0",
        )
        command = [sys.executable, __file__, str(tmp_path)]
        ranks.append(
            subprocess.Popen(
                command, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True
            )
        )
    said = [rank.communicate(timeout = 600)[0] for rank in ranks]
    assert [rank.returncode for rank in ranks] == [0, 0], said[0][-3000:] + said[1][-3000:]
    batches = [json.loads(text.split("BATCHES ")[1].splitlines()[0]) for text in said]
    seen = [batch["input_ids"][row][0] for rank in batches for batch in rank for row in range(2)]
    assert sorted(seen) == list(range(ROWS))
    assert all(len(b["pixel_values"]) == 2 * PATCHES + 1 for rank in batches for b in rank)


if __name__ == "__main__":
    trainer = make(DataCollatorForVisionThings(), sys.argv[1])
    print("BATCHES " + json.dumps(read(trainer.get_train_dataloader())), flush = True)
