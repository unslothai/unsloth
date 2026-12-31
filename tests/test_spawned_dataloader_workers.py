# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""dataloader_num_workers > 0 works where dataloader workers are spawned, as on Windows."""

import copy
import importlib.util
import os
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


class Trainer(SimpleNamespace):
    """A SimpleNamespace cannot be referenced weakly."""


class Collator:
    padding_free = True

    def torch_call(self, examples):
        rows = [token for example in examples for token in example["input_ids"]]
        return {"input_ids": torch.tensor([rows]), "labels": torch.tensor([rows])}


@pytest.mark.parametrize("wrap", ["enable_sample_packing", "enable_padding_free_metadata"])
@pytest.mark.parametrize("label", [None, -5])
def test_a_wrapped_collator_can_be_pickled(wrap, label):
    try:
        from unsloth.utils import packing
    except NotImplementedError as error:  # no GPU of a kind it knows, as on a Mac
        pytest.skip(reason = str(error))
    trainer = Trainer(args = SimpleNamespace(remove_unused_columns = True), data_collator = Collator())
    getattr(packing, wrap)(SimpleNamespace(max_seq_length = 16, children = lambda: []), trainer)
    if label is not None:
        trainer.label_smoother = SimpleNamespace(ignore_index = label)
    collator = trainer.data_collator
    sent = pickle.loads(pickle.dumps(collator))
    copied = copy.deepcopy(collator)
    examples = [{"input_ids": [10, 11, 12]}, {"input_ids": [13, 14]}]
    skipped = -100 if label is None else label
    for one in (collator, sent, copied):
        batch = one.torch_call(examples)
        assert batch["labels"].tolist() == [[skipped, 11, 12, skipped, 14]]
        assert batch["packed_seq_lengths"].tolist() == [3, 2]
    # The copies call themselves, not the collator they were made from.
    assert sent.torch_call.args[0] is sent and copied.torch_call.args[0] is copied


def test_training_with_a_spawned_worker_gives_the_same_losses():
    for name in ("torchvision", "trl", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    root = os.path.dirname(HERE)
    path = os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))
    done = subprocess.run(
        [sys.executable, os.path.join(HERE, "_spawned_dataloader_worker.py")],
        cwd = root,
        env = {**os.environ, "PYTHONPATH": path},
        capture_output = True,
        text = True,
        timeout = 1800,
    )
    assert done.returncode == 0 and "SAME LOSSES" in done.stdout, (done.stdout + done.stderr)[
        -6000:
    ]
