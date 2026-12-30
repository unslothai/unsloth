# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import re
import subprocess
import sys
import types

import pytest
from transformers import DataCollatorForSeq2Seq


class _Padder(DataCollatorForSeq2Seq):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        import torch
        return {"input_ids": torch.tensor(features)}


HERE = os.path.dirname(os.path.abspath(__file__))


def test_the_trainer_uses_the_collator_of_the_user():
    for name in ("torch", "torchvision", "trl"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    # A real load patches Trainer for the whole process, so it gets its own.
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
    done = subprocess.run(
        command + [os.path.join(HERE, "_own_collator_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])


def test_a_missing_label_is_added_and_the_collator_can_go_to_a_worker():
    import pickle

    import torch
    import transformers
    from unsloth.models._own_collator import is_own_collator, labels_if_missing

    stock = transformers.DataCollatorForSeq2Seq
    assert is_own_collator(_Padder(None), stock) and not is_own_collator(stock(None), stock)
    assert not is_own_collator(transformers.DataCollatorWithPadding(None), stock)
    tokenizer = types.SimpleNamespace(pad_token_id = 0)
    collator = pickle.loads(pickle.dumps(labels_if_missing(_Padder(tokenizer))))
    assert isinstance(collator, _Padder) and collator.tokenizer.pad_token_id == 0
    assert collator([[5, 6, 0]])["labels"].tolist() == [[5, 6, -100]]
    assert torch.equal(_Padder(tokenizer)([[1]])["input_ids"], torch.tensor([[1]]))
