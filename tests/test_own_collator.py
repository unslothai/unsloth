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


def _stand_ins():
    pytest.importorskip("torch")
    from unsloth.models import _own_collator
    return _own_collator


def test_a_missing_label_is_added_and_the_collator_can_go_to_a_worker():
    import pickle

    import transformers

    own = _stand_ins()
    stock = transformers.DataCollatorForSeq2Seq
    assert own.is_own_collator(_Padder(None), stock) and not own.is_own_collator(stock(None), stock)
    assert not own.is_own_collator(transformers.DataCollatorWithPadding(None), stock)
    tokenizer = types.SimpleNamespace(pad_token_id = 0)
    collator = pickle.loads(pickle.dumps(own.labels_if_missing(_Padder(tokenizer))))
    assert isinstance(collator, _Padder) and collator.tokenizer.pad_token_id == 0
    assert own.is_own_collator(collator, stock) and own.labels_if_missing(collator) is collator
    assert collator([[5, 6, 0]])["labels"].tolist() == [[5, 6, -100]]
    assert "labels" not in _Padder(tokenizer)([[1]])


class _Counter(_Padder):
    __slots__ = ("calls",)

    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        self.calls += 1
        self.seen = len(features)
        return super().__call__([[token + self.shift for token in row] for row in features])


def test_the_users_object_keeps_its_state_and_its_later_edits():
    collator = _Counter(types.SimpleNamespace(pad_token_id = 0))
    collator.calls, collator.shift = 0, 0
    used = _stand_ins().labels_if_missing(collator)
    used([[1], [2]])
    collator.shift = 10
    assert used([[1]])["labels"].tolist() == [[11]]
    assert (collator.calls, collator.seen) == (2, 1)
    used.shift = 20
    assert collator.shift == 20


def test_masked_rows_are_never_trained_on_all_tokens():
    class DropsLabels(_Padder):
        def __call__(
            self,
            features,
            return_tensors = None,
        ):
            return super().__call__([row["input_ids"] for row in features])

    used = _stand_ins().labels_if_missing(DropsLabels(types.SimpleNamespace(pad_token_id = 0)))
    assert used([{"input_ids": [1, 2]}])["labels"].tolist() == [[1, 2]]
    with pytest.raises(ValueError, match = "DropsLabels returns a batch without them"):
        used([{"input_ids": [1, 2], "labels": [-100, 2]}])


class _KeepsLabels(_Padder):
    def __call__(
        self,
        features,
        return_tensors = None,
    ):
        import torch
        names = [name for name in ("input_ids", "labels") if name in features[0]]
        return {name: torch.tensor([list(row[name]) for row in features]) for name in names}


@pytest.mark.parametrize(
    "completion_only_loss, columns, wanted",
    [
        (None, ["prompt", "completion"], [-100, 6, -100]),
        (True, ["input_ids"], [-100, 6, -100]),
        (None, ["input_ids"], [5, 6, -100]),
        (False, ["prompt", "completion"], [5, 6, -100]),
    ],
)
def test_the_users_collator_gets_labels_for_masked_rows(completion_only_loss, columns, wanted):
    import pickle

    args = types.SimpleNamespace(completion_only_loss = completion_only_loss)
    tokenizer = types.SimpleNamespace(pad_token_id = 0)
    used = _stand_ins().labels_if_missing(_KeepsLabels(tokenizer), args, columns)
    row = {"input_ids": [5, 6, 7], "completion_mask": [0, 1, 1], "assistant_masks": [1, 1, 0]}
    for collator in (used, pickle.loads(pickle.dumps(used))):
        assert collator([row])["labels"].tolist() == [wanted]
        assert "labels" not in row
        assert collator([{**row, "labels": [-100, -100, 7]}])["labels"].tolist() == [
            [-100, -100, 7]
        ]


class _Processor:
    image_processor = "images"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, text):
        return "processor", text


def test_a_processor_can_pad_and_stays_the_users_processor():
    import pickle

    own = _stand_ins()
    tokenizer = types.SimpleNamespace(pad = 1, pad_token_id = 0)
    collator = _Padder(_Processor(tokenizer))
    own.let_processor_pad(own.labels_if_missing(collator))
    for held in (collator.tokenizer, pickle.loads(pickle.dumps(collator)).tokenizer):
        assert isinstance(held, _Processor) and held("hi") == ("processor", "hi")
        assert (held.pad, held.pad_token_id, held.image_processor) == (1, 0, "images")
        assert held.tokenizer == tokenizer
    before = collator.tokenizer
    own.let_processor_pad(collator)
    assert collator.tokenizer is before
    text_only = _Padder(tokenizer)
    own.let_processor_pad(text_only)
    assert text_only.tokenizer is tokenizer
