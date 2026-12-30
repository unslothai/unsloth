# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import numpy as np
import pytest
import torch
import unsloth  # noqa: F401
from unsloth import FastLanguageModel  # noqa: F401  installs Unsloth's prediction step
from transformers import Qwen3Config, Qwen3ForSequenceClassification, Trainer, TrainingArguments
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

ROWS = [{"input_ids": [3 + i, 4, 5 + i, 6], "attention_mask": [1] * 4} for i in range(6)]
LABELS = [0, 1, 2, 0, 1, 2]


@pytest.fixture(autouse = True)
def _no_spoofed_card(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)


def _collate(rows):
    return {k: torch.tensor([row[k] for row in rows]) for k in rows[0]}


def _trainer(
    tmp_path,
    model = None,
    processing_class = None,
):
    if model is None:
        torch.manual_seed(0)
        model = Qwen3ForSequenceClassification(
            Qwen3Config(
                vocab_size = 32,
                hidden_size = 16,
                intermediate_size = 16,
                num_hidden_layers = 1,
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 8,
                num_labels = 3,
                pad_token_id = 0,
            )
        )
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_eval_batch_size = 2,
        use_cpu = True,
        report_to = "none",
        label_names = ["labels"],
        remove_unused_columns = False,
    )
    trainer = Trainer(model = model, args = args, data_collator = _collate)
    trainer.processing_class = processing_class
    assert trainer.prediction_step.__func__.__name__ == "unsloth_prediction_step"
    return trainer


def _with_labels():
    return [{**row, "labels": label} for row, label in zip(ROWS, LABELS)]


def test_a_classifier_scores_rows_without_labels(tmp_path):
    trainer = _trainer(tmp_path)
    scored = trainer.predict(_with_labels())
    assert scored.metrics["test_loss"] > 0
    plain = trainer.predict(ROWS)
    assert plain.label_ids is None and "test_loss" not in plain.metrics
    assert plain.predictions.shape == (6, 3)
    assert np.array_equal(plain.predictions, scored.predictions)


class _ReturnsCache(torch.nn.Module):
    """A model whose config names no keys to ignore, as Qwen3.5 has it."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head = torch.nn.Linear(1, 3)

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        labels = None,
        **kwargs,
    ):
        logits = self.head(input_ids.float().mean(-1, keepdim = True))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
        return SequenceClassifierOutputWithPast(loss = loss, logits = logits, past_key_values = object())


class _Config:
    def to_dict(self):
        return {}


@pytest.mark.parametrize("rows", [ROWS, _with_labels()], ids = ["no labels", "labels"])
def test_the_kv_cache_is_no_prediction(tmp_path, rows):
    predictions = _trainer(tmp_path, _ReturnsCache(_Config())).predict(rows).predictions
    assert isinstance(predictions, np.ndarray) and predictions.shape == (6, 3)


def test_the_callers_ignore_list_wins(tmp_path):
    trainer = _trainer(tmp_path)
    step = trainer.prediction_step
    batch = _collate(ROWS[:2])
    assert step(trainer.model, batch, False, ignore_keys = ["logits", "past_key_values"])[1] == ()
    assert step(trainer.model, batch, False)[1].shape == (2, 3)


def test_text_prompts_are_still_tokenized(tmp_path):
    seen = []

    class Batch(dict):
        def to(self, device):
            return self

    def tokenizer(prompts, **kwargs):
        seen.append((prompts, kwargs))
        return Batch(_collate(ROWS[: len(prompts)]))

    trainer = _trainer(tmp_path, processing_class = tokenizer)
    loss, logits, labels = trainer.prediction_step(
        trainer.model, {"prompt": ["a", "b"]}, False, None
    )
    assert loss is None and labels is None and logits.shape == (2, 3)
    assert seen == [(["a", "b"], {"padding": True, "truncation": True, "return_tensors": "pt"})]
