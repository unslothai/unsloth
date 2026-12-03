# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
import torch

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from core.training import drafter, token_preview_worker  # noqa: E402

IDS = [10, 11, 12, 13, 14, 15]
COMPLETION = [0, 0, 1, 1, 1, 1]
ASSISTANT = [0, 0, 0, 0, 1, 1]


def _collator_labels(row, completion_only_loss):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
    collator = DataCollatorForLanguageModeling(
        pad_token_id = 0, completion_only_loss = completion_only_loss
    )
    return collator([row])["labels"][0].tolist()


@pytest.mark.parametrize(
    "row, completion_only_loss",
    [
        ({"input_ids": IDS, "completion_mask": COMPLETION, "assistant_masks": ASSISTANT}, True),
        ({"input_ids": IDS, "completion_mask": COMPLETION, "assistant_masks": ASSISTANT}, False),
        ({"input_ids": IDS, "completion_mask": COMPLETION}, True),
        ({"input_ids": IDS, "completion_mask": COMPLETION}, False),
        ({"input_ids": IDS, "assistant_masks": ASSISTANT}, True),
        ({"input_ids": IDS}, True),
    ],
)
def test_drafter_examples_train_what_the_collator_trains(row, completion_only_loss):
    examples = drafter.collect_examples([row], 10, 2048, completion_only_loss)
    assert len(examples) == 1
    assert examples[0]["labels"] == _collator_labels(row, completion_only_loss)


def test_both_masks_intersect():
    row = {"input_ids": IDS, "completion_mask": COMPLETION, "assistant_masks": ASSISTANT}
    labels = drafter.collect_examples([row], 10, 2048, True)[0]["labels"]
    assert [t for t in labels if t != -100] == [14, 15]


def test_the_phase_reads_the_resolved_completion_only_loss():
    sft = types.SimpleNamespace(completion_only_loss = False, args = types.SimpleNamespace())
    assert drafter._sft_completion_only_loss(types.SimpleNamespace(trainer = sft)) is False
    unset = types.SimpleNamespace(trainer = types.SimpleNamespace(args = None))
    assert drafter._sft_completion_only_loss(unset) is True


def test_preview_masks_pretokenized_rows_by_their_assistant_masks():
    rows = [{"input_ids": IDS, "assistant_masks": ASSISTANT}]
    _ids, labels, _lengths, _masking = token_preview_worker._pretokenized(None, "m", rows, 2048, {})
    assert labels == [[-100, -100, -100, -100, 14, 15]]
    rendered = token_preview_worker._render_tokens(_Pieces(), IDS, labels[0])
    assert rendered["num_trained"] == 2


@pytest.mark.parametrize("masks_user_labels", [True, False])
def test_preview_masks_user_labels_as_the_installed_trl_does(monkeypatch, masks_user_labels):
    from utils.datasets import pretokenized

    monkeypatch.setattr(pretokenized, "_collator_masks_user_labels", lambda: masks_user_labels)
    rows = [{"input_ids": IDS, "labels": IDS, "assistant_masks": ASSISTANT}]
    _ids, labels, _lengths, _masking = token_preview_worker._pretokenized(
        None, "m", rows, 2048, {"train_on_completions": True}
    )
    assert labels == [[-100] * 4 + [14, 15] if masks_user_labels else IDS]


class _Pieces:
    def convert_ids_to_tokens(self, ids):
        return [str(i) for i in ids]

    def decode(self, ids):
        return "".join(map(str, ids))


class _CharTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def apply_chat_template(
        self,
        turns,
        add_generation_prompt = False,
        tokenize = False,
    ):
        text = "".join(f"<u>{t['content']}</u>" for t in turns)
        return text + ("<a>" if add_generation_prompt else "")

    def __call__(
        self,
        text,
        add_special_tokens = False,
    ):
        return {"input_ids": [ord(c) for c in text]}


class _Model(torch.nn.Module):
    def __init__(
        self,
        answer,
        pad,
        eos = None,
    ):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.answer = answer
        self.pad = pad
        self.asked = []
        self.generation_config = types.SimpleNamespace(eos_token_id = eos)

    def generate(self, input_ids, attention_mask, max_new_tokens, **_):
        self.asked.append((input_ids.shape[0], max_new_tokens))
        row = (self.answer + [self.pad] * max_new_tokens)[:max_new_tokens]
        new = torch.tensor([row] * input_ids.shape[0])
        return torch.cat([input_ids, new], 1)


def _row(text):
    ids = [ord(c) for c in text]
    return {"input_ids": ids, "labels": list(ids)}


def test_a_long_neighbour_does_not_shorten_a_short_prompts_answer():
    short, long = _row("<u>hi</u><a>ok"), _row("<u>" + "x" * 15 + "</u><a>ok")
    model = _Model(answer = list(range(100, 140)), pad = 0)
    out = drafter.regenerate_examples(
        model, _CharTokenizer(), [short, long, short], max_new_tokens = 16, max_seq_length = 32
    )
    prompt_short, prompt_long = len("<u>hi</u><a>"), len("<u>" + "x" * 15 + "</u><a>")
    assert [
        len(ex["input_ids"]) - p for ex, p in zip(out, (prompt_short, prompt_long, prompt_short))
    ] == [
        16,
        32 - prompt_long,
        16,
    ]
    assert all(len(ex["input_ids"]) <= 32 for ex in out)
    assert model.asked == [(2, 16), (1, 32 - prompt_long)]


def test_close_budgets_share_a_batch_within_the_context():
    rows = [_row("<u>" + "x" * n + "</u><a>ok") for n in range(2, 10)]
    model = _Model(answer = list(range(100, 200)), pad = 0)
    out = drafter.regenerate_examples(
        model, _CharTokenizer(), rows, max_new_tokens = 64, max_seq_length = 80
    )
    # Prompts of 12..19 tokens: budgets 64 (x5), 63, 62, 61; slack 4 keeps them in one batch.
    assert model.asked == [(8, 61)]
    assert [len(ex["input_ids"]) for ex in out] == [p + 61 for p in range(12, 20)]
    assert max(len(ex["input_ids"]) for ex in out) <= 80


def test_answers_stop_at_any_generation_terminator():
    tok = _CharTokenizer()
    tok.eos_token_id = tok.pad_token_id = 51
    model = _Model(answer = [5, 6, 50], pad = 51, eos = [50, 51])
    out = drafter.regenerate_examples(model, tok, [_row("<u>hi</u><a>ok")], max_new_tokens = 8)
    prompt = len("<u>hi</u><a>")
    assert out[0]["input_ids"][prompt:] == [5, 6, 50]
    assert out[0]["labels"][prompt:] == [5, 6, 50]


def test_a_pad_valued_token_inside_an_answer_is_kept():
    tok = _CharTokenizer()
    tok.pad_token_id = 7
    model = _Model(answer = [5, 7, 6, 0], pad = 7, eos = 0)
    out = drafter.regenerate_examples(model, tok, [_row("<u>hi</u><a>ok")], max_new_tokens = 8)
    assert out[0]["input_ids"][len("<u>hi</u><a>") :] == [5, 7, 6, 0]


@pytest.mark.parametrize(
    "masks_user_labels, expected", [(True, [-100] * 4 + [14, 15]), (False, IDS)]
)
def test_user_labels_follow_the_installed_trl(monkeypatch, masks_user_labels, expected):
    """TRL < 1.7 applies the masks on top of a row's own labels; 1.7+ uses the labels as they are."""
    from utils.datasets import pretokenized

    monkeypatch.setattr(pretokenized, "_collator_masks_user_labels", lambda: masks_user_labels)
    row = {"input_ids": IDS, "labels": IDS, "assistant_masks": ASSISTANT}
    assert drafter.collect_examples([row], 10, 2048, True)[0]["labels"] == expected
