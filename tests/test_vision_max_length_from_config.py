# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""SFTConfig(max_length = ...) cuts the rows of a vision collator, but never through an image."""

import pickle
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from unsloth.trainer import (  # noqa: E402
    UnslothVisionDataCollator,
    _collator_within,
    _UnslothVisionDataCollatorBase,
)

PAD, IMAGE = 0, 9
ROWS = ([1, IMAGE, IMAGE, 2, 3, 4, 5], [1, 2, 3, 4, IMAGE], [1, 2])


def _collator(
    side = "right",
    multiple = None,
    own = False,
    length = 2048,
):
    collator = object.__new__(UnslothVisionDataCollator)
    collator._own_max_seq_length = own
    collator._config_max_length = None
    collator.max_seq_length = length
    collator.pad_to_multiple_of = multiple
    collator.ignore_index = -100
    collator._feature_token_ids = [IMAGE]
    tokenizer = SimpleNamespace(pad_token_id = PAD, padding_side = side)
    collator.processor = SimpleNamespace(tokenizer = tokenizer)
    return collator


def _batch(rows, side = "right"):
    width = max(map(len, rows))

    def padded(row, value):
        fill = [value] * (width - len(row))
        return fill + row if side == "left" else row + fill

    ids = torch.tensor([padded(list(row), PAD) for row in rows])
    mask = torch.tensor([padded([1] * len(row), 0) for row in rows])
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": torch.where(mask == 1, ids, -100).masked_fill(ids == IMAGE, -100),
        "mm_token_type_ids": (ids == IMAGE).long(),
        "moe_mm_token_type_ids": (ids == IMAGE).long(),
        "cross_attention_mask": ids[:, :, None, None].expand(-1, -1, 1, 2).clone(),
        "pixel_values": torch.ones(3, width, 4),
    }


def _collate(
    monkeypatch,
    collator,
    rows,
    side = "right",
):
    monkeypatch.setattr(
        _UnslothVisionDataCollatorBase, "_collate", lambda self, rows: _batch(rows, side)
    )
    return collator._collate(rows)


@pytest.mark.parametrize("side", ["right", "left"])
def test_rows_are_cut_and_images_are_not(monkeypatch, side):
    user = _collator(side)
    collator = _collator_within(user, 4)
    assert collator is not user and user._config_max_length is None
    out = _collate(monkeypatch, collator, ROWS, side)
    # The second row has its image behind the limit, so it stays whole.
    want = _batch(([1, IMAGE, IMAGE, 2], [1, 2, 3, 4, IMAGE], [1, 2]), side)
    for key in want:
        if key != "pixel_values":
            assert torch.equal(out[key], want[key]), key
    assert out["pixel_values"].shape == (3, 7, 4)


def test_the_width_keeps_its_multiple(monkeypatch):
    rows = ([1] * 40, [1, 2])
    out = _collate(monkeypatch, _collator_within(_collator(multiple = 8), 10), rows)
    assert out["input_ids"].shape == (2, 16)
    assert out["attention_mask"].sum(-1).tolist() == [10, 2]
    assert all(
        out[key].shape[1] == 16 for key in ("labels", "mm_token_type_ids", "cross_attention_mask")
    )


def test_short_batches_are_returned_as_they_are(monkeypatch):
    batch = _batch(ROWS)
    monkeypatch.setattr(_UnslothVisionDataCollatorBase, "_collate", lambda self, rows: batch)
    before = dict(batch)
    out = _collator_within(_collator(), 7)._collate(ROWS)
    assert out is batch and all(out[key] is before[key] for key in before)


@pytest.mark.parametrize("limit", [None, 0, 2048, 4096])
def test_only_a_smaller_limit_counts(limit):
    collator = _collator()
    assert _collator_within(collator, limit) is collator


def test_the_length_given_to_the_collator_wins(capsys):
    collator = _collator(own = True, length = 300)
    assert _collator_within(collator, 128) is collator
    other = object()
    assert _collator_within(other, 128) is other
    assert not capsys.readouterr().out


def test_one_line_tells_the_user(capsys):
    _collator_within(_collator(), 128)
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "128" in out and "2048" in out and "max_seq_length" in out


def test_an_answer_that_is_cut_away_is_no_error(monkeypatch):
    if not hasattr(_UnslothVisionDataCollatorBase, "_check_supervised"):
        pytest.skip(reason = "older unsloth_zoo releases have no supervision check to test")
    rows = ([1] * 40,)

    def masker(batch):
        return {"labels": batch["labels"].clone().fill_(-100)}

    for limit in (10, 100):
        collator = _collator_within(_collator(), limit)
        collator.train_on_responses_only = masker
        collator._checked_video_paths = set()
        collator.formatting_func = None
        monkeypatch.setattr(
            _UnslothVisionDataCollatorBase, "_collate", lambda self, rows: _batch(rows)
        )
        if limit == 10:
            assert collator(list(rows))["labels"].shape == (1, 10)
        else:
            with pytest.raises(ValueError, match = "no trainable"):
                collator(list(rows))
        assert collator.max_seq_length == 2048


@pytest.mark.parametrize("shape", [(3, 7), (3, 7, 2), (4, 3, 7)])
def test_an_unknown_input_per_token_keeps_the_batch_whole(monkeypatch, shape):
    batch = {**_batch(ROWS), "position_ids": torch.zeros(shape, dtype = torch.long)}
    monkeypatch.setattr(_UnslothVisionDataCollatorBase, "_collate", lambda self, rows: dict(batch))
    out = _collator_within(_collator(), 4)._collate(ROWS)
    assert all(out[key] is batch[key] for key in batch)


def test_a_subclass_is_left_alone(capsys):
    class Mine(UnslothVisionDataCollator):
        pass

    collator = object.__new__(Mine)
    collator._own_max_seq_length, collator.max_seq_length = False, 2048
    assert _collator_within(collator, 128) is collator
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "args, kwargs, own",
    [((), {}, False), ((None,), {}, False), ((64,), {}, True), ((), {"max_seq_length": 64}, True)],
)
def test_only_a_given_length_counts_as_the_collators_own(monkeypatch, args, kwargs, own):
    monkeypatch.setattr(_UnslothVisionDataCollatorBase, "__init__", lambda self, *a, **k: None)
    collator = UnslothVisionDataCollator("model", "processor", *args, **kwargs)
    assert collator._own_max_seq_length is own


def test_the_copy_pickles_for_workers():
    copied = pickle.loads(pickle.dumps(_collator_within(_collator(), 128)))
    assert copied._config_max_length == 128 and copied.max_seq_length == 2048
