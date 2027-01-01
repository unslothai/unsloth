# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""SFTTrainer says it when a vision model would train on picture chats without the pictures."""

import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")

import unsloth  # noqa: F401
from unsloth import _unread_pictures

VISION = SimpleNamespace(config = SimpleNamespace(vision_config = {}))
TEXT = SimpleNamespace(config = SimpleNamespace())
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def _rows(
    part = None,
    column = "messages",
    plain = 0,
):
    def row(part):
        question = [{"type": "text", "text": "read"}] + ([part] if part else [])
        return {column: [{"role": "user", "content": question}]}

    return datasets.Dataset.from_list([row(None)] * plain + [row(part)])


def _warned(model, collator, *data):
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        _unread_pictures.warn_unread_pictures(model, collator, *data)
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("column", ["messages", "conversations", "prompt"])
@pytest.mark.parametrize(
    "part",
    [PICTURE, {"type": "image", "image": "a.png"}, {"type": "input_audio", "input_audio": "x"}],
)
def test_pictures_without_a_vision_collator_are_named(column, part):
    (message,) = _warned(VISION, None, _rows(part, column, plain = 150))
    assert f"`{column}` column" in message and "UnslothVisionDataCollator" in message
    assert len(_warned(VISION, None, _rows(), {"eval": _rows(part, column)})) == 1


def test_runs_that_lose_nothing_stay_quiet():
    class DataCollatorForVisionLanguageModeling:
        pass

    assert _warned(VISION, None, _rows(), None) == []
    assert _warned(TEXT, None, _rows(PICTURE)) == []
    assert _warned(VISION, DataCollatorForVisionLanguageModeling(), _rows(PICTURE)) == []
    # TRL picks its own vision collator for this column.
    with_column = _rows({"type": "image"}).add_column("images", [["a.png"]])
    assert _warned(VISION, None, with_column) == []


def test_the_sft_trainer_asks():
    import inspect

    from trl import SFTTrainer

    source = inspect.getsource(SFTTrainer.__init__)
    assert "warn_unread_pictures(model, data_collator, train_dataset" in source
