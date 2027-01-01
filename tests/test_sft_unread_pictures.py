# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""SFTTrainer says it when a vision model would train on picture chats without the pictures."""

import sys
import warnings
from types import SimpleNamespace

import pytest

pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")

import unsloth  # noqa: F401
from transformers import DataCollatorForSeq2Seq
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

    class MyCollator(DataCollatorForSeq2Seq):
        pass

    assert _warned(VISION, None, _rows(), None) == []
    assert _warned(TEXT, None, _rows(PICTURE)) == []
    own = MyCollator.__new__(MyCollator)
    for collator in (DataCollatorForVisionLanguageModeling(), own, lambda rows: rows):
        assert _warned(VISION, collator, _rows(PICTURE)) == []


def test_text_collators_read_no_pictures():
    collator = DataCollatorForSeq2Seq.__new__(DataCollatorForSeq2Seq)
    assert len(_warned(VISION, collator, _rows(PICTURE))) == 1
    assert _warned(VISION, collator, _rows()) == []


@pytest.mark.parametrize("key", ["images", "image"])
def test_rows_for_trls_own_vision_collator_stay_quiet(key):
    row = {**_rows({"type": "image"})[0], key: ["a.png"]}
    stored = datasets.Dataset.from_list([row])
    made = datasets.Dataset.from_dict({"id": [0]})
    made.set_transform(lambda batch: {k: [v] * len(batch["id"]) for k, v in row.items()})
    before = set(sys.modules)
    for train in (stored, [row], made):
        assert _warned(VISION, None, train, _rows(PICTURE)) == []
    # On a Mac, unsloth.models would put the GPU trainer over the MLX one.
    assert "unsloth.models" in before or "unsloth.models" not in sys.modules
    collator = DataCollatorForSeq2Seq.__new__(DataCollatorForSeq2Seq)
    assert len(_warned(VISION, collator, stored)) == 1
    # TRL looks at the training rows alone, and takes no vision collator for videos.
    assert len(_warned(VISION, None, _rows(), stored)) == 1
    videos = _rows({"type": "video"}).add_column("videos", [["a.mp4"]])
    assert len(_warned(VISION, None, videos)) == 1


def test_rows_a_select_dropped_do_not_count():
    rows = _rows(PICTURE, plain = 300)
    assert len(_warned(VISION, None, rows.shuffle(seed = 0))) == 1
    assert _warned(VISION, None, rows.select(range(0, 300, 2))) == []


def test_a_shuffled_text_dataset_is_not_read_through_its_indices(monkeypatch):
    reads = []
    monkeypatch.setattr(_unread_pictures, "_batches", lambda *args: reads.append(args) or [])
    for part, count in ((None, 0), (PICTURE, 1)):
        _unread_pictures._parts_hold_pictures(_rows(part, plain = 300).shuffle(seed = 0), "messages")
        assert len(reads) == count


def test_one_rank_speaks(monkeypatch):
    import torch.distributed as dist
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    for rank, count in ((0, 1), (1, 0)):
        monkeypatch.setattr(dist, "get_rank", lambda rank = rank: rank)
        assert len(_warned(VISION, None, _rows(PICTURE))) == count


def test_the_sft_trainer_asks():
    import inspect

    from trl import SFTTrainer

    if hasattr(SFTTrainer, "_unsloth_mlx_trainer_name"):
        pytest.skip("the MLX trainer takes its vision path by the model, not by a collator")
    source = inspect.getsource(SFTTrainer.__init__)
    assert "warn_unread_pictures(model, data_collator, train_dataset" in source
