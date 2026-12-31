# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLaVA's instruction data mixes chats about a picture (<image> in the text) with chats that have none."""

import json

import pytest
from datasets import load_dataset
from PIL import Image

from utils.datasets import format_and_template_dataset


@pytest.fixture
def convert(tmp_path):
    picture = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(picture)

    def run(rows, **mapping):
        rows = [{**row, **({"image": str(picture)} if row.get("image") else {})} for row in rows]
        file = tmp_path / "train.json"
        file.write_text(json.dumps(rows), encoding = "utf-8")
        data = load_dataset(
            "json", data_files = str(file), split = "train", cache_dir = str(tmp_path / "cache")
        )
        result = format_and_template_dataset(
            data, model_name = "vlm", tokenizer = None, is_vlm = True, **mapping
        )
        assert result["success"], result["errors"]
        run.warning = result.get("dropped_rows_warning")
        return [
            "|".join(
                part.get("text") or "PICTURE"
                for turn in row["messages"]
                for part in turn["content"]
            )
            for row in result["dataset"]
        ]

    return run


def _llava(question, answer, **row):
    turns = [{"from": "human", "value": question}, {"from": "gpt", "value": answer}]
    return {**row, "conversations": turns}


SEEN = _llava("<image>Color?", "Black.", image = True)
TEXT = _llava("1 + 1?", "2")


@pytest.mark.parametrize("rows", [[SEEN, TEXT, SEEN], [TEXT, SEEN, SEEN]])
@pytest.mark.parametrize("empty", [{}, {"image": None}, {"image": ""}])
def test_text_chats_train_beside_marked_pictures(convert, rows, empty):
    rows = [row if row is SEEN else {**row, **empty} for row in rows]
    expected = ["PICTURE|Color?|Black." if row is SEEN else "1 + 1?|2" for row in rows]
    assert convert(rows) == expected
    assert convert(rows, custom_format_mapping = {"image": "image", "conversations": "text"}) == (
        expected
    )


def test_openai_turns_with_one_picture_column_keep_their_text_chats(convert):
    def chat(row):
        turns = [
            {"role": role, "content": turn["value"]}
            for role, turn in zip(("user", "assistant"), row["conversations"])
        ]
        return {**{key: row[key] for key in row if key != "conversations"}, "messages": turns}

    assert convert([chat(SEEN), chat(TEXT)]) == ["PICTURE|Color?|Black.", "1 + 1?|2"]


@pytest.mark.parametrize(
    "missing",
    [
        _llava("<image>Color?", "Red.", image = None),
        _llava("<|image_pad|>Color?", "Red.", image = None),
        _llava("Color?", "", image = None),
    ],
)
def test_a_marked_or_unanswered_chat_without_its_picture_is_left_out(convert, missing):
    assert convert([SEEN, missing, TEXT]) == ["PICTURE|Color?|Black.", "1 + 1?|2"]
    assert convert.warning.startswith("Left out 1 of 3 rows. First failure: ")


def test_without_marks_a_missing_picture_is_still_left_out(convert):
    seen, unseen = _llava("Color?", "Black.", image = True), _llava("Color?", "Red.", image = None)
    assert convert([seen, unseen]) == ["PICTURE|Color?|Black."]
    assert convert.warning == "Left out 1 of 2 rows. First failure: The row has no image"
