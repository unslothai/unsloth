# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLaVA's instruction data mixes chats about a picture (<image> in the text) with chats that have none."""

import json

import pytest
from datasets import Dataset, load_dataset
from PIL import Image

from utils.datasets import format_and_template_dataset
from utils.datasets.format_conversion import (
    convert_sharegpt_with_images_to_vlm_format,
    convert_to_vlm_format,
)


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


LEFT_OUT = "Left out 1 of 3 rows. First failure: "
NOTICE = "Trained as text chats, as they have no image and no <image> mark: 1 of 3 rows"
LOST = "The chat refers to an image or a clip, but the row has no image"


@pytest.mark.parametrize(
    "missing, reason",
    [
        *(
            (_llava(f"{mark}Color?", "Red.", image = None), LOST)
            for mark in ("<image>", "<image_1>", "<|image|>", "<|image_pad|>", "<img>", "<video>")
        ),
        (_llava("Color?", "Red.", videos = ["clip.mp4"]), LOST),
        (_llava("Color?", "Red.", picture = "b.png"), LOST),
        (_llava("Color?", "", image = None), "The chat has no image and no answer"),
    ],
)
def test_a_chat_that_lost_its_picture_is_left_out(convert, missing, reason):
    assert convert([SEEN, missing, TEXT]) == ["PICTURE|Color?|Black.", "1 + 1?|2"]
    assert convert.warning == f"{LEFT_OUT}{reason}. {NOTICE}"


def test_without_marks_a_missing_picture_is_still_left_out(convert):
    seen, unseen = _llava("Color?", "Black.", image = True), _llava("Color?", "Red.", image = None)
    assert convert([seen, unseen]) == ["PICTURE|Color?|Black."]
    assert convert.warning == "Left out 1 of 2 rows. First failure: The row has no image"


def test_all_picture_chats_decide_whether_the_dataset_marks_them(convert):
    unmarked = _llava("Color?", "Black.", image = True)
    assert len(convert([unmarked, *[SEEN] * 10, TEXT])) == 12
    assert len(convert([SEEN, *[unmarked] * 10, TEXT])) == 11
    assert convert.warning == "Left out 1 of 12 rows. First failure: The row has no image"


def test_the_warning_names_no_path(convert, tmp_path):
    gone = {**SEEN, "image": None, "picture": None}
    data = Dataset.from_list(
        [{**SEEN, "image": str(tmp_path / name)} for name in ("a.png", "private.png")] + [gone]
    )
    left_out = []
    assert len(convert_sharegpt_with_images_to_vlm_format(data, left_out = left_out)) == 1
    assert left_out == [
        "Left out 2 of 3 rows. First failure: An image could not be read "
        "(FileNotFoundError, details in the server log)"
    ]


def test_captions_count_every_row_that_is_left_out():
    picture = Image.new("RGB", (4, 4))
    data = Dataset.from_dict({"image": [picture, None, picture], "text": ["black", "none", None]})
    left_out = []
    assert len(convert_to_vlm_format(data, instruction = "Describe.", left_out = left_out)) == 1
    assert left_out == ["Left out 2 of 3 rows. First failure: The row has no text"]
