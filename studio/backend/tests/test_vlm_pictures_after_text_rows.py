# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json

import datasets
import pytest
from datasets import Dataset, IterableDataset, load_dataset
from PIL import Image

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting
from utils.datasets import format_and_template_dataset, llm_assist
from utils.datasets.format_detection import detect_vlm_dataset_structure


def _chat(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


@pytest.fixture
def check(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_assist, "llm_generate_vlm_instruction", lambda **kwargs: None)
    monkeypatch.setattr(llm_assist, "llm_generate_dataset_warning", lambda *a, **kwargs: None)

    def run(rows):
        path = str(tmp_path / "train.parquet")
        Dataset.from_list(rows).to_parquet(path)
        data = Dataset.from_parquet(path, cache_dir = str(tmp_path / "cache"))
        monkeypatch.setattr(
            formatting,
            "load_preview_slice",
            lambda request, token, size, **kwargs: (
                data.select(range(min(size, len(data)))),
                len(data),
            ),
        )
        monkeypatch.setattr(formatting, "_start_hub_rows_lookup", lambda *a: None)
        monkeypatch.setattr(formatting, "account_path", lambda *a, **kwargs: None)
        response = formatting.check_format_response(
            CheckFormatRequest(dataset_name = path, is_vlm = True)
        )
        result = format_and_template_dataset(data, model_name = "vlm", tokenizer = None, is_vlm = True)
        assert result["success"], result["errors"]
        return response, result

    return run


@pytest.mark.parametrize("count", [12, 40, 1100])
def test_pictures_after_text_chats_are_found(check, count):
    rows = [{"images": [], "messages": _chat(f"{i} + 1?", str(i + 1))} for i in range(count)]
    picture = {"images": [Image.new("RGB", (4, 4))], "messages": _chat("Color?", "Black.")}
    response, result = check(rows + [picture, picture])

    assert response.requires_manual_mapping is False
    assert response.detected_image_column == "images"
    parts = [
        [part["type"] for turn in row["messages"] for part in turn["content"]]
        for row in result["dataset"]
    ]
    assert parts == [["text", "text"]] * count + [["image", "text", "text"]] * 2


def test_text_chats_with_an_empty_picture_column_train_as_they_are(check):
    rows = [{"images": [], "messages": _chat(f"{i} + 1?", str(i + 1))} for i in range(40)]
    response, result = check(rows)
    assert response.requires_manual_mapping is False
    assert [row["messages"] for row in result["dataset"]] == [row["messages"] for row in rows]


def test_rows_that_miss_their_picture_still_ask_for_the_columns(check):
    rows = [{"images": None, "messages": _chat("Color?", "Red.")} for i in range(12)]
    rows += [{"images": [Image.new("RGB", (4, 4))], "messages": _chat("Color?", "Black.")}]
    assert check(rows)[0].requires_manual_mapping is True


def test_a_whole_file_of_text_chats_still_asks_for_the_columns(check):
    rows = [{"images": [], "messages": _chat(f"{i} + 1?", str(i + 1))} for i in range(10)]
    assert check(rows)[0].requires_manual_mapping is True


def _picture_count(dataset):
    return [
        sum(part["type"] == "image" for turn in row["messages"] for part in turn["content"])
        for row in dataset
    ]


@pytest.mark.parametrize("count", [5, 12, 40])
def test_pictures_placed_by_image_parts_are_found(check, count):
    def turns(*question):
        return [
            {"role": "user", "content": list(question)},
            {"role": "assistant", "content": [{"type": "text", "text": "Black."}]},
        ]

    text = {"type": "text", "text": "Color?"}
    rows = [{"images": [], "messages": turns(text)}] * count
    picture = {
        "images": [Image.new("RGB", (4, 4))],
        "messages": turns({"type": "image", "text": None}, text),
    }
    response, result = check(rows + [picture])
    assert response.requires_manual_mapping is False
    assert result["detected_format"] == "vlm_messages_llava"
    assert _picture_count(result["dataset"]) == [0] * count + [1]


@pytest.mark.parametrize("cell", ["str", "list", "mixed"])
def test_jsonl_picture_paths_after_text_chats_are_found(tmp_path, cell):
    path = str(tmp_path / "a.png")
    Image.new("RGB", (4, 4)).save(path)
    images = {"str": path, "list": [path], "mixed": [path, {"path": path}]}[cell]
    rows = [{"images": [], "messages": _chat("1 + 1?", "2")}] * 40
    rows.append({"images": images, "messages": _chat("Color?", "Black.")})
    file = tmp_path / "train.jsonl"
    file.write_text("\n".join(map(json.dumps, rows)), encoding = "utf-8")

    def load():
        return load_dataset(
            "json", data_files = str(file), split = "train", cache_dir = str(tmp_path / "cache")
        )

    if cell != "list" and not hasattr(datasets, "Json"):
        # Studio's datasets 4.3 has no column type for a cell that is a list in one row and text in another.
        with pytest.raises(datasets.exceptions.DatasetGenerationError):
            load()
        return
    data = load()
    result = format_and_template_dataset(data, model_name = "vlm", tokenizer = None, is_vlm = True)
    assert result["success"], result["errors"]
    assert _picture_count(result["dataset"]) == [0] * 40 + [2 if cell == "mixed" else 1]


def test_later_pictures_that_cannot_be_read_are_reported():
    rows = [{"images": [], "messages": _chat("1 + 1?", "2")}] * 40
    rows.append({"images": ["data:image/png;base64,AAAA"], "messages": _chat("Color?", "Red.")})
    result = format_and_template_dataset(
        Dataset.from_list(rows), model_name = "vlm", tokenizer = None, is_vlm = True
    )
    assert result["success"] is False
    assert "None of the 1 samples with an image could be used" in result["errors"][0]


def test_sharegpt_turns_without_pictures_stay_in(check):
    chat = [{"from": "human", "value": "Color?"}, {"from": "gpt", "value": "Black."}]
    rows = [{"images": [], "messages": chat}] * 40
    result = check(rows + [{"images": [Image.new("RGB", (4, 4))], "messages": chat}])[1]
    assert _picture_count(result["dataset"]) == [0] * 40 + [1]


def test_a_stream_and_an_array_view_of_text_chats_are_left_as_they_are():
    rows = [{"images": [], "messages": _chat("1 + 1?", "2")}] * 40
    stream = IterableDataset.from_generator(lambda: iter(rows))
    assert detect_vlm_dataset_structure(stream)["format"] == "unknown"
    arrays = Dataset.from_list(rows).with_format("numpy")
    assert detect_vlm_dataset_structure(arrays)["format"] == "unknown"
