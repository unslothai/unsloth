# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A messages + images file that starts with text chats: the format check and training find its pictures."""

import pytest
from datasets import Dataset
from PIL import Image

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting
from utils.datasets import format_and_template_dataset, llm_assist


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
