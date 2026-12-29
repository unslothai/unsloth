# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from datasets import Dataset
from PIL import Image

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_and_template_dataset, format_conversion, llm_assist


def test_rows_without_an_image_are_left_out_of_vision_training():
    ds = Dataset.from_dict(
        {
            "image": [None, Image.new("RGB", (4, 4)), None],
            "text": ["no picture", "a black square", "also no picture"],
        }
    )

    out = format_conversion.convert_to_vlm_format(ds, instruction = "Describe.")

    images = [
        part["image"]
        for sample in out
        for message in sample["messages"]
        for part in message["content"]
        if part.get("type") == "image"
    ]
    assert len(out) == 1
    assert out[0]["messages"][1]["content"][0]["text"] == "a black square"
    assert all(isinstance(image, Image.Image) for image in images)


def test_rows_without_an_image_do_not_count_as_broken_urls(monkeypatch):
    import io

    from core.inference import tools

    png = io.BytesIO()
    Image.new("RGB", (4, 4)).save(png, format = "PNG")
    # The SSRF-guarded fetch refuses loopback, so stub it.
    monkeypatch.setattr(
        tools, "_fetch_url_raw", lambda url, **kwargs: (None, png.getvalue(), "image/png")
    )
    url = "https://example.com/a.png"
    ds = Dataset.from_dict(
        {
            "image": [url, None, None, url, None],
            "text": ["first", "none", "none", "second", "none"],
        }
    )
    out = format_conversion.convert_to_vlm_format(ds, instruction = "Describe.")

    assert [sample["messages"][1]["content"][0]["text"] for sample in out] == ["first", "second"]


def _chat(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def test_chats_with_an_empty_image_list_train_beside_picture_chats(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_assist, "llm_generate_vlm_instruction", lambda **kwargs: None)
    monkeypatch.setattr(llm_assist, "llm_generate_dataset_warning", lambda *a, **kwargs: None)
    picture = [Image.new("RGB", (4, 4), (255, 0, 0))]
    rows = [
        {"images": [], "messages": _chat("What is 4 + 5?", "9")},
        {"images": picture, "messages": _chat("Which color?", "Red.")},
        {
            "images": [],
            "messages": [
                {"role": "human", "content": "Name a river."},
                {"role": "gpt", "content": "The Seine."},
            ],
        },
        # Left out as before: no picture for the marker, no list at all, no answer.
        {"images": [], "messages": _chat("<image>Which color?", "Blue.")},
        {"images": None, "messages": _chat("Which color?", "Green.")},
        {"images": [], "messages": _chat("Hello?", " ")},
    ]
    path = str(tmp_path / "train.parquet")
    Dataset.from_list(rows).to_parquet(path)
    data = Dataset.from_parquet(path, cache_dir = str(tmp_path / "cache"))
    assert check_dataset_format(data, is_vlm = True)["requires_manual_mapping"] is False

    result = format_and_template_dataset(data, model_name = "vlm", tokenizer = None, is_vlm = True)

    assert result["success"], result["errors"]
    parts = [
        [part for turn in row["messages"] for part in turn["content"]] for row in result["dataset"]
    ]
    texts = [[part["text"] for part in row if part["type"] == "text"] for row in parts]
    assert texts == [
        ["What is 4 + 5?", "9"],
        ["Which color?", "Red."],
        ["Name a river.", "The Seine."],
    ]
    assert [sum(part["type"] == "image" for part in row) for row in parts] == [0, 1, 0]
