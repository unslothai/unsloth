# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io

import pytest
from datasets import ClassLabel, Dataset, Features, Value
from datasets import Image as ImageFeature
from PIL import Image

from utils.datasets import format_conversion


def test_rows_with_a_null_caption_are_left_out_of_vision_training():
    ds = Dataset.from_dict(
        {
            "image": [Image.new("RGB", (4, 4)) for _ in range(3)],
            "text": ["a cat", None, "a dog"],
        }
    )

    out = format_conversion.convert_to_vlm_format(ds, instruction = "Describe.")

    answers = [sample["messages"][1]["content"][0]["text"] for sample in out]
    assert answers == ["a cat", "a dog"]


CLASSES = ClassLabel(names = ["cat", "dog"])


def _labelled(labels, feature, urls):
    images = [
        f"https://example.com/{i}.png" if urls else Image.new("RGB", (4, 4))
        for i in range(len(labels))
    ]
    ds = Dataset.from_dict({"image": images, "label": labels})
    return ds.cast(Features({**ds.features, "label": feature}))


@pytest.mark.parametrize("urls", [False, True])
@pytest.mark.parametrize(
    "labels, feature, want",
    [
        ([1, -1, 0, None, -1], CLASSES, ["dog", "cat"]),
        ([0.5, float("nan"), None, 2.0], Value("float64"), ["0.5", "2.0"]),
        ([-1, 3], Value("int64"), ["-1", "3"]),
    ],
)
def test_rows_without_a_class_or_a_number_are_not_broken_pictures(
    monkeypatch, urls, labels, feature, want
):
    monkeypatch.setattr(format_conversion, "_fetch_row_image", lambda url: Image.new("RGB", (4, 4)))
    out = format_conversion.convert_to_vlm_format(
        _labelled(labels, feature, urls), instruction = "Describe.", text_column = "label"
    )
    assert [row["messages"][1]["content"][0]["text"] for row in out] == want


@pytest.mark.parametrize("urls", [False, True])
def test_a_dataset_without_any_class_says_so(monkeypatch, urls):
    from utils.datasets import llm_assist

    monkeypatch.setattr(llm_assist, "llm_generate_dataset_warning", lambda *a, **k: None)
    monkeypatch.setattr(format_conversion, "_fetch_row_image", lambda url: Image.new("RGB", (4, 4)))
    with pytest.raises(ValueError, match = "The row has no text"):
        format_conversion.convert_to_vlm_format(
            _labelled([-1, -1], CLASSES, urls), instruction = "Describe.", text_column = "label"
        )


@pytest.mark.parametrize("captions", [[None, None, "a", "b"], [None, None, 1, 2]])
def test_a_broken_picture_without_a_caption_stops_nothing(captions):
    good = io.BytesIO()
    Image.new("RGB", (4, 4)).save(good, format = "PNG")
    cells = [
        {"bytes": b, "path": None} for b in (good.getvalue(), b"broken", *[good.getvalue()] * 2)
    ]
    ds = Dataset.from_dict({"image": cells, "text": captions}).cast_column("image", ImageFeature())
    out = format_conversion.convert_to_vlm_format(ds, instruction = "Describe.")
    answers = [row["messages"][1]["content"][0]["text"] for row in out]
    assert answers == [str(c) for c in captions[2:]]
