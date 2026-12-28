# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One string column is raw training text: the preview and the formatter must agree on it."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from hub.services.datasets.local import _load_local_preview_slice  # noqa: E402
from hub.utils import dataset_format  # noqa: E402
from utils.datasets import format_detection  # noqa: E402
from utils.datasets.cache_safe import load_dataset_cache_safe  # noqa: E402
from utils.datasets.cells import csv_as_text_kwargs  # noqa: E402
from utils.datasets.dataset_utils import format_and_template_dataset, format_dataset  # noqa: E402


def _text_dataset(column: str = "text"):
    return Dataset.from_list(
        [
            {column: "## What happened\nWrote the fix."},
            {column: "## What happened\nReviewed the diff."},
        ]
    )


@pytest.mark.parametrize("column", ["text", "content", "body"], ids = ["text", "content", "body"])
@pytest.mark.parametrize("is_vlm", [False, True], ids = ["text_model", "vision_model"])
def test_single_string_column_needs_no_mapping(column, is_vlm):
    result = dataset_format.check_dataset_format(_text_dataset(column), is_vlm = is_vlm)

    assert result["requires_manual_mapping"] is False
    assert result["detected_format"] == "raw"
    assert result["suggested_mapping"] is None
    assert result["columns"] == [column]


@pytest.mark.parametrize(
    "suffix, missing_document",
    [
        pytest.param("csv", None, id = "csv"),
        pytest.param("jsonl", None, id = "jsonl"),
        pytest.param("jsonl", " \t ", id = "jsonl_whitespace"),
    ],
)
def test_raw_text_upload_with_one_missing_document_is_recognized(
    tmp_path, suffix, missing_document
):
    path = tmp_path / f"documents.{suffix}"
    documents = [
        "Take the blue line downtown.",
        missing_document,
        "The last train leaves at midnight.",
    ]
    if suffix == "csv":
        with path.open("w", encoding = "utf-8", newline = "") as file:
            writer = csv.writer(file)
            writer.writerow(["text"])
            writer.writerows([text] for text in documents)
    else:
        path.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in documents), encoding = "utf-8"
        )

    preview_rows, _ = _load_local_preview_slice(
        dataset_path = path, train_split = "train", preview_size = 10
    )
    files = [str(path)]
    dataset = load_dataset_cache_safe(
        "csv" if suffix == "csv" else "json",
        data_files = files,
        split = "train",
        **csv_as_text_kwargs(files),
    )
    assert len(preview_rows) == len(dataset) == len(documents)

    preview = dataset_format.check_dataset_format(preview_rows)
    trained = format_dataset(dataset)

    assert (
        preview["detected_format"],
        trained["final_format"],
        preview["requires_manual_mapping"],
    ) == (
        "raw",
        "raw_text",
        False,
    )
    assert trained["requires_manual_mapping"] is False
    assert list(trained["dataset"]["text"]) == [documents[0], documents[2]]


@pytest.mark.parametrize(
    "rows, preview_format, training_format",
    [
        pytest.param('1\n""\n2\n', "unknown", "unknown", id = "blank"),
        pytest.param("1\n2\n", "raw", "raw_text", id = "no_blank"),
    ],
)
def test_numeric_csv_keeps_legacy_detection(tmp_path, rows, preview_format, training_format):
    path = tmp_path / "numbers.csv"
    path.write_text(f"text\n{rows}", encoding = "utf-8")

    preview_rows, _ = _load_local_preview_slice(
        dataset_path = path, train_split = "train", preview_size = 10
    )
    files = [str(path)]
    dataset = load_dataset_cache_safe(
        "csv", data_files = files, split = "train", **csv_as_text_kwargs(files)
    )

    assert dataset_format.check_dataset_format(preview_rows)["detected_format"] == preview_format
    assert format_dataset(dataset)["final_format"] == training_format


def test_text_column_keeps_detection_flags_for_other_branches():
    result = dataset_format.check_dataset_format(_text_dataset())

    assert result["is_image"] is False
    assert result["is_audio"] is False
    assert result["detected_image_column"] is None


def test_media_named_text_column_is_not_routed_as_media():
    result = dataset_format.check_dataset_format(_text_dataset("speech"), is_vlm = True)

    assert result["detected_format"] == "raw"
    assert result["is_audio"] is False
    assert result["detected_audio_column"] is None
    assert result["is_image"] is False


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([{"text": "a", "id": 1}], id = "text_plus_metadata"),
        pytest.param([{"text": ""}, {"text": "   "}], id = "blank_text"),
        pytest.param([{"text": None}, {"text": None}], id = "null_text"),
        pytest.param([{"text": 5}], id = "non_string_text"),
    ],
)
def test_other_shapes_still_require_mapping(rows):
    dataset = Dataset.from_list(rows)
    preview = dataset_format.check_dataset_format(dataset)
    trained = format_dataset(dataset)

    assert preview["detected_format"] == trained["final_format"] == "unknown"
    assert preview["requires_manual_mapping"] is True
    assert trained["requires_manual_mapping"] is True


@pytest.mark.parametrize(
    "row", [{"image": "photos/sloth.jpg"}, {"audio": "clips/sloth.wav"}], ids = ["image", "audio"]
)
def test_media_path_column_is_not_raw_text(row):
    result = dataset_format.check_dataset_format(Dataset.from_list([row]))

    assert result["detected_format"] != "raw"
    assert result["requires_manual_mapping"] is True


def test_plain_text_dataset_helper_rejects_other_shapes():
    assert format_detection.is_plain_text_dataset(_text_dataset()) is True
    assert format_detection.is_plain_text_dataset(_text_dataset("content")) is True
    assert (
        format_detection.is_plain_text_dataset(Dataset.from_list([{"text": "a", "id": 1}])) is False
    )


def test_plain_text_dataset_helper_rejects_non_string_among_documents():
    rows = [{"text": "document"}, {"text": None}, {"text": 0}]

    assert format_detection.is_plain_text_dataset(rows) is False


@pytest.mark.parametrize("column", ["text", "content"], ids = ["text", "content"])
def test_auto_resolves_a_single_string_column_to_raw_text(column):
    info = format_dataset(_text_dataset(column), format_type = "auto")

    assert info["final_format"] == "raw_text"
    assert info["requires_manual_mapping"] is False
    assert info["dataset"].column_names == ["text"]
    assert info["dataset"]["text"] == [
        "## What happened\nWrote the fix.",
        "## What happened\nReviewed the diff.",
    ]


def test_renamed_column_is_reported():
    info = format_dataset(_text_dataset("content"), format_type = "auto")

    assert any("content" in warning for warning in info["warnings"])


def test_auto_leaves_a_mapped_dataset_alone():
    info = format_dataset(
        Dataset.from_list([{"text": "a", "id": 1}]),
        format_type = "auto",
        custom_format_mapping = {"text": "user"},
    )

    assert info["final_format"] != "raw_text"


@pytest.mark.parametrize("column", ["text", "content"], ids = ["text", "content"])
def test_auto_raw_text_rows_end_in_eos(column):
    tokenizer = SimpleNamespace(eos_token = "</s>")
    train = format_and_template_dataset(
        _text_dataset(column), model_name = "unsloth/test", tokenizer = tokenizer
    )
    eval_split = format_and_template_dataset(
        _text_dataset(column),
        model_name = "unsloth/test",
        tokenizer = tokenizer,
        split_name = "eval",
        raw_text_column = train["raw_text_column"],
    )

    for info in (train, eval_split):
        assert info["final_format"] == "raw_text"
        assert info["dataset"]["text"] == [
            "## What happened\nWrote the fix.</s>",
            "## What happened\nReviewed the diff.</s>",
        ]


def test_auto_raw_text_reads_eos_from_a_processors_tokenizer():
    processor = SimpleNamespace(tokenizer = SimpleNamespace(eos_token = "<|im_end|>"))
    info = format_and_template_dataset(
        _text_dataset(), model_name = "unsloth/test", tokenizer = processor
    )

    assert all(text.endswith("<|im_end|>") for text in info["dataset"]["text"])


def test_explicit_raw_leaves_eos_to_the_trainer():
    info = format_and_template_dataset(
        _text_dataset(),
        model_name = "unsloth/test",
        tokenizer = SimpleNamespace(eos_token = "</s>"),
        format_type = "raw",
    )

    assert not any(text.endswith("</s>") for text in info["dataset"]["text"])
