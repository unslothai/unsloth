# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chats that hold their pictures inside the turns train with the pictures, or the page says why not."""

import base64
import io
import json

import pytest
from datasets import Dataset, load_dataset
from PIL import Image

from hub.schemas.datasets import CheckFormatRequest
from hub.services.datasets import formatting, row_counts
from hub.services.datasets.local import DATASET_UPLOAD_DIR
from hub.utils.dataset_format import check_dataset_format
from utils.datasets.chat_media import left_out_media
from utils.datasets.dataset_utils import format_and_template_dataset


def _png(shade):
    data = io.BytesIO()
    Image.new("RGB", (16, 8), (shade, 0, 0)).save(data, "PNG")
    return data.getvalue()


def _uri(shade):
    return "data:image/png;base64," + base64.b64encode(_png(shade)).decode()


def _row(
    index,
    part = None,
    text = "Read the picture.",
):
    question = [{"type": "text", "text": text}] + ([part] if part else [])
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": [{"type": "text", "text": f"answer {index}"}]},
        ]
    }


PARTS = {
    "image_url": lambda i: {"type": "image_url", "image_url": {"url": _uri(i)}},
    "image_url_text": lambda i: {"type": "image_url", "image_url": _uri(i)},
    "image": lambda i: {"type": "image", "image": _uri(i)},
    "input_image": lambda i: {"type": "input_image", "image_url": _uri(i)},
    "bytes": lambda i: {"type": "image", "image": {"bytes": _png(i), "path": None}},
}


def _format(rows, **kwargs):
    return format_and_template_dataset(
        rows, model_name = "tiny-vlm", tokenizer = None, is_vlm = True, format_type = "auto", **kwargs
    )


def _shades(row):
    """The red of every picture as the vision collator gets it."""
    found = []
    for turn in row["messages"]:
        for part in turn["content"]:
            if part["type"] != "text":
                assert part["type"] == "image"
                value = part["image"]
                value = value["bytes"] if isinstance(value, dict) else value
                if isinstance(value, str):
                    value = base64.b64decode(value.split("base64,")[1])
                found.append(Image.open(io.BytesIO(value)).getpixel((0, 0))[0])
    return found


@pytest.mark.parametrize("kind", PARTS)
def test_pictures_in_the_turns_train_as_pictures(kind):
    rows = Dataset.from_list([_row(i, PARTS[kind](i)) for i in range(4)])
    assert check_dataset_format(rows)["is_image"]

    check = check_dataset_format(rows, is_vlm = True)
    assert check["is_image"] and not check["requires_manual_mapping"] and not check["warning"]

    info = _format(rows)
    assert info["success"], info["errors"]
    assert [_shades(info["dataset"][i]) for i in range(4)] == [[0], [1], [2], [3]]


def test_a_tool_call_without_content_has_no_parts():
    row = _row(0, PARTS["image"](0))
    call = {"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    row["messages"].insert(1, {"role": "assistant", "content": None, "tool_calls": [call]})
    turn = _format(Dataset.from_list([row]))["dataset"][0]["messages"][1]
    assert turn["content"] == [] and turn["tool_calls"] == [call]


def test_the_mac_trainer_gets_the_pictures_beside_the_turns():
    from core.training.worker import _adapt_for_mlx_vlm

    rows = Dataset.from_list([_row(0, PARTS["image_url"](7)), _row(1)])
    pictured, plain = _adapt_for_mlx_vlm(_format(rows)["dataset"])
    assert pictured["images"] == _uri(7)
    assert {"type": "image"} in pictured["messages"][0]["content"]
    assert "images" not in plain


def _upload(tmp_name, rows):
    DATASET_UPLOAD_DIR.mkdir(parents = True, exist_ok = True)
    path = DATASET_UPLOAD_DIR / tmp_name
    if path.suffix == ".parquet":
        Dataset.from_list(rows).to_parquet(str(path))
    elif path.suffix == ".json":
        path.write_text(json.dumps(rows, indent = 1))
    else:
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _check(path, is_vlm = False):
    return formatting.check_format_response(
        CheckFormatRequest(dataset_name = str(path), is_vlm = is_vlm)
    )


@pytest.mark.parametrize("suffix", [".jsonl", ".json", ".parquet"])
@pytest.mark.parametrize("first", [3, 15])
def test_text_rows_before_the_first_picture_do_not_hide_it(suffix, first):
    rows = [_row(i, PARTS["image"](i) if i >= first else None) for i in range(20)]
    path = _upload(f"late_{first}{suffix}", rows)
    try:
        assert _check(path).is_image
        assert not _check(path, is_vlm = True).requires_manual_mapping
        loader = "parquet" if suffix == ".parquet" else "json"
        info = _format(load_dataset(loader, data_files = str(path), split = "train"))
        assert info["success"], info["errors"]
        assert [_shades(info["dataset"][i]) for i in (0, 19)] == [[], [19]]
    finally:
        path.unlink()


def test_text_about_pictures_stays_text():
    words = (
        'Send {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}} as JSON.'
    )
    rows = [_row(i, text = words) for i in range(20)]
    path = _upload("words.jsonl", rows)
    try:
        check = _check(path)
        assert (check.is_image, check.is_audio, check.detected_format) == (False, False, "chatml")
    finally:
        path.unlink()
    assert left_out_media(Dataset.from_list(rows)) is None


def test_a_missing_file_is_named_before_the_run(tmp_path):
    rows = Dataset.from_list([_row(0, {"type": "image", "image": "pictures/0.png"})])
    check = check_dataset_format(rows, is_vlm = True)
    assert check["requires_manual_mapping"] and "pictures/0.png" in check["warning"]
    info = _format(rows)
    assert not info["success"] and "pictures/0.png" in info["errors"][0]

    path = tmp_path / "0.png"
    path.write_bytes(_png(0))
    rows = Dataset.from_list([_row(0, {"type": "image", "image": str(path)})])
    assert not check_dataset_format(rows, is_vlm = True)["requires_manual_mapping"]


def test_links_are_used_with_a_note():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    check = check_dataset_format(Dataset.from_list([_row(0, part)]), is_vlm = True)
    assert check["is_image"] and not check["requires_manual_mapping"]
    assert "links to pictures" in check["warning"]


@pytest.mark.parametrize("is_vlm", [False, True])
@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
        {"type": "audio", "audio": "clip.wav"},
    ],
)
def test_audio_in_the_turns_is_refused_before_the_run(part, is_vlm):
    rows = Dataset.from_list([_row(0, part)])
    check = check_dataset_format(rows, is_vlm = is_vlm)
    assert check["is_audio"] and check["requires_manual_mapping"]
    assert "audio inside its chats" in check["warning"]


def test_an_images_column_keeps_its_own_way():
    rows = [
        {
            "messages": [{"role": "user", "content": "<image>\nRead."}],
            "images": [Image.new("RGB", (8, 8))],
        }
    ]
    assert check_dataset_format(rows, is_vlm = True)["detected_format"] == "sharegpt_with_images"


@pytest.mark.parametrize("shuffled", [False, True])
def test_a_text_run_finds_pictures_in_any_row(shuffled):
    rows = Dataset.from_list(
        [_row(i, PARTS["image_url"](i) if i == 2500 else None) for i in range(3000)]
    )
    if shuffled:
        assert left_out_media(rows.shuffle(seed = 1).select(range(3000)))
        assert left_out_media(rows.select([5, 1, 7])) is None
    else:
        assert left_out_media(rows).startswith("Row 2501 of the dataset holds a picture")
        assert left_out_media(rows.select(range(2500))) is None


@pytest.mark.parametrize("reads_media", [False, True])
def test_a_vision_model_never_trains_on_the_text_alone(reads_media):
    from core.training.trainer import UnslothTrainer

    trainer = UnslothTrainer.__new__(UnslothTrainer)
    trainer.__init__()
    trainer._reads_media = reads_media
    path = _upload("guard.jsonl", [_row(i, PARTS["image_url"](i)) for i in range(3)])
    try:
        trainer.load_and_format_dataset(None, format_type = "auto", local_datasets = [str(path)])
    finally:
        path.unlink()
    error = trainer.training_progress.error or ""
    assert ("would never see it" in error) is reads_media


def test_rows_are_counted_as_before(tmp_path):
    path = tmp_path / "rows.jsonl"
    lines = [b'{"a": 1}', b"", b"  ", b' {"a": 2}', b"\t", b"x" * (1 << 20), b'{"a": 3}', b" \r"]
    for end in (b"", b"\n", b"\n \n"):
        for join in (b"\n", b"\r\n"):
            path.write_bytes(join.join(lines * 3) + end)
            with open(path, "rb") as file:
                expected = sum(1 for line in file if line.strip())
            assert row_counts._count_jsonl_lines(path) == expected
