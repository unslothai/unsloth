# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`unsloth train` sniffs media cells with the backend detectors; a lost import reads every dataset as text."""

import sys
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_ROOT.parents[1]
for root in (_BACKEND_ROOT, _REPO_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

pytest.importorskip("typer")
from datasets import Dataset  # noqa: E402

from unsloth_cli.commands.train import _media_columns_hold_media  # noqa: E402
from utils.datasets.format_detection import detect_multimodal_dataset  # noqa: E402


def test_cli_media_check_finds_image_and_audio_cells():
    dataset = Dataset.from_dict(
        {
            "image": [{"bytes": b"\x89PNG\r\n\x1a\n" + bytes(8), "path": "a.png"}],
            "audio": [{"bytes": b"RIFF\0\0\0\0WAVEfmt ", "path": "a.wav"}],
            "text": ["hi"],
        }
    )
    assert _media_columns_hold_media(dataset, detect_multimodal_dataset(dataset)) == (True, True)


@pytest.mark.parametrize(
    "column, value",
    [
        ("video", "clips/a.mp4"),
        (
            "messages",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": "clips/a.mp4"},
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
        ),
    ],
)
def test_cli_media_check_takes_video_datasets_down_the_vision_path(column, value):
    dataset = Dataset.from_list([{column: value, "text": "hi"}])
    assert _media_columns_hold_media(dataset, detect_multimodal_dataset(dataset)) == (True, False)
    text = Dataset.from_list([{"text": "a video of a cat"}])
    assert _media_columns_hold_media(text, detect_multimodal_dataset(text)) == (False, False)


@pytest.mark.parametrize(
    "row, video_columns",
    [
        ({"instruction": "Name it", "output": "Save the result as movie.mp4"}, []),
        ({"video": "clips/a.mp4", "text": "He opens movie.mp4"}, ["video"]),
        ({"clip": "my holiday.mp4", "text": "hi"}, ["clip"]),
        ({"instruction": "Hi", "output": "Hello", "system_prompt": "Save it as movie.mp4"}, []),
        ({"problem": "Name it", "solution": "Save it to out/movie.mp4"}, []),
        ({"instruction": "Hi", "output": "Input/output is saved as movie.mp4"}, []),
        ({"user_profile": "I save results as movie.mp4", "text": "hi"}, []),
        ({"videoPath": "my holiday.mp4", "text": "hi"}, ["videoPath"]),
    ],
)
def test_text_that_ends_in_a_video_file_name_is_not_a_clip(row, video_columns):
    dataset = Dataset.from_list([row])
    detected = detect_multimodal_dataset(dataset)
    assert detected["multimodal_columns"] == video_columns
    assert _media_columns_hold_media(dataset, detected) == (bool(video_columns), False)


def test_a_spaced_path_in_any_column_is_a_clip_when_the_file_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "training clips").mkdir()
    (tmp_path / "training clips" / "a.mp4").write_bytes(b"clip")
    row = {"input": "training clips/a.mp4", "question": "Who?", "answer": "A cat"}
    assert detect_multimodal_dataset(Dataset.from_list([row]))["multimodal_columns"] == ["input"]
    row["input"] = "Convert it to movie.mp4"
    assert detect_multimodal_dataset(Dataset.from_list([row]))["multimodal_columns"] == []


def test_a_clip_path_on_a_network_share_is_never_opened(monkeypatch):
    from utils.datasets import format_detection, remote_images

    def opened(path):
        raise AssertionError(path)

    monkeypatch.setattr(remote_images, "_WINDOWS", True)
    monkeypatch.setattr("os.path.isfile", opened)
    row = {"sample": "\\\\host\\share\\my clip.mp4", "text": "hi"}
    assert format_detection.detect_video_columns(row) == ["sample"]


@pytest.mark.parametrize("texts, pictures, image", [(16, 0, True), (40, 1, True), (40, 0, False)])
def test_cli_media_check_finds_pictures_after_text_chats(texts, pictures, image):
    """16 rows are what a local preview holds, so later rows can have the pictures."""
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
    rows = [{"images": [], "messages": chat}] * texts
    rows += [{"images": [{"bytes": b"\x89PNG\r\n\x1a\n" + bytes(8)}], "messages": chat}] * pictures
    dataset = Dataset.from_list(rows)
    assert _media_columns_hold_media(dataset, detect_multimodal_dataset(dataset)) == (image, False)
