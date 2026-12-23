# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import Dataset
from PIL import Image

from utils.datasets import format_conversion


def _fake_hub(monkeypatch, tmp_path, repo_files):
    local = tmp_path / "a.png"
    Image.new("RGB", (4, 4)).save(local)
    fetched = []

    def _download(repo_id, filename, **kwargs):
        fetched.append(filename)
        return str(local)

    # String targets resolve the live sys.modules entry, which a sibling test may have replaced.
    monkeypatch.setattr(
        "huggingface_hub.HfApi.list_repo_files", lambda self, *a, **k: list(repo_files)
    )
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _download)
    # The all-failed path asks the helper model for a friendlier message; keep it offline.
    from utils.datasets import llm_assist

    monkeypatch.setattr(llm_assist, "llm_generate_dataset_warning", lambda *a, **k: None)
    return fetched


def test_simple_image_text_resolves_a_repo_relative_image_path(monkeypatch, tmp_path):
    fetched = _fake_hub(monkeypatch, tmp_path, ["README.md", "images/a.png"])
    ds = Dataset.from_dict({"image": ["images/a.png"], "text": ["a cat"]})

    out = format_conversion.convert_to_vlm_format(
        ds, instruction = "Describe.", dataset_name = "org/ds"
    )

    assert fetched == ["images/a.png"]
    assert len(out) == 1
    image = next(
        part["image"] for part in out[0]["messages"][0]["content"] if part.get("type") == "image"
    )
    assert image.size == (4, 4)


def test_simple_image_text_still_resolves_a_bare_filename(monkeypatch, tmp_path):
    fetched = _fake_hub(monkeypatch, tmp_path, ["images/a.png"])
    ds = Dataset.from_dict({"image": ["a.png"], "text": ["a cat"]})

    out = format_conversion.convert_to_vlm_format(
        ds, instruction = "Describe.", dataset_name = "org/ds"
    )

    assert fetched == ["images/a.png"]
    assert len(out) == 1


def test_bare_filenames_resolve_when_the_first_row_has_no_image(monkeypatch, tmp_path):
    fetched = _fake_hub(monkeypatch, tmp_path, ["images/a.png"])
    ds = Dataset.from_dict({"image": [None, "a.png"], "text": ["no picture", "a cat"]})

    out = format_conversion.convert_to_vlm_format(
        ds, instruction = "Describe.", dataset_name = "org/ds"
    )

    assert fetched == ["images/a.png"]
    assert [sample["messages"][1]["content"][0]["text"] for sample in out] == ["a cat"]


def _convert_simple(names):
    ds = Dataset.from_dict({"image": names, "text": [f"caption of {name}" for name in names]})
    return format_conversion.convert_to_vlm_format(
        ds, instruction = "Describe.", dataset_name = "org/ds"
    )


def _convert_sharegpt(names):
    conversations = [
        [
            {"from": "human", "value": "<image> What?"},
            {"from": "gpt", "value": f"caption of {name}"},
        ]
        for name in names
    ]
    ds = Dataset.from_dict({"image": names, "conversations": conversations})
    return format_conversion.convert_sharegpt_with_images_to_vlm_format(ds, dataset_name = "org/ds")


_TWO_FOLDERS = ["train/a.png", "train/b.png", "val/a.png"]


@pytest.mark.parametrize("convert", [_convert_simple, _convert_sharegpt])
def test_a_file_name_in_two_repo_folders_is_not_guessed(monkeypatch, tmp_path, convert):
    fetched = _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)

    out = convert(["a.png", "b.png"])

    assert fetched == ["train/b.png"]
    assert [row["messages"][-1]["content"][0]["text"] for row in out] == ["caption of b.png"]


@pytest.mark.parametrize("convert", [_convert_simple, _convert_sharegpt])
def test_only_ambiguous_file_names_say_which_files_match(monkeypatch, tmp_path, convert):
    _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)

    with pytest.raises(
        ValueError, match = r"'a\.png' matches several files.*train/a\.png, val/a\.png"
    ):
        convert(["a.png"])


@pytest.mark.parametrize("convert", [_convert_simple, _convert_sharegpt])
def test_an_exact_repo_path_wins_over_the_same_name_in_a_folder(monkeypatch, tmp_path, convert):
    fetched = _fake_hub(monkeypatch, tmp_path, ["a.png", *_TWO_FOLDERS])

    assert len(convert(["val/a.png", "a.png"])) == 2
    assert sorted(fetched) == ["a.png", "val/a.png"]
