# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from datasets import Dataset
from PIL import Image

from utils.datasets import format_conversion
from utils.datasets.dataset_utils import format_and_template_dataset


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


def test_a_first_image_missing_from_the_repo_skips_only_its_row(monkeypatch, tmp_path):
    fetched = _fake_hub(monkeypatch, tmp_path, ["images/b.png", "images/c.png"])
    names = ["missing.png", "b.png", "images/c.png"]
    ds = Dataset.from_dict({"image": names, "text": ["gone", "a cat", "a dog"]})

    out = format_conversion.convert_to_vlm_format(
        ds, instruction = "Describe.", dataset_name = "org/ds"
    )

    assert sorted(fetched) == ["images/b.png", "images/c.png"]
    assert [row["messages"][1]["content"][0]["text"] for row in out] == ["a cat", "a dog"]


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


both_converters = pytest.mark.parametrize("convert", [_convert_simple, _convert_sharegpt])


def _captions(rows):
    return [row["messages"][-1]["content"][0]["text"] for row in rows]


@both_converters
def test_a_file_name_in_two_repo_folders_is_refused_with_its_row_count(
    monkeypatch, tmp_path, convert
):
    fetched = _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)

    with pytest.raises(
        ValueError,
        match = r"2 of 3 rows .*'a\.png' matches several files \(train/a\.png, val/a\.png\)",
    ):
        convert(["b.png", "a.png", "a.png"])
    assert fetched == []


@both_converters
def test_a_repeated_name_no_row_uses_does_not_matter(monkeypatch, tmp_path, convert):
    fetched = _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)

    assert _captions(convert(["b.png"])) == ["caption of b.png"]
    assert fetched == ["train/b.png"]


def test_the_ambiguity_check_keeps_the_columns_a_custom_transform_reads(monkeypatch, tmp_path):
    _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)
    turns = [{"from": "human", "value": "<image>"}, {"from": "gpt", "value": "a caption"}]
    ds = Dataset.from_dict({"stem": ["b"], "conversations": [turns], "image": ["b"]})
    ds = ds.with_transform(
        lambda batch: {**batch, "image": [f"{stem}.png" for stem in batch["stem"]]}
    )

    out = format_conversion.convert_sharegpt_with_images_to_vlm_format(ds, dataset_name = "org/ds")

    assert _captions(out) == ["a caption"]


@both_converters
def test_an_exact_repo_path_wins_over_the_same_name_in_a_folder(monkeypatch, tmp_path, convert):
    fetched = _fake_hub(monkeypatch, tmp_path, ["a.png", *_TWO_FOLDERS])

    assert len(convert(["val/a.png", "a.png"])) == 2
    assert sorted(fetched) == ["a.png", "val/a.png"]


@both_converters
@pytest.mark.parametrize("missing_at", [0, 1, 2])
def test_a_missing_image_drops_only_its_own_row(monkeypatch, tmp_path, convert, missing_at):
    _fake_hub(monkeypatch, tmp_path, ["images/b.png", "images/c.png"])
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", lambda _repo, name, **_k: tmp_path / name
    )
    colors = {"b.png": (255, 0, 0), "c.png": (0, 128, 0)}
    (tmp_path / "images").mkdir()
    for name, color in colors.items():
        Image.new("RGB", (8, 8), color).save(tmp_path / "images" / name)
    names = ["b.png", "c.png"]
    names.insert(missing_at, "not-in-the-repo.png")

    out = convert(names)

    pairs = [
        (part["image"].getpixel((0, 0)), caption)
        for row, caption in zip(out, _captions(out))
        for part in row["messages"][0]["content"]
        if part["type"] == "image"
    ]
    assert pairs == [(color, f"caption of {name}") for name, color in colors.items()]


@pytest.mark.parametrize("mapping", [None, {"image": "image", "text": "text"}])
def test_the_run_stops_with_the_ambiguous_row_count(monkeypatch, tmp_path, mapping):
    _fake_hub(monkeypatch, tmp_path, _TWO_FOLDERS)
    monkeypatch.setenv("UNSLOTH_HELPER_MODEL_DISABLE", "1")
    ds = Dataset.from_dict({"image": ["a.png", "b.png"], "text": ["one", "two"]})

    result = format_and_template_dataset(
        ds,
        model_name = "org/model",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "org/ds",
        custom_format_mapping = mapping,
    )

    assert result["success"] is False
    assert "1 of 2 rows" in result["errors"][0]
    assert "train/a.png, val/a.png" in result["errors"][0]
