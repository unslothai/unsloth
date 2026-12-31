# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Data Recipes run names its pictures relative to its own folder: images/photo/one.png."""

import ast
import inspect
import json
import shutil
import textwrap

import pytest
from datasets import Dataset, load_dataset
from PIL import Image

from utils.datasets.own_pictures import with_own_pictures

_COLORS = {"lamp": (255, 0, 0), "mug": (0, 0, 255)}


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "recipe_photos"
    (folder / "images" / "photo").mkdir(parents = True)
    (folder / "parquet-files").mkdir()
    for name, color in _COLORS.items():
        Image.new("RGB", (32, 32), color).save(folder / "images" / "photo" / f"{name}.png")
    rows = [{"subject": name, "photo": [f"images/photo/{name}.png"]} for name in _COLORS]
    Dataset.from_list(rows).to_parquet(str(folder / "parquet-files" / "batch_00000.parquet"))
    return folder


def _trained(folder):
    """{answer: color of its picture} as the trainer formats them, or its error."""
    trainer_module = pytest.importorskip("core.training.trainer")
    trainer = trainer_module.UnslothTrainer()
    trainer.is_vlm, trainer.model_name = True, "unsloth/Qwen2.5-VL-7B-Instruct"
    loaded = trainer.load_and_format_dataset(
        None,
        format_type = "auto",
        local_datasets = [str(folder)],
        custom_format_mapping = {"photo": "image", "subject": "text"},
    )
    if not loaded:
        return trainer.training_progress.error
    found = {}
    for row in loaded[0]["dataset"]:
        user, assistant = row["messages"]
        picture = next(part["image"] for part in user["content"] if part["type"] == "image")
        found[assistant["content"][0]["text"]] = picture.convert("RGB").getpixel((0, 0))
    return found


def test_a_run_trains_its_own_pictures(run):
    assert _trained(run / "parquet-files") == _COLORS


def test_the_mac_worker_finds_the_pictures_of_a_run(run):
    worker = pytest.importorskip("core.training.worker")
    tree = ast.parse(textwrap.dedent(inspect.getsource(worker._run_mlx_training)))
    lifted = next(node for node in ast.walk(tree) if getattr(node, "name", "") == "_load_local")
    scope = {**vars(worker), "load_dataset": load_dataset}
    exec(compile(ast.Module(body = [lifted], type_ignores = []), "<load>", "exec"), scope)
    photos = scope["_load_local"]([str(run / "parquet-files")])["photo"]
    assert [Image.open(row[0]).getpixel((0, 0)) for row in photos] == list(_COLORS.values())


def test_a_renamed_run_trains_its_own_pictures(run):
    assert _trained(run / "parquet-files") == _COLORS
    Image.new("RGB", (32, 32), (0, 255, 0)).save(run / "images" / "photo" / "mug.png")
    renamed = run.rename(run.with_name("recipe_other"))
    assert _trained(renamed / "parquet-files") == {**_COLORS, "mug": (0, 255, 0)}


@pytest.mark.parametrize("name", ["photos.jsonl", "batch_00000.parquet"])
def test_an_unpacked_download_trains_its_own_pictures(run, tmp_path, name):
    download = tmp_path / "download"
    shutil.copytree(run / "images", download / "images")
    rows = Dataset.from_parquet(str(run / "parquet-files" / "batch_00000.parquet"))
    if name.endswith(".jsonl"):
        (download / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        rows.to_parquet(str(download / name))
    assert _trained(download / name) == _COLORS


@pytest.mark.parametrize("picture", ["images/photo/mug.png", ["images\\photo\\mug.png"]])
def test_the_first_rows_may_have_no_picture(run, picture):
    file = run / "rows.jsonl"
    rows = [{"photo": None, "n": n} for n in range(300)] + [{"photo": picture, "n": 300}]
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset = Dataset.from_json(str(file))
    found = with_own_pictures(dataset, [str(file)])
    full = str((run / "images" / "photo" / "mug.png").resolve())
    assert found[300]["photo"] == (full if isinstance(picture, str) else [full])
    assert found.features == dataset.features and found[299]["photo"] == dataset[299]["photo"]


@pytest.mark.parametrize("name", ["images/../../secret.png", "images/photo/link.png"])
def test_a_picture_outside_the_folder_is_refused(run, name):
    secret = run.parent / "secret.png"
    Image.new("RGB", (32, 32)).save(secret)
    if name.endswith("link.png"):
        try:
            (run / name).symlink_to(secret)
        except OSError:
            pytest.skip("no links here")
    file = run / "parquet-files" / "batch_00000.parquet"
    Dataset.from_list([{"subject": "lamp", "photo": [name]}]).to_parquet(str(file))
    assert "outside the folder of its dataset" in _trained(file.parent)


def test_a_missing_picture_is_not_looked_for_elsewhere(run, tmp_path, monkeypatch):
    (tmp_path / "images" / "photo").mkdir(parents = True)
    shutil.move(run / "images" / "photo" / "mug.png", tmp_path / "images" / "photo" / "mug.png")
    monkeypatch.chdir(tmp_path)
    file = str(run / "parquet-files" / "batch_00000.parquet")
    photos = with_own_pictures(Dataset.from_parquet(file), [file])["photo"]
    assert [row[0] for row in photos] == [
        str((run / "images" / "photo" / f"{name}.png").resolve()) for name in _COLORS
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [{"image": "https://example.com/images/a.png"}, {"image": None}],
        [{"text": "images are fun", "n": 1}],
        [{"image": "/data/images/a.png", "tags": ["images"]}],
    ],
)
def test_other_rows_stay_the_same_dataset(run, rows):
    dataset = Dataset.from_list(rows)
    assert with_own_pictures(dataset, [str(run / "rows.jsonl")]) is dataset


def test_rows_without_an_images_folder_stay_the_same_dataset(tmp_path):
    dataset = Dataset.from_list([{"image": "images/a.png"}])
    assert with_own_pictures(dataset, [str(tmp_path / "rows.jsonl")]) is dataset
