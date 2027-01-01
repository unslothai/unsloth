# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import base64
import importlib
import io
import json
import os
import shutil
import sys
import types
import zipfile
from unittest.mock import MagicMock

import pytest
from datasets import Dataset
from PIL import Image

from utils.datasets import own_pictures as own_module
from utils.datasets.dataset_utils import format_and_template_dataset
from utils.datasets.own_pictures import own_pictures

_STUBBED: list[str] = []


def _stub_if_missing(name, attrs):
    """__spec__ None keeps core.import_guards from treating a stub as a shadow."""
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001 - unusable here either way, so stub it
        pass
    _STUBBED.append(name)
    mod = types.ModuleType(name)
    mod.__spec__ = None
    for attr in attrs:
        setattr(mod, attr, MagicMock())
    sys.modules[name] = mod
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, mod)


_stub_if_missing("unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported"))
_stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
_stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))

import core.training.trainer as trainer_module  # noqa: E402
import core.training.worker as worker  # noqa: E402

for _name in reversed(_STUBBED):
    sys.modules.pop(_name, None)

_COLORS = {"lamp": (255, 0, 0), "mug": (0, 0, 255)}
_GREEN = (0, 255, 0)
_MAPPING = {"photo": "image", "subject": "text"}


def _paint(path, color):
    path.parent.mkdir(parents = True, exist_ok = True)
    Image.new("RGB", (32, 32), color).save(path)
    return path


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory = target.is_dir())
    except OSError as exc:
        pytest.skip(f"this account may not create links: {exc}")


@pytest.fixture(autouse = True)
def _torch_trainer_without_helper_model(monkeypatch):
    monkeypatch.setenv("UNSLOTH_HELPER_MODEL_DISABLE", "1")
    # On a Mac UnslothTrainer() is an adapter that formats nothing.
    monkeypatch.setattr(trainer_module, "should_use_mlx_training_backend", lambda: False)


@pytest.fixture
def run(tmp_path, monkeypatch):
    start = tmp_path / "started_here"
    start.mkdir()
    monkeypatch.chdir(start)
    folder = tmp_path / "recipe_photos"
    for name, color in _COLORS.items():
        _paint(folder / "images" / "photo" / f"{name}.png", color)
    _write(folder, [{"subject": n, "photo": [f"images/photo/{n}.png"]} for n in _COLORS])
    return folder


def _write(run, rows):
    file = run / "parquet-files" / "batch_00000.parquet"
    file.parent.mkdir(exist_ok = True)
    Dataset.from_list(rows).to_parquet(str(file))
    return file


def _colors(rows):
    found = {}
    for row in rows:
        user, assistant = row["messages"]
        picture = next(part["image"] for part in user["content"] if part["type"] == "image")
        found[assistant["content"][0]["text"]] = picture.convert("RGB").getpixel((0, 0))
    return found


def _trained(folder, **options):
    trainer = trainer_module.UnslothTrainer()
    trainer.is_vlm, trainer.model_name = True, "unsloth/Qwen2.5-VL-7B-Instruct"
    options = {"custom_format_mapping": _MAPPING, **options}
    loaded = trainer.load_and_format_dataset(None, local_datasets = [str(folder)], **options)
    if not loaded:
        return trainer.training_progress.error
    info, evaluated = loaded
    return _colors(info["dataset"]) if evaluated is None else _colors(evaluated)


def _formatted(
    rows,
    file,
    mapping = _MAPPING,
):
    info = format_and_template_dataset(
        Dataset.from_list(rows),
        model_name = "unsloth/Qwen2.5-VL-7B-Instruct",
        tokenizer = None,
        is_vlm = True,
        vlm_instruction = "What is it?",
        custom_format_mapping = mapping,
        pictures = own_pictures([str(file)]),
    )
    return _colors(info["dataset"]) if info["success"] else "; ".join(info["errors"])


def test_a_run_trains_its_own_pictures(run):
    assert _trained(run / "parquet-files") == _COLORS
    assert _trained(run) == _COLORS


def test_a_run_of_several_files_trains_its_own_pictures(run):
    _paint(run / "images" / "photo" / "cup.png", _GREEN)
    row = {"subject": "cup", "photo": ["images/photo/cup.png"]}
    Dataset.from_list([row]).to_parquet(str(run / "parquet-files" / "batch_00001.parquet"))
    assert _trained(run) == {**_COLORS, "cup": _GREEN}


def test_an_evaluation_run_uses_its_own_pictures_not_those_of_the_training_run(run, tmp_path):
    other = tmp_path / "recipe_other"
    _paint(other / "images" / "photo" / "mug.png", _GREEN)
    _write(other, [{"subject": "mug", "photo": ["images/photo/mug.png"]}])
    found = _trained(run, local_eval_datasets = [str(other)], eval_steps = 1)
    assert found == {"mug": _GREEN}


def test_a_renamed_run_trains_its_own_pictures(run):
    assert _trained(run) == _COLORS
    _paint(run / "images" / "photo" / "mug.png", _GREEN)
    assert _trained(run.rename(run.with_name("recipe_new"))) == {**_COLORS, "mug": _GREEN}


@pytest.mark.parametrize("export_format", ["parquet", "jsonl"])
def test_the_unpacked_download_trains_its_own_pictures(run, tmp_path, monkeypatch, export_format):
    from core.data_recipe import export

    monkeypatch.setattr(export, "_resolve_recipe_artifact_path", lambda path: run)
    archive, _, _ = export.build_dataset_download(
        artifact_path = "x", export_format = export_format, filename_stem = "photos"
    )
    download = tmp_path / "download"
    with zipfile.ZipFile(archive) as opened:
        opened.extractall(download)
    archive.unlink()
    file = next(path for path in download.iterdir() if path.is_file())
    assert _trained(download) == _trained(file) == _COLORS


def test_the_mac_worker_formats_both_sets_with_the_pictures_beside_them(run, tmp_path):
    from .test_mlx_dataset_format_failure import _format_block

    other = tmp_path / "recipe_other"
    _paint(other / "images" / "photo" / "mug.png", _GREEN)
    file = _write(other, [{"subject": "mug", "photo": ["images/photo/mug.png"]}])
    scope = dict(vars(worker), hf_dataset = "", model_name = "vlm", model = None, tokenizer = None)
    scope.update(custom_format_mapping = _MAPPING, mlx_max_train_rows_seed = 1)
    scope.update(vision_image_size = None, _fmt_progress = None, _send = lambda *a, **k: None)
    scope.update(_adapt_for_mlx_vlm = lambda rows, **options: rows)
    scope.update(format_and_template_dataset = format_and_template_dataset)
    scope["config"] = {"local_datasets": [str(run)], "local_eval_datasets": [str(other)]}
    scope["dataset"] = Dataset.from_parquet(str(run / "parquet-files" / "batch_00000.parquet"))
    scope["eval_dataset"] = Dataset.from_parquet(str(file))
    body = ast.Module(body = _format_block("is_vlm").body, type_ignores = [])
    exec(compile(body, "<mlx>", "exec"), scope)
    assert _colors(scope["dataset"]) == _COLORS and _colors(scope["eval_dataset"]) == {
        "mug": _GREEN
    }


@pytest.mark.parametrize("name", ["images/photo/mug.png", "images\\photo\\mug.png"])
def test_a_single_name_is_found_without_a_mapping(run, name):
    row = {"image": name, "text": "mug"}
    assert _formatted([row], run / "parquet-files" / "x", mapping = None) == {"mug": (0, 0, 255)}


@pytest.mark.parametrize("marker", ["<image>What is it?", "What is it?"])
def test_a_chat_finds_its_pictures(run, marker):
    chat = [{"role": "user", "content": marker}, {"role": "assistant", "content": "mug"}]
    rows = [{"messages": chat, "images": ["images/photo/mug.png"]}]
    found = _formatted(rows, run / "parquet-files" / "x", mapping = None)
    assert found == {"mug": _COLORS["mug"]}


def test_only_the_picture_column_is_opened_and_no_text_changes(run):
    text = "images/photo/mug.png"
    rows = [{"photo": "images/photo/lamp.png", "subject": text}]
    assert _formatted(rows, run / "parquet-files" / "x") == {text: _COLORS["lamp"]}


def test_a_text_model_trains_on_the_names_as_written(run):
    rows = [
        {"instruction": "images/photo/mug.png", "input": "", "output": "images/ holds pictures"}
    ]
    _write(run, rows)
    trainer = trainer_module.UnslothTrainer()
    trainer.is_vlm, trainer.model_name = False, "unsloth/tiny"
    info, _ = trainer.load_and_format_dataset(None, local_datasets = [str(run)])
    seen = json.dumps(info["dataset"].to_list())
    assert "images/photo/mug.png" in seen and "images/ holds pictures" in seen
    assert str(run) not in seen


@pytest.mark.parametrize("name", ["images/../../secret.png", "images/photo/link.png"])
def test_a_picture_outside_the_folder_is_refused(run, name):
    secret = _paint(run.parent / "secret.png", _GREEN)
    if name.endswith("link.png"):
        _link(run / name, secret)
    _write(run, [{"subject": "lamp", "photo": [name]}])
    error = _trained(run)
    assert "outside the folder of its dataset" in error and str(run) not in error


def test_a_linked_images_folder_is_refused(run, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    shutil.move(run / "images", elsewhere)
    _link(run / "images", elsewhere)
    assert "outside the folder of its dataset" in _trained(run)


@pytest.mark.parametrize("swapped", ["images/photo/mug.png", "images/photo", "images"])
def test_a_link_put_there_after_the_check_is_not_followed(run, tmp_path, monkeypatch, swapped):
    outside = tmp_path / "outside"
    _paint(outside / "images" / "photo" / "mug.png", _GREEN)
    probe = tmp_path / "probe"
    _link(probe, outside)
    check = own_module._open_unlinked

    def swap_then_open(root, target):
        (run / swapped).rename(tmp_path / "taken")
        (run / swapped).symlink_to(outside / swapped, (outside / swapped).is_dir())
        return check(root, target)

    monkeypatch.setattr(own_module, "_open_unlinked", swap_then_open)
    with pytest.raises(OSError) as raised:
        own_pictures([str(run / "parquet-files" / "x")]).open("images/photo/mug.png")
    assert str(run) not in str(raised.value)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason = "Windows has no named pipes in folders")
def test_a_pipe_is_refused_without_waiting_for_it(run):
    os.mkfifo(run / "images" / "pipe.png")
    with pytest.raises(PermissionError, match = "not a file"):
        own_pictures([str(run / "parquet-files" / "x")]).open("images/pipe.png")


def test_a_missing_picture_of_a_run_is_not_looked_for_elsewhere(run):
    (run / "images" / "photo" / "mug.png").unlink()
    _paint(run.parent / "started_here" / "images" / "photo" / "mug.png", _GREEN)
    assert _trained(run) == {"lamp": _COLORS["lamp"]}


def _embedded(path):
    with Image.open(path) as image:
        return image.copy()


@pytest.mark.parametrize(
    "written",
    [
        str,
        lambda path: "images/a.png",
        lambda path: os.path.join("images", "sub", "..", "a.png"),
        _embedded,
        lambda path: [str(path), "images/a.png"],
    ],
)
def test_names_that_worked_before_still_do_beside_an_images_folder(tmp_path, monkeypatch, written):
    start, data = tmp_path / "start", tmp_path / "data"
    (data / "images").mkdir(parents = True)
    (start / "images" / "sub").mkdir(parents = True)
    monkeypatch.chdir(start)
    cell = written(_paint(start / "images" / "a.png", _GREEN))
    assert _formatted([{"photo": cell, "subject": "a"}], data / "rows.jsonl") == {"a": _GREEN}


@pytest.mark.parametrize(
    "name",
    [
        "https://example.com/images/a.png",
        base64.b64encode(b"images/").decode(),
        "C:\\images\\a.png",
        "\\\\server\\images\\a.png",
        "//server/images/a.png",
        "/images/photo/mug.png",
        "photo/mug.png",
        "imagesphoto/mug.png",
        None,
        {"path": "images/photo/mug.png"},
    ],
)
def test_other_names_are_left_to_the_usual_reader(run, name):
    assert own_pictures([str(run / "parquet-files" / "x")]).open(name) is None


def test_no_images_folder_or_several_folders_mean_no_own_pictures(run, tmp_path):
    assert own_pictures([]) is None and own_pictures([str(tmp_path / "rows.jsonl")]) is None
    assert own_pictures([str(run / "a.jsonl"), str(tmp_path / "b.jsonl")]) is None


def _preview(folder, is_vlm = True):
    from hub.schemas.datasets import CheckFormatRequest
    from hub.services.datasets.formatting import check_format_response

    request = CheckFormatRequest(dataset_name = str(folder), is_vlm = is_vlm)
    return check_format_response(request).preview_samples


@pytest.fixture
def home(run, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(run.parent / "studio"))
    from utils.paths import recipe_datasets_root
    return shutil.copytree(run, recipe_datasets_root() / "recipe_photos")


def test_the_preview_shows_the_pictures_that_training_uses(home):
    shown = {}
    for row in _preview(home):
        picture = Image.open(io.BytesIO(base64.b64decode(row["photo"][0]["data"])))
        shown[row["subject"]] = tuple(round(c / 255) * 255 for c in picture.getpixel((0, 0)))
    assert shown == _trained(home) == _COLORS
    assert [row["photo"] for row in _preview(home, is_vlm = False)] == [
        ["images/photo/lamp.png"],
        ["images/photo/mug.png"],
    ]
    _write(home, [{"subject": "x", "photo": ["images/../../secret.png", "images/photo/no.png"]}])
    assert _preview(home)[0]["photo"] == ["images/../../secret.png", "images/photo/no.png"]


def test_the_preview_keeps_a_text_that_is_the_name_of_a_picture(home):
    name = "images/photo/mug.png"
    _write(home, [{"image": name, "text": name}])
    (row,) = _preview(home)
    assert row["image"]["type"] == "image" and row["text"] == name
