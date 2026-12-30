# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows reads "\\dir" and "D:name" as places of their own, yet pathlib calls neither absolute."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from fastapi import HTTPException

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from hub.utils import paths as hub_paths  # noqa: E402
from utils.paths import storage_roots  # noqa: E402
from utils.paths import path_utils  # noqa: E402

windows_only = pytest.mark.skipif(os.name != "nt", reason = "only Windows has drive letters")
both_resolvers = pytest.mark.parametrize(
    "resolve", [storage_roots.resolve_dataset_path, hub_paths.resolve_dataset_path]
)
ROWS = [{"instruction": f"question {n}", "input": "", "output": f"answer {n}"} for n in range(4)]


def _write_rows(path: Path) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text("".join(json.dumps(row) + "\n" for row in ROWS), encoding = "utf-8")
    return path


@pytest.fixture(autouse = True)
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    return tmp_path / "studio"


@pytest.fixture
def elsewhere(tmp_path):
    """A data file next to the Studio folder, not in a dataset folder."""
    return _write_rows(tmp_path / "elsewhere" / "rows.jsonl")


def _without_drive(path: Path) -> list[str]:
    text = str(path)[len(path.drive) :]
    return [text, text.replace("\\", "/")]


@pytest.mark.parametrize(
    ("text", "windows", "posix"),
    [
        ("data.jsonl", False, False),
        ("uploads/data.jsonl", False, False),
        ("assets\\datasets\\my set\\a.b.jsonl", False, False),
        ("./data.jsonl", False, False),
        ("~data.jsonl", False, False),
        ("", False, False),
        ("/data/rows.jsonl", True, True),
        ("\\data\\rows.jsonl", True, False),
        ("C:\\data\\rows.jsonl", True, False),
        ("C:/data/rows.jsonl", True, False),
        ("D:rows.jsonl", True, False),
        ("D:", True, False),
        ("uploads/D:/rows.jsonl", True, False),
        ("\\\\server\\share\\rows.jsonl", True, False),
        ("\\\\?\\C:\\data\\rows.jsonl", True, False),
    ],
)
def test_names_own_place_reads_the_text_as_the_system_does(text, windows, posix):
    assert path_utils.names_own_place(text, PureWindowsPath) is windows
    assert path_utils.names_own_place(text, PurePosixPath) is posix
    assert path_utils.names_own_place(text) is (windows if os.name == "nt" else posix)


@both_resolvers
def test_a_full_path_outside_the_dataset_folders_is_refused(resolve, elsewhere):
    with pytest.raises(ValueError, match = "relative or under a dataset root"):
        resolve(str(elsewhere))


@windows_only
@both_resolvers
def test_the_same_path_without_its_drive_is_refused_too(resolve, elsewhere):
    for spelling in _without_drive(elsewhere):
        with pytest.raises(ValueError, match = "relative or under a dataset root"):
            resolve(spelling)


@windows_only
@both_resolvers
@pytest.mark.parametrize(
    "text",
    [
        "Z:rows.jsonl",
        "Z:",
        "Z:sub/rows.jsonl",
        "uploads/Z:/rows.jsonl",
        "assets/datasets/Z:/a/b.csv",
    ],
)
def test_a_drive_without_a_folder_is_refused(resolve, text):
    with pytest.raises(ValueError, match = "relative or under a dataset root"):
        resolve(text)


@both_resolvers
@pytest.mark.parametrize(
    "root_name", ["datasets_root", "dataset_uploads_root", "recipe_datasets_root"]
)
def test_paths_inside_the_dataset_folders_still_resolve(resolve, root_name):
    root = getattr(storage_roots, root_name)()
    file = _write_rows(root / "my set" / "rows.jsonl")
    assert resolve(str(file)) == file
    for spelling in _without_drive(file):
        assert resolve(spelling) == file
    relative = file.relative_to(storage_roots.datasets_root())
    for spelling in (relative.as_posix(), str(relative), f"assets/datasets/{relative.as_posix()}"):
        assert resolve(spelling) == file


@both_resolvers
def test_a_linked_folder_in_uploads_still_resolves_by_its_name(resolve, elsewhere):
    uploads = storage_roots.dataset_uploads_root()
    uploads.mkdir(parents = True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(elsewhere.parent), str(uploads / "linked"))
    else:
        (uploads / "linked").symlink_to(elsewhere.parent, target_is_directory = True)
    for name in ("uploads/linked/rows.jsonl", "linked/rows.jsonl"):
        assert resolve(name).read_bytes() == elsewhere.read_bytes()


@windows_only
@both_resolvers
def test_dataset_folders_on_another_drive(resolve, tmp_path, elsewhere, monkeypatch):
    other = next(
        (
            f"{d}:\\"
            for d in "DEFG"
            if f"{d}:" != tmp_path.drive.upper() and os.path.isdir(f"{d}:\\")
        ),
        None,
    )
    if other is None:
        pytest.skip("this machine has one drive")
    folder = Path(tempfile.mkdtemp(prefix = "studio-", dir = other))
    try:
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(folder))
        monkeypatch.chdir(tmp_path)
        file = _write_rows(storage_roots.dataset_uploads_root() / "rows.jsonl")
        assert file.drive.upper() == other[:2]
        for spelling in (str(file), "rows.jsonl", "uploads/rows.jsonl", *_without_drive(file)):
            assert resolve(spelling) == file
        for spelling in (str(elsewhere), *_without_drive(elsewhere)):
            with pytest.raises(ValueError, match = "relative or under a dataset root"):
                resolve(spelling)
    finally:
        monkeypatch.chdir(_BACKEND_ROOT)
        shutil.rmtree(folder, ignore_errors = True)


def _outside_spellings(path: Path) -> list[str]:
    return [str(path), *_without_drive(path)]


def test_check_format_refuses_a_path_outside(elsewhere):
    from routes import datasets as datasets_route
    for spelling in _outside_spellings(elsewhere):
        with pytest.raises(HTTPException) as exc:
            datasets_route.check_format(
                datasets_route.CheckFormatRequest(dataset_name = spelling),
                hf_token = None,
                current_subject = "test",
            )
        assert exc.value.status_code == 400
        assert "under a dataset root" in str(exc.value.detail)


def test_check_format_still_reads_a_file_inside():
    from routes import datasets as datasets_route
    file = _write_rows(storage_roots.dataset_uploads_root() / "rows.jsonl")
    for spelling in (*_outside_spellings(file), "rows.jsonl", "uploads/rows.jsonl"):
        response = datasets_route.check_format(
            datasets_route.CheckFormatRequest(dataset_name = spelling),
            hf_token = None,
            current_subject = "test",
        )
        assert [row["output"] for row in response.preview_samples] == [
            row["output"] for row in ROWS
        ]


@windows_only
def test_a_missing_file_without_its_drive_reports_404():
    from routes import datasets as datasets_route
    missing = storage_roots.dataset_uploads_root() / "deleted.jsonl"
    for spelling in _outside_spellings(missing):
        with pytest.raises(HTTPException) as exc:
            datasets_route.check_format(
                datasets_route.CheckFormatRequest(dataset_name = spelling),
                hf_token = None,
                current_subject = "test",
            )
        assert exc.value.status_code == 404


def test_training_takes_no_text_dataset_from_outside(elsewhere):
    from routes import training

    for spelling in _outside_spellings(elsewhere):
        with pytest.raises(ValueError, match = "relative or under a dataset root"):
            training._validate_local_dataset_paths([spelling])
    file = _write_rows(storage_roots.dataset_uploads_root() / "rows.jsonl")
    for spelling in (*_outside_spellings(file), "uploads/rows.jsonl"):
        assert training._validate_local_dataset_paths([spelling]) == [str(file)]


def test_training_takes_no_picture_folder_from_outside(elsewhere):
    from routes import training

    for spelling in _outside_spellings(elsewhere.parent):
        with pytest.raises(ValueError, match = "relative or under a dataset root"):
            training._resolve_diffusion_data_dir(spelling)
    folder = storage_roots.datasets_root() / "photos"
    folder.mkdir(parents = True)
    for spelling in (*_outside_spellings(folder), "photos", "assets/datasets/photos"):
        assert training._resolve_diffusion_data_dir(spelling) == folder


def test_a_recipe_result_from_outside_is_not_offered(elsewhere):
    from core.data_recipe.huggingface import (
        RecipeDatasetPublishError,
        _resolve_recipe_artifact_path,
    )
    for spelling in _outside_spellings(elsewhere.parent):
        with pytest.raises(RecipeDatasetPublishError, match = "outside the Recipe Studio"):
            _resolve_recipe_artifact_path(spelling)


def _names_outside(path: Path) -> list[str]:
    return [*_without_drive(path), "Z:model.gguf", "sub/Z:/model.gguf"]


def test_a_model_file_name_stays_in_its_folder(tmp_path, monkeypatch):
    from core.inference.diffusion_content import local_pick_file
    from core.inference.gpu_residency import _cached_pick
    from utils.models import model_config
    from utils.models.gguf_training import find_in_hf_cache

    folder = tmp_path / "model"
    (folder / "sub").mkdir(parents = True)
    (folder / "sub" / "model.gguf").write_bytes(b"inside")
    other = tmp_path / "other" / "model.gguf"
    other.parent.mkdir()
    other.write_bytes(b"other")
    monkeypatch.setattr(model_config, "_iter_hf_cache_snapshots", lambda repo: [folder])

    inside = str(folder / "sub" / "model.gguf")
    assert local_pick_file(str(folder), "sub/model.gguf") == inside
    assert _cached_pick(str(folder), "sub/model.gguf") == inside
    assert find_in_hf_cache("org/model", "sub/model.gguf") == inside
    for name in _names_outside(other):
        assert local_pick_file(str(folder), name) is None
        assert _cached_pick(str(folder), name) is None
        assert find_in_hf_cache("org/model", name) is None


@windows_only
def test_an_adapter_file_name_stays_in_its_repo():
    from core.inference.diffusion_lora import _lora_source
    for name in ("Z:adapter.safetensors", "sub/Z:/adapter.safetensors"):
        with pytest.raises(ValueError, match = "invalid LoRA weight file path"):
            _lora_source(
                f"org/repo:{name}", family = None, hf_token = None, catalog = {}, local_files_only = True
            )


def test_planned_embedding_files_stay_in_their_snapshot(tmp_path, monkeypatch):
    from core.rag.embed_llama_server import LlamaServerBackend
    from routes import settings
    from utils import embedding_model_settings

    snapshot = tmp_path / "snapshot"
    (snapshot / "sub").mkdir(parents = True)
    (snapshot / "sub" / "model.gguf").write_bytes(b"inside")
    other = tmp_path / "other" / "model.gguf"
    other.parent.mkdir()
    other.write_bytes(b"other")
    planned = []
    monkeypatch.setattr(
        LlamaServerBackend, "_cached_snapshot_dir", staticmethod(lambda repo: snapshot)
    )
    monkeypatch.setattr(embedding_model_settings, "get_stored_gguf_files", lambda model: planned)

    planned[:] = ["sub/model.gguf"]
    assert LlamaServerBackend._planned_family_path("m", "org/m") == str(snapshot / "sub/model.gguf")
    assert settings._cached_embedding_gguf_files("org/m", planned)
    for name in _names_outside(other):
        planned[:] = [name]
        assert LlamaServerBackend._planned_family_path("m", "org/m") is None
        assert not settings._cached_embedding_gguf_files("org/m", planned)


def test_a_decision_checkpoint_folder_stays_in_the_model(tmp_path):
    from utils.models import model_config

    def laya(folder: Path) -> Path:
        for name in ("encoder", "tokenizer"):
            (folder / name).mkdir(parents = True)
        for name in (model_config._LAYA_MARKER, "model.safetensors"):
            (folder / name).write_bytes(b"{}")
        return folder

    model = tmp_path / "model"
    laya(model / "small")
    other = laya(tmp_path / "other")
    assert model_config.decision_layout(str(model), subfolder = "small") == "laya"
    for name in _names_outside(other):
        assert model_config.decision_layout(str(model), subfolder = name) is None


def test_a_module_folder_named_elsewhere_is_not_part_of_the_model(tmp_path):
    from utils.utils import checkpoint_directory_is_complete

    (tmp_path / "config.json").write_text("{}", encoding = "utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"0" * 64)

    def complete_with(module: str) -> bool:
        modules = [
            {"path": "", "type": "sentence_transformers.models.Transformer"},
            {"path": module, "type": "sentence_transformers.models.Pooling"},
        ]
        (tmp_path / "modules.json").write_text(json.dumps(modules), encoding = "utf-8")
        return checkpoint_directory_is_complete(tmp_path)

    assert not complete_with("1_Pooling")
    assert complete_with("/missing/1_Pooling")
    for name in ("Z:/missing/1_Pooling", "Z:1_Pooling", "sub/Z:/1_Pooling"):
        assert complete_with(name) is (os.name == "nt")
