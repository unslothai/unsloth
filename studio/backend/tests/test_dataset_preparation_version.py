# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import errno
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

datasets = pytest.importorskip("datasets")

from hub.utils import hf_cache_state
from hub.utils.dataset_cache import load_cached_hf_dataset
from utils import host_memory
from utils.datasets import cache_safe, json_rows, saved
from utils.datasets.saved import load_saved_dataset

_ROW = {"text": "2+2?"}


def _clean(text):
    return text


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Loads the row by each route training uses; "dates" goes through json_rows."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets"))
    monkeypatch.setattr(hf_cache_state, "hf_cache_roots", lambda *a, **k: [tmp_path / "hub"])
    snapshot = tmp_path / "hub" / "datasets--org--chat" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents = True)
    (tmp_path / "datasets" / "org___chat").mkdir(parents = True)
    dates = {**_ROW, "when": "2024-01-01T00:00:00"}
    for path, row in (
        (tmp_path / "file", _ROW),
        (tmp_path / "dates", dates),
        (snapshot / "t", _ROW),
    ):
        path.with_suffix(".jsonl").write_text(json.dumps(row) + "\n", encoding = "utf-8")
    rows = datasets.Dataset.from_list([_ROW])
    rows.save_to_disk(str(tmp_path / "saved"))
    datasets.DatasetDict(train = rows).save_to_disk(str(tmp_path / "saved_dict"))
    datasets.DatasetDict({"en/train": rows}).save_to_disk(str(tmp_path / "saved_nested"))

    def load(route):
        if route.startswith("saved"):
            return load_saved_dataset(tmp_path / route)
        if route in ("snapshot", "processed"):
            path = snapshot if route == "snapshot" else tmp_path / "datasets" / "org___chat"
            return load_cached_hf_dataset("org/chat", str(path), subset = None, split = "train")
        return cache_safe.load_dataset_cache_safe(
            "json",
            data_files = [str(tmp_path / f"{route}.jsonl")],
            split = "train",
            cache_dir = str(tmp_path / "datasets"),
        )

    return load


def _update_helper(monkeypatch, module, name, new):
    # datasets pickles an importable function by name, so this is what an update looks like to it.
    new.__module__, new.__qualname__, new.__name__ = module.__name__, name, name
    monkeypatch.setattr(module, name, new)


@pytest.mark.parametrize("route", ["file", "dates", "saved", "saved_dict", "snapshot"])
def test_only_a_raised_version_prepares_a_dataset_again(monkeypatch, load, route):
    def prepared():
        mapped = load(route).map(lambda row: {"text": _clean(row["text"])})
        return mapped["text"][0], [entry["filename"] for entry in mapped.cache_files]

    before = prepared()
    assert before[0] == "2+2?"
    _update_helper(monkeypatch, sys.modules[__name__], "_clean", lambda text: "fixed")
    assert prepared() == before

    monkeypatch.setattr(cache_safe, "PREPARATION_VERSION", 1_000, raising = False)
    after = prepared()
    assert after[0] == "fixed"
    assert all(Path(name).is_file() for name in before[1] + after[1])


def _refuse_link(self, target, *args):
    raise OSError("A required privilege is not held by the client")


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("route", ["saved", "saved_dict", "saved_nested"])
def test_a_read_only_saved_folder_is_prepared_in_the_studio_cache(
    monkeypatch, load, tmp_path, route, links
):
    def prepared():
        mapped = load(route).map(lambda row: {"text": _clean(row["text"])})
        return mapped["text"][0], [Path(entry["filename"]) for entry in mapped.cache_files]

    def files():
        return sorted((tmp_path / route).rglob("*"))

    earlier, before = prepared()[1], files()
    monkeypatch.setattr(saved, "_can_write", lambda folder: False)
    if not links:
        monkeypatch.setattr(Path, "symlink_to", _refuse_link)
    # Rows prepared while the folder was writable are still used.
    assert [path.name for path in prepared()[1]] == [path.name for path in earlier]

    monkeypatch.setattr(cache_safe, "PREPARATION_VERSION", 1_000, raising = False)
    text, written = prepared()
    assert text == "2+2?" and files() == before
    assert all(tmp_path / "studio" in path.parents for path in written)
    assert prepared() == (text, written)


def test_a_copied_saved_folder_follows_a_new_save(monkeypatch, load, tmp_path):
    monkeypatch.setattr(saved, "_can_write", lambda folder: False)
    monkeypatch.setattr(Path, "symlink_to", _refuse_link)
    assert load("saved")["text"][0] == "2+2?"
    datasets.Dataset.from_list([{"text": "3+3?"}]).save_to_disk(str(tmp_path / "saved"))
    assert load("saved")["text"][0] == "3+3?"


def test_a_link_out_of_a_saved_folder_is_not_copied(monkeypatch, load, tmp_path):
    (tmp_path / "other.txt").write_text("not part of the dataset", encoding = "utf-8")
    try:
        (tmp_path / "saved" / "notes.txt").symlink_to(tmp_path / "other.txt")
    except OSError:
        pytest.skip(reason = "this Windows account may not create links")
    monkeypatch.setattr(saved, "_can_write", lambda folder: False)
    monkeypatch.setattr(Path, "symlink_to", _refuse_link)
    assert load("saved")["text"][0] == "2+2?"
    assert not list((tmp_path / "studio").rglob("notes.txt"))


@pytest.mark.parametrize("entry", ["split", "file"])
def test_a_manifest_cannot_reach_another_datasets_view(monkeypatch, load, tmp_path, entry):
    monkeypatch.setattr(saved, "_can_write", lambda folder: False)
    for name in ("one", "two"):
        # Both views would resolve "../saved/..." to the same folder of Studio's cache.
        path = tmp_path / name / "saved"
        rows = datasets.Dataset.from_list([{"text": name}])
        if entry == "split":
            datasets.DatasetDict(train = rows).save_to_disk(str(path))
            manifest, old, new = path / "dataset_dict.json", '"train"', '"../saved/train"'
        else:
            rows.save_to_disk(str(path))
            manifest, old, new = path / "state.json", '"data-', '"../saved/data-'
        manifest.write_text(
            manifest.read_text(encoding = "utf-8").replace(old, new), encoding = "utf-8"
        )
        assert load_saved_dataset(path)["text"][:] == [name]
    assert not list((tmp_path / "studio").rglob("*.arrow"))


def test_json_rows_kept_in_memory_match_the_saved_ones(monkeypatch, tmp_path):
    rows = [
        {"text": "a", "meta": {"x": 1}, "turns": [{"role": "user"}]},
        {"text": "b", "meta": {"y": "z"}, "turns": [{"role": "user", "content": "hi"}], "new": 1},
        {"new": 2},
    ]
    files = [tmp_path / "rows.jsonl"]
    files[0].write_text("\n".join(map(json.dumps, rows)), encoding = "utf-8")
    row_chunks = json_rows._row_chunks
    monkeypatch.setattr(json_rows, "_row_chunks", lambda path: row_chunks(path, 2))
    kept = json_rows.json_rows_dataset(files, cache_dir = str(tmp_path / "cache"))
    in_memory = json_rows.json_rows_in_memory(files)
    assert in_memory.features == kept.features and in_memory.to_list() == kept.to_list()


def test_only_the_folders_of_a_saved_dataset_are_checked(monkeypatch, load, tmp_path):
    other = tmp_path / "saved" / "lost+found"
    other.mkdir()
    monkeypatch.setattr(saved, "_can_write", lambda folder: folder != other)
    assert Path(load("saved").cache_files[0]["filename"]).parent == tmp_path / "saved"


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason = "root can write anywhere")
def test_a_locked_folder_is_seen_as_read_only(tmp_path):
    def icacls(*change):
        subprocess.run(["icacls", str(tmp_path), *change], check = True, capture_output = True)

    assert saved._can_write(tmp_path)
    if sys.platform == "win32":
        icacls("/deny", "*S-1-1-0:(W)")
    else:
        tmp_path.chmod(0o555)
    try:
        assert not saved._can_write(tmp_path)
    finally:
        if sys.platform == "win32":
            icacls("/remove:d", "*S-1-1-0")
        else:
            tmp_path.chmod(0o755)
    assert not list(tmp_path.iterdir())


def _train_rows(dataset):
    mapped = dataset.map(lambda row: {"text": _clean(row["text"])}).filter(lambda row: True)
    return mapped.shuffle(seed = 1)["text"][:], mapped.cache_files


@pytest.mark.parametrize("route", ["file", "dates", "saved", "saved_dict", "snapshot"])
def test_a_full_disk_still_prepares_the_rows(monkeypatch, load, route):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    assert _train_rows(load(route))[1]
    monkeypatch.setattr(cache_safe, "PREPARATION_VERSION", 1_000)
    _update_helper(monkeypatch, sys.modules[__name__], "_clean", lambda text: "fixed")
    monkeypatch.setattr(datasets.Dataset, "from_generator", full)
    dataset = load(route)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", full)
    assert _train_rows(dataset) == (["fixed"], [])
    # Rows too big for memory keep the disk's own error.
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 0)
    if route != "dates":
        with pytest.raises(OSError, match = "No space left"):
            _train_rows(dataset)


@pytest.mark.parametrize("kind", ["Audio", "Image"])
def test_media_rows_are_not_moved_to_memory(monkeypatch, load, kind):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    dataset = load("file")
    dataset = dataset.add_column("clips", [["clip"]])
    dataset.info.features["clips"] = [getattr(datasets, kind)()]
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", full)
    with pytest.raises(OSError, match = "No space left"):
        dataset.map(lambda row: {"n": 1}, input_columns = "text")


def test_a_saved_folder_loads_without_any_writable_cache(monkeypatch, load):
    def refuse(
        *args,
        dir = None,
        **kwargs,
    ):
        raise PermissionError(errno.EACCES, "Permission denied", str(Path(dir or args[0]) / "tmp"))

    monkeypatch.setattr(saved, "_writable_view", refuse)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", refuse)
    assert _train_rows(load("saved")) == (["2+2?"], [])


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason = "chmod does not lock a folder on Windows or for root",
)
def test_a_cache_that_became_read_only_still_prepares_the_rows(monkeypatch, load):
    folder = Path(load("file").cache_files[0]["filename"]).parent
    folder.chmod(0o555)
    try:
        assert _train_rows(load("file")) == (["2+2?"], [])
    finally:
        folder.chmod(0o755)


@pytest.mark.parametrize("code", [errno.EACCES, errno.EROFS])
def test_json_rows_load_without_any_writable_cache(monkeypatch, load, code):
    def refuse(*args, **kwargs):
        raise OSError(code, "refused")

    monkeypatch.setattr(datasets.Dataset, "from_generator", refuse)
    assert load("dates")["when"][:] == ["2024-01-01T00:00:00"]
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 0)
    with pytest.raises(OSError, match = "refused"):
        load("dates")


def test_a_data_file_in_a_subfolder_is_loaded_in_place(monkeypatch, load, tmp_path):
    folder = tmp_path / "saved"
    state = folder / "state.json"
    [shard] = folder.glob("data-*.arrow")
    (folder / "shards").mkdir()
    shard.rename(folder / "shards" / shard.name)
    state.write_text(
        state.read_text(encoding = "utf-8").replace('"data-', '"shards/data-'), encoding = "utf-8"
    )
    monkeypatch.setattr(saved, "_can_write", lambda folder: False)
    assert load("saved")["text"][:] == ["2+2?"]


def test_an_error_of_the_map_function_is_not_retried(load):
    calls = []

    def unreadable(row):
        calls.append(row)
        raise PermissionError(errno.EACCES, "Permission denied", "clip.wav")

    with pytest.raises(PermissionError):
        load("file").map(unreadable)
    assert len(calls) == 1


def test_a_raised_version_reads_the_json_rows_again(monkeypatch, load):
    assert load("dates")["when"][0] == "2024-01-01T00:00:00"
    _update_helper(
        monkeypatch, json_rows, "_row_chunks", lambda path: [[{**_ROW, "when": "fixed"}]]
    )
    assert load("dates")["when"][0] == "2024-01-01T00:00:00"
    monkeypatch.setattr(cache_safe, "PREPARATION_VERSION", 1_000, raising = False)
    assert load("dates")["when"][0] == "fixed"


def test_every_route_applies_the_version_once(monkeypatch, load):
    def same_dataset(*args, **kwargs):
        dataset = datasets.Dataset.from_list([_ROW])
        dataset._fingerprint = "a" * 16
        return dataset

    monkeypatch.setattr(datasets, "load_dataset", same_dataset)
    monkeypatch.setattr(datasets, "load_from_disk", same_dataset)
    keys = {load(route)._fingerprint for route in ("file", "saved", "snapshot", "processed")}
    assert len(keys) == 1 and keys != {"a" * 16}


@pytest.mark.parametrize("fmt", ["torch", "numpy", "pandas", "arrow", None])
def test_a_saved_dataset_reads_as_plain_rows_whatever_format_it_was_saved_with(
    monkeypatch, tmp_path, fmt
):
    """save_to_disk keeps with_format("torch"): format detection then saw tensors and refused the dataset."""
    if fmt == "torch":
        pytest.importorskip("torch")
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    rows = datasets.Dataset.from_dict({"input_ids": [[1, 2], [3, 4]], "labels": [[1, 2], [3, 4]]})
    rows.with_format(fmt).save_to_disk(str(tmp_path / "saved"))
    loaded = load_saved_dataset(tmp_path / "saved")
    assert loaded[0] == {"input_ids": [1, 2], "labels": [1, 2]}
    rows.with_format(fmt, columns = ["input_ids"]).save_to_disk(str(tmp_path / "hidden"))
    assert load_saved_dataset(tmp_path / "hidden")[0] == {"input_ids": [1, 2]}
