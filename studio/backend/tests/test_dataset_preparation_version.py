# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

datasets = pytest.importorskip("datasets")

from hub.utils import hf_cache_state
from hub.utils.dataset_cache import load_cached_hf_dataset
from utils.datasets import cache_safe, json_rows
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
    saved = datasets.Dataset.from_list([_ROW])
    saved.save_to_disk(str(tmp_path / "saved"))
    datasets.DatasetDict(train = saved).save_to_disk(str(tmp_path / "saved_dict"))
    datasets.DatasetDict({"en/train": saved}).save_to_disk(str(tmp_path / "saved_nested"))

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


@pytest.mark.skipif(sys.platform == "win32", reason = "os.access does not see a read-only folder")
@pytest.mark.parametrize("route", ["saved", "saved_dict", "saved_nested"])
def test_a_read_only_saved_folder_is_prepared_in_the_studio_cache(
    monkeypatch, load, tmp_path, route
):
    def prepared():
        mapped = load(route).map(lambda row: {"text": _clean(row["text"])})
        return mapped["text"][0], [Path(entry["filename"]) for entry in mapped.cache_files]

    def files():
        return sorted((tmp_path / route).rglob("*"))

    earlier, before = prepared()[1], files()
    monkeypatch.setattr(os, "access", lambda path, mode, **kwargs: False)
    # Rows prepared while the folder was writable are still used.
    assert [path.resolve() for path in prepared()[1]] == earlier

    monkeypatch.setattr(cache_safe, "PREPARATION_VERSION", 1_000, raising = False)
    text, written = prepared()
    assert text == "2+2?" and files() == before
    assert all(tmp_path / "studio" in path.parents for path in written)
    assert prepared() == (text, written)


def test_only_the_folders_of_a_saved_dataset_are_checked(monkeypatch, load, tmp_path):
    other = tmp_path / "saved" / "lost+found"
    other.mkdir()
    monkeypatch.setattr(os, "access", lambda path, mode, **kwargs: Path(path) != other)
    assert Path(load("saved").cache_files[0]["filename"]).parent == tmp_path / "saved"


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
