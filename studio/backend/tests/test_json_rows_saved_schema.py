# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A JSON file with dates is parsed for its schema once per state of the file, not at every training start."""

import json
import os
import sys
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from utils.datasets import json_rows
from utils.datasets.cache_safe import load_dataset_cache_safe


@pytest.fixture
def load(tmp_path, monkeypatch):
    """Loads the file and says how often its rows were read."""
    reads = []
    row_chunks = json_rows._row_chunks

    def counted(*args):
        reads.append(args)
        yield from row_chunks(*args)

    monkeypatch.setattr(json_rows, "_row_chunks", counted)
    # A file written this moment is not trusted yet.
    now = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: now() + 10_000_000_000)

    def run(path):
        reads.clear()
        dataset = load_dataset_cache_safe(
            "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
        )
        return dataset, len(reads)

    return run


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding = "utf-8")
    return path


def _saved(tmp_path):
    return list((tmp_path / "cache" / "generator").glob("schema-*"))


def test_the_second_load_reads_no_row_and_returns_the_same(tmp_path, load):
    rows = [{"when": "2024-03-04", "x": {"n": i}} for i in range(5)] + [{"when": None, "late": 1.5}]
    path = _write(tmp_path / "a.jsonl", rows)
    first, reads = load(path)
    again, reads_again = load(path)
    assert reads and not reads_again
    assert again._fingerprint == first._fingerprint
    assert repr(again.features) == repr(first.features)
    assert again.to_list() == first.to_list()
    assert again[0]["when"] == "2024-03-04" and again[5]["late"] == 1.5


@pytest.mark.parametrize("same_size", [False, True])
def test_a_changed_file_gets_its_own_schema(tmp_path, load, same_size):
    if same_size and os.name == "nt":
        pytest.skip("Windows keeps no change time")
    path = _write(tmp_path / "a.jsonl", [{"when": "2024-03-04", "n": 1}])
    stat = path.stat()
    load(path)
    _write(
        path, [{"when": "2024-03-04", "m": 1} if same_size else {"when": "2024-03-04", "other": 1}]
    )
    os.utime(path, ns = (stat.st_atime_ns, stat.st_mtime_ns))
    assert (path.stat().st_size == stat.st_size) is same_size
    features, _ = json_rows._saved_features([str(path)], str(tmp_path / "cache"))
    assert list(features) == ["when", "m" if same_size else "other"]


def test_a_damaged_or_partial_file_is_ignored_and_replaced(tmp_path, load):
    path = _write(tmp_path / "a.jsonl", [{"when": "2024-03-04", "n": 1}])
    first, _ = load(path)
    (saved,) = _saved(tmp_path)
    data = saved.read_bytes()
    flipped = data[:-20] + bytes([data[-20] ^ 1]) + data[-19:]
    for broken in (b"", data[:10], data[:32], data[:-1], flipped, b"not a schema" * 20):
        saved.write_bytes(broken)
        dataset, reads = load(path)
        assert reads and dataset._fingerprint == first._fingerprint
        assert saved.read_bytes() == data


def test_nothing_is_saved_while_the_file_may_still_change(tmp_path, load, monkeypatch):
    path = _write(tmp_path / "a.jsonl", [{"when": "2024-03-04", "n": 1}])
    features = json_rows.json_rows_features

    def written_meanwhile(files):
        found = features(files)
        _write(path, [{"when": "2024-03-04", "n": 1, "more": 1}])
        return found

    with monkeypatch.context() as patch:
        patch.setattr(json_rows, "json_rows_features", written_meanwhile)
        json_rows._saved_features([str(path)], str(tmp_path / "cache"))
    assert not _saved(tmp_path)
    monkeypatch.undo()
    json_rows._saved_features([str(path)], str(tmp_path / "cache"))
    assert not _saved(tmp_path)


def test_a_cache_that_refuses_the_file_still_loads(tmp_path, load, monkeypatch):
    path = _write(tmp_path / "a.jsonl", [{"when": "2024-03-04", "n": 1}])
    replace = os.replace

    def refuse(source, target):
        if "schema-" in str(target):
            raise PermissionError(13, "denied")
        replace(source, target)

    monkeypatch.setattr(os, "replace", refuse)
    dataset, _ = load(path)
    assert dataset.to_list() == [{"when": "2024-03-04", "n": 1}] and not _saved(tmp_path)
