# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A local Parquet preview reads only its leading rows, and shows what loading the files whole shows."""

from __future__ import annotations

import datetime as dt
import decimal
import io
import os
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import pytest  # noqa: E402

import hub.services.datasets.local as local  # noqa: E402
import utils.datasets.cache_safe as cache_safe  # noqa: E402


@pytest.fixture(autouse = True)
def _own_datasets_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets_cache"))
    import datasets.config
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_datasets_cache")


def _jpeg(shade: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (shade, 0, 255 - shade)).save(buffer, format = "JPEG")
    return buffer.getvalue()


def _typed_table(rows: int) -> pa.Table:
    return pa.table(
        {
            "instruction": [f"q{i}" if i % 4 else None for i in range(rows)],
            "messages": [
                [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": None}]
                for i in range(rows)
            ],
            "ts": pa.array(
                [dt.datetime(2024, 1, 1, 0, 0, i % 60) for i in range(rows)],
                pa.timestamp("us", tz = "UTC"),
            ),
            "price": pa.array(
                [decimal.Decimal(f"{i}.25") for i in range(rows)], pa.decimal128(9, 2)
            ),
            "tag": pa.array([f"t{i % 3}" for i in range(rows)]).dictionary_encode(),
            "long": pa.array([f"L{i}" for i in range(rows)], pa.large_string()),
            "nested": [{"a": i, "b": [f"x{i}"]} for i in range(rows)],
        }
    )


def _image_file(path: Path, rows: int) -> None:
    from datasets import Features, Image, Value

    features = Features({"image": Image(), "text": Value("string")})
    table = pa.table(
        {
            "image": [{"bytes": _jpeg(i * 9 % 256), "path": f"{i}.jpg"} for i in range(rows)],
            "text": [f"caption {i}" for i in range(rows)],
        },
        schema = features.arrow_schema,
    )
    pq.write_table(table, path, row_group_size = 4)


_LEADING_ROWS = getattr(local, "_parquet_preview_slice", None)


def _preview(
    path: Path,
    monkeypatch,
    *,
    whole: bool,
    split: str = "train",
):
    leading_rows = (lambda files, size: None) if whole else _LEADING_ROWS
    monkeypatch.setattr(local, "_parquet_preview_slice", leading_rows, raising = False)
    try:
        dataset, total = local._load_local_preview_slice(
            dataset_path = path, train_split = split, preview_size = 10
        )
    except Exception as error:  # noqa: BLE001 - the error itself is compared
        return ("error", type(error).__name__, str(error))
    table = dataset.with_format("arrow")[:]
    return total, repr(dataset.features), table.schema, table.to_pylist()


def _fixtures(root: Path) -> list[Path]:
    pq.write_table(_typed_table(37), root / "typed.parquet", row_group_size = 6)
    _image_file(root / "images.parquet", 13)
    pq.write_table(pa.table({"text": ["a", "b", "c"]}), root / "short.parquet")
    shards = root / "shards"
    shards.mkdir()
    for index in range(5):
        pq.write_table(_typed_table(index % 3 + 5), shards / f"part-{index:05d}.parquet")
    recipe = root / "recipe" / "parquet-files"
    recipe.mkdir(parents = True)
    for index in range(3):
        pq.write_table(
            pa.table({"prompt": [f"p{index}{i}" for i in range(4)]}),
            recipe / f"batch_{index}.parquet",
        )
    return [
        root / "typed.parquet",
        root / "images.parquet",
        root / "short.parquet",
        shards,
        root / "recipe",
    ]


def test_parquet_preview_matches_the_whole_load(tmp_path, monkeypatch):
    for path in _fixtures(tmp_path):
        whole = _preview(path, monkeypatch, whole = True)
        leading = _preview(path, monkeypatch, whole = False)
        assert whole[0] != "error", whole
        assert leading == whole, path.name


def test_parquet_preview_does_not_load_the_files_whole(tmp_path, monkeypatch):
    calls = []
    real = cache_safe.load_dataset_cache_safe

    def counting(*args, **kwargs):
        calls.append(kwargs.get("data_files"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cache_safe, "load_dataset_cache_safe", counting)
    for path in _fixtures(tmp_path):
        dataset, total = local._load_local_preview_slice(
            dataset_path = path, train_split = "train", preview_size = 10
        )
        assert len(dataset) == min(10, total)
    assert calls == []
    assert not (tmp_path / "hf_datasets_cache").exists() or not any(
        (tmp_path / "hf_datasets_cache").rglob("*.arrow")
    )


def test_parquet_preview_still_fails_on_data_damaged_past_the_preview_rows(tmp_path, monkeypatch):
    damaged = tmp_path / "damaged.parquet"
    pq.write_table(_typed_table(60), damaged, row_group_size = 10)
    column = pq.read_metadata(damaged).row_group(5).column(0)
    with open(damaged, "r+b") as handle:
        handle.seek(column.data_page_offset)
        handle.write(b"\0" * 64)
    assert _LEADING_ROWS([damaged], 10) is None
    whole = _preview(damaged, monkeypatch, whole = True)
    leading = _preview(damaged, monkeypatch, whole = False)
    assert whole[0] == "error", whole
    assert leading == whole


def test_parquet_preview_leaves_uncertain_inputs_to_the_whole_load(tmp_path, monkeypatch):
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    pq.write_table(pa.table({"text": ["x", "y"]}), mixed / "a.parquet")
    pq.write_table(pa.table({"text": [1, 2]}), mixed / "b.parquet")
    renamed = tmp_path / "renamed"
    renamed.mkdir()
    pq.write_table(pa.table({"text": ["x"]}), renamed / "a.parquet")
    pq.write_table(pa.table({"other": ["y"]}), renamed / "b.parquet")
    empty = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"text": pa.array([], pa.string())}), empty)
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not parquet" * 8)
    typed = tmp_path / "typed.parquet"
    pq.write_table(_typed_table(12), typed)

    cases = [
        (mixed, "train"),
        (renamed, "train"),
        (empty, "train"),
        (broken, "train"),
        (typed, "test"),
    ]
    for path, split in cases:
        if split == "train":
            files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
            assert _LEADING_ROWS(files, 10) is None, path.name
        whole = _preview(path, monkeypatch, whole = True, split = split)
        leading = _preview(path, monkeypatch, whole = False, split = split)
        assert leading == whole, (path.name, split)


def test_parquet_preview_of_a_folder_with_an_empty_shard_fails_like_the_full_load(
    tmp_path, monkeypatch
):
    from datasets import load_dataset

    shards = tmp_path / "with_empty_shard"
    shards.mkdir()
    pq.write_table(pa.table({"text": ["a", "b"]}), shards / "a.parquet")
    pq.write_table(pa.table({"text": pa.array([], pa.string())}), shards / "b.parquet")
    files = sorted(shards.glob("*.parquet"))
    assert _LEADING_ROWS(files, 10) is None

    with pytest.raises(Exception) as full:
        load_dataset("parquet", data_files = [str(p) for p in files], split = "train")
    whole = _preview(shards, monkeypatch, whole = True)
    leading = _preview(shards, monkeypatch, whole = False)
    assert leading[0] == "error", leading
    assert leading == whole
    assert leading[1] == type(full.value).__name__


def test_parquet_preview_of_non_empty_shards_keeps_the_fast_path(tmp_path, monkeypatch):
    calls = []
    real = cache_safe.load_dataset_cache_safe

    def counting(*args, **kwargs):
        calls.append(kwargs.get("data_files"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cache_safe, "load_dataset_cache_safe", counting)
    shards = tmp_path / "shards"
    shards.mkdir()
    pq.write_table(pa.table({"text": ["a", "b"]}), shards / "a.parquet")
    pq.write_table(pa.table({"text": ["c"]}), shards / "b.parquet")
    dataset, total = local._load_local_preview_slice(
        dataset_path = shards, train_split = "train", preview_size = 10
    )
    assert (total, dataset["text"]) == (3, ["a", "b", "c"])
    assert calls == []


@pytest.fixture
def decoded(monkeypatch):
    """Row counts of the batches decoded, with every file version old enough to be trusted."""
    monkeypatch.setattr(local, "STAT_SETTLE_NS", -(10**11), raising = False)
    if hasattr(local, "_decoded_parquet"):
        local._decoded_parquet.clear()
    batches = []
    real = pq.ParquetFile.iter_batches

    def counting(self, *args, **kwargs):
        for batch in real(self, *args, **kwargs):
            batches.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", counting)
    return batches


def _decoded_rows(decoded, path: Path, monkeypatch) -> tuple[int, tuple]:
    decoded.clear()
    result = _preview(path, monkeypatch, whole = False)
    return sum(decoded), result


def test_a_repeated_parquet_preview_decodes_only_its_leading_rows(tmp_path, monkeypatch, decoded):
    for path in _fixtures(tmp_path):
        whole = _preview(path, monkeypatch, whole = True)
        rows, first = _decoded_rows(decoded, path, monkeypatch)
        assert rows == whole[0], path.name
        rows, second = _decoded_rows(decoded, path, monkeypatch)
        assert first == second == whole, path.name
        assert rows < whole[0] or whole[0] <= 12, path.name


def test_a_parquet_file_changed_since_is_decoded_whole_again(tmp_path, monkeypatch, decoded):
    shards = tmp_path / "shards"
    shards.mkdir()
    for index in range(3):
        pq.write_table(_typed_table(30), shards / f"part-{index}.parquet", row_group_size = 10)
    assert _decoded_rows(decoded, shards, monkeypatch)[0] == 90
    assert _decoded_rows(decoded, shards, monkeypatch)[0] == 10

    replacement = tmp_path / "new.parquet"
    pq.write_table(_typed_table(30), replacement, row_group_size = 10)
    os.replace(replacement, shards / "part-2.parquet")
    assert _decoded_rows(decoded, shards, monkeypatch)[0] == 90
    assert _decoded_rows(decoded, shards, monkeypatch)[0] == 10

    pq.write_table(_typed_table(20), shards / "part-3.parquet", row_group_size = 10)
    rows, (total, *_) = _decoded_rows(decoded, shards, monkeypatch)
    assert (rows, total) == (110, 110)

    last = shards / "part-3.parquet"
    column = pq.read_metadata(last).row_group(1).column(0)
    before = last.stat()
    with open(last, "r+b") as handle:
        handle.seek(column.data_page_offset)
        handle.write(b"\0" * 64)
    # Even with the same size; a second apart so that a coarse clock tells the two versions apart.
    os.utime(last, ns = (before.st_atime_ns, before.st_mtime_ns + 10**9))
    for _ in range(2):
        assert _preview(shards, monkeypatch, whole = False)[0] == "error"


def test_a_parquet_file_changed_during_the_read_is_not_remembered(tmp_path, monkeypatch, decoded):
    path = tmp_path / "typed.parquet"
    pq.write_table(_typed_table(60), path, row_group_size = 10)
    real = local._parquet_files_key
    keys = iter((b"before", b"after"))
    monkeypatch.setattr(local, "_parquet_files_key", lambda files: next(keys))
    assert _decoded_rows(decoded, path, monkeypatch)[0] == 60
    assert not local._decoded_parquet

    monkeypatch.setattr(local, "_parquet_files_key", real)
    assert _decoded_rows(decoded, path, monkeypatch)[0] == 60
    known = real([path])
    # Replaced during the short read: the answer is not used, and every page decodes again.
    keys = iter((known, b"after", b"after", b"after"))
    monkeypatch.setattr(local, "_parquet_files_key", lambda files: next(keys))
    assert _decoded_rows(decoded, path, monkeypatch)[0] == 70


def test_a_parquet_file_written_just_now_is_not_remembered(tmp_path, monkeypatch, decoded):
    monkeypatch.setattr(local, "STAT_SETTLE_NS", 3600 * 10**9)
    path = tmp_path / "typed.parquet"
    pq.write_table(_typed_table(60), path, row_group_size = 10)
    for _ in range(2):
        assert _decoded_rows(decoded, path, monkeypatch)[0] == 60
    assert not local._decoded_parquet


def test_remembered_parquet_files_stay_bounded(tmp_path, monkeypatch, decoded):
    monkeypatch.setattr(local, "_DECODED_PARQUET_MAX", 2)
    paths = [tmp_path / f"{index}.parquet" for index in range(3)]
    for path in paths:
        pq.write_table(_typed_table(30), path, row_group_size = 10)
        _decoded_rows(decoded, path, monkeypatch)
    assert len(local._decoded_parquet) == 2
    assert _decoded_rows(decoded, paths[0], monkeypatch)[0] == 30
    assert _decoded_rows(decoded, paths[2], monkeypatch)[0] == 10


def test_a_large_parquet_folder_is_decoded_only_as_far_as_shown(tmp_path, monkeypatch, decoded):
    """A dataset on this computer has no size limit, so its first preview cannot read all of it."""
    monkeypatch.setattr(local, "_PARQUET_DECODE_MAX_BYTES", 0)
    for index in range(2):
        # pandas writes the row range into each file's metadata, so the files never match exactly.
        table = pa.table({"text": [f"{index}-{i}" for i in range(50_000)]})
        table = table.replace_schema_metadata({"pandas": str(index)})
        pq.write_table(table, tmp_path / f"{index}.parquet", row_group_size = 10_000)

    preview, total = local._load_local_preview_slice(
        dataset_path = tmp_path, train_split = "train", preview_size = 10
    )
    assert preview["text"][:2] == ["0-0", "0-1"] and total == 100_000
    assert sum(decoded) <= 10_000
