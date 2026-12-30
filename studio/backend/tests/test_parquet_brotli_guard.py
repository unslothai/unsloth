# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Brotli Parquet is refused before a page is decoded, but only by a reader with the old decoder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("datasets")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

BACKEND = Path(__file__).resolve().parent.parent

PROBE = """
import sys
import pyarrow
pyarrow.__version__ = sys.argv[1]
{before}
from utils.security import hub_data_files
hub_data_files.install()
hub_data_files.install()
import pandas
import pyarrow.dataset
import pyarrow.parquet as pq
from datasets import load_dataset
from hub.services.datasets.local import _read_parquet_preview
from pathlib import Path

def show(label, read):
    try:
        print(label, len(read()))
    except Exception as exc:
        while exc is not None and "Brotli" not in str(exc):
            exc = exc.__cause__
        print(label, "refused" if exc else "other error")

path, cache = sys.argv[2], sys.argv[3]
options = dict(data_files = path, split = "train", cache_dir = cache)
show("LOAD", lambda: load_dataset("parquet", **options))
show("STREAM", lambda: list(load_dataset("parquet", streaming = True, **options)))
show("FILE", lambda: pq.ParquetFile(path).read())
show("TABLE", lambda: pq.read_table(path))
show("PANDAS", lambda: pandas.read_parquet(path))
folder = Path(path).parent
show("FOLDER", lambda: pq.read_table(folder))
show("LIST", lambda: pq.read_table([path]))
show("DATASET", lambda: pq.ParquetDataset(folder).read())
show("PANDAS_FOLDER", lambda: pandas.read_parquet(folder))
later = Path(cache).parent / "later"
later.mkdir()
for index in range(40):
    pq.write_table(pyarrow.table({{"n": [index]}}), later / f"{{index:02}}.parquet")
(later / "39.parquet").write_bytes(Path(path).read_bytes())
show("MANY", lambda: pq.read_table(later, columns = ["n"]))
try:
    files = [str(later / "00.parquet"), path]
    load_dataset("parquet", data_files = files, split = "train", cache_dir = cache, columns = ["n"])
    print("REASON none")
except Exception as exc:
    print("REASON", "Snappy or ZSTD" in str(exc))
preview = _read_parquet_preview([Path(path)], 2)
print("PREVIEW", "refused" if preview is None else len(preview[0]))
"""
READS = [
    "LOAD",
    "STREAM",
    "FILE",
    "TABLE",
    "PANDAS",
    "FOLDER",
    "LIST",
    "DATASET",
    "PANDAS_FOLDER",
]


READ = [*(f"{label} 3" for label in READS), "MANY 42", "REASON none", "PREVIEW 2"]


def _write(path: Path, compression) -> Path:
    table = pa.table({"text": ["one", "two", "three"], "n": [1, 2, 3]})
    pq.write_table(table, path, compression = compression)
    return path


def _probe(
    tmp_path: Path,
    version: str,
    compression,
    before: str = "",
) -> list[str]:
    (tmp_path / "data").mkdir()
    path = _write(tmp_path / "data" / "rows.parquet", compression)
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            PROBE.format(before = before),
            version,
            str(path),
            str(tmp_path / "cache"),
        ],
        cwd = BACKEND,
        env = {**os.environ, "PYTHONPATH": str(BACKEND), "HF_HUB_OFFLINE": "1"},
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    labels = tuple([*READS, "MANY", "REASON", "PREVIEW"])
    return [line for line in done.stdout.splitlines() if line.startswith(labels)]


@pytest.mark.parametrize("before", ["", "import pyarrow.dataset, pyarrow.parquet, datasets"])
@pytest.mark.parametrize("version", ["23.0.1", "26.0.0"])
def test_an_old_pyarrow_refuses_brotli_on_every_path(tmp_path, version, before) -> None:
    # One late column is enough: every column chunk names its own codec.
    lines = _probe(tmp_path, version, {"text": "snappy", "n": "brotli"}, before)
    # The later file of a dataset is refused inside datasets, which would replace the reason.
    refused = [f"{label} refused" for label in [*READS, "MANY"]]
    assert lines == [*refused, "REASON True", "PREVIEW refused"]


@pytest.mark.parametrize("compression", ["snappy", "zstd", "gzip"])
def test_other_codecs_are_read_as_before(tmp_path, compression) -> None:
    lines = _probe(tmp_path, "23.0.1", compression)
    assert lines == READ


@pytest.mark.parametrize("version", ["26.0.1", "27.0.0"])
def test_a_fixed_pyarrow_reads_brotli(tmp_path, version) -> None:
    lines = _probe(tmp_path, version, "brotli")
    assert lines == READ


@pytest.mark.parametrize("version, refused", [("1.5.6", True), ("2.0.0", True), ("2.0.1", False)])
def test_a_recipe_seed_is_checked_before_duckdb_reads_it(
    tmp_path, monkeypatch, version, refused
) -> None:
    pytest.importorskip("data_designer")
    duckdb = pytest.importorskip("duckdb")
    from core.data_recipe import service
    from data_designer.config.seed_source import LocalFileSeedSource
    from data_designer.engine.resources.seed_reader import LocalFileSeedReader

    monkeypatch.setattr(duckdb, "__version__", version)
    service._apply_data_designer_seed_uri_quote_patch()
    getattr(service, "_apply_data_designer_seed_brotli_patch", lambda: None)()

    def rows(compression):
        path = _write(tmp_path / f"bob's {compression}.parquet", compression)
        reader = LocalFileSeedReader()
        reader.attach(LocalFileSeedSource(path = str(path)), None)
        for _ in range(2):
            batches = reader.create_batch_reader(batch_size = 10, index_range = None, shuffle = False)
            frame = batches.read_next_batch().to_pandas()
        return len(frame)

    assert rows("snappy") == 3
    if refused:
        with pytest.raises(ValueError, match = "Brotli"):
            rows("brotli")
    else:
        assert rows("brotli") == 3


def test_checking_a_remote_seed_opens_it_no_more_often(monkeypatch) -> None:
    pytest.importorskip("data_designer")
    duckdb = pytest.importorskip("duckdb")
    from core.data_recipe import service
    from data_designer.engine.resources.seed_reader import LocalFileSeedReader
    from fsspec.implementations.memory import MemoryFileSystem

    service._apply_data_designer_seed_brotli_patch()
    opened = []

    class Remote(MemoryFileSystem):
        cachable = False

        def _open(self, *args, **kwargs):
            opened.append(args)
            return super()._open(*args, **kwargs)

    class Reader(LocalFileSeedReader):
        def create_duckdb_connection(self):
            connection = duckdb.connect()
            connection.register_filesystem(Remote())
            return connection

        def get_dataset_uri(self):
            return "memory://seed.parquet"

    table = pa.table({"text": ["a", "b", "c"], "pair": [{"x": 1, "y": 2}] * 3})

    def opens(version, compression = "snappy"):
        with Remote().open("memory://seed.parquet", "wb") as handle:
            pq.write_table(table, handle, row_group_size = 2, compression = compression)
        monkeypatch.setattr(duckdb, "__version__", version)
        opened.clear()
        reader = Reader()
        reader.attach(None, None)
        assert reader.get_column_names() == ["text", "pair"]
        assert reader.get_seed_dataset_size() == 3
        reader.create_batch_reader(batch_size = 3, index_range = None, shuffle = False)
        return len(opened)

    assert opens("1.5.6") == opens("2.0.1")
    with pytest.raises(ValueError, match = "Brotli"):
        opens("1.5.6", "brotli")


def test_the_seed_preview_says_why(monkeypatch, tmp_path) -> None:
    from fastapi import HTTPException
    from routes.data_recipe import seed as seed_route
    from utils.security import parquet_brotli

    path = _write(tmp_path / "seed.parquet", "brotli")

    def open_file(*args, **kwargs):
        parquet_brotli._refuse("PyArrow", (26, 0, 1))

    monkeypatch.setattr(pq, "ParquetFile", open_file)
    monkeypatch.setattr(seed_route, "account_path", lambda value, **kwargs: value, raising = False)
    with pytest.raises(HTTPException) as raised:
        seed_route._read_preview_rows_from_local_file(path, 2)
    assert raised.value.status_code == 422
    assert "Snappy or ZSTD" in raised.value.detail
