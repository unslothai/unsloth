# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Refuses Brotli Parquet where the installed reader has the old Brotli decoder. Fixed readers stay untouched."""

import functools
import glob
import importlib.abc
import importlib.util
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

_PYARROW_FIXED = (26, 0, 1)
_DUCKDB_FIXED = (2, 0, 1)
_PATCHES = {
    "pyarrow.parquet.core": "_patch_parquet_readers",
    "pyarrow.dataset": "_patch_file_format",
}
_MARK = "_unsloth_brotli_guard"
_THREADS = 8


class BrotliParquetRefused(ValueError):
    pass


@functools.lru_cache(maxsize = None)
def _refusal_type(datasets_error):
    return type(BrotliParquetRefused.__name__, (BrotliParquetRefused, datasets_error), {})


def _older(version, fixed: tuple[int, ...]) -> bool:
    numbers = tuple(int(part) for part in re.findall(r"\d+", str(version))[: len(fixed)])
    return numbers < fixed


def _refuse(reader: str, fixed: tuple[int, ...]) -> None:
    # datasets replaces any other error with "An error occurred while generating the dataset".
    datasets_errors = sys.modules.get("datasets.exceptions")
    refusal = (
        _refusal_type(datasets_errors.DatasetGenerationError)
        if datasets_errors
        else BrotliParquetRefused
    )
    raise refusal(
        "This Parquet file uses Brotli compression, which the installed "
        f"{reader} cannot read safely. Save the file with Snappy or ZSTD compression, or use "
        f"{reader} {'.'.join(map(str, fixed))} or newer."
    )


def _check_metadata(metadata) -> None:
    # Any column of any row group may name its own codec. Reads the footer only, no page.
    columns = range(metadata.num_columns)
    for index in range(metadata.num_row_groups):
        column = metadata.row_group(index).column
        for position in columns:
            if column(position).compression == "BROTLI":
                _refuse("PyArrow", _PYARROW_FIXED)


def _check_fragments(fragments) -> None:
    for fragment in fragments:
        _check_metadata(fragment.metadata)


def _patch_parquet_readers(module) -> None:
    _patch_parquet_file(module)
    _patch_parquet_dataset(module)


def _patch_parquet_dataset(module) -> None:
    """A path, folder or list gets its fragments in C++, past ``make_fragment``."""
    cls = module.ParquetDataset
    original = cls.read
    if getattr(original, _MARK, False):
        return

    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        # The fragments keep their footers for the read. Files the filter drops are not opened.
        fragments = list(self._dataset.get_fragments(filter = self._filter_expression))
        if len(fragments) < 4 * _THREADS:
            _check_fragments(fragments)
        else:
            with ThreadPoolExecutor(_THREADS) as pool:
                list(pool.map(_check_fragments, (fragments[i::_THREADS] for i in range(_THREADS))))
        return original(self, *args, **kwargs)

    setattr(guarded, _MARK, True)
    cls.read = guarded


def _patch_parquet_file(module) -> None:
    cls = module.ParquetFile
    original = cls.__init__
    if getattr(original, _MARK, False):
        return

    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        original(self, *args, **kwargs)
        try:
            _check_metadata(self.metadata)
        except BaseException:
            self.close()
            raise

    setattr(guarded, _MARK, True)
    cls.__init__ = guarded


def _patch_file_format(module) -> None:
    original = getattr(module, "ParquetFileFormat", None)
    if original is None or getattr(original, _MARK, False):
        return

    class ParquetFileFormat(original):
        def make_fragment(self, *args, **kwargs):
            fragment = super().make_fragment(*args, **kwargs)
            # The fragment keeps this footer for its own read.
            _check_metadata(fragment.metadata)
            return fragment

    setattr(ParquetFileFormat, _MARK, True)
    module.ParquetFileFormat = ParquetFileFormat


def _patch(module) -> None:
    import pyarrow
    if _older(pyarrow.__version__, _PYARROW_FIXED):
        globals()[_PATCHES[module.__name__]](module)


class _Loader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        name,
        path,
        target = None,
    ):
        if name not in _PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        spec.loader = _Loader(spec.loader)
        return spec


def install() -> None:
    for name in _PATCHES:
        if name in sys.modules:
            _patch(sys.modules[name])
    if not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def check_duckdb_source(connection, quoted_uri: str) -> int | None:
    """DuckDB bundles its own decoder. ``quoted_uri`` is already escaped for a SQL string.

    Returns the row count when DuckDB read it from the same footers.
    """
    lowered = quoted_uri.lower()
    if not (lowered.endswith(".parquet") or ".parquet?" in lowered):
        return None
    import duckdb

    if not _older(duckdb.__version__, _DUCKDB_FIXED):
        return None
    path = quoted_uri.replace("''", "'")
    if not glob.has_magic(path) and os.path.isfile(path):
        import pyarrow.parquet as pq
        try:
            _check_metadata(pq.read_metadata(path))
            return None
        except BrotliParquetRefused:
            _refuse("DuckDB", _DUCKDB_FIXED)
        except Exception:  # noqa: BLE001 - DuckDB may still read it, so DuckDB is asked
            pass
    rows, brotli = connection.execute(
        "SELECT SUM(row_group_num_rows) FILTER (WHERE column_id = 0), "
        f"BOOL_OR(compression = 'BROTLI') FROM parquet_metadata('{quoted_uri}')"
    ).fetchone()
    if brotli:
        _refuse("DuckDB", _DUCKDB_FIXED)
    return None if rows is None else int(rows)
