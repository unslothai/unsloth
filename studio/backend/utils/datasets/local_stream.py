# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reads local dataset files while training, without an Arrow copy, as the rows a full load gives."""

import json
import os
import re
import tempfile
from datetime import datetime, timezone

# JSON columns are typed from this much of the data, read in windows spread over all files.
_SAMPLE_BYTES = 32 << 20
_SAMPLE_WINDOWS = 64
_READ_CHARS = 1 << 20
_MAX_ROW_CHARS = 256 << 20
_CHECK_ROWS = 1000
_GAP = re.compile(r"\s*,?\s*")


def stream_local_files(loader, files):
    read = {"json": _stream_json, "csv": _stream_csv, "parquet": _stream_parquet}[loader]
    return read(files, [(str(path), *_state(os.stat(path))) for path in files])


def _stream_csv(files, states):
    from functools import partial

    from utils.datasets.cache_safe import load_dataset_cache_safe
    from utils.datasets.cells import csv_as_text_kwargs

    kwargs = csv_as_text_kwargs(files)
    if "converters" in kwargs:
        # Their types are only settled by the copy that streaming leaves out.
        raise ValueError(
            "CSV files with different columns cannot be streamed. Give them the same columns, or "
            "turn off dataset streaming."
        )
    stream = load_dataset_cache_safe(
        "csv",
        data_files = files,
        split = "train",
        streaming = True,
        chunksize = _CHECK_ROWS,
        **kwargs,
    )
    return stream.map(
        partial(_unchanged_batch, states = states),
        batched = True,
        batch_size = _CHECK_ROWS,
        features = stream.features,
    )


def _unchanged_batch(batch, states):
    for path, *state in states:
        _check_state(path, state, os.stat(path))
    return batch


def _stream_parquet(files, states):
    """datasets reads many row groups ahead, which can be most of a file."""
    import pyarrow.parquet as pq
    from datasets import DatasetInfo, Features, IterableDataset, NamedSplit
    from datasets.iterable_dataset import ArrowExamplesIterable

    features = Features.from_arrow_schema(pq.read_schema(files[0]))
    return IterableDataset(
        ArrowExamplesIterable(_parquet_tables, {"files": states, "schema": features.arrow_schema}),
        info = DatasetInfo(features = features),
        split = NamedSplit("train"),
    )


def _parquet_tables(files, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.table import table_cast

    for path, *state in files:
        _check_state(path, state, os.stat(path))
        # pre_buffer would keep the whole file in RAM.
        with pq.ParquetFile(path, buffer_size = _READ_CHARS, pre_buffer = False) as file:
            batches = file.iter_batches(batch_size = _CHECK_ROWS, use_threads = False)
            for index, batch in enumerate(batches):
                _check_state(path, state, os.stat(path))
                yield f"{path}_{index}", table_cast(pa.Table.from_batches([batch]), schema)


def stream_saved_dataset(dataset):
    chosen = dataset.format
    if not chosen["output_all_columns"]:
        dataset = dataset.with_format(None).select_columns(chosen["columns"])
    return dataset.to_iterable_dataset()


def _stream_json(files, states):
    from datasets import IterableDataset
    columns, places = _columns_and_places(files)
    return IterableDataset.from_generator(
        _json_rows, gen_kwargs = {"files": states, "columns": columns, "places": places}
    )


def _state(stat):
    return stat.st_size, stat.st_mtime_ns


def _check_state(path, state, stat):
    if _state(stat) != tuple(state):
        raise ValueError(f"{_name(path)} changed while training was reading it.")


def _columns_and_places(files):
    """The columns a full load of a sample finds, so both kinds of load read a row alike."""
    from utils.datasets.cache_safe import load_dataset_cache_safe
    from utils.datasets.json_rows import file_text_beside_parts, parses_text

    with tempfile.TemporaryDirectory(
        prefix = "unsloth-stream-", ignore_cleanup_errors = True
    ) as folder:
        samples = _write_samples(files, folder)
        if not samples:
            raise ValueError("The dataset files have no rows.")
        # Only the features are kept: Windows cannot delete a file while a dataset maps it.
        columns = load_dataset_cache_safe(
            "json",
            data_files = samples,
            split = "train",
            cache_dir = os.path.join(folder, "cache"),
        ).features
        places = () if parses_text(columns) else file_text_beside_parts(samples)
    return columns, places


def _write_samples(files, folder):
    sizes = [os.path.getsize(path) for path in files]
    total = sum(sizes)
    step = max(1, -(-total // _SAMPLE_WINDOWS))
    window = min(step, max(1, _SAMPLE_BYTES // _SAMPLE_WINDOWS))
    starts = range(0, total, step)
    samples, base = [], 0
    for path, size in zip(files, sizes):
        windows = [
            (max(start - base, 0), min(start + window - base, size))
            for start in starts
            if start < base + size and start + window > base
        ]
        base += size
        if not windows:
            continue
        array = is_array(path)
        sample = os.path.join(folder, f"{len(samples)}.json" + ("" if array else "l"))
        rows = (
            _sample_array(path, sum(end - start for start, end in windows))
            if array
            else _sample_lines(path, windows)
        )
        if _write_sample(sample, rows, array):
            samples.append(sample)
    return samples


def _write_sample(sample, rows, array):
    count = 0
    with open(sample, "w", encoding = "utf-8", newline = "") as file:
        file.write("[" if array else "")
        for row in rows:
            file.write(("," if array and count else "") + row + ("" if array else "\n"))
            count += 1
        file.write("]" if array else "")
    return count


def _sample_lines(path, windows):
    with open(path, "rb") as file:
        for start, end in windows:
            # A line belongs to the window that holds its first byte.
            file.seek(max(start - 1, 0))
            if start:
                file.readline()
            while (offset := file.tell()) < end:
                line = _line(path, file.readline(), offset, f"byte {offset}")
                if line:
                    _row(path, line, f"byte {offset}")
                    yield line


def _sample_array(path, size):
    for text, row in array_rows(path):
        yield text
        size -= len(text)
        if size <= 0:
            break


def is_array(path):
    with open(path, encoding = "utf-8-sig", errors = "replace") as file:
        head = file.read(1)
        while head.isspace():
            head = file.read(1)
    return head == "["


def _name(path):
    # Uploads are stored as <32 hex digits>_<name>.
    return re.sub(r"^[0-9a-f]{32}_", "", os.path.basename(path))


def _unreadable(path, where, reason):
    return ValueError(
        f"{_name(path)} cannot be streamed: {where} {reason}. Streaming reads JSON Lines "
        "(one JSON object per line) or one array of JSON objects."
    )


def _line(path, line, offset, where):
    try:
        return line.decode("utf-8-sig" if offset == 0 else "utf-8").strip()
    except UnicodeDecodeError as error:
        raise _unreadable(path, where, "is not UTF-8 text") from error


def _row(path, text, where):
    try:
        row = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise _unreadable(path, where, "is not valid JSON") from error
    if not isinstance(row, dict):
        raise _unreadable(path, where, "is not a JSON object")
    return row


def array_rows(path):
    """One array can be as large as the dataset, so its rows are decoded one at a time."""
    decode = json.JSONDecoder().raw_decode
    count = 0
    with open(path, encoding = "utf-8-sig") as file:
        text = file.read(_READ_CHARS)
        at = text.find("[") + 1
        while True:
            at = _GAP.match(text, at).end()
            if text.startswith("]", at):
                if (text[at + 1 :] + file.read(_READ_CHARS)).strip():
                    raise _unreadable(path, "the array", "is followed by more data")
                return
            try:
                row, end = decode(text, at)
            except ValueError as error:
                left = len(text) - at
                more = file.read(max(_READ_CHARS, left)) if left < _MAX_ROW_CHARS else ""
                if not more:
                    raise _unreadable(path, f"row {count + 1}", "is not valid JSON") from error
                text, at = text[at:] + more, 0
                continue
            count += 1
            if not isinstance(row, dict):
                raise _unreadable(path, f"row {count}", "is not a JSON object")
            yield text[at:end], row
            at = end


def _file_rows(path, state):
    _check_state(path, state, os.stat(path))
    if is_array(path):
        for number, (_, row) in enumerate(array_rows(path), 1):
            if number % _CHECK_ROWS == 0:
                _check_state(path, state, os.stat(path))
            yield f"row {number}", row
    else:
        with open(path, "rb", buffering = _READ_CHARS) as file:
            for number, line in enumerate(file, 1):
                if number % _CHECK_ROWS == 0:
                    _check_state(path, state, os.fstat(file.fileno()))
                where = f"line {number}"
                line = _line(path, line, number - 1, where)
                if line:
                    yield where, _row(path, line, where)
    _check_state(path, state, os.stat(path))


def _json_rows(files, columns, places):
    from utils.datasets.json_rows import text_as_parts
    for path, *state in files:
        for where, row in _file_rows(path, state):
            text_as_parts([row], places)
            try:
                if extra := row.keys() - columns.keys():
                    raise _Misfit(sorted(extra)[0])
                yield {name: _fit(row.get(name), columns[name], name) for name in columns}
            except _Misfit as misfit:
                raise ValueError(
                    f"{_name(path)}, {where}: '{misfit}' differs from the other rows, which a "
                    "streamed dataset cannot change any more. Make the rows alike, or turn off "
                    "dataset streaming."
                ) from None


class _Misfit(Exception):
    pass


def _fit(value, feature, name):
    """Arrow's view of one value: missing keys are None, and whole numbers among floats are floats."""
    if value is None:
        return None
    if isinstance(feature, dict):
        if isinstance(value, dict):
            filled = {key: _fit(value.get(key), item, key) for key, item in feature.items()}
            # A key inside an object that the sample never showed stays as written.
            return filled if value.keys() <= feature.keys() else {**value, **filled}
        raise _Misfit(name)
    item = feature[0] if isinstance(feature, list) else getattr(feature, "feature", None)
    if item is not None:
        if isinstance(value, list):
            return [_fit(entry, item, name) for entry in value]
        raise _Misfit(name)
    kind = getattr(feature, "dtype", None)
    if type(feature).__name__ == "Json" or kind == "null":
        return value
    if isinstance(value, str) and kind in ("string", "large_string"):
        return value
    if isinstance(value, str) and str(kind).startswith("timestamp"):
        return _moment(value, name)
    if isinstance(value, bool):
        if kind == "bool":
            return value
    elif isinstance(value, (int, float)) and kind == "float64":
        return float(value)
    elif isinstance(value, int) and kind == "int64" and -(1 << 63) <= value < 1 << 63:
        return value
    raise _Misfit(name)


def _moment(text, name):
    """A column of mixed types makes datasets parse the dates in the others, to UTC without a zone."""
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise _Misfit(name) from None
    return moment.astimezone(timezone.utc).replace(tzinfo = None) if moment.tzinfo else moment
