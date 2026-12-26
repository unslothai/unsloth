# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""datasets types a JSON file from its first block, so a later row adding a key fails the whole load."""

import hashlib
import json
import os
import time
import uuid

_CHUNK_ROWS = 10_000
_CHUNK_BYTES = 16 << 20


def _row_chunks(path, size = _CHUNK_ROWS):
    with open(path, encoding = "utf-8-sig") as file:
        head = file.read(1)
        while head.isspace():
            head = file.read(1)
        file.seek(0)
        if head == "[":
            rows = json.load(file)
            if not isinstance(rows, list):
                raise ValueError("not a JSON array")
            for start in range(0, len(rows), size):
                yield rows[start : start + size]
            return
        rows, chunk_bytes = [], 0
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
                chunk_bytes += len(line)
                if len(rows) == size or chunk_bytes >= _CHUNK_BYTES:
                    yield rows
                    rows, chunk_bytes = [], 0
        if rows:
            yield rows


def json_rows_features(files):
    """One schema fitting every row (missing keys become nulls), or None."""
    import pyarrow as pa
    from datasets import Features

    schema = None
    try:
        for path in files:
            for rows in _row_chunks(path):
                if not all(isinstance(row, dict) for row in rows):
                    return None
                # pa.array merges the keys of every object, at any depth.
                chunk = pa.Table.from_struct_array(pa.array(rows)).schema
                schema = (
                    chunk
                    if schema is None
                    else pa.unify_schemas([schema, chunk], promote_options = "permissive")
                )
    except (OSError, ValueError, TypeError, OverflowError, pa.ArrowException):
        return None
    return None if schema is None else Features.from_arrow_schema(schema)


def has_timestamp(data_type):
    """The Arrow JSON reader turns ISO date strings into timestamps, at any depth."""
    import pyarrow as pa

    if isinstance(data_type, pa.Schema) or pa.types.is_struct(data_type):
        return any(has_timestamp(field.type) for field in data_type)
    if hasattr(data_type, "value_type"):
        return has_timestamp(data_type.value_type)
    return pa.types.is_timestamp(data_type)


def head_rows(path, count):
    rows = []
    for chunk in _row_chunks(path, count) if count > 0 else ():
        rows.extend(chunk[: count - len(rows)])
        if len(rows) >= count:
            break
    return rows


def timestamps_as_strings(data_type):
    import pyarrow as pa

    if isinstance(data_type, pa.Schema):
        return pa.schema([f.with_type(timestamps_as_strings(f.type)) for f in data_type])
    if pa.types.is_timestamp(data_type):
        return pa.string()
    if pa.types.is_struct(data_type):
        return pa.struct([f.with_type(timestamps_as_strings(f.type)) for f in data_type])
    if pa.types.is_large_list(data_type):
        return pa.large_list(timestamps_as_strings(data_type.value_type))
    if pa.types.is_list(data_type):
        return pa.list_(timestamps_as_strings(data_type.value_type))
    return data_type


def _rows(files):
    for path, *_ in files:
        for rows in _row_chunks(path):
            yield from rows


def _file_states(files):
    stats = [os.stat(path) for path in files]
    return [
        (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        for path, stat in zip(files, stats)
    ]


def _saved_features(files, cache_dir):
    """json_rows_features, saved beside the prepared rows: it parses every row."""
    import datasets
    import pyarrow as pa
    from datasets import Features
    from utils.datasets.cache_safe import PREPARATION_VERSION

    started = time.time_ns()
    try:
        states = _file_states(files)
    except OSError:
        return json_rows_features(files)
    key = repr((states, PREPARATION_VERSION, pa.__version__, datasets.__version__))
    name = f"schema-{hashlib.sha256(key.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}"
    folder = os.path.join(cache_dir or datasets.config.HF_DATASETS_CACHE, "generator")
    path = os.path.join(folder, name)

    def read(data):
        if hashlib.sha256(data[32:]).digest() != data[:32]:
            raise ValueError("damaged schema file")
        return Features.from_arrow_schema(pa.ipc.read_schema(pa.py_buffer(data[32:])))

    try:
        with open(path, "rb") as file:
            return read(file.read())
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
        pass
    features = json_rows_features(files)
    # A write within the clock's resolution of our first look would leave the same times.
    settled = all(started - max(state[2:4]) > 2_000_000_000 for state in states)
    if features is None or not settled or _file_states(files) != states:
        return features
    part = f"{path}.{uuid.uuid4().hex}"
    try:
        schema = features.arrow_schema.serialize().to_pybytes()
        data = hashlib.sha256(schema).digest() + schema
        if repr(read(data)) == repr(features):
            os.makedirs(folder, exist_ok = True)
            with open(part, "wb") as file:
                file.write(data)
            os.replace(part, path)
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
        # Saving is only for speed.
        try:
            os.unlink(part)
        except OSError:
            pass
    return features


def json_rows_dataset(files, cache_dir = None):
    from datasets import Dataset
    from utils.datasets.cache_safe import PREPARATION_VERSION

    features = _saved_features(files, cache_dir)
    if features is None:
        return None
    # These key the cache, so an edited file or a raised version is reread.
    stats = [
        (str(path), os.stat(path).st_size, os.stat(path).st_mtime_ns, PREPARATION_VERSION)
        for path in files
    ]
    return Dataset.from_generator(
        _rows,
        features = features,
        cache_dir = cache_dir,
        gen_kwargs = {"files": stats},
        # A large writer batch of long-context rows holds too much RAM.
        writer_batch_size = 100,
    )


def json_rows_in_memory(files):
    from datasets import Dataset, concatenate_datasets

    features = json_rows_features(files)
    if features is None:
        return None
    chunks = (rows for path in files for rows in _row_chunks(path))
    return concatenate_datasets(
        [
            Dataset.from_dict(
                {name: [row.get(name) for row in rows] for name in features}, features = features
            )
            for rows in chunks
        ]
    )
