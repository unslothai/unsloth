# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""datasets types a JSON file from its first block, so a later row adding a key fails the whole load."""

import hashlib
import json
import os
import re
import time
import uuid
from contextlib import suppress

_CHUNK_ROWS = 10_000
_CHUNK_BYTES = 16 << 20
_PEEK_BYTES = 256 << 10
_PLACES_KEY = b"text_as_parts"
_TURN_TEXT_KEYS = ("content", "value")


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


def _turns(row, column):
    chat = row.get(column)
    return [turn for turn in chat if isinstance(turn, dict)] if isinstance(chat, list) else []


def turn_texts(row):
    for column in row:
        for turn in _turns(row, column):
            yield from (turn[key] for key in _TURN_TEXT_KEYS if isinstance(turn.get(key), str))


def text_beside_parts(chunks):
    """(column, key) of chats whose turns hold text in one place and a list of parts in another."""
    kinds = {}
    for rows in chunks:
        for row in rows:
            for column in row if isinstance(row, dict) else ():
                for turn in _turns(row, column):
                    for key in _TURN_TEXT_KEYS:
                        value = turn.get(key)
                        if isinstance(value, str):
                            kinds.setdefault((column, key), set()).add(str)
                        elif isinstance(value, list) and any(
                            isinstance(part, dict) and isinstance(part.get("type"), str)
                            for part in value
                        ):
                            kinds.setdefault((column, key), set()).add(list)
                            if any(isinstance(part, str) for part in value):
                                kinds[column, key].add(str)
    return tuple(sorted(place for place, kind in kinds.items() if len(kind) == 2))


def file_text_beside_parts(files, strict = False):
    """strict: a line that is not JSON raises."""
    try:
        return text_beside_parts(rows for path in files for rows in _row_chunks(path))
    except (OSError, ValueError) as error:
        if strict and isinstance(error, json.JSONDecodeError):
            raise
        return ()


def parses_text(features):
    """A turn text with the datasets Json type reads the text "1" as a number; whole turns as Json do not."""
    for column in features.values():
        turn = column[0] if isinstance(column, list) else getattr(column, "feature", None)
        if isinstance(turn, dict) and any(
            type(turn.get(key)).__name__ == "Json" for key in _TURN_TEXT_KEYS
        ):
            return True
    return False


def start_mixed(files):
    """Cheap look at the first lines: such files fail in Arrow, after which pandas reads all of them."""
    heads = []
    try:
        for path in files:
            with open(path, "rb") as file:
                head = file.read(_PEEK_BYTES).removeprefix(b"\xef\xbb\xbf")
                lines = head.split(b"\n")
                if file.read(1):
                    lines.pop()
            if not head.startswith(b"{"):
                return False
            heads.append([json.loads(line) for line in lines if line.strip()])
    except (OSError, ValueError, RecursionError):
        return False
    return bool(text_beside_parts(heads))


def text_as_parts(rows, places):
    """Arrow has one type per column: where chats mix both, text becomes the one text part it stands for."""

    def part(value):
        return {"type": "text", "text": value} if isinstance(value, str) else value

    for row in rows if places else ():
        for column, key in places:
            for turn in _turns(row, column):
                value = turn.get(key)
                if isinstance(value, str):
                    turn[key] = [part(value)]
                elif isinstance(value, list):
                    turn[key] = [part(item) for item in value]
    return rows


def write_text_as_parts(path):
    """Rewrites a file whose chats mix text and parts, for readers that turn such columns into JSON text."""
    places = file_text_beside_parts([path])
    if not places:
        return
    rows = [row for rows in _row_chunks(path) for row in text_as_parts(rows, places)]
    with open(path, encoding = "utf-8-sig") as file:
        array = file.read(1 << 16).lstrip()[:1] == "["
    part = f"{path}.part"
    try:
        with open(part, "w", encoding = "utf-8") as file:
            if array:
                json.dump(rows, file)
            else:
                file.writelines(json.dumps(row) + "\n" for row in rows)
        os.replace(part, path)
    finally:
        with suppress(OSError):
            os.unlink(part)


def json_rows_features(files, places = ()):
    """One schema fitting every row (missing keys become nulls), or None. Raises at a line that is not JSON."""
    import pyarrow as pa
    from datasets import Features

    schema = None
    try:
        for path in files:
            for rows in _row_chunks(path):
                if not all(isinstance(row, dict) for row in rows):
                    return None
                text_as_parts(rows, places)
                # pa.array merges the keys of every object, at any depth.
                chunk = pa.Table.from_struct_array(pa.array(rows)).schema
                schema = (
                    chunk
                    if schema is None
                    else pa.unify_schemas([schema, chunk], promote_options = "permissive")
                )
    except json.JSONDecodeError:
        raise
    except (OSError, ValueError, TypeError, OverflowError, pa.ArrowException):
        return None
    return None if schema is None else Features.from_arrow_schema(schema)


def invalid_json_line(files):
    """Names the first line that is not JSON; datasets only says that it could not generate the dataset."""
    for path in files:
        number = 0
        try:
            with open(path, encoding = "utf-8-sig") as file:
                if str(path).lower().endswith(".json"):
                    try:
                        json.load(file)
                        continue
                    except json.JSONDecodeError as error:
                        # "Extra data": the first line parsed, so these are JSON Lines.
                        if error.msg != "Extra data":
                            raise
                    file.seek(0)
                for number, line in enumerate(file, 1):
                    if line.strip():
                        json.loads(line)
        except json.JSONDecodeError as error:
            name = re.sub(r"^[0-9a-f]{32}_", "", os.path.basename(path))
            return f"Invalid JSON at {name}:{number or error.lineno}: {error.msg}"
        except (OSError, ValueError):
            return None
    return None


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


def _rows_as_parts(files, places):
    for path, *_ in files:
        for rows in _row_chunks(path):
            yield from text_as_parts(rows, places)


def _features_and_places(files):
    features = json_rows_features(files)
    if features is not None:
        return features, ()
    places = file_text_beside_parts(files, strict = True)
    return (json_rows_features(files, places) if places else None), places


def _file_states(files):
    stats = [os.stat(path) for path in files]
    return [
        (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        for path, stat in zip(files, stats)
    ]


def _saved_features(files, cache_dir):
    """_features_and_places, saved beside the prepared rows: it parses every row."""
    import datasets
    import pyarrow as pa
    from datasets import Features
    from utils.datasets.cache_safe import PREPARATION_VERSION

    started = time.time_ns()
    try:
        states = _file_states(files)
    except OSError:
        return _features_and_places(files)
    key = repr((states, PREPARATION_VERSION, pa.__version__, datasets.__version__))
    name = f"schema-{hashlib.sha256(key.encode('utf-8', 'surrogatepass')).hexdigest()[:32]}"
    folder = os.path.join(cache_dir or datasets.config.HF_DATASETS_CACHE, "generator")
    path = os.path.join(folder, name)

    def read(data):
        if hashlib.sha256(data[32:]).digest() != data[:32]:
            raise ValueError("damaged schema file")
        schema = pa.ipc.read_schema(pa.py_buffer(data[32:]))
        places = json.loads((schema.metadata or {}).get(_PLACES_KEY, b"[]"))
        return Features.from_arrow_schema(schema), tuple(map(tuple, places))

    try:
        with open(path, "rb") as file:
            return read(file.read())
    except (OSError, ValueError, TypeError, KeyError, pa.ArrowException):
        pass
    features, places = _features_and_places(files)
    # A write within the clock's resolution of our first look would leave the same times.
    settled = all(started - max(state[2:4]) > 2_000_000_000 for state in states)
    if features is None or not settled or _file_states(files) != states:
        return features, places
    part = f"{path}.{uuid.uuid4().hex}"
    try:
        schema = features.arrow_schema
        if places:
            schema = schema.with_metadata(
                {**(schema.metadata or {}), _PLACES_KEY: json.dumps(places)}
            )
        schema = schema.serialize().to_pybytes()
        data = hashlib.sha256(schema).digest() + schema
        if repr(read(data)) == repr((features, places)):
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
    return features, places


def json_rows_dataset(files, cache_dir = None):
    from datasets import Dataset
    from utils.datasets.cache_safe import PREPARATION_VERSION

    features, places = _saved_features(files, cache_dir)
    if features is None:
        return None
    # These key the cache, so an edited file or a raised version is reread.
    stats = [
        (str(path), os.stat(path).st_size, os.stat(path).st_mtime_ns, PREPARATION_VERSION)
        for path in files
    ]
    return Dataset.from_generator(
        _rows_as_parts if places else _rows,
        features = features,
        cache_dir = cache_dir,
        gen_kwargs = {"files": stats, **({"places": places} if places else {})},
        # A large writer batch of long-context rows holds too much RAM.
        writer_batch_size = 100,
    )


def json_rows_in_memory(files):
    from datasets import Dataset, concatenate_datasets

    features, places = _features_and_places(files)
    if features is None:
        return None
    chunks = (text_as_parts(rows, places) for path in files for rows in _row_chunks(path))
    return concatenate_datasets(
        [
            Dataset.from_dict(
                {name: [row.get(name) for row in rows] for name in features}, features = features
            )
            for rows in chunks
        ]
    )
