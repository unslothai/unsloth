# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Optional

_KINDS = {
    "image": "image",
    "image_url": "image",
    "input_image": "image",
    "audio": "audio",
    "input_audio": "audio",
    "audio_url": "audio",
    "video": "video",
    "video_url": "video",
    "input_video": "video",
}
# In the order in which the vision collator reads a picture.
_VALUE_KEYS = ("bytes", "base64", "data", "path", "url", "source", "array")
# A JSON string cannot hold an unescaped quote, so chats about these words do not match.
_TYPE_IN_JSON = r'"type"\s*:\s*"(' + "|".join(_KINDS) + ')"'
SCAN_MAX_BYTES = 256 * 1024 * 1024
ARRAY_MAX_BYTES = 32 * 1024 * 1024
_MAX_TRIES = 200
_WINDOW = 4 << 20
# Longer than any match of _TYPE_IN_JSON without unusual spacing.
_OVERLAP = 64


def part_media(part):
    kind = _KINDS.get(part.get("type")) if isinstance(part, dict) else None
    if kind is None:
        return None
    for key in (*_KINDS, *_VALUE_KEYS):
        value = part.get(key)
        while isinstance(value, dict) and "array" not in value:
            value = next((value[k] for k in _VALUE_KEYS if _is_set(value.get(k))), None)
        if _is_set(value):
            return kind, value
    return None


def _is_set(value) -> bool:
    return value is not None and not (isinstance(value, (str, bytes, dict, list)) and not value)


def chat_media(chat) -> list:
    return [
        found
        for turn in (chat if isinstance(chat, list) else ())
        if isinstance(turn, dict) and isinstance(turn.get("content"), list)
        for found in map(part_media, turn["content"])
        if found
    ]


def row_media(row) -> list:
    return [found for chat in row.values() for found in chat_media(chat)]


def pictures_as_image_parts(chat):
    """Chat templates know {"type": "image"}; few know the other names of the same part."""

    def renamed(part):
        found = part_media(part)
        if not found or found[0] != "image":
            return part
        if part["type"] == "image" and found[1] is part.get("image"):
            return part
        kept = {k: v for k, v in part.items() if k not in _KINDS and k not in _VALUE_KEYS}
        return {**kept, "type": "image", "image": found[1]}

    def named(turn):
        if not isinstance(turn, dict) or not isinstance(
            turn.get("content", ""), (list, type(None))
        ):
            return turn
        # Null beside tool_calls: the templates of vision models loop over the parts.
        return {**turn, "content": [renamed(part) for part in turn.get("content") or ()]}

    return [named(turn) for turn in chat] if isinstance(chat, list) else chat


def may_rename_parts(rows, column) -> bool:
    """False: every picture is already {"type": "image", "image": ...}, as the vision collator reads it."""
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        chats = rows.data.column(column)
        content = pc.struct_field(pc.list_flatten(chats), "content")
        if chats.null_count or content.null_count:
            return True
        parts = pc.list_flatten(content)
        fields = {field.name: field.type for field in parts.type}
        if fields.keys() & ({*_KINDS, *_VALUE_KEYS} - {"image"}):
            return True
        image = fields["image"]
        if pa.types.is_struct(image) and {field.name for field in image} - {"bytes", "path"}:
            return True
        names = pc.unique(pc.struct_field(parts, "type")).to_pylist()
        return any(name != "image" and _KINDS.get(name) == "image" for name in names)
    except Exception:  # noqa: BLE001 - a list, a stream or an unusual column
        return True


def _part_types(chats):
    import pyarrow as pa
    import pyarrow.compute as pc

    def inner(values):
        while pa.types.is_list(values.type) or pa.types.is_large_list(values.type):
            values = pc.list_flatten(values)
        if isinstance(values.type, pa.BaseExtensionType):
            values = pa.chunked_array([chunk.storage for chunk in values.chunks])
        return values

    for name in ("content", "type"):
        chats = inner(chats)
        if pa.types.is_struct(chats.type):
            if chats.type.get_field_index(name) < 0:
                return None
            chats = pc.struct_field(chats, name)
    chats = inner(chats)
    return chats if pa.types.is_string(chats.type) or pa.types.is_large_string(chats.type) else None


def _may_hold_media(chats):
    import pyarrow.compute as pc

    types = _part_types(chats)
    if types is None:
        return None
    return bool(
        pc.any(pc.match_substring_regex(types, f"^({'|'.join(_KINDS)})$|{_TYPE_IN_JSON}")).as_py()
    )


def _names_media(batch) -> bool:
    import pyarrow as pa
    return any(map(_may_hold_media, pa.Table.from_batches([batch]).columns))


def _chat_columns(schema) -> list:
    return [f.name for f in schema if str(f.type).startswith(("list<", "large_list<"))]


def first_media_row(dataset):
    table = getattr(getattr(dataset, "data", None), "table", None)
    if table is None:
        return None
    from datasets import Dataset

    picked, dataset = dataset._indices, Dataset(dataset.data, info = dataset.info)
    picked = picked and set(picked.column(0).to_pylist())
    names, tries = _chat_columns(table.schema), 0
    for start in range(0, len(table), 1000) if names else ():
        part = table.slice(start, 1000)
        for name in list(names):
            found = _may_hold_media(part.column(name))
            if found is None:
                names.remove(name)
            if not found:
                continue
            chats = dataset.select_columns([name])
            for at in range(start, start + len(part), 16):
                if not _may_hold_media(table.slice(at, 16).column(name)):
                    continue
                for index, chat in enumerate(chats[at : at + 16][name], at):
                    if (picked is None or index in picked) and chat_media(chat):
                        return index, dataset[index]
            tries += 1
            if tries >= _MAX_TRIES:
                return None
    return None


def _left_out(kind, where, seen) -> str:
    what = {"image": "a picture", "audio": "audio", "video": "a video"}[kind]
    if kind == "audio":
        how = "Put the clips into a column of their own, named audio, and their text into a column named text."
    else:
        first = "" if seen else "Put such a row first in the dataset. "
        how = (
            f"{first}Select the dataset again on the Train page and start a new run: a run that started as "
            "text cannot go on with pictures. An API request sets is_dataset_image to true."
        )
    return (
        f"{where} holds {what} inside its chat, but this run is set up for text only, "
        f"so the model would never see it. {how}"
    )


def left_out_media(dataset, name = "dataset") -> Optional[str]:
    found = first_media_row(dataset)
    if found is None:
        return None
    index, row = found
    return _left_out(row_media(row)[0][0], f"Row {index + 1} of the {name}", index < 10)


def refuse_left_out_media(dataset, name = "dataset"):
    from .iterable import is_streaming_dataset

    if not is_streaming_dataset(dataset):
        if problem := left_out_media(dataset, name):
            raise ValueError(problem)
        return dataset

    def check(row):
        if found := row_media(row):
            raise ValueError(_left_out(found[0][0], f"A row of the {name}", False))
        return True

    return dataset.filter(check)


def _type_in_window(path, start: int, end: int) -> int:
    import struct

    import pyarrow as pa
    import pyarrow.compute as pc

    with open(path, "rb") as file:
        file.seek(start)
        data = file.read(end - start + _OVERLAP)
    offsets = pa.py_buffer(struct.pack("=qq", 0, len(data)))
    text = pa.Array.from_buffers(pa.large_binary(), 1, [None, offsets, pa.py_buffer(data)])
    found = pc.find_substring_regex(text, _TYPE_IN_JSON)[0].as_py()
    return found if found < 0 else start + found


def _next_type(path, start: int, end: int, pool) -> int:
    first = min(start + (1 << 20), end)
    found = _type_in_window(path, start, first) if start < end else -1
    while found < 0 and first < end:
        starts = range(first, min(first + 4 * _WINDOW, end), _WINDOW)
        windows = pool.map(lambda at: _type_in_window(path, at, min(at + _WINDOW, end)), starts)
        found = next((at for at in windows if at >= 0), -1)
        first = starts[-1] + _WINDOW
    return found


def _line_at(file, at: int):
    start, before = at, b""
    while start > 0 and b"\n" not in before and at - start <= ARRAY_MAX_BYTES:
        step = min(start, 1 << 16)
        start -= step
        file.seek(start)
        before = file.read(step)
    start += before.rfind(b"\n") + 1
    file.seek(start)
    line = file.readline(ARRAY_MAX_BYTES + 1)
    return (None if len(line) > ARRAY_MAX_BYTES else line), start + len(line)


def first_media_line(path):
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor

    at, size = 0, min(os.path.getsize(path), SCAN_MAX_BYTES)
    with open(path, "rb") as file, ThreadPoolExecutor(4) as pool:
        for _ in range(_MAX_TRIES):
            at = _next_type(path, at, size, pool)
            if at < 0:
                return None
            line, at = _line_at(file, at)
            if line is None:
                return None
            try:
                rows = json.loads(line)
            except ValueError:
                return _first_media_in_array(path)
            for row in rows if isinstance(rows, list) else [rows]:
                if isinstance(row, dict) and row_media(row):
                    return row
    return None


def _first_media_in_array(path):
    import json
    import os

    if os.path.getsize(path) > ARRAY_MAX_BYTES:
        return None
    with open(path, "rb") as file:
        try:
            rows = json.load(file)
        except ValueError:
            return None
    rows = rows if isinstance(rows, list) else []
    return next((row for row in rows if isinstance(row, dict) and row_media(row)), None)


def first_media_row_of_parquet(path):
    import pyarrow.parquet as pq
    with open(path, "rb") as handle:
        file = pq.ParquetFile(handle, buffer_size = 1 << 20)
        types = {field.name: str(field.type) for field in file.schema_arrow}
        names = [
            name
            for name in _chat_columns(file.schema_arrow)
            if any(f"{key}: " in types[name] for key in (*_KINDS, *_VALUE_KEYS))
        ]
        columns = [file.schema.column(i).path for i in range(len(file.schema))]
        leaves = [c for c in columns if c.endswith(".type") and c.split(".")[0] in names]
        tries, left = 0, SCAN_MAX_BYTES
        for group in range(file.num_row_groups) if leaves else ():
            kinds = file.iter_batches(4096, row_groups = [group], columns = leaves)
            if not any(_names_media(batch) for batch in kinds):
                continue
            for batch in file.iter_batches(16, row_groups = [group], columns = names):
                left -= batch.nbytes
                if _names_media(batch):
                    tries += 1
                    for row in batch.to_pylist():
                        if row_media(row):
                            return row
                if left <= 0 or tries >= _MAX_TRIES:
                    return None
    return None
