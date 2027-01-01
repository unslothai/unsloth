# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pictures, sounds and videos that stand inside the turns of a chat."""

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
# Parts without a picture of their own match too; a file full of them is not read to its end.
_MAX_TRIES = 200


def part_media(part):
    """(kind, value) of what a part holds; None for text and for a bare place such as {"type": "image"}."""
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
    """(kind, value) of every picture, sound and video in the turns of a chat."""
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
        if not found or found[0] != "image" or part.get("image") is not None:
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


def _part_types(chats):
    """The `type` of every part as one Arrow array, or the parts as JSON text. None: turns hold no parts."""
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


def first_media_row(dataset):
    """(index, row) of the first row with a picture, sound or video in its chat. Reads only the part types."""
    import pyarrow.compute as pc

    table = getattr(getattr(dataset, "data", None), "table", None)
    if table is None:
        return None
    from datasets import Dataset

    picked, dataset = dataset._indices, Dataset(dataset.data, info = dataset.info)
    names = [
        name
        for name in table.column_names
        if str(table.schema.field(name).type).startswith(("list<", "large_list<"))
    ]
    size, tries = 1000, 0
    for start in range(0, len(table), size) if names else ():
        part = table.slice(start, size)
        for name in list(names):
            types = _part_types(part.column(name))
            if types is None:
                names.remove(name)
                continue
            pattern = f"^({'|'.join(_KINDS)})$|{_TYPE_IN_JSON}"
            if not pc.any(pc.match_substring_regex(types, pattern)).as_py():
                continue
            chats = dataset.select_columns([name])[start : start + size][name]
            for index, chat in enumerate(chats, start):
                if chat_media(chat) and (picked is None or index in picked.column(0).to_pylist()):
                    return index, dataset[index]
            tries += 1
            if tries >= _MAX_TRIES:
                return None
    return None


def left_out_media(dataset) -> str | None:
    """Why a model that reads pictures or sounds must not train on these rows as text."""
    found = first_media_row(dataset)
    if found is None:
        return None
    index, row = found
    kind = next(kind for kind, _ in row_media(row))
    what = {"image": "a picture", "audio": "audio", "video": "a video"}[kind]
    how = (
        "Put the clips into a column of their own, named audio, and their text into a column named text."
        if kind == "audio"
        else "Put such a row first in the dataset and select the dataset again, so that Studio sees it. "
        "An API request sets is_dataset_image to true."
    )
    return (
        f"Row {index + 1} of the dataset holds {what} inside its chat, but this run is set up for text only, "
        f"so the model would never see it. {how}"
    )


def _find_type(data: bytes, start: int) -> int:
    """Offset of the next media part, or -1. Arrow searches without the GIL, so a request can go on beside it."""
    import struct

    import pyarrow as pa
    import pyarrow.compute as pc

    offsets = pa.py_buffer(struct.pack("=qq", start, len(data)))
    text = pa.Array.from_buffers(pa.large_binary(), 1, [None, offsets, pa.py_buffer(data)])
    found = pc.find_substring_regex(text, _TYPE_IN_JSON)[0].as_py()
    return found if found < 0 else start + found


def _blocks(file, size = 1 << 20):
    """Whole lines; a JSON array on one line comes as one block."""
    rest, left = b"", SCAN_MAX_BYTES
    while left > 0 and (block := file.read(size)):
        left -= len(block)
        end = block.rfind(b"\n") + 1
        if end:
            yield rest + block[:end]
            rest = block[end:]
        else:
            rest += block
    if rest:
        yield rest


def first_media_line(path):
    """The first row of a JSON or JSON Lines file with a picture, sound or video in its chat."""
    import json

    tries = 0
    with open(path, "rb") as file:
        for data in _blocks(file):
            at = _find_type(data, 0)
            while at >= 0 and tries < _MAX_TRIES:
                tries += 1
                start, end = data.rfind(b"\n", 0, at) + 1, data.find(b"\n", at)
                end = end if end >= 0 else len(data)
                try:
                    rows = json.loads(data[start:end])
                except ValueError:
                    return _first_media_in_array(path)
                for row in rows if isinstance(rows, list) else [rows]:
                    if isinstance(row, dict) and row_media(row):
                        return row
                at = _find_type(data, end)
            if tries >= _MAX_TRIES:
                break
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
    """Like first_media_row; reads only the chat columns, and only if their turns can hold media."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset

    with open(path, "rb") as handle:
        file = pq.ParquetFile(handle)
        names = [
            field.name
            for field in file.schema_arrow
            if str(field.type).startswith(("list<", "large_list<"))
            and any(f"{key}: " in str(field.type) for key in _KINDS)
        ]
        for batch in file.iter_batches(1000, columns = names) if names else ():
            found = first_media_row(Dataset(pa.Table.from_batches([batch])))
            if found:
                return found[1]
    return None
