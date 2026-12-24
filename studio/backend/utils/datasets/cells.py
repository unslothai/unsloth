# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Turning raw dataset cells into the text we are willing to train on."""

import json
import math
from pathlib import Path

# Feature ids tagging each column of a CSV read by `csv_as_text_kwargs`.
_CSV_TEXT = "csv_text"
_CSV_TYPED = "csv_typed"
# The csv loader types each column from the first chunk of the first file.
_CSV_CHUNK_ROWS = 10_000
# pandas' default missing-value markers.
_NA_CELLS = frozenset(
    ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN")
    + ("<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null")
)


def _finite(value):
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def cell_text(value):
    """Blank cells (None or NaN) become empty text, since None would train the word None; numeric
    cells arrive as floats, which fail on .strip(); dict/list cells train as JSON."""
    if value is None:
        return ""
    if isinstance(value, dict) and {"text", "answer_start"} <= value.keys():
        # match _extract_column_value by training the first SQuAD answer.
        answer = value["text"]
        if isinstance(answer, list):
            answer = answer[0] if answer else None
        return cell_text(answer)
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value != value:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(_finite(value), ensure_ascii = False, default = str)
    return str(value)


_SYSTEM_COLUMNS = ("system", "system_prompt", "system_instruction")


def system_column(columns):
    return next((name for name in _SYSTEM_COLUMNS if name in columns), None)


def system_cells(examples, rows):
    """The first system-prompt column present, else a None per row."""
    name = system_column(examples)
    return [None] * rows if name is None else examples[name]


_SHAREGPT_ROLES = {"human": "user", "gpt": "assistant"}


def content_text(content):
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return cell_text(content)


def only_text_parts(content):
    return (
        isinstance(content, list)
        and bool(content)
        and all(isinstance(part, dict) and part.get("type") == "text" for part in content)
    )


def _turn_text(content):
    return content_text(content) if only_text_parts(content) else cell_text(content)


def _message(turn):
    if not isinstance(turn, dict):
        return None
    if {"role", "content"} <= turn.keys():
        return turn
    if turn.get("role") == "assistant" and "tool_calls" in turn:
        return {**turn, "content": None}
    if {"from", "value"} <= turn.keys():
        return {"role": _SHAREGPT_ROLES.get(turn["from"], turn["from"]), "content": turn["value"]}
    return None


def wrapped_messages(value):
    if isinstance(value, dict) and len(value) == 1:
        (inner,) = value.values()
        if inner is None or isinstance(inner, list):
            return inner
    return value


def unwrap_message_column(
    dataset,
    column,
    batch_size = 1000,
):
    features = getattr(dataset, "features", None)
    feature = features.get(column) if features else None
    if column is None or (features and not (isinstance(feature, dict) and len(feature) == 1)):
        return dataset
    if features:
        from datasets import Features
        (inner,) = feature.values()
        features = Features({**features, column: inner})
    return dataset.map(
        lambda batch: {column: [wrapped_messages(value) for value in batch[column]]},
        batched = True,
        batch_size = batch_size,
        features = features,
    )


def message_list_columns(dataset):
    features = getattr(dataset, "features", None) or {}
    columns = set()
    for column, feature in features.items():
        if isinstance(feature, dict) and len(feature) == 1:
            (feature,) = feature.values()
        item = getattr(feature, "feature", None)
        if item is None and isinstance(feature, list) and len(feature) == 1:
            item = feature[0]
        if isinstance(item, dict) and (
            {"role", "content"} <= item.keys() or {"from", "value"} <= item.keys()
        ):
            columns.add(column)
    return columns


def join_question_options(examples, mapping):
    """Combine two mapped inputs into one user turn for letter-answer reading tasks."""
    role = mapping.get("question")
    if role not in ("user", "human", "instruction") or "question" not in examples:
        return examples
    if mapping.get("answer") not in ("assistant", "gpt", "output"):
        return examples
    if not any(mapping.get(k) in ("system", "input") for k in ("article", "passage", "context")):
        return examples
    keys = [k for k in ("options", "choices") if mapping.get(k) == role and k in examples]
    if len(keys) != 1:
        return examples

    def combine(question, options):
        if not options:
            return question
        if not isinstance(question, str) or not isinstance(options, list):
            return cell_text(question) + "\n\n" + cell_text(options)
        if not 2 <= len(options) <= 26 or not all(isinstance(s, str) for s in options):
            return question + "\n\n" + cell_text(options)
        lines = [s.strip() for s in options]
        labels = [chr(65 + i) for i in range(len(lines))]
        if not all(s.startswith((f"{c}. ", f"{c}) ", f"({c}) ")) for c, s in zip(labels, lines)):
            lines = [f"{c}. {s}" for c, s in zip(labels, lines)]
        if all(f"\n{line}\n" in f"\n{question}\n" for line in lines):
            return question
        return question.rstrip() + "\n\n" + "\n".join(lines)

    key = keys[0]
    result = {k: v for k, v in examples.items() if k != key}
    result["question"] = [combine(q, opts) for q, opts in zip(examples["question"], examples[key])]
    return result


def cell_turns(
    value,
    role,
    empty_is_messages = False,
):
    turns = wrapped_messages(value)
    if turns is None and value is not None and empty_is_messages:
        turns = []
    messages = [_message(turn) for turn in turns] if isinstance(turns, list) else [None]
    if (messages or empty_is_messages) and all(message is not None for message in messages):
        return [
            message
            if message["content"] is None and message.get("tool_calls")
            else {**message, "content": _turn_text(message["content"])}
            for message in messages
        ]
    return [{"role": role, "content": cell_text(value)}]


def _column_ids(dataset) -> dict:
    features = getattr(dataset, "features", None) or {}
    return {column: getattr(feature, "id", None) for column, feature in features.items()}


def typed_csv_columns(dataset) -> frozenset:
    """CSV columns inferred as numbers, booleans, or all missing by the loader."""
    return frozenset(column for column, tag in _column_ids(dataset).items() if tag == _CSV_TYPED)


def text_cell_check(dataset):
    """`(column, cell) -> bool`: `False` for CSV cells the loader would not parse as strings."""
    ids = _column_ids(dataset)

    def is_text(column, cell):
        tag = ids.get(column)
        return tag not in (_CSV_TEXT, _CSV_TYPED) or (tag == _CSV_TEXT and cell not in _NA_CELLS)

    return is_text


def csv_as_text_kwargs(files):
    if Path(files[0]).suffix.lower() != ".csv":
        return {}
    import pandas as pd
    import pyarrow as pa
    from datasets import Features, Value

    def _string_columns(frame):
        return {
            field.name
            for field in pa.Table.from_pandas(frame).schema
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
        }

    def _cell_text(value):
        return None if value == "" else value

    with pd.read_csv(files[0], chunksize = _CSV_CHUNK_ROWS) as chunks:
        first = next(chunks)
    headers = [first.columns] + [pd.read_csv(path, nrows = 0).columns for path in files[1:]]
    if all(set(columns) == set(headers[0]) for columns in headers):
        strings = _string_columns(first)
        tags = {name: _CSV_TEXT if name in strings else _CSV_TYPED for name in first.columns}
        return {
            "features": Features({name: Value("string", id = tag) for name, tag in tags.items()}),
            "keep_default_na": False,
            "na_values": [""],
        }
    # Features needs every column in every file, so read text columns through converters;
    # columns numeric in every file stay typed, as the default loader reads them.
    text = set()
    for path in files:
        text |= _string_columns(
            pd.read_csv(path, nrows = _CSV_CHUNK_ROWS, keep_default_na = False, na_values = [""])
        )
    return {
        "converters": {name: _cell_text for name in text},
        "keep_default_na": False,
        "na_values": [""],
    }
