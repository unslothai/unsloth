# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import re
from itertools import islice
from typing import Optional

from utils.paths.storage_roots import own_entry, resolve_dataset_path

_WRITTEN = ("llm-text", "llm-code", "llm-structured")
_GRADES = ("llm-judge", "validation")
_JINJA = re.compile(r"\{[{%](.*?)[%}]\}", re.DOTALL)
_PREVIEW_ROWS = 10


def _saved_columns(source) -> dict[str, dict]:
    try:
        path = resolve_dataset_path(str(source))
        for folder in (path, *path.parents[:2]):
            file = folder / "builder_config.json"
            if own_entry(file):
                # Refuses a link out of the dataset folders; own_entry lets the owner follow it.
                text = resolve_dataset_path(str(file)).read_text(encoding = "utf-8")
                columns = json.loads(text)["data_designer"]["columns"]
                return {column["name"]: column for column in columns}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return {}


def _reads(column: dict) -> set[str]:
    texts = (column.get("prompt"), column.get("system_prompt"), column.get("expr"))
    return {
        name
        for text in texts
        if isinstance(text, str)
        for block in _JINJA.findall(text)
        for name in re.findall(r"\w+", block)
    }


def recipe_mapping(source, dataset) -> Optional[dict[str, str]]:
    from .format_detection import detect_custom_format_heuristic

    columns = _saved_columns(source) if source else {}
    if not columns:
        return None
    rows = [row for row in islice(iter(dataset), _PREVIEW_ROWS) if isinstance(row, dict)]
    names = list(rows[0]) if rows else []
    if not columns.keys() & set(names):
        return None

    def kind(name):
        return columns.get(name, {}).get("column_type")

    def by_name(kept):
        mapping = detect_custom_format_heuristic(
            [{name: row.get(name) for name in kept} for row in rows]
        )
        return mapping if mapping and {"user", "assistant"} <= set(mapping.values()) else None

    def is_random(name, seen = ()):
        if kind(name) == "expression":
            seen = (*seen, name)
            used = _reads(columns[name]) & columns.keys()
            return all(other not in seen and is_random(other, seen) for other in used)
        return kind(name) == "sampler"

    def with_context(mapping):
        """Adds what the prompt of the answer showed beside the question, such as a passage."""
        pair = {role: name for name, role in mapping.items()}
        if len(mapping) != 2 or len(pair) != 2:
            return mapping
        shown = _reads(columns.get(pair["assistant"], {})) - mapping.keys()
        shown = [n for n in names if n in shown and n not in system and kind(n) not in _GRADES]
        ends = {"question": pair["user"], "answer": pair["assistant"]}
        guess = detect_custom_format_heuristic(
            [
                {
                    **{name: row.get(name) for name in shown},
                    **{k: row.get(v) for k, v in ends.items()},
                }
                for row in rows
            ]
        )
        if not guess or (guess.get("question"), guess.get("answer")) != ("user", "assistant"):
            return mapping
        return {**mapping, **{name: guess[name] for name in shown if name in guess.keys() - ends}}

    system = [name for name in names if "system" in name.lower() and kind(name) not in _GRADES]
    written = [name for name in names if kind(name) in _WRITTEN and name not in system]
    if len(written) > 1:
        mapping = by_name([*system, *written])
        if mapping:
            return with_context(mapping)
        for answer in reversed(written):
            shown = [name for name in written if name in _reads(columns[answer]) and name != answer]
            if shown:
                roles = {shown[0]: "user", answer: "assistant"}
                full = with_context(roles)
                if not system:
                    return full
                # Many templates refuse a second system turn, so with a passage too the page asks.
                return {system[0]: "system", **roles} if full == roles else None
    mapping = by_name(
        [name for name in names if name in system or not (kind(name) in _GRADES or is_random(name))]
    )
    return with_context(mapping) if mapping else None


def run_mapping(
    sources,
    dataset,
    trained = None,
) -> Optional[dict[str, str]]:
    """For an API run without columns; ``trained`` applies to eval rows that have its columns."""
    from .format_detection import detect_dataset_format

    mapping = recipe_mapping(sources[0], dataset) if sources and len(sources) == 1 else None
    if not mapping and trained and trained.keys() <= set(dataset.column_names or ()):
        mapping = trained
    if mapping and detect_dataset_format(dataset)["format"] == "unknown":
        return mapping
    return None
