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
_QUESTION = re.compile(r"question|query|prompt|instruction|request|problem|exercise|input", re.I)
_ANSWER = re.compile(r"answer|response|output|solution|completion|reply|result", re.I)
_LABEL = re.compile(r"(^|_)(id|type|category|label|title|tag)s?$", re.I)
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

    system = [name for name in names if "system" in name.lower() and kind(name) not in _GRADES]
    written = [name for name in names if kind(name) in _WRITTEN and name not in system]

    def context_of(pair, shown):
        """{column: role} of those columns that are context beside this question and answer."""
        ends = dict(zip(("question", "answer"), pair))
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
            return {}
        return {name: guess[name] for name in shown if name in guess and name not in ends}

    def with_context(mapping):
        """Adds what the prompt of the answer showed beside the question, such as a passage."""
        pair = {role: name for name, role in mapping.items()}
        if len(mapping) != 2 or len(pair) != 2:
            return mapping
        shown = _reads(columns.get(pair["assistant"], {})) - mapping.keys()
        shown = [n for n in names if n in shown and n not in system and kind(n) not in _GRADES]
        return {**mapping, **context_of((pair["user"], pair["assistant"]), shown)}

    def behind(name):
        """Every column that the prompt of this one shows, also through other columns."""
        reached, todo = set(), [name]
        while todo:
            new = _reads(columns.get(todo.pop(), {})) & columns.keys() - reached
            reached |= new
            todo += new
        return reached - {name}

    def asks(name):
        return bool(_QUESTION.search(name)) and not _LABEL.search(name)

    texts = [name for name in written if not _LABEL.search(name)]
    given = [
        name
        for name in names
        if kind(name) not in (*_WRITTEN, *_GRADES)
        and name not in system
        and asks(name)
        and any(name in behind(text) for text in texts)
    ]
    if len(texts) > 1 or (texts and given):
        mapping = by_name([*system, *given, *texts]) or {}
        shown = {
            other
            for name, role in mapping.items()
            if role == "assistant" and name in columns
            for other in _reads(columns[name])
        }
        drafts = [
            name
            for name, role in mapping.items()
            if role == "user"
            and any(
                other in shown if asks(name) and asks(other) else not asks(name)
                for other in behind(name) & set(texts)
            )
        ]
        # A draft of the answer comes after the question, so there the prompts decide. A question that was
        # rewritten from another one is no draft: the answer was shown the new one only.
        if mapping and not drafts:
            return with_context(mapping)
    answer = next((name for name in reversed(texts) if behind(name) & set(texts)), None)
    if answer:
        before = behind(answer)
        # The question is the one text that all others start from; whatever is unclear, the page asks.
        first = [name for name in texts if name in before and not behind(name) & set(texts)]
        named = [name for name in texts if name in before and _ANSWER.search(name)]
        if len(first) != 1 or first[0] not in _reads(columns[answer]):
            return None
        if named and not _ANSWER.search(answer):
            return None
        both = _reads(columns[answer]) & _reads(columns[first[0]])
        seeds = [
            name
            for name in names
            if name in before
            and name not in (*system, *written)
            and kind(name) not in _GRADES
            and (not is_random(name) or asks(name) or name in both)
        ]
        if set(seeds) - context_of((first[0], answer), seeds).keys():
            return None
        roles = {first[0]: "user", answer: "assistant"}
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
