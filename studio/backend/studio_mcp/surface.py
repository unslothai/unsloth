# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-caller tool text; ``<<tool: shown with it | shown without it>>`` hides tools not given."""

from __future__ import annotations

import json
import re
from typing import Any, Collection, Optional

_SEGMENT = re.compile(r"<<(\w+): (.*?)(?: \| (.*?))?>>", re.DOTALL)


def render(text: Any, tools: Collection[str]) -> Any:
    if not isinstance(text, str) or "<<" not in text:
        return text
    rendered = _SEGMENT.sub(
        lambda match: match.group(2) if match.group(1) in tools else (match.group(3) or ""),
        text,
    )
    # A dropped segment may leave a doubled or trailing space before punctuation.
    return re.sub(r" {2,}", " ", re.sub(r" +([.,;:)])(?=\s|$)", r"\1", rendered)).strip()


def render_schema(schema: Any, tools: Collection[str]) -> Any:
    """``render`` every string in a JSON schema, so field descriptions follow the same rule."""
    if isinstance(schema, dict):
        return {key: render_schema(value, tools) for key, value in schema.items()}
    if isinstance(schema, list):
        return [render_schema(value, tools) for value in schema]
    return render(schema, tools)


NULL = {"type": "null"}


def compact_schema(
    schema: Any,
    *,
    output: bool = False,
    name: str = "",
    seen: Optional[dict[str, str]] = None,
) -> Any:
    """The same schema in fewer tokens: no titles, a shared description given once per tool, and an optional
    input shown as its plain type (null still works). A result can hold null, so its schema keeps saying so."""
    seen = {} if seen is None else seen

    def inner(value: Any, field: str = name) -> Any:
        return compact_schema(value, output = output, name = field, seen = seen)

    if isinstance(schema, list):
        return [inner(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in ("default", "enum", "const", "examples", "required"):
            out[key] = value
        elif key == "properties":
            out[key] = {field: inner(value[field], field) for field in value}
        elif key == "description" and len(value) > 100:
            first = seen.setdefault(value, name)
            out[key] = value if first == name else f"Same fields as ``{first}``."
        else:
            out[key] = inner(value)
    options = out.get("anyOf") or []
    if NULL not in options or out.get("default", 0) is not None:
        return out
    del out["default"]
    rest = [option for option in options if option != NULL]
    if output:
        if len(rest) == 1 and isinstance(rest[0].get("type"), str) and "enum" not in rest[0]:
            del out["anyOf"]
            out = {**rest[0], **out, "type": [rest[0]["type"], "null"]}
    elif len(rest) == 1:
        del out["anyOf"]
        notes = [note for note in (out.get("description"), rest[0].get("description")) if note]
        out = {**rest[0], **out, **({"description": " ".join(notes)} if notes else {})}
    else:
        out["anyOf"] = rest
    return out


# A null is data in dataset rows, where an all-null column is still a column, and in an app's own schema.
_VERBATIM = frozenset({"data_rows", "input_schema"})


def _drop_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: item if key in _VERBATIM else _drop_nulls(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [_drop_nulls(item) for item in value]
    return value


def text_without_nulls(result: Any) -> Any:
    if getattr(result, "is_error", False):  # an app's own words
        return result
    content = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None) if getattr(block, "type", None) == "text" else None
        if isinstance(text, str) and text[:1] in "{[":
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, (dict, list)):
                block = block.model_copy(
                    update = {
                        "text": json.dumps(
                            _drop_nulls(parsed), ensure_ascii = False, separators = (",", ":")
                        )
                    }
                )
        content.append(block)
    if content:
        result.content = content
    return result


def without_nulls(result: Any) -> Any:
    result = text_without_nulls(result)
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, (dict, list)):
        result.structured_content = _drop_nulls(structured)
    return result
