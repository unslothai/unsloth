# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared OpenAI Responses request and SSE normalization helpers."""

from __future__ import annotations

from typing import Any


def _normalize_schema_node(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema

    normalized = dict(schema)
    # String `format` is only an annotation; ChatGPT rejects unknown ones (e.g. "lower").
    # Applied to schema nodes only, so a parameter that is itself named "format" is kept.
    if isinstance(normalized.get("format"), str):
        del normalized["format"]
    for key in (
        "additionalProperties",
        "additionalItems",
        "contains",
        "contentSchema",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    ):
        if key in normalized:
            value = normalized[key]
            if key == "items" and isinstance(value, list):
                normalized[key] = [_normalize_schema_node(item) for item in value]
            else:
                normalized[key] = _normalize_schema_node(value)

    for key in ("allOf", "anyOf", "oneOf", "prefixItems"):
        value = normalized.get(key)
        if isinstance(value, list):
            normalized[key] = [_normalize_schema_node(item) for item in value]

    for key in (
        "$defs",
        "definitions",
        "dependencies",
        "dependentSchemas",
        "patternProperties",
        "properties",
    ):
        value = normalized.get(key)
        if isinstance(value, dict):
            normalized[key] = {
                name: _normalize_schema_node(subschema) for name, subschema in value.items()
            }

    schema_type = normalized.get("type")
    if schema_type == "object" or (isinstance(schema_type, list) and "object" in schema_type):
        properties = normalized.get("properties")
        normalized["properties"] = properties if isinstance(properties, dict) else {}
    return normalized


def normalize_function_schema(schema: Any) -> dict[str, Any]:
    """Ensure every object schema has properties, including nested combinators."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    return _normalize_schema_node(schema)


def responses_function_call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def responses_function_output(call_id: str, content: Any) -> dict[str, Any]:
    """Send a tool result as text, or as input parts when it carries images."""
    output = content if isinstance(content, str) else ""
    if isinstance(content, list):
        parts = []
        for part in content:
            if part.get("type") == "text" and part.get("text"):
                parts.append({"type": "input_text", "text": part["text"]})
            elif part.get("type") == "image_url" and (part.get("image_url") or {}).get("url"):
                parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        has_image = any(part["type"] == "input_image" for part in parts)
        output = parts if has_image else "".join(part["text"] for part in parts)
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": output,
    }


def responses_function_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    converted = []
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        function = tool.get("function")
        if not isinstance(function, dict) or not function.get("name"):
            continue
        entry: dict[str, Any] = {"type": "function", "name": function["name"]}
        if function.get("description"):
            entry["description"] = function["description"]
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            # Closed: a strict tool requires it.
            parameters = {"type": "object", "additionalProperties": False}
        entry["parameters"] = normalize_function_schema(parameters)
        if function.get("strict") is not None:
            entry["strict"] = bool(function["strict"])
        converted.append(entry)
    return converted


def responses_tool_choice(tool_choice: Any) -> str | dict[str, Any] | None:
    if isinstance(tool_choice, str):
        mode = tool_choice.strip().lower()
        return mode if mode in ("auto", "none", "required") else None
    if not isinstance(tool_choice, dict) or tool_choice.get("type") != "function":
        return None
    function = tool_choice.get("function")
    name = function.get("name") if isinstance(function, dict) else None
    # An invalid name is sent too: ignoring it would unpin the tool and allow billed hosted ones.
    return {"type": "function", "name": name} if name else None


def responses_text_format(response_format: Any) -> dict[str, Any] | None:
    """Responses uses text.format, not response_format, or JSON mode degrades to free prose."""
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_object":
        return {"type": "json_object"}
    schema = response_format.get("json_schema") if kind == "json_schema" else None
    if not isinstance(schema, dict) or not isinstance(schema.get("schema"), dict):
        return None
    return {
        "type": "json_schema",
        "name": str(schema.get("name") or "response"),
        "schema": schema["schema"],
        "strict": bool(schema.get("strict", True)),
    }


def response_event_type(event: Any, event_name: str = "") -> str:
    """Return a validated Responses event type from JSON or the SSE event field."""
    if not isinstance(event, dict):
        raise ValueError("Responses event must be an object")
    value = event.get("type") or event_name
    if not isinstance(value, str) or not value:
        raise ValueError("Responses event type is missing")
    return value


def responses_usage_to_chat(usage: Any) -> dict[str, Any] | None:
    """Translate Responses token usage into Chat Completions usage names."""
    if not isinstance(usage, dict):
        return None
    prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    result: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": int(usage.get("total_tokens") or prompt_tokens + completion_tokens),
    }
    input_details = usage.get("input_tokens_details")
    if isinstance(input_details, dict):
        result["prompt_tokens_details"] = dict(input_details)
    output_details = usage.get("output_tokens_details")
    if isinstance(output_details, dict):
        result["completion_tokens_details"] = dict(output_details)
    return result
