# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Datasets that write tools, calls and results as <tools>, <tool_call> and <tool_response> text."""

import ast
import json
import re

from .cells import content_text, only_text_parts

# The Hermes instructions around the catalog. Text in any other wording is the user's own and is kept.
_BEFORE_CATALOG = re.compile(
    r"You are a function calling AI model\.\s*"
    r"You are provided with function signatures within <tools>\s*</tools> XML tags\.\s*"
    r"You may call one or more functions to assist with the user query\.\s*"
    r"(?:If available tools are not relevant in assisting with user query, "
    r"just respond in natural conversational language\.\s*)?"
    r"Don't make assumptions about what values to plug into functions\.\s*"
    r"(?:After calling & executing the functions, you will be provided with function results "
    r"within <tool_response>\s*</tool_response> XML tags\.\s*)?"
    r"(?:Here are the available tools:\s*)?\Z"
)
_AFTER_CATALOG = re.compile(
    r"\s*(?:Use the following pydantic model json schema for each tool call you will make:\s*\{[^\n]*?\}\s*)?"
    r"For each function call return a json object"
    r"(?: with function name and arguments within <tool_call>\s*</tool_call> (?:XML )?tags "
    r"(?:with the following schema|as follows):"
    r"|, with the following pydantic model json schema(?: for each)?:\s*\{[^\n]*\}\s*"
    r"Each function call should be enclosed within <tool_call>\s*</tool_call> XML tags\.(?:\s*Example:)?)"
    r"\s*<tool_call>\s*\{[^\n]*\}\s*</tool_call>",
    re.IGNORECASE,
)

_MAX_SHAPES = 512
# Which row shapes a template renders completely; one probe answers for every row of that shape.
_SHAPES = {}


def _parsed(text):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def _text(message):
    content = message.get("content") if isinstance(message, dict) else None
    return content_text(content) if only_text_parts(content) else content


def _with_text(message, text):
    # A processor-loaded model has every turn as text parts.
    if isinstance(message.get("content"), list):
        return {**message, "content": [{"type": "text", "text": text}]}
    return {**message, "content": text}


def _tool_names(tools):
    names = [(tool.get("function") or {}).get("name") for tool in tools or ()]
    return sorted(names) if names and all(isinstance(name, str) for name in names) else None


def _split_tag(text, tag):
    """[outside, inside, outside, ...] of the tag, or None where one is not closed."""
    parts = []
    first, *rest = text.split(f"<{tag}>")
    parts.append(first)
    for piece in rest:
        inside, closed, outside = piece.partition(f"</{tag}>")
        if not closed:
            return None
        parts += [inside.strip(), outside]
    return parts


def _calls_in(text):
    """(text before the calls, calls), or None where a turn cannot be written with tool_calls."""
    parts = _split_tag(text, "tool_call")
    if parts is None or any(outside.strip() for outside in parts[2::2]):
        return None
    calls = []
    for body in parts[1::2]:
        call = _parsed(body)
        if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
            return None
        name, arguments = call["name"], call["arguments"]
        if isinstance(arguments, str):
            arguments = _parsed(arguments)
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return None
        calls.append((name, arguments))
    return parts[0].strip(), calls


def _results_in(text):
    parts = _split_tag(text, "tool_response")
    if parts is None or any(outside.strip() for outside in parts[::2]):
        return None
    return parts[1::2] or None


def _catalog_span(system):
    """(start of the opening tag, listed text, end of the closing tag); a prompt also names the empty tag pair."""
    end = -1
    while (start := system.find("<tools>", end + 1)) >= 0:
        end = system.find("</tools>", start)
        if end < 0:
            return None
        listed = system[start + len("<tools>") : end].strip()
        if listed:
            return start, listed, end + len("</tools>")
    return None


def _split_results(turns):
    split = []
    for message in turns:
        text = (
            _text(message) if isinstance(message, dict) and message.get("role") == "tool" else None
        )
        results = _results_in(text) if isinstance(text, str) else None
        split.extend(
            [message] if results is None else [_with_text(message, result) for result in results]
        )
    return split


def _as_tool_turns(turns):
    """The turns with real tool_calls and one tool turn per result, or None if one cannot be converted."""
    converted = []
    waiting = []
    made = 0
    for message in turns:
        role = message.get("role") if isinstance(message, dict) else None
        text = _text(message)
        if role not in ("system", "user", "assistant", "tool"):
            return None
        if role == "assistant" and isinstance(text, str) and not message.get("tool_calls"):
            found = _calls_in(text)
            if found is None:
                return None
            before, calls = found
            message = _with_text(message, before)
            waiting = []
            if calls:
                message["tool_calls"] = []
                for name, arguments in calls:
                    made += 1
                    # Nine alphanumerics, as Mistral requires. A JSON string keeps explicit nulls.
                    waiting.append((f"call{made:05d}", name))
                    arguments = json.dumps(arguments, ensure_ascii = False)
                    message["tool_calls"].append(
                        {
                            "id": waiting[-1][0],
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    )
            converted.append(message)
            continue
        if role == "tool" and isinstance(text, str):
            results = _results_in(text) or [text]
            # Results pair with calls by position only when there is one per call.
            paired = waiting if len(results) == len(waiting) else [None] * len(results)
            waiting = []
            for result, call in zip(results, paired):
                turn = _with_text(message, result)
                if call is not None and not turn.get("tool_call_id"):
                    turn.update(tool_call_id = call[0], name = turn.get("name") or call[1])
                converted.append(turn)
            continue
        converted.append(message)
    return converted


def _probe(turns, tools):
    """The same shape with a marker for the catalog, each call's text, name and arguments, and each result."""
    markers = []

    def mark(kind):
        markers.append(f"unsloth{kind}{len(markers)}end")
        return markers[-1]

    probe = []
    for message in turns:
        calls = message.get("tool_calls")
        if message["role"] == "tool":
            message = _with_text(message, mark("result"))
            if message.get("name"):
                message["name"] = "unslothcall"
        elif calls:
            message = _with_text(message, mark("text") if _text(message) else "")
            message["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {
                        "name": mark("name"),
                        "arguments": json.dumps({"probe": mark("call")}),
                    },
                }
                for call in calls
            ]
        else:
            message = _with_text(message, "probe")
        probe.append(message)
    if tools:
        schema = {
            "type": "object",
            "properties": {"probe": {"type": "string", "description": "probe"}},
        }
        function = {"name": mark("tool"), "description": "probe", "parameters": schema}
        tools = [{"type": "function", "function": function}]
    return probe, tools, markers


def _shape(turns, tools):
    return bool(tools), tuple(
        (
            message["role"],
            len(message.get("tool_calls") or ()),
            bool(_text(message)),
            isinstance(message.get("content"), list),
            bool(message.get("tool_call_id")),
        )
        for message in turns
    )


def _probed(tokenizer, render, turns, tools):
    """(rendered probe, markers it leaves out) for the shape of these turns; no text where the template refuses it."""
    key = (str(getattr(tokenizer, "chat_template", None)), *_shape(turns, tools))
    if key not in _SHAPES:
        probe, schemas, markers = _probe(turns, tools)
        try:
            text = render(tokenizer, probe, schemas, fallback_without_tools = False)
        except Exception:
            text = ""
        if len(_SHAPES) >= _MAX_SHAPES:
            _SHAPES.clear()
        _SHAPES[key] = text, [marker for marker in markers if marker not in text]
    return _SHAPES[key]


_ONE_CALL = (
    {"role": "user", "content": "probe"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call00001", "type": "function", "function": {}}],
    },
    {"role": "tool", "content": "probe", "tool_call_id": "call00001", "name": "probe"},
)


def _own_tags(tokenizer, render, turns):
    """Whether the template itself writes <tool_call> with JSON inside, and <tool_response>."""
    chat = _ONE_CALL
    if any(isinstance(message.get("content"), list) for message in turns):
        chat = [{**turn, "content": [{"type": "text", "text": turn["content"]}]} for turn in chat]
    text, _ = _probed(tokenizer, render, chat, None)
    return (
        re.search(r'<tool_call>\s*\{"name": "unslothname', text) is not None,
        re.search(r"<tool_response>\s*unslothresult", text) is not None,
    )


def writes_tools_as_text(turns):
    for message in turns:
        if isinstance(message, dict) and message.get("role") != "user":
            content = message.get("content")
            if isinstance(content, list):
                content = _text(message)
            if isinstance(content, str) and "<tool" in content:
                return True
    return False


def tool_text_forms(tokenizer, render, turns, tools):
    """Better forms of a row that writes its tools as text, best first; none where the row is right as it is.

    Templates that print the tools themselves would else repeat a catalog the system text already holds, wrap
    tagged results in a second tag, and teach a call format next to instructions for another."""
    from .chat_templates import _one_call_per_message, _row_tools

    if not all(isinstance(message, dict) for message in turns):
        return
    texts = [_text(message) for message in turns]
    written = [
        (message.get("role"), text) for message, text in zip(turns, texts) if isinstance(text, str)
    ]
    system = texts[0] if turns and turns[0].get("role") == "system" else None
    system = system if isinstance(system, str) else ""
    catalog = _catalog_span(system) if tools and "<tools>" in system else None
    called = any(role == "assistant" and "<tool_call>" in text for role, text in written)
    answered = any(role == "tool" and "<tool_response>" in text for role, text in written)
    if not (catalog or called or answered):
        return

    json_calls, wraps_results = _own_tags(tokenizer, render, turns)
    listed = False
    own_system = None
    if catalog:
        start, text, end = catalog
        listed = _tool_names(_row_tools(_parsed(text))) == _tool_names(tools)
        before = _BEFORE_CATALOG.search(system[:start]) if listed else None
        after = _AFTER_CATALOG.match(system, end) if before else None
        if after:
            left = (
                system[: before.start()].rstrip() + "\n\n" + system[after.end() :].lstrip()
            ).strip()
            own_system = [_with_text(turns[0], left)] if left else []
    elif tools and called and not json_calls and "<tools>" not in system:
        own_system = turns[:1]
    converted = None if own_system is None else _as_tool_turns([*own_system, *turns[1:]])
    lossy = None
    if converted is not None:
        split = _one_call_per_message(converted)
        for form in (converted,) if split is converted else (converted, split):
            text, lost = _probed(tokenizer, render, form, tools)
            if text and not lost:
                yield form, tools
                break
            if text and lossy is None and all(marker.startswith("unslothtext") for marker in lost):
                lossy = form
    if listed or (answered and wraps_results):
        as_written = _split_results(turns) if answered and wraps_results else turns
        yield as_written, None if listed else tools
    if listed and lossy is not None:
        # gpt-oss drops the reasoning before earlier calls, and refuses results after a call written as text.
        yield lossy, tools
