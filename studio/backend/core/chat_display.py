# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The display view of a conversation the server writes (the claw's).

A tab only shows such a conversation: it never saves it back or replays it to a model, so long tool
results can travel as their start and load in full when a card is opened. The stored rows are never
changed. Regular chats are not served this way: their tabs replay tool results to the model.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any, Optional

# Part of every display digest: a change to the preview rules below must change it, so a reader
# never keeps a preview cut by the old rules.
DIGEST_TAG = "display-1"
# A result whose JSON is longer than this is sent as a preview.
RESULT_LIMIT_CHARS = 2_000
# How much of a long text the preview keeps.
PREVIEW_CHARS = 500
# Nested values (a file list, a session id) up to this size stay in the preview whole.
KEEP_NESTED_CHARS = 2_000
# Where Studio appends a result's images to its text; the preview stops before them.
_IMAGE_MARKERS = ("\n__MCP_IMAGES__:", "\n__IMAGES__:")
# Keys whose values a card shows beside the text, outside the collapsed card.
_MEDIA_KEYS = frozenset(("images", "webImages", "ui"))


def _json_len(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii = False))


def _text_preview(text: str) -> str:
    for marker in _IMAGE_MARKERS:
        at = text.find(marker)
        if at != -1:
            text = text[:at]
    return text[:PREVIEW_CHARS]


def _preview(result: Any) -> tuple[Any, bool]:
    """The start of a long result, in its own shape, and whether media were left out."""
    if isinstance(result, str):
        media = any(marker in result for marker in _IMAGE_MARKERS)
        return _text_preview(result), media
    if isinstance(result, dict):
        out: dict = {}
        media = False
        for key, value in result.items():
            if isinstance(value, str):
                out[key] = _text_preview(value)
            elif _json_len(value) <= KEEP_NESTED_CHARS:
                out[key] = value
            else:
                media = media or key in _MEDIA_KEYS
        return out, media
    if isinstance(result, list):
        out_list, used = [], 0
        for item in result:
            used += _json_len(item)
            if used > KEEP_NESTED_CHARS:
                break
            out_list.append(item)
        return out_list, False
    return result, False


def trimmed_part(part: Any) -> Any:
    """A tool-call part with a long result cut to its preview, marked with the full result's size
    in bytes (of its text, or of its JSON when it is not text)."""
    if not isinstance(part, dict) or part.get("type") != "tool-call" or "result" not in part:
        return part
    result = part["result"]
    if isinstance(result, str):
        if len(result) <= RESULT_LIMIT_CHARS:
            return part
        size = len(result.encode("utf-8"))
    else:
        encoded = json.dumps(result, ensure_ascii = False)
        if len(encoded) <= RESULT_LIMIT_CHARS:
            return part
        size = len(encoded.encode("utf-8"))
    preview, media = _preview(result)
    marker: dict = {"size": size}
    if media:
        marker["media"] = True
    return {**part, "result": preview, "resultTrimmed": marker}


def trimmed_message(message: dict) -> dict:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    parts = [trimmed_part(part) for part in content]
    if all(new is old for new, old in zip(parts, content)):
        return message
    return {**message, "content": parts}


def tool_result(message: dict, tool_call_id: str) -> Optional[tuple[Any]]:
    """The stored result of one tool call, as a 1-tuple (a result may be None), or None."""
    for part in message.get("content") or []:
        if (
            isinstance(part, dict)
            and part.get("type") == "tool-call"
            and part.get("toolCallId") == tool_call_id
            and "result" in part
        ):
            return (part["result"],)
    return None


class DisplayRows:
    """Display-view messages as sent, by message id and digest, so a conversation opened again
    is served without reading and trimming its stored rows. A digest names one revision of a
    message, so a kept entry is never out of date; the least recently used go past the limit."""

    def __init__(self, max_bytes: int) -> None:
        self._max = max_bytes
        self._rows: OrderedDict[str, tuple[str, bytes]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, message_id: str, digest: str) -> Optional[bytes]:
        with self._lock:
            entry = self._rows.get(message_id)
            if entry is None or entry[0] != digest:
                return None
            self._rows.move_to_end(message_id)
            return entry[1]

    def put(self, message_id: str, digest: str, encoded: bytes) -> None:
        if len(encoded) > self._max // 8:
            return
        with self._lock:
            old = self._rows.pop(message_id, None)
            if old is not None:
                self._bytes -= len(old[1])
            self._rows[message_id] = (digest, encoded)
            self._bytes += len(encoded)
            while self._bytes > self._max:
                _, (_, dropped) = self._rows.popitem(last = False)
                self._bytes -= len(dropped)


# A long claw conversation's display view is about 1 MB.
DISPLAY_ROWS = DisplayRows(32 * 1024 * 1024)
