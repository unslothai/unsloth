# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Helpers over stored chat message content; no heavy imports."""

from __future__ import annotations

from typing import Any

# A long paste arrives as a text attachment in this tag, with no `content` text
_PASTED_TEXT_OPEN = "<pasted_text name="
_PASTED_TEXT_CLOSE = "</pasted_text>"


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for item in content:
            if isinstance(item, str):
                if item:
                    parts.append(item)
            elif isinstance(item, dict):
                part_type = item.get("type")
                if part_type is not None and part_type != "text":
                    continue
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def verified_inline_pastes(message: dict, pastes: list[str]) -> list[str]:
    if not pastes or message.get("role") != "user":
        return []
    body = content_to_text(message.get("content"))
    return [text for text in dict.fromkeys(pastes) if text and text in body]


def named_turn(turn: dict, source: Any) -> dict:
    if isinstance(source, dict) and source.get("name"):
        turn["name"] = source["name"]
    return turn


def pasted_text_body(text: str) -> str:
    if not text.startswith(_PASTED_TEXT_OPEN):
        return ""
    body_start = text.find("\n")
    if body_start == -1:
        return ""
    body_end = len(text)
    closing = "\n" + _PASTED_TEXT_CLOSE
    if text.endswith(closing):
        body_end = max(len(text) - len(closing), body_start + 1)
    return text[body_start + 1 : body_end]


def message_text_with_pastes(message: Any) -> str:
    if not isinstance(message, dict):
        return ""
    parts = [content_to_text(message.get("content"))]
    attachments = message.get("attachments")
    if isinstance(attachments, (list, tuple)):
        for attachment in attachments:
            if not isinstance(attachment, dict):
                continue
            body = pasted_text_body(content_to_text(attachment.get("content")))
            if body:
                parts.append(body)
    return "\n\n".join(part for part in parts if part)


def with_attachments(message: dict) -> Any:
    """Mirrors the parts Chat sends (`collectTextParts`, `collectImageParts`)."""
    content = message.get("content")
    attachments = message.get("attachments")
    if not isinstance(attachments, list) or str(message.get("role") or "") == "assistant":
        return content
    attached = [
        part
        for attachment in attachments
        if isinstance(attachment, dict)
        and attachment.get("mcpToolOnly") is not True
        and isinstance(attachment.get("content"), list)
        for part in attachment["content"]
        if isinstance(part, dict) and part.get("type") in ("text", "image")
    ]
    if not attached:
        return content
    if isinstance(content, list):
        return [*content, *attached]
    if isinstance(content, str) and content:
        return [{"type": "text", "text": content}, *attached]
    return attached


def is_injected(message: dict, prefixes: tuple[str, ...] = ("rag_auto_", "conv_recall_")) -> bool:
    """Automatic search or recall: archiving retrieved passages would self-feed the index."""
    ids = [message.get("tool_call_id")]
    ids += [(call or {}).get("id") for call in message.get("tool_calls") or ()]
    return any(str(value or "").startswith(prefixes) for value in ids)
