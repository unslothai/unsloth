# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claude Code: ``~/.claude/projects/<encoded-path>/<session>.jsonl``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    display_name,
    file_times_ms,
    first_user_text,
    iso_ms,
    read_jsonl,
    stable_id,
    title_from,
    tool_call,
)

# Not anchored: Claude Code pads these tags with whitespace.
_COMMAND = re.compile(r"<command-(?:name|message|args)>")
_TYPED_COMMAND = re.compile(r"<command-(name|args)>(.*?)</command-\1>", re.DOTALL)
_LOCAL_STDOUT = re.compile(r"</?local-command-stdout>")
# Ledger revision: "" counted turns before typed commands and pasted images were imported.
_REVISION = "commands"


def list_projects(home: Path) -> list[SourceProject]:
    root = home / "projects"
    if not root.is_dir():
        return []
    projects = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        sessions = sorted(p for p in entry.iterdir() if p.is_file() and p.suffix == ".jsonl")
        if sessions:
            projects.append(SourceProject(entry.name, display_name(entry.name), sessions))
    return projects


def _user_text(text: str, expanded: bool) -> str:
    # Only commands that expanded into a prompt are the user's; command output can trail a prompt.
    if _COMMAND.search(text):
        if not expanded:
            return ""
        return clean_text(" ".join(value.strip() for _, value in _TYPED_COMMAND.findall(text)))
    return clean_text(_LOCAL_STDOUT.split(text)[0])


def _image(block: dict) -> dict | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    media = str(source.get("media_type") or "")
    if source.get("type") == "base64" and media.startswith("image/") and source.get("data"):
        return {"data": str(source["data"]), "mimeType": media}
    return None


def _result(content: Any) -> str | dict:
    if not isinstance(content, list):
        return clean_text(content) if isinstance(content, str) else ""
    blocks = [block for block in content if isinstance(block, dict)]
    text = clean_text(
        "\n\n".join(block.get("text") or "" for block in blocks if block.get("type") == "text")
    )
    images = [
        image for block in blocks if block.get("type") == "image" and (image := _image(block))
    ]
    return {"text": text, "images": images} if images else text


def _parts(
    record: dict, message_id: str, expanded: bool
) -> tuple[list[dict], dict[str, str | dict], bool]:
    """Parts, ``{tool_use_id: result}`` this record answers, and whether revision "" kept it. Thinking is dropped."""
    content = record.get("message", {}).get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [], {}, False
    user = record.get("type") == "user"
    parts, results, legacy = [], {}, False
    for position, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            raw = block.get("text") or ""
            text = _user_text(raw, expanded) if user else clean_text(raw)
            if text:
                parts.append({"type": "text", "text": text})
                legacy = legacy or not (user and _COMMAND.search(raw))
        elif kind == "image" and user and (image := _image(block)):
            parts.append(
                {"type": "image", "image": f"data:{image['mimeType']};base64,{image['data']}"}
            )
        elif kind == "tool_use" and not user:
            legacy = True
            parts.append(tool_call(str(block.get("id") or f"{message_id}-{position}"), block))
        elif kind == "tool_result" and user and block.get("tool_use_id"):
            # empty output still marks a finished call; Studio replays "" differently from none
            results[str(block["tool_use_id"])] = _result(block.get("content"))
    return parts, results, legacy


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    file_created, file_updated = file_times_ms(path)
    # file order preserves the append-only import ledger
    # attachments and system lines link ancestry; compact_boundary inherits prior if logicalParentUuid is absent or forward.
    records: list[tuple[dict[str, Any], int | None, int | None]] = []
    parents: list[int | None] = []
    latest: dict[str, int] = {}
    # attachment runs can be written child first; those wait for their parent's line.
    waiting: dict[str, list[int]] = {}
    previous_node = None
    expanded = set()
    for line in read_jsonl(path):
        parent_uuid = str(line.get("parentUuid") or "")
        parent_node = latest.get(parent_uuid)
        node = None
        if line.get("uuid"):
            compacted = line.get("subtype") == "compact_boundary" and not line.get("parentUuid")
            if compacted:
                logical = str(line.get("logicalParentUuid") or "")
                parent_node = latest[logical] if logical in latest else previous_node
            node = len(parents)
            parents.append(parent_node)
            latest[str(line["uuid"])] = node
            for child in waiting.pop(str(line["uuid"]), ()):
                parents[child] = node
            if parent_node is None and parent_uuid:
                waiting.setdefault(parent_uuid, []).append(node)
            previous_node = node
        if line.get("isMeta") and line.get("type") == "user":
            expanded.add(line.get("parentUuid"))
        if (
            line.get("type") in ("user", "assistant")
            and isinstance(line.get("message"), dict)
            and not line.get("isSidechain")
            and not line.get("isMeta")
        ):
            records.append((line, node, parent_node))
    imported: dict[int, str] = {}
    # parallel tool results hang off their own call; continue from the reply's last block, not a fork.
    tail_of: dict[int, int] = {}
    active_reply = None
    active_blocks: list[int] = []
    open_calls: dict[str, dict] = {}
    messages: list[dict] = []
    legacy_ends = [0]
    for index, (record, node, parent_node) in enumerate(records):
        if node is not None:
            parent_node = parents[node]
        uuid = str(record.get("uuid") or "")
        reply = record.get("message", {}).get("id") if record["type"] == "assistant" else None
        continues_reply = record["type"] == "assistant" and reply and reply == active_reply
        if continues_reply and active_blocks:
            ancestor, seen = parent_node, set()
            while ancestor is not None and ancestor not in imported and ancestor not in seen:
                seen.add(ancestor)
                ancestor = parents[ancestor]
            continues_reply = ancestor == active_blocks[-1]
        if not continues_reply:
            if active_blocks:
                tail_of.update((block, active_blocks[-1]) for block in active_blocks)
            active_reply = reply
            active_blocks = []
        message_id = stable_id("claude", session_id, uuid or f"index:{index}", length = 16)
        parts, results, legacy = _parts(record, message_id, uuid in expanded)
        for call_id, result in results.items():
            if call_id in open_calls:
                open_calls.pop(call_id)["result"] = result
        if not parts:
            continue
        open_calls.update((p["toolCallId"], p) for p in parts if p["type"] == "tool-call")
        # use the nearest imported ancestor so rewinds stay on their original branch.
        parent, seen = parent_node, set()
        while parent is not None and parent not in imported and parent not in seen:
            seen.add(parent)
            parent = parents[parent]
        parent = tail_of.get(parent, parent)
        timestamp = iso_ms(record.get("timestamp"))
        messages.append(
            {
                "id": message_id,
                "threadId": thread_id,
                "parentId": imported.get(parent) if parent is not None else None,
                "role": record["type"],
                "content": parts,
                "createdAt": timestamp if timestamp is not None else file_created + index,
                "metadata": {"importedFrom": "claude", "claudeSessionId": session_id},
            }
        )
        if legacy:
            legacy_ends.append(len(messages))
        if node is not None:
            imported[node] = message_id
            if reply:
                active_blocks.append(node)
    if active_blocks:
        tail_of.update((block, active_blocks[-1]) for block in active_blocks)
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = title_from(first_user_text(messages), "Claude session"),
        created_at_ms = messages[0]["createdAt"] if messages else file_created,
        updated_at_ms = max(messages[-1]["createdAt"] if messages else 0, file_updated),
        messages = messages,
        revision = _REVISION,
        earlier = {"": legacy_ends},
    )


SOURCE = Source(
    key = "claude",
    label = "Claude",
    home_env = "UNSLOTH_CLAUDE_HOME",
    default_home = ".claude",
    list_projects = list_projects,
    read_transcript = read_transcript,
)
