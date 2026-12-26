# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pi coding agent: ``$PI_CODING_AGENT_DIR/sessions/**/<ts>_<id>.jsonl``.
Files keep abandoned branches; the active one runs from the last entry up its parentId chain."""

from __future__ import annotations

import os
from itertools import islice
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    fenced,
    file_stamp,
    file_times_ms,
    folder_projects,
    iso_ms,
    linear_transcript,
    read_jsonl,
    stable_id,
    text_part,
    tool_call,
)

# Ledger revision: the untagged reader skipped bashExecution messages.
_REVISION = "shell"


def _roots(home: Path) -> list[Path]:
    flat = (os.environ.get("PI_CODING_AGENT_SESSION_DIR") or "").strip()
    roots = [home / "sessions"] + ([Path(flat).expanduser()] if flat else [])
    return [root for root in roots if root.is_dir()]


def _sessions(home: Path) -> list[tuple[Path, str]]:
    found = {}
    for root in _roots(home):
        for path in sorted(root.rglob("*.jsonl")):
            try:
                header = next(islice(read_jsonl(path), 1), {})
            except OSError:
                continue
            if header.get("type") == "session":
                found.setdefault(path.resolve(), (path, str(header.get("cwd") or "")))
    return list(found.values())


def list_projects(home: Path) -> list[SourceProject]:
    return folder_projects(_sessions(home))


def count_sessions(home: Path) -> int:
    return len(_sessions(home))


def _active_branch(entries: list[dict]) -> list[dict]:
    """v2+ entries form a tree: walk from the last one up; v1 files (no ids) are already one list."""
    if not any("id" in entry for entry in entries):
        return entries
    by_id = {entry["id"]: entry for entry in entries if entry.get("id")}
    branch, seen = [], set()
    entry = entries[-1] if entries else None
    while entry is not None and entry.get("id") not in seen:
        seen.add(entry.get("id"))
        branch.append(entry)
        entry = by_id.get(entry.get("parentId"))
    return branch[::-1]


def _forks(entries: list[dict], branch: list[dict]) -> list[int]:
    """Indexes of the branch's entries that have a sibling: /tree appends a new branch in place.
    The deepest names the revision; the ledger re-bases at the shallowest, since turns past it may
    never have been imported."""
    children: dict = {}
    for entry in entries:
        if entry.get("id"):
            parent = entry.get("parentId")
            children[parent] = children.get(parent, 0) + 1
    return [i for i, entry in enumerate(branch) if children.get(entry.get("parentId"), 0) > 1]


def _image(block: dict) -> dict | None:
    mime = str(block.get("mimeType") or "")
    if block.get("type") == "image" and block.get("data") and mime.startswith("image/"):
        return {"data": str(block["data"]), "mimeType": mime}
    return None


def _parts(message: dict) -> list[dict]:
    content = message.get("content")
    if isinstance(content, str):
        return text_part(content)
    images: list[dict] = []
    parts: list[dict] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts += text_part(block.get("text"))
        elif image := _image(block):
            images.append(
                {"type": "image", "image": f"data:{image['mimeType']};base64,{image['data']}"}
            )
        elif kind == "toolCall":
            args = block.get("arguments")
            parts.append(
                tool_call(
                    str(block.get("id") or (len(images) + len(parts))),
                    {"name": block.get("name"), "input": args if isinstance(args, dict) else {}},
                )
            )
    return images + parts


def _result(message: dict) -> str | dict:
    blocks = [b for b in message.get("content") or [] if isinstance(b, dict)]
    text = clean_text(
        "\n\n".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
    )
    images = [image for b in blocks if (image := _image(b))]
    return {"text": text, "images": images} if images else text


def _bash_parts(message: dict) -> list[dict]:
    text = f"Ran `{message.get('command') or ''}`\n"
    output = message.get("output")
    text += fenced(str(output)) if output else "(no output)"
    if message.get("cancelled"):
        text += "\n\n(command cancelled)"
    elif message.get("exitCode") not in (None, 0):
        text += f"\n\nCommand exited with code {message['exitCode']}"
    if message.get("truncated"):
        if message.get("fullOutputPath"):
            note = f"Output truncated. Full output: {message['fullOutputPath']}"
        elif message.get("fullOutputError"):
            note = f"Output truncated. Could not save the full output: {message['fullOutputError']}"
        else:
            note = "Output truncated"
        text += f"\n\n[{note}]"
    return text_part(text)


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    entries = [record for record in read_jsonl(path) if record.get("type") != "session"]
    name = ""
    for entry in entries:
        if entry.get("type") == "session_info" and "name" in entry:
            name = str(entry.get("name") or "")  # an empty name clears it
    turns = []
    calls: dict[str, dict] = {}
    reread: set[str] = set()
    shells = 0
    branch = _active_branch(entries)
    forks = _forks(entries, branch)
    inherited = 0
    for index, entry in enumerate(branch):
        if forks and index == forks[0]:
            inherited = sum(1 for turn in turns if turn[2])
        message = entry.get("message")
        if entry.get("type") != "message" or not isinstance(message, dict):
            continue
        role = message.get("role")
        stamp = (
            message.get("timestamp")
            if isinstance(message.get("timestamp"), int)
            else iso_ms(entry.get("timestamp"))
        )
        if role == "toolResult":
            call = calls.get(str(message.get("toolCallId")))
            if call is not None:
                call["result"] = _result(message)
            continue
        if role == "bashExecution":
            # v1 entries have no ids: keep the positional ids the old reader gave the other turns.
            message_id = str(entry.get("id") or f"bash{index}")
            turns.append((message_id, "user", _bash_parts(message), stamp))
            reread.add(stable_id("pi", session_id, message_id, length = 16))
            shells += 1
            continue
        if role not in ("user", "assistant"):
            continue
        parts = _parts(message)
        calls.update((p["toolCallId"], p) for p in parts if p["type"] == "tool-call")
        turns.append((str(entry.get("id") or len(turns) - shells), role, parts, stamp))
    transcript = linear_transcript(
        "pi",
        session_id,
        thread_id,
        turns,
        title = name,
        default_title = "Pi session",
        created_ms = created,
        updated_ms = updated,
    )
    if forks:
        transcript.revision = str(branch[forks[-1]]["id"])
        transcript.inherited = inherited
    transcript.revision += f":{_REVISION}"
    transcript.reread = frozenset(reread)
    return transcript


SOURCE = Source(
    key = "pi",
    label = "Pi",
    home_env = ("PI_CODING_AGENT_DIR",),
    default_home = ".pi/agent",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    stamp = file_stamp,
    session_key = lambda path: path.stem.rsplit("_", 1)[-1],
)
