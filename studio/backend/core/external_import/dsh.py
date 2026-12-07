# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek Harness: ``$DSH_HOME/sessions/<project>/<session>/session[.vN].jsonl[.zstd]``, an event log
The highest ``vN`` is current; subagent and side sessions are skipped."""

from __future__ import annotations

import json
import re
from itertools import islice
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    file_times_ms,
    folder_projects,
    linear_transcript,
    read_jsonl,
    text_part,
    tool_call,
)

_LOG = re.compile(r"^session(?:\.v(\d+))?\.jsonl(?:\.zstd)?$")


def _log(session_dir: Path) -> Path | None:
    """The newest format's log: a migration writes ``session.vN`` beside the old file."""
    logs = [(int(m.group(1) or 0), p) for p in session_dir.iterdir() if (m := _LOG.match(p.name))]
    return (
        max(logs, key = lambda item: (item[0], item[1].name.endswith(".jsonl")))[1] if logs else None
    )


def _header(path: Path) -> dict:
    try:
        first = next(islice(read_jsonl(path), 1), {})
    except (OSError, ImportError):
        return {}
    return first if first.get("type") == "session" else {}


def _sessions(home: Path) -> list[tuple[Path, dict]]:
    root = home / "sessions"
    if not root.is_dir():
        return []
    found = []
    for project in sorted(root.iterdir()):
        if not project.is_dir():
            continue
        for session_dir in sorted(project.iterdir()):
            log = _log(session_dir) if session_dir.is_dir() else None
            header = _header(log) if log else {}
            # Subagent and side sessions repeat work their parent shows.
            if (
                not header
                or header.get("origin") in ("subagent", "side")
                or header.get("delegationDepth")
            ):
                continue
            found.append((log, header))
    return found


def list_projects(home: Path) -> list[SourceProject]:
    return folder_projects(
        [(path, str(header.get("cwd") or "")) for path, header in _sessions(home)]
    )


def count_sessions(home: Path) -> int:
    return len(_sessions(home))


def _content(blocks, role: str) -> list[dict]:
    parts: list[dict] = []
    for block in blocks if isinstance(blocks, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            parts += text_part(block.get("text"))
        elif block.get("type") == "tool-call" and role == "assistant":
            raw = block.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = {"input": raw}
            parts.append(
                tool_call(
                    str(block.get("id") or len(parts)),
                    {"name": block.get("name"), "input": args if isinstance(args, dict) else {}},
                )
            )
    return parts


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    turns = []
    calls: dict[str, dict] = {}
    title = ""
    header: dict = {}
    for record in read_jsonl(path):
        kind, data = record.get("type"), record.get("data")
        if kind == "session":
            header = record
            continue
        if not isinstance(data, dict):
            continue
        if kind == "session/title":
            title = str(data.get("title") or "")
        elif kind == "user/message":
            source = data.get("source") if isinstance(data.get("source"), dict) else {}
            # Other sources are injected context (file notices, AGENTS.md, skills, compaction stand-ins).
            if source.get("kind") == "user":
                turns.append(
                    (
                        str(data.get("id") or record.get("seq")),
                        "user",
                        _content(data.get("content"), "user"),
                        record.get("time"),
                    )
                )
        elif kind == "assistant/message" and isinstance(data.get("message"), dict):
            message = data["message"]
            parts = _content(message.get("content"), "assistant")
            calls.update((p["toolCallId"], p) for p in parts if p["type"] == "tool-call")
            turns.append(
                (
                    str(message.get("id") or record.get("seq")),
                    "assistant",
                    parts,
                    record.get("time"),
                )
            )
        elif kind == "tool/result" and isinstance(data.get("message"), dict):
            message = data["message"]
            call = calls.get(str(message.get("toolCallId")))
            if call is not None:
                call["result"] = clean_text(
                    "\n\n".join(
                        str(b.get("text") or "")
                        for b in message.get("content") or []
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                )
    started = header.get("createdAt")
    return linear_transcript(
        "dsh",
        session_id,
        thread_id,
        turns,
        title = title,
        default_title = "DeepSeek Harness session",
        created_ms = started if isinstance(started, int) else created,
        updated_ms = updated,
    )


SOURCE = Source(
    key = "dsh",
    label = "DeepSeek Harness",
    home_env = ("DSH_HOME",),
    default_home = ".dsh",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    # The session folder, not the log: a format migration renames the log.
    session_key = lambda path: path.parent.name,
)
