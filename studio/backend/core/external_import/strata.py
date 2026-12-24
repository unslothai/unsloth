# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Strata's desktop app: ``$STRATA_HOME/data/chats/<id>.json``, ``~/.strata`` on every OS. Pictures stay
in its window's own storage, so only their names come over."""

from __future__ import annotations

import json
import re
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    file_times_ms,
    folder_name,
    iso_ms,
    linear_transcript,
    project_root,
    text_part,
    tool_call,
    with_reasoning,
)

# Where a chat with no folder of its own runs.
_DEFAULT_WORKSPACE = re.compile(r"[/\\]Strata[/\\]Workspace[/\\]?$", re.IGNORECASE)


def _chats(home: Path) -> list[Path]:
    root = home / "data" / "chats"
    # A save writes "<id>.json.tmp-<pid>-<n>" first, and index.json is only a list.
    return sorted(p for p in root.glob("*.json") if p.name != "index.json")


def _session(path: Path) -> dict:
    data = json.loads(path.read_text(encoding = "utf-8"))
    session = data.get("session") if isinstance(data, dict) else None
    return session if isinstance(session, dict) else {}


def list_projects(home: Path) -> list[SourceProject]:
    try:
        folders = json.loads((home / "data" / "chat-folders.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        folders = {}
    projects: dict[str | None, SourceProject] = {}
    for path in _chats(home):
        try:
            session = _session(path)
        except (OSError, ValueError):
            session = {}  # listed anyway, so the import names the file it could not read
        if session.get("showcase"):
            continue
        chosen = folders.get(path.stem) if isinstance(folders, dict) else None
        cwd = str(chosen or session.get("workspace") or "")
        folder = None if _DEFAULT_WORKSPACE.search(cwd) else project_root(cwd)
        if folder not in projects:
            projects[folder] = SourceProject(folder, folder_name(folder) if folder else "", [])
        projects[folder].sessions.append(path)
    return list(projects.values())


def count_sessions(home: Path) -> int:
    return len(_chats(home))


def _call(call: dict, fallback_id: str) -> dict:
    part = tool_call(
        str(call.get("id") or fallback_id), {"name": call.get("name"), "input": call.get("args")}
    )
    if call.get("state") in ("done", "error", "denied"):
        result = call.get("result")
        part["result"] = clean_text(result) if isinstance(result, str) else ""
    return part


def _parts(message: dict, message_id: str) -> list[dict]:
    text = text_part(message.get("content"))
    if message["role"] == "user":
        photos = [p for p in message.get("photos") or [] if isinstance(p, dict)]
        return text + text_part("\n".join(str(p.get("name") or "") for p in photos))
    calls = [
        _call(call, f"{message_id}-{index}")
        for index, call in enumerate(message.get("tools") or [])
        if isinstance(call, dict)
    ]
    return with_reasoning(calls + text, message.get("reasoning"))


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    session = _session(path)
    turns = []
    last = 0
    for index, message in enumerate(session.get("messages") or []):
        if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
            continue
        # Lines the app wrote itself, and its built-in examples.
        if message.get("local") or message.get("example") or message.get("demo"):
            continue
        if message.get("streaming"):
            break  # still being written: the next import brings it whole
        # A question and its answer can share a time, and stored messages sort by it.
        last = max(last + 1, iso_ms(message.get("at")) or created + index)
        message_id = str(message.get("id") or index)
        turns.append((message_id, message["role"], _parts(message, message_id), last))
    transcript = linear_transcript(
        "strata",
        session_id,
        thread_id,
        turns,
        title = "" if session.get("defaultTitle") else str(session.get("title") or ""),
        default_title = "Strata chat",
        created_ms = iso_ms(session.get("createdAt")) or created,
        updated_ms = iso_ms(session.get("updatedAt")) or updated,
    )
    transcript.thread = {"archived": bool(session.get("archived"))}
    # Editing a message drops the ones after it, so a count of turns would skip what replaced them.
    transcript.by_time = True
    return transcript


SOURCE = Source(
    key = "strata",
    label = "Strata",
    home_env = ("UNSLOTH_STRATA_HOME", "STRATA_HOME"),
    default_home = ".strata",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    # Not the default split at the first dot: Strata's ids may hold dots.
    session_key = lambda path: path.stem,
)
