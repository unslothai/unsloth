# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ollama's desktop app: ``db.sqlite`` beside its settings. The CLI keeps only typed
prompts, so there is nothing to import from it. Chats land in Recents."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    linear_transcript,
    read_only_db,
    stable_id,
    table_names,
    text_part,
    tool_call,
)
from utils.device_sync_settings import sniff_image_type


def _locate() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Ollama"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "Ollama"
    return Path.home() / ".ollama"


def _chat_ids(home: Path) -> list[str]:
    db = home / "db.sqlite"
    if not db.is_file():
        return []
    with read_only_db(db) as conn:
        if not {"chats", "messages"} <= table_names(conn):
            return []
        return [row[0] for row in conn.execute("SELECT id FROM chats ORDER BY created_at, id")]


def list_projects(home: Path) -> list[SourceProject]:
    sessions = [home / "db.sqlite" / chat_id for chat_id in _chat_ids(home)]
    return [SourceProject(None, "", sessions)] if sessions else []


def count_sessions(home: Path) -> int:
    return len(_chat_ids(home))


def _seconds(value) -> int | None:
    return int(value) * 1000 if isinstance(value, (int, str)) and str(value).isdigit() else None


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    with read_only_db(path.parent) as conn:
        tables = table_names(conn)
        chat = conn.execute(
            "SELECT title, strftime('%s', created_at) AS created FROM chats WHERE id = ?",
            (session_id,),
        ).fetchone()
        if chat is None:
            raise OSError(f"chat {session_id} is gone")
        rows = conn.execute(
            "SELECT id, role, content, strftime('%s', created_at) AS created,"
            " strftime('%Y-%m-%d %H:%M:%f', created_at) AS created_utc,"
            " strftime('%s', updated_at) AS updated FROM messages WHERE chat_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        calls_by_message: dict[int, list[sqlite3.Row]] = {}
        if "tool_calls" in tables:
            for call in conn.execute(
                "SELECT t.* FROM tool_calls t JOIN messages m ON m.id = t.message_id"
                " WHERE m.chat_id = ? ORDER BY t.id",
                (session_id,),
            ):
                calls_by_message.setdefault(call["message_id"], []).append(call)
        images: dict[int, list[str]] = {}
        if "attachments" in tables:
            for attachment in conn.execute(
                "SELECT a.message_id, a.data FROM attachments a JOIN messages m ON m.id = a.message_id"
                " WHERE m.chat_id = ? ORDER BY a.id",
                (session_id,),
            ):
                data = bytes(attachment["data"] or b"")
                if mime := sniff_image_type(data):
                    images.setdefault(attachment["message_id"], []).append(
                        f"data:{mime};base64,{base64.b64encode(data).decode()}"
                    )
    created_ms = _seconds(chat["created"]) or 0
    turns = []
    open_calls: list[dict] = []
    names: Counter[str] = Counter()
    updated_ms = created_ms
    for index, row in enumerate(rows):
        stamp = _seconds(row["created"])
        updated_ms = max(updated_ms, _seconds(row["updated"]) or 0)
        if row["role"] == "tool":
            # A tool row answers the oldest call still waiting for its result.
            if open_calls:
                open_calls.pop(0)["result"] = clean_text(str(row["content"] or ""))
            continue
        # Ollama re-inserts every row when it saves a chat; only the time and role outlive that.
        name = f"{row['created_utc']} {row['role']}"
        names[name] += 1
        name = f"{name} {names[name]}"
        parts = [{"type": "image", "image": url} for url in images.get(row["id"], [])]
        parts += text_part(row["content"])
        for number, call in enumerate(calls_by_message.get(row["id"], [])):
            try:
                args = json.loads(call["function_arguments"] or "{}")
            except ValueError:
                args = {"input": call["function_arguments"]}
            part = tool_call(
                stable_id("ollama", session_id, name, str(number)),
                {"name": call["function_name"], "input": args if isinstance(args, dict) else {}},
            )
            if call["function_result"]:
                part["result"] = clean_text(str(call["function_result"]))
            else:
                open_calls.append(part)
            parts.append(part)
        turns.append((name, row["role"], parts, stamp + index if stamp else None))
    transcript = linear_transcript(
        "ollama",
        session_id,
        thread_id,
        turns,
        title = str(chat["title"] or ""),
        default_title = "Ollama chat",
        created_ms = created_ms,
        updated_ms = updated_ms,
    )
    transcript.follow_last = True
    return transcript


SOURCE = Source(
    key = "ollama",
    label = "Ollama",
    home_env = ("UNSLOTH_OLLAMA_HOME",),
    default_home = ".ollama",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
    locate = _locate,
)
