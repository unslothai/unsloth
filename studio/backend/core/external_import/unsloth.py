# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Another Unsloth install (an older one, a copy from another machine, a Docker volume):
its owner's chats and projects, merged in under fresh ids so a re-import only adds what is new."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from core import chat_originals
from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    read_only_db,
    stable_id,
    table_names,
    thread_id_for,
    title_from,
)
from storage import studio_db
from utils.paths.storage_roots import studio_db_path

_TABLES = {"chat_threads", "chat_messages", "chat_projects"}

# Mirrors RESTORABLE_SETTING_KEYS in studio-backup-import.ts.
_RESTORABLE_SETTING_KEYS = frozenset(
    {
        "temperature",
        "topP",
        "topK",
        "minP",
        "minPMode",
        "repetitionPenalty",
        "presencePenalty",
        "seed",
        "reasoningEnabled",
        "reasoningEffort",
    }
)


def resolve_db(home: Path) -> Optional[Path]:
    """``studio.db`` itself, a Studio folder holding it, or the ``.unsloth`` folder above one."""
    for candidate in (home, home / "studio.db", home / "studio" / "studio.db"):
        if candidate.is_file() and candidate.name == "studio.db":
            return candidate
    return None


def is_this_install(db: Path) -> bool:
    try:
        return db.resolve() == studio_db_path().resolve()
    except OSError:
        return False


def candidates() -> list[Path]:
    roots = [Path.home() / ".unsloth" / "studio"]
    found = []
    for root in roots:
        db = resolve_db(root)
        if db is not None and not is_this_install(db):
            found.append(db.parent)
    return found


def _db(home: Path) -> Path:
    db = resolve_db(home)
    if db is None:
        raise FileNotFoundError(f"No Unsloth chats (studio.db) found in {home}.")
    if is_this_install(db):
        raise ValueError("That is this install's own folder; pick another Unsloth folder.")
    return db


_HEX6 = re.compile(r"\A#[0-9a-fA-F]{6}\Z")


def _source_color(value: object) -> Optional[str]:
    """A stored accent is user data from another install: only a plain #rrggbb survives."""
    return value.lower() if isinstance(value, str) and _HEX6.match(value) else None


def list_projects(home: Path) -> list[SourceProject]:
    db = _db(home)
    with read_only_db(db) as conn:
        if not _TABLES <= table_names(conn):
            return []
        # Older installs may lack either column; read each only where it exists.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(chat_projects)")}
        has_color = "color" in columns
        has_mode = "memory_mode" in columns
        mode_column = "memory_mode" if has_mode else "'default' AS memory_mode"
        projects = {
            row["id"]: SourceProject(
                row["id"],
                str(row["name"] or "Project"),
                [],
                instructions = row["instructions"] or "",
                archived = bool(row["archived"]),
                color = _source_color(row["color"]) if has_color else None,
                memory_mode = row["memory_mode"]
                if row["memory_mode"] in ("project_only", "off")
                else "default",
            )
            for row in conn.execute(
                "SELECT id, name, instructions, archived"
                + (", color" if has_color else "")
                + f", {mode_column} FROM chat_projects"
            )
        }
        recents = SourceProject(None, "", [])
        for row in conn.execute("SELECT id, project_id FROM chat_threads ORDER BY created_at, id"):
            projects.get(row["project_id"], recents).sessions.append(db / row["id"])
    return [p for p in (recents, *projects.values()) if p.sessions]


def count_sessions(home: Path) -> int:
    db = resolve_db(home)
    if db is None or is_this_install(db):
        return 0
    with read_only_db(db) as conn:
        if not _TABLES <= table_names(conn):
            return 0
        return conn.execute("SELECT COUNT(*) FROM chat_threads").fetchone()[0]


def _mapped(message_id: Optional[str]) -> Optional[str]:
    return stable_id("unsloth", message_id, length = 16) if message_id else None


def _restorable_settings(settings: object) -> Optional[dict]:
    if not isinstance(settings, dict):
        return None
    from routes.chat_history import ChatThreadSettings

    restored = {}
    for key, value in settings.items():
        if key not in _RESTORABLE_SETTING_KEYS:
            continue
        try:
            validated = ChatThreadSettings.model_validate({key: value})
        except ValidationError:
            continue
        restored[key] = validated.model_dump(exclude_unset = True)[key]
    return restored or None


def _thread_fields(thread: dict) -> dict:
    fork = thread["forkedFromThreadId"]
    return {
        **{k: thread[k] for k in ("modelType", "modelId", "modelGgufVariant", "archived")},
        "pairId": stable_id("unsloth-pair", thread["pairId"]) if thread["pairId"] else None,
        "forkedFromThreadId": thread_id_for(SOURCE, fork) if fork else None,
        "forkedFromMessageId": _mapped(thread["forkedFromMessageId"]) if fork else None,
        "forkBoundaryMessageId": _mapped(thread["forkBoundaryMessageId"]),
        "forkTitleBase": thread["forkTitleBase"],
        "settings": _restorable_settings(thread["settings"]),
    }


def _copy_originals(db: Path, messages: list[dict]) -> None:
    """Uploaded documents live beside the database by hash; re-saving checks the bytes still match."""
    source = db.parent / "chat-originals"
    for message in messages:
        for attachment in message.get("attachments") or []:
            sha256 = chat_originals.attachment_sha256(attachment)
            if not sha256 or chat_originals.path_for(attachment) is not None:
                continue
            try:
                with (source / sha256).open("rb") as handle:
                    chat_originals.save(
                        iter(lambda: handle.read(1 << 20), b""), chat_originals.TOOL_ONLY_MAX_BYTES
                    )
            except (OSError, chat_originals.TooLarge):
                continue


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    db = path.parent
    with read_only_db(db) as conn:
        row = conn.execute("SELECT * FROM chat_threads WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise OSError(f"chat {session_id} is gone")
        thread = studio_db._chat_thread_from_row(row)
        rows = conn.execute(
            "SELECT * FROM chat_messages WHERE thread_id = ? ORDER BY created_at, id", (session_id,)
        ).fetchall()
    messages = []
    for row in rows:
        # A copy belongs to no run of this install, like a fork or a restored backup.
        data = dict(row)
        data["content_json"], data["metadata_json"] = studio_db._detach_research_message_json(
            data["content_json"], data["metadata_json"]
        )
        message = studio_db._chat_message_from_row(data)
        messages.append(
            {
                **message,
                "id": _mapped(message["id"]),
                "threadId": thread_id,
                "parentId": _mapped(message.get("parentId")),
            }
        )
    _copy_originals(db, messages)
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = title_from(thread["title"] or "", "Unsloth chat"),
        created_at_ms = int(thread["createdAt"]),
        updated_at_ms = max(
            int(thread["updatedAt"] or 0), messages[-1]["createdAt"] if messages else 0
        ),
        messages = messages,
        thread = _thread_fields(thread),
        by_time = True,
    )


SOURCE = Source(
    key = "unsloth",
    label = "Unsloth",
    home_env = ("UNSLOTH_IMPORT_STUDIO_HOME",),
    default_home = ".unsloth/studio",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
    prefix_projects = False,
)
