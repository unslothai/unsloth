# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hermes Agent: ``state.db`` in its home and in each ``profiles/<name>``. Context compression ends a
session and continues it in a child, so one chat is a root plus its chain of continuations; subagent
runs are children too and are skipped."""

from __future__ import annotations

import base64
import json
import os
import re
import stat
import sqlite3
import sys
from pathlib import Path
from typing import Optional

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    folder_name,
    linear_transcript,
    project_root,
    read_only_db,
    stable_id,
    table_names,
    tool_call,
)
from utils.device_sync_settings import MAX_BACKGROUND_IMAGE_BYTES, sniff_image_type

_CONTENT_JSON_PREFIX = "\x00json:"
_RESET_END_REASONS = (
    "session_reset",
    "session_switch",
    "idle",
    "daily",
    "suspended",
    "resume_pending_expired",
)
_MARKERS = ("_branched_from", "_delegate_from", "_reset_from")
# Recalled memory Hermes injects into a user turn and strips again on load.
_MEMORY_CONTEXT = re.compile(
    r"<\s*memory-context\s*>[\s\S]*?</\s*memory-context\s*>"
    r"|\[System note:\s*The following is recalled memory context,\s*NOT new user input\.[^\]]*\]\s*"
    r"|</?\s*memory-context\s*>",
    re.IGNORECASE,
)
# Hermes stores a natively sent image only as this note plus a "[screenshot]" line.
_ATTACHED = re.compile(r"^\[Image attached at: (.+)\]$", re.MULTILINE)
_SCREENSHOT = re.compile(r"\n\[screenshot\]\s*$")


def _locate() -> Path:
    if sys.platform == "win32":
        local = (os.environ.get("LOCALAPPDATA") or "").strip()
        return (Path(local) if local else Path.home() / "AppData" / "Local") / "hermes"
    return Path.home() / ".hermes"


def _databases(home: Path) -> list[Path]:
    dbs = [home / "state.db"]
    profiles = home / "profiles"
    if profiles.is_dir():
        dbs += sorted(
            p / "state.db" for p in profiles.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
    return [db for db in dbs if db.is_file()]


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _markers(row: dict) -> dict:
    try:
        config = json.loads(row.get("model_config") or "")
    except (TypeError, ValueError):
        return {}
    return {k: config.get(k) for k in _MARKERS if config.get(k)} if isinstance(config, dict) else {}


def _session_table(conn: sqlite3.Connection) -> dict[str, dict]:
    if not {"sessions", "messages"} <= table_names(conn):
        return {}
    wanted = (
        "id",
        "source",
        "parent_session_id",
        "started_at",
        "ended_at",
        "end_reason",
        "session_key",
        "model_config",
        "cwd",
        "title",
        "hidden",
        "last_activity_at",
    )
    have = _columns(conn, "sessions")
    select = ", ".join(c if c in have else f"NULL AS {c}" for c in wanted)
    return {str(row["id"]): dict(row) for row in conn.execute(f"SELECT {select} FROM sessions")}


def _is_continuation(child: dict, parent: Optional[dict]) -> bool:
    """A compression continuation: the parent ended ``compression`` and no fork marker names it."""
    return (
        parent is not None
        and parent["end_reason"] == "compression"
        and parent["id"] not in _markers(child).values()
        and child["source"] != "tool"
    )


def _listed(row: dict, table: dict[str, dict]) -> bool:
    """Roots plus /branch and reset children, as Hermes lists them; never subagent runs."""
    markers = _markers(row)
    if markers.get("_delegate_from") or row["source"] == "tool" or row["hidden"]:
        return False
    parent = table.get(str(row["parent_session_id"] or ""))
    if not row["parent_session_id"]:
        return True
    if _is_continuation(row, parent):
        return False
    if markers.get("_branched_from") or markers.get("_reset_from"):
        return True
    if parent is None:
        return False
    branched = parent["end_reason"] == "branched" and (row["started_at"] or 0) >= (
        parent["ended_at"] or 0
    )
    reset = (
        parent["end_reason"] in _RESET_END_REASONS
        and bool(row["session_key"])
        and row["session_key"] == parent["session_key"]
    )
    return branched or reset


def _lineage(session_id: str, table: dict[str, dict]) -> list[str]:
    """The session and its continuations, oldest first; the newest child wins at a fork."""
    children: dict[str, list[dict]] = {}
    for row in table.values():
        if row["parent_session_id"]:
            children.setdefault(str(row["parent_session_id"]), []).append(row)
    chain = [session_id]
    while len(chain) < 100:
        parent = table[chain[-1]]
        nexts = [
            c
            for c in children.get(chain[-1], [])
            if _is_continuation(c, parent) and c["id"] not in chain
        ]
        if not nexts:
            break
        chain.append(max(nexts, key = lambda c: (c["started_at"] or 0, str(c["id"])))["id"])
    return chain


def _visible(conn: sqlite3.Connection) -> str:
    have = _columns(conn, "messages")
    clauses = []
    if {"active", "compacted"} <= have:
        clauses.append("(active = 1 OR compacted = 1)")
    if "_compressed_summary" in have:
        clauses.append("_compressed_summary = 0")
    return "".join(f" AND {c}" for c in clauses)


def _chats(conn: sqlite3.Connection) -> list[tuple[dict, list[str]]]:
    table = _session_table(conn)
    if not table:
        return []
    spoken = {
        str(row[0])
        for row in conn.execute(
            "SELECT DISTINCT session_id FROM messages WHERE role IN ('user', 'assistant')"
            + _visible(conn)
        )
    }
    chats = []
    for row in table.values():
        if _listed(row, table):
            chain = _lineage(str(row["id"]), table)
            if spoken.intersection(chain):
                chats.append((row, chain))
    return chats


def _sessions(home: Path) -> dict[str, tuple[Path, dict]]:
    found: dict[str, tuple[Path, dict]] = {}
    for db in _databases(home):
        try:
            with read_only_db(db) as conn:
                for row, _chain in _chats(conn):
                    found.setdefault(str(row["id"]), (db, row))
        except (sqlite3.Error, OSError):
            continue
    return found


def list_projects(home: Path) -> list[SourceProject]:
    projects: dict[Optional[str], SourceProject] = {}
    for session_id, (db, row) in sorted(_sessions(home).items()):
        folder = project_root(str(row["cwd"] or ""))
        if folder not in projects:
            projects[folder] = SourceProject(folder, folder_name(folder) if folder else "", [])
        projects[folder].sessions.append(db / session_id)
    return list(projects.values())


def count_sessions(home: Path) -> int:
    return len(_sessions(home))


def _decode(content):
    if isinstance(content, str) and content.startswith(_CONTENT_JSON_PREFIX):
        try:
            return json.loads(content[len(_CONTENT_JSON_PREFIX) :])
        except ValueError:
            return content
    return content


def _text(content) -> str:
    content = _decode(content)
    if isinstance(content, str):
        return content
    texts = []
    for part in content if isinstance(content, list) else []:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
    return "\n\n".join(texts)


def _read_image(path: str) -> Optional[bytes]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        with os.fdopen(fd, "rb") as f:
            data = f.read(MAX_BACKGROUND_IMAGE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= MAX_BACKGROUND_IMAGE_BYTES else None


def _attached(text: str) -> tuple[list[dict], str]:
    images = []
    for note in reversed(list(_ATTACHED.finditer(text))):
        data = _read_image(note[1])
        if data and (mime := sniff_image_type(data)):
            image = f"data:{mime};base64,{base64.b64encode(data).decode()}"
            images.insert(0, {"type": "image", "image": image})
            text = text[: note.start()] + text[note.end() :]
    for _ in images:
        text = _SCREENSHOT.sub("", text)
    return images, text


def _parts(role: str, content) -> tuple[list[dict], list[dict]]:
    content = _decode(content)
    parts = []
    for part in content if isinstance(content, list) else []:
        image = part.get("image_url") if isinstance(part, dict) else None
        url = image.get("url") if isinstance(image, dict) else image
        if role == "user" and isinstance(url, str) and url.startswith("data:image/"):
            parts.append({"type": "image", "image": url})
    text = _text(content)
    if role == "user":
        text = _MEMORY_CONTEXT.sub("", text)
    older = parts + ([{"type": "text", "text": t}] if (t := clean_text(text)) else [])
    if role == "user":
        images, text = _attached(text)
        parts += images
    if text := clean_text(text):
        parts.append({"type": "text", "text": text})
    return parts, older


def _calls(raw, message_id: str) -> list[dict]:
    try:
        calls = json.loads(raw) if raw else []
    except ValueError:
        return []
    out = []
    for index, call in enumerate(calls if isinstance(calls, list) else []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        args = function.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"arguments": args}
        out.append(
            tool_call(
                str(call.get("id") or call.get("call_id") or f"{message_id}-{index}"),
                {"name": function.get("name"), "input": args},
            )
        )
    return out


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    with read_only_db(path.parent) as conn:
        table = _session_table(conn)
        if session_id not in table:
            raise OSError(f"session {session_id} is gone")
        chain = _lineage(session_id, table)
        have = _columns(conn, "messages")
        uid = "message_uid" if "message_uid" in have else "NULL AS message_uid"
        rows = conn.execute(
            f"SELECT id, role, content, tool_call_id, tool_calls, timestamp, {uid} FROM messages"
            f" WHERE session_id IN ({', '.join('?' * len(chain))})"
            + _visible(conn)
            + " ORDER BY id",
            chain,
        ).fetchall()
        undone = None
        if {"active", "compacted"} <= have:
            undone = conn.execute(
                f"SELECT MAX(id), MIN(id) FROM messages WHERE session_id IN ({', '.join('?' * len(chain))})"
                " AND active = 0 AND compacted = 0"
                + (" AND _compressed_summary = 0" if "_compressed_summary" in have else ""),
                chain,
            ).fetchone()
    turns = []
    calls: dict[str, dict] = {}
    superseded: dict[str, list[dict]] = {}
    seen: set = set()
    for row in rows:
        # Compaction copies the kept tail into the next generation: show each message once.
        key = row["message_uid"] or (
            row["role"],
            row["timestamp"],
            row["content"],
            row["tool_call_id"],
        )
        if key in seen:
            continue
        seen.add(key)
        if row["role"] == "tool":
            if (call := calls.get(str(row["tool_call_id"]))) is not None:
                call["result"] = clean_text(_text(row["content"]))
            continue
        if row["role"] not in ("user", "assistant"):
            continue
        parts, older = _parts(row["role"], row["content"])
        if row["role"] == "user" and _ATTACHED.search(_text(_decode(row["content"]))):
            superseded[stable_id("hermes", session_id, str(row["id"]), length = 16)] = older
        if row["role"] == "assistant":
            new = _calls(row["tool_calls"], str(row["id"]))
            calls.update((c["toolCallId"], c) for c in new)
            parts += new
        stamp = row["timestamp"]
        turns.append(
            (
                str(row["id"]),
                row["role"],
                parts,
                int(stamp * 1000) if isinstance(stamp, (int, float)) else None,
            )
        )
    head, tip = table[chain[0]], table[chain[-1]]
    started = int((head["started_at"] or 0) * 1000)
    updated = max(
        (
            int(v * 1000)
            for v in (tip["last_activity_at"], tip["ended_at"])
            if isinstance(v, (int, float))
        ),
        default = started,
    )
    transcript = linear_transcript(
        "hermes",
        session_id,
        thread_id,
        turns,
        title = str(head["title"] or tip["title"] or ""),
        default_title = "Hermes session",
        created_ms = started,
        updated_ms = updated,
    )
    transcript.superseded = superseded
    if undone is not None and undone[0] is not None:
        # Several undos may land between imports: re-base before the earliest.
        transcript.revision = f"undo{undone[0]}"
        transcript.inherited = sum(1 for turn in turns if int(turn[0]) < undone[1] and turn[2])
    return transcript


SOURCE = Source(
    key = "hermes",
    label = "Hermes Agent",
    home_env = ("HERMES_HOME",),
    default_home = ".hermes",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
    locate = _locate,
)
