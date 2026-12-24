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
    first_user_text,
    folder_name,
    linear_transcript,
    project_root,
    read_only_db,
    stable_id,
    table_names,
    title_from,
    tool_call,
)
from utils.device_sync_settings import MAX_BACKGROUND_IMAGE_BYTES
from utils.image_files import sniff_image_type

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
# A sent image is stored as a "[screenshot]" line paired in order with its path note (Hermes' own replay rule).
# The TUI and desktop app write "@image:<path>", quoted when the path has spaces.
_IMAGE_NOTE = re.compile(
    r"\[Image attached(?P<local> at)?: (?P<ref>.+)\]"
    r"|@image:(?:`(?P<q1>[^`]+)`|\"(?P<q2>[^\"]+)\"|'(?P<q3>[^']+)'|(?P<bare>\S+))"
)
# Where the user typed the text; other sessions (messaging platforms, API) only read Hermes' own files.
_LOCAL_SOURCES = frozenset({"cli", "tui", "desktop", "local"})
# What every vision provider takes; Hermes may have sent a converted copy of anything else.
_MODEL_IMAGE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
_SCREENSHOT = re.compile(r"\[screenshot(?: detail=(?:low|high|auto))?\]")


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


def _session_select(conn: sqlite3.Connection) -> str:
    if not {"sessions", "messages"} <= table_names(conn):
        return ""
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
    return f"SELECT {select} FROM sessions"


def _session_table(conn: sqlite3.Connection) -> dict[str, dict]:
    select = _session_select(conn)
    return {str(row["id"]): dict(row) for row in conn.execute(select)} if select else {}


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


def _family(conn: sqlite3.Connection, session_id: str) -> dict[str, dict]:
    """The part of the session table _lineage and _typed_locally look at for one chat: its continuations
    and every ancestor. Reading the whole table per chat is quadratic."""
    select = _session_select(conn)
    if not select or "parent_session_id" not in _columns(conn, "sessions"):
        return _session_table(conn)
    table: dict[str, dict] = {}

    def load(sid: str) -> bool:
        table.update(
            (str(row["id"]), dict(row)) for row in conn.execute(f"{select} WHERE id = ?", (sid,))
        )
        return sid in table

    pending = [session_id] if load(session_id) else []
    while pending:
        parent = table[pending.pop()]
        if parent["end_reason"] != "compression":
            continue
        children = conn.execute(f"{select} WHERE parent_session_id = ?", (parent["id"],)).fetchall()
        for child in map(dict, children):
            if str(child["id"]) not in table and _is_continuation(child, parent):
                table[str(child["id"])] = child
                pending.append(str(child["id"]))
    pending = list(table)
    while pending:
        row = table[pending.pop()]
        for sid in (row["parent_session_id"], _markers(row).get("_branched_from")):
            if sid and str(sid) not in table and load(str(sid)):
                pending.append(str(sid))
    return table


def _typed_locally(chain: list[str], table: dict[str, dict]) -> bool:
    """A branch copies its parent's messages, so every ancestor must be local too; a deleted one may not be."""
    seen: set[str] = set()
    pending = list(chain)
    while pending:
        sid = pending.pop()
        if sid in seen:
            continue
        if sid not in table or table[sid]["source"] not in _LOCAL_SOURCES:
            return False
        seen.add(sid)
        row = table[sid]
        pending += [
            str(p) for p in (row["parent_session_id"], _markers(row).get("_branched_from")) if p
        ]
    return True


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


def _read_image(path: str, home: Optional[Path]) -> Optional[bytes]:
    try:
        if home is not None:
            # Checked by name first: resolving a UNC path on Windows already contacts its server.
            named = Path(os.path.abspath(path))
            if not named.is_relative_to(home) and not named.is_relative_to(home.resolve()):
                return None
            # Then open what the path really names, since symlinks resolve before "..".
            path = os.path.realpath(path)
            if not Path(path).is_relative_to(home.resolve()):
                return None
        with open(
            path, "rb", opener = lambda p, f: os.open(p, f | getattr(os, "O_NONBLOCK", 0))
        ) as f:
            if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                return None
            data = f.read(MAX_BACKGROUND_IMAGE_BYTES + 1)
    except OSError:
        return None
    return data if len(data) <= MAX_BACKGROUND_IMAGE_BYTES else None


def _attached(text: str, home: Optional[Path]) -> Optional[tuple[list[dict], str]]:
    lines = text.split("\n")
    notes = [(i, m) for i, line in enumerate(lines) if (m := _IMAGE_NOTE.fullmatch(line))]
    shots = [i for i, line in enumerate(lines) if _SCREENSHOT.fullmatch(line)]
    if not shots or len(notes) != len(shots):
        return None
    images, dropped = [], set()
    for (at, note), shot in zip(notes, shots):
        path = (
            note["ref"] if note["local"] else note["q1"] or note["q2"] or note["q3"] or note["bare"]
        )
        data = _read_image(path, home) if path else None
        if data and (mime := sniff_image_type(data)) in _MODEL_IMAGE_TYPES:
            images.append(
                {"type": "image", "image": f"data:{mime};base64,{base64.b64encode(data).decode()}"}
            )
            dropped |= {at, shot}
    return images, "\n".join(line for i, line in enumerate(lines) if i not in dropped)


def _parts(role: str, content, home: Optional[Path]) -> tuple[list[dict], Optional[list[dict]]]:
    """Parts, and for a turn with paired image notes the parts an older reader stored."""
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
    older = None
    if role == "user" and (attached := _attached(text, home)) is not None:
        older = parts + ([{"type": "text", "text": t}] if (t := clean_text(text)) else [])
        parts += attached[0]
        text = attached[1]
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
        # One read snapshot for lineage, visible rows and undone rows.
        conn.execute("BEGIN")
        try:
            table = _family(conn, session_id)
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
            undone_ids: list[int] = []
            if {"active", "compacted"} <= have:
                undone_ids = [
                    int(row[0])
                    for row in conn.execute(
                        f"SELECT id FROM messages WHERE session_id IN ({', '.join('?' * len(chain))})"
                        " AND active = 0 AND compacted = 0"
                        + (" AND _compressed_summary = 0" if "_compressed_summary" in have else "")
                        + " ORDER BY id",
                        chain,
                    ).fetchall()
                ]
        finally:
            if conn.in_transaction:
                conn.rollback()
    home = None if _typed_locally(chain, table) else Path(os.path.abspath(path.parent.parent))
    turns = []
    calls: dict[str, dict] = {}
    superseded: dict[str, list[dict]] = {}
    before: list[dict] = []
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
        parts, older = _parts(row["role"], row["content"], home)
        if older is not None:
            superseded[stable_id("hermes", session_id, str(row["id"]), length = 16)] = older
        before.append({"role": row["role"], "content": parts if older is None else older})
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
    # The title an older reader derived from the notes it left in the text.
    transcript.auto_titles |= {title_from(first_user_text(before), "Hermes session")}
    # Undo walks back to smaller ids, so the undone set, not its max, names the revision.
    transcript.cursors = tuple(int(turn[0]) for turn in turns if turn[2])
    if undone_ids:
        transcript.revision = "id:" + ",".join(map(str, undone_ids))
        transcript.inherited = sum(1 for turn in turns if int(turn[0]) < undone_ids[0] and turn[2])
    else:
        transcript.revision = "id"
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
