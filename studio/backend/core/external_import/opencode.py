# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The JSON tree from before 1.2 is not read."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from core.external_import import (
    NO_FOLDER,
    Machine,
    Source,
    SourceProject,
    Transcript,
    clean_text,
    fenced,
    first_user_text,
    folder_name,
    project_root,
    read_only_db,
    respelled,
    stable_id,
    table_names,
    title_from,
    tool_call,
)

_UNKNOWN_FOLDER = "unknown-folder"
_PLACEHOLDER_TITLE = re.compile(r"^(?:New|Child) session - \d{4}-\d{2}-\d{2}T")
_V2 = "session_v2"


def _locate(machine: Machine) -> Path:
    return machine.xdg_data / "opencode"


def _databases(home: Path) -> list[Path]:
    if not home.is_dir():
        return []
    # opencode.db first: a session copied into a channel database keeps its original.
    return sorted(home.glob("opencode*.db"), key = lambda p: (p.name != "opencode.db", p.name))


def _session_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    tables = table_names(conn)
    rows = []
    # 2.x first: its migration leaves the 1.x rows behind.
    for table in (_V2, "session"):
        if table in tables:
            rows += conn.execute(
                f"SELECT id, directory, title, time_created, time_updated, '{table}' AS layout"
                f" FROM {table} WHERE parent_id IS NULL"
            ).fetchall()
    return rows


def _sessions(home: Path) -> dict[str, tuple[Path, sqlite3.Row]]:
    """{session id: (database, row)}; subagent sessions repeat work their parent already shows."""
    found: dict[str, tuple[Path, sqlite3.Row]] = {}
    for db in _databases(home):
        try:
            with read_only_db(db) as conn:
                for row in _session_rows(conn):
                    found.setdefault(str(row["id"]), (db, row))
        except (sqlite3.Error, OSError):
            continue
    return found


def list_projects(home: Path) -> list[SourceProject]:
    projects: dict[str, SourceProject] = {}
    for session_id, (db, row) in sorted(_sessions(home).items()):
        folder = project_root(str(row["directory"] or ""))
        slug = folder or _UNKNOWN_FOLDER
        if slug not in projects:
            projects[slug] = SourceProject(slug, folder_name(folder) if folder else NO_FOLDER, [])
        projects[slug].sessions.append(db / session_id)
        if earlier := respelled(str(row["directory"] or ""), folder):
            projects[slug].moved_from[db / session_id] = earlier
    return list(projects.values())


def count_sessions(home: Path) -> int:
    return len(_sessions(home))


def _loads(text) -> dict:
    try:
        value = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _image(mime, url) -> list[dict]:
    url = str(url or "")
    return (
        [{"type": "image", "image": url}]
        if str(mime).startswith("image/") and url.startswith("data:image/")
        else []
    )


def _tool(call_id: str, name, args, status, output) -> dict:
    call = tool_call(call_id, {"name": name, "input": args})
    if status in ("completed", "error"):
        call["result"] = clean_text(output) if isinstance(output, str) else ""
    return call


def _v1_parts(role: str, parts: list[dict], message_id: str) -> list[dict]:
    out = []
    for index, part in enumerate(parts):
        kind = part.get("type")
        if kind == "text" and not part.get("synthetic") and not part.get("ignored"):
            if text := clean_text(str(part.get("text") or "")):
                out.append({"type": "text", "text": text})
        elif kind == "file" and role == "user":
            out += _image(part.get("mime"), part.get("url"))
        elif kind == "tool" and role == "assistant":
            state = part.get("state") if isinstance(part.get("state"), dict) else {}
            output = (
                state.get("output") if state.get("status") == "completed" else state.get("error")
            )
            out.append(
                _tool(
                    str(part.get("callID") or f"{message_id}-{index}"),
                    part.get("tool"),
                    state.get("input"),
                    state.get("status"),
                    output,
                )
            )
    return out


def _v1_messages(
    conn: sqlite3.Connection, session_id: str
) -> list[tuple[str, str, int, list[dict]]]:
    parts: dict[str, list[dict]] = {}
    for row in conn.execute(
        "SELECT message_id, data FROM part WHERE session_id = ? ORDER BY message_id, id",
        (session_id,),
    ):
        parts.setdefault(row["message_id"], []).append(_loads(row["data"]))
    turns = []
    for row in conn.execute(
        "SELECT id, time_created, data FROM message WHERE session_id = ?", (session_id,)
    ):
        data = _loads(row["data"])
        role = data.get("role")
        # A compaction's summary is the model briefing itself, not a reply the user read.
        if role not in ("user", "assistant") or data.get("summary") is True:
            continue
        created = (
            (data.get("time") or {}).get("created") if isinstance(data.get("time"), dict) else None
        )
        created = created if isinstance(created, int) else row["time_created"]
        turns.append(
            (row["id"], role, created, _v1_parts(role, parts.get(row["id"], []), row["id"]))
        )
    return sorted(turns, key = lambda t: (t[2], t[0]))


def _v2_messages(
    conn: sqlite3.Connection, session_id: str, superseded: dict[str, list[dict]]
) -> list[tuple[str, str, int, list[dict]]]:
    parts: dict[str, list[dict]] = {}
    if "session_part" in table_names(conn):
        for row in conn.execute(
            "SELECT message_id, data FROM session_part WHERE session_id = ? ORDER BY message_id, ordinal",
            (session_id,),
        ):
            parts.setdefault(row["message_id"], []).append(_loads(row["data"]))
    turns = []
    for row in conn.execute(
        "SELECT id, type, time_created, data FROM session_message WHERE session_id = ? ORDER BY seq",
        (session_id,),
    ):
        data = _loads(row["data"])
        if row["type"] == "user":
            files = [f for f in data.get("files") or [] if isinstance(f, dict)]
            content = [
                image
                for f in files
                if isinstance(f.get("data"), str)
                for image in _image(f.get("mime"), f"data:{f.get('mime')};base64,{f['data']}")
            ]
            if text := clean_text(str(data.get("text") or "")):
                content.append({"type": "text", "text": text})
            turns.append((row["id"], "user", row["time_created"], content))
        elif row["type"] == "shell":
            output = data.get("output") if isinstance(data.get("output"), str) else ""
            text = f"!{data.get('command') or ''}" + (
                f"\n\n{fenced(output.strip())}" if output.strip() else ""
            )
            turns.append((row["id"], "user", row["time_created"], [{"type": "text", "text": text}]))
        elif row["type"] == "assistant":
            content = []
            errors = {}
            for index, part in enumerate(parts.get(row["id"]) or data.get("content") or []):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text" and (text := clean_text(str(part.get("text") or ""))):
                    content.append({"type": "text", "text": text})
                elif part.get("type") == "tool":
                    state = part.get("state") if isinstance(part.get("state"), dict) else {}
                    output = "\n\n".join(
                        str(c.get("text") or "")
                        for c in state.get("content") or []
                        if isinstance(c, dict) and c.get("type") == "text"
                    )
                    error = state.get("error")
                    message = error.get("message") if isinstance(error, dict) else None
                    if state.get("status") == "error" and isinstance(message, str) and message:
                        errors[len(content)] = clean_text(f"{output}\n\n{message}")
                    content.append(
                        _tool(
                            str(part.get("id") or f"{row['id']}-{index}"),
                            part.get("name"),
                            state.get("input"),
                            state.get("status"),
                            output,
                        )
                    )
            if errors:
                key = stable_id("opencode", session_id, row["id"], length = 16)
                superseded[key] = content.copy()
                for i, result in errors.items():
                    content[i] = {**content[i], "result": result}
            turns.append((row["id"], "assistant", row["time_created"], content))
    return turns


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    with read_only_db(path.parent) as conn:
        tables = table_names(conn)
        row = None
        for layout in (_V2, "session"):
            if layout in tables:
                row = conn.execute(
                    f"SELECT title, time_created, time_updated FROM {layout} WHERE id = ?",
                    (session_id,),
                ).fetchone()
                if row is not None:
                    break
        if row is None:
            raise OSError(f"session {session_id} is gone")
        superseded = {}
        if layout == _V2:
            turns = _v2_messages(conn, session_id, superseded)
        else:
            turns = _v1_messages(conn, session_id)
    messages: list[dict] = []
    for index, (message_id, role, created, content) in enumerate(turns):
        if not content:
            continue
        messages.append(
            {
                "id": stable_id("opencode", session_id, message_id, length = 16),
                "threadId": thread_id,
                "parentId": messages[-1]["id"] if messages else None,
                "role": role,
                "content": content,
                "createdAt": int(created)
                if isinstance(created, (int, float))
                else row["time_created"] + index,
                "metadata": {"importedFrom": "opencode", "opencodeSessionId": session_id},
            }
        )
    fallback = title_from(first_user_text(messages), "OpenCode session")
    title = str(row["title"] or "")
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = fallback if _PLACEHOLDER_TITLE.match(title) else title_from(title, fallback),
        created_at_ms = messages[0]["createdAt"] if messages else int(row["time_created"]),
        updated_at_ms = max(messages[-1]["createdAt"] if messages else 0, int(row["time_updated"])),
        messages = messages,
        superseded = superseded,
        auto_titles = frozenset({fallback}),
    )


SOURCE = Source(
    key = "opencode",
    label = "OpenCode",
    home_env = ("UNSLOTH_OPENCODE_HOME",),
    default_home = ".local/share/opencode",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
    locate = _locate,
)
