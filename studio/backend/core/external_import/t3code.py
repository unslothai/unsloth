# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""T3 Code: ``~/.t3/userdata/statev2.sqlite`` on every OS, or ``state.sqlite`` before its V2."""

from __future__ import annotations

import base64
import json
import re
import sqlite3
from pathlib import Path

import storage.studio_db as studio_db
from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    folder_projects,
    iso_ms,
    linear_transcript,
    read_only_db,
    sources,
    table_names,
    text_part,
    thread_id_for,
    tool_call,
)
from utils.device_sync_settings import sniff_image_type

_V2 = "orchestration_v2_projection_"
_AGENTS = {"claudeAgent": "claude", "codex": "codex", "opencode": "opencode", "pi": "pi"}
_FINISHED = ("completed", "interrupted", "failed", "cancelled")
_ATTACHMENT_ID = re.compile(r"[\w-]+")


def _database(home: Path) -> Path | None:
    for name in ("statev2.sqlite", "state.sqlite"):
        if (db := home / "userdata" / name).is_file():
            return db
    return None


def _loads(text: object) -> dict:
    try:
        value = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _threads(conn: sqlite3.Connection, only: str | None = None) -> dict[str, dict]:
    one = (" AND thread_id = ?", (only,)) if only else ("", ())
    tables = table_names(conn)
    found = {}
    for table in ("projection_threads", f"{_V2}threads"):
        if table not in tables:
            continue
        for row in conn.execute(f"SELECT * FROM {table} WHERE deleted_at IS NULL{one[0]}", one[1]):
            thread = {**dict(row), **_loads(dict(row).get("payload_json"))}
            lineage = thread.get("lineage") or {}
            if (
                lineage.get("relationshipToParent") == "subagent"
                or lineage.get("sideChat")
                or lineage.get("workflowStep")
            ):
                continue
            found[str(row["thread_id"])] = thread
    return found


def list_projects(home: Path) -> list[SourceProject]:
    db = _database(home)
    if db is None:
        return []
    with read_only_db(db) as conn:
        threads = _threads(conn)
        folders = (
            {
                row["project_id"]: (str(row["workspace_root"] or ""), str(row["title"] or ""))
                for row in conn.execute("SELECT * FROM projection_projects")
            }
            if threads
            else {}
        )
    listed = folder_projects(
        [
            (db / thread_id, folders.get(thread["project_id"], ("", ""))[0])
            for thread_id, thread in sorted(threads.items())
        ]
    )
    own = {folder: title for folder, title in folders.values() if title}
    for project in listed:
        if project.slug in own and Path(project.slug).is_relative_to(home):
            project.name = own[project.slug]
    return listed


def count_sessions(home: Path) -> int:
    db = _database(home)
    if db is None:
        return 0
    with read_only_db(db) as conn:
        return len(_threads(conn))


def _items(
    conn: sqlite3.Connection,
    thread_id: str,
    through_run: str | None = None,
) -> list[dict]:
    row = conn.execute(f"SELECT * FROM {_V2}threads WHERE thread_id = ?", (thread_id,)).fetchone()
    if row is None:
        return []
    inherited = []
    fork = _loads(row["payload_json"]).get("forkedFrom")
    if isinstance(fork, dict) and fork.get("type") == "run" and fork.get("threadId") != thread_id:
        inherited = _items(conn, str(fork["threadId"]), str(fork.get("runId")))
    runs = {
        run["run_id"]: run["status"]
        for run in conn.execute(
            f"SELECT run_id, status FROM {_V2}runs WHERE thread_id = ?", (thread_id,)
        )
    }
    items = []
    for row in conn.execute(
        f"SELECT * FROM {_V2}turn_items WHERE thread_id = ? ORDER BY ordinal, turn_item_id",
        (thread_id,),
    ):
        status = runs.get(row["run_id"], "completed")
        if status in _FINISHED or row["run_id"] == through_run:
            items.append(
                {**_loads(row["payload_json"]), "id": row["turn_item_id"], "run": row["run_id"]}
            )
        elif status != "rolled_back":
            break
    if through_run is not None:
        ends = [index for index, item in enumerate(items) if item["run"] == through_run]
        items = items[: ends[-1] + 1] if ends else []
    return inherited + items


def _old_items(conn: sqlite3.Connection, thread_id: str) -> list[dict]:
    if "projection_thread_messages" not in table_names(conn):
        return []
    return [
        {
            # The id V2 gives the copy, so importing it again adds nothing.
            "id": f"migration:v1:turn-item:{row['message_id']}",
            "type": f"{row['role']}_message",
            "text": row["text"],
            "startedAt": row["created_at"],
            "attachments": json.loads(dict(row).get("attachments_json") or "[]"),
        }
        for row in conn.execute(
            "SELECT * FROM projection_thread_messages"
            " WHERE thread_id = ? AND is_streaming = 0 ORDER BY created_at, message_id",
            (thread_id,),
        )
    ]


def _attachments(home: Path, item: dict) -> list[dict]:
    parts, names = [], []
    for file in item.get("attachments") or []:
        if not isinstance(file, dict):
            continue
        file_id = str(file.get("id") or "")
        stored = (
            next((home / "userdata" / "attachments").glob(f"{file_id}.*"), None)
            if file.get("type") == "image" and _ATTACHMENT_ID.fullmatch(file_id)
            else None
        )
        try:
            data = stored.read_bytes() if stored else b""
        except OSError:
            # An unavailable attachment must not prevent importing the chat's text.
            data = b""
        if mime := sniff_image_type(data):
            image = f"data:{mime};base64,{base64.b64encode(data).decode()}"
            parts.append({"type": "image", "image": image})
        else:
            names.append(str(file.get("name") or ""))
    return parts + text_part("\n".join(names))


def _text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii = False)


_TOOLS = {
    "command_execution": ("bash", lambda i: {"command": i.get("input")}, "output"),
    "dynamic_tool": (None, lambda i: i.get("input"), "output"),
    "file_change": ("edit", lambda i: {"path": i.get("fileName")}, "diffStr"),
    "file_search": ("search", lambda i: {"pattern": i.get("pattern")}, "results"),
    "web_search": ("web_search", lambda i: {"queries": i.get("patterns")}, "results"),
    "subagent": ("task", lambda i: {"prompt": i.get("prompt")}, "result"),
    "user_input_request": (
        "ask_user",
        lambda i: {"questions": i.get("questions")},
        "questionAnswer",
    ),
}


def _answer_parts(item: dict) -> list[dict]:
    kind = item.get("type")
    if kind == "assistant_message":
        return text_part(item.get("text"))
    if kind == "proposed_plan":
        return text_part(item.get("markdown"))
    if kind == "reasoning":
        return [{**part, "type": "reasoning"} for part in text_part(item.get("text"))]
    if kind not in _TOOLS:
        return []
    name, arguments, result = _TOOLS[kind]
    call = tool_call(item["id"], {"name": name or item.get("toolName"), "input": arguments(item)})
    output = item.get(result)
    call["result"] = clean_text(_text(output)) if output is not None else ""
    return [call]


def _turns(home: Path, items: list[dict], created: int) -> list[tuple[str, str, list[dict], int]]:
    turns: list[tuple[str, str, list[dict], int]] = []
    last = 0
    for item in items:
        if item.get("type") == "user_message":
            if item.get("idleCompaction") or item.get("workflowScript"):
                continue
            role, parts = "user", _attachments(home, item) + text_part(item.get("text"))
        else:
            role, parts = "assistant", _answer_parts(item)
        if not parts:
            continue
        if role == "assistant" and turns and turns[-1][1] == role:
            turns[-1][2].extend(parts)
            continue
        last = max(last + 1, iso_ms(item.get("startedAt") or item.get("updatedAt")) or created)
        turns.append((item["id"], role, parts, last))
    return [t for t in turns if any(part["type"] != "reasoning" for part in t[2])]


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    db = path.parent
    with read_only_db(db) as conn:
        thread = _threads(conn, session_id).get(session_id)
        if thread is None:
            raise OSError(f"chat {session_id} is gone")
        items = _items(conn, session_id) if f"{_V2}threads" in table_names(conn) else []
        items = items or _old_items(conn, session_id)
    created = iso_ms(thread["created_at"]) or 0
    transcript = linear_transcript(
        "t3code",
        session_id,
        thread_id,
        _turns(db.parent.parent, items, created),
        title = str(thread.get("title") or ""),
        default_title = "T3 Code chat",
        created_ms = created,
        updated_ms = iso_ms(thread["updated_at"]) or created,
    )
    transcript.thread = {"archived": bool(thread.get("archived_at"))}
    transcript.by_time = True
    return transcript


def _agent_sessions() -> dict[str, set[tuple[str, str]]]:
    found: dict[str, set[tuple[str, str]]] = {}
    for db in filter(None, map(_database, SOURCE.homes())):
        with read_only_db(db) as conn:
            if f"{_V2}provider_threads" not in table_names(conn):
                continue
            for row in conn.execute(f"SELECT thread_id, payload_json FROM {_V2}provider_threads"):
                saved = _loads(row["payload_json"])
                native = (saved.get("nativeThreadRef") or {}).get("nativeId")
                if row["thread_id"] and native and saved.get("driver") in _AGENTS:
                    pair = (_AGENTS[saved["driver"]], str(native))
                    found.setdefault(str(row["thread_id"]), set()).add(pair)
    return found


def imported_elsewhere(source: Source, automatic: bool) -> set[str]:
    if source.key != SOURCE.key and source.key not in _AGENTS.values():
        return set()
    known = sources()

    def here(key: str, session: str) -> bool:
        # A background sync must not bring back a chat the user deleted under its other name.
        return studio_db.get_chat_thread(thread_id_for(known[key], session)) is not None or (
            automatic and studio_db.get_external_import_mark(key, session) is not None
        )

    found = set()
    for chat, sessions in _agent_sessions().items():
        if source.key == SOURCE.key:
            if all(here(*session) for session in sessions):
                found.add(chat)
        elif here(SOURCE.key, chat):
            found |= {session for key, session in sessions if key == source.key}
    return {s for s in found if studio_db.get_chat_thread(thread_id_for(source, s)) is None}


SOURCE = Source(
    key = "t3code",
    label = "T3 Code",
    home_env = ("UNSLOTH_T3CODE_HOME", "T3CODE_HOME"),
    default_home = ".t3",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
)
