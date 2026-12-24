# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Jan: ``<data folder>/threads/<id>/{thread.json,messages.jsonl}``; its chats have no folder, so they land in Recents."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    file_times_ms,
    linear_transcript,
    read_jsonl,
    text_part,
    tool_call,
)


def _locate() -> Path:
    if folder := (os.environ.get("JAN_DATA_FOLDER") or "").strip():
        return Path(folder).expanduser()
    if sys.platform == "darwin":
        app = Path.home() / "Library" / "Application Support" / "Jan"
    elif os.name == "nt":
        app = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Jan"
    else:
        app = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "Jan"
    try:
        custom = json.loads((app / "settings.json").read_text(encoding = "utf-8")).get("data_folder")
    except (OSError, ValueError, AttributeError):
        custom = None
    return Path(custom).expanduser() if isinstance(custom, str) and custom.strip() else app / "data"


def _threads(home: Path) -> list[Path]:
    root = home / "threads"
    if not root.is_dir():
        return []
    # ".deleting-" folders are threads Jan is removing.
    return sorted(
        p / "messages.jsonl"
        for p in root.iterdir()
        if not p.name.startswith(".deleting-") and (p / "messages.jsonl").is_file()
    )


def list_projects(home: Path) -> list[SourceProject]:
    sessions = _threads(home)
    return [SourceProject(None, "", sessions)] if sessions else []


def count_sessions(home: Path) -> int:
    return len(_threads(home))


def _text(part: dict) -> str:
    text = part.get("text")
    return str(text.get("value") or "") if isinstance(text, dict) else str(text or "")


def _parts(role: str, content, errors: dict) -> list[dict]:
    parts: list[dict] = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            parts += text_part(_text(part))
        elif kind == "image_url" and role == "user":
            url = str((part.get("image_url") or {}).get("url") or "")
            if url.startswith("data:image/"):
                parts.append({"type": "image", "image": url})
        elif kind == "tool_call" and role == "assistant":
            args = part.get("input")
            call = tool_call(
                str(part.get("tool_call_id") or len(parts)),
                {
                    "name": part.get("tool_name"),
                    "input": args if isinstance(args, dict) else {"input": args},
                },
            )
            output = part.get("output")
            # A failed, denied or stopped call has no output; Jan keeps its text in metadata.toolErrors.
            if output is None:
                output = errors.get(str(part.get("tool_call_id") or ""))
            if output is not None:
                call["result"] = (
                    output
                    if isinstance(output, str)
                    else "\n\n".join(
                        str(o.get("text") or "") for o in output if isinstance(o, dict)
                    )
                    if isinstance(output, list)
                    else json.dumps(output)
                )
            parts.append(call)
    return parts


def _tool_errors(record: dict) -> dict:
    meta = record.get("metadata")
    errors = meta.get("toolErrors") if isinstance(meta, dict) else None
    return errors if isinstance(errors, dict) else {}


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    try:
        meta = json.loads((path.parent / "thread.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        meta = {}
    meta = meta if isinstance(meta, dict) else {}
    turns = [
        (
            str(record.get("id") or index),
            str(record.get("role") or ""),
            _parts(str(record.get("role") or ""), record.get("content"), _tool_errors(record)),
            record.get("created_at") if isinstance(record.get("created_at"), int) else None,
        )
        for index, record in enumerate(read_jsonl(path))
    ]
    stamp = meta.get("updated")
    return linear_transcript(
        "jan",
        session_id,
        thread_id,
        turns,
        title = str(meta.get("title") or ""),
        default_title = "Jan chat",
        created_ms = created,
        updated_ms = int(stamp * 1000) if isinstance(stamp, (int, float)) else updated,
    )


SOURCE = Source(
    key = "jan",
    label = "Jan",
    home_env = ("UNSLOTH_JAN_HOME",),
    default_home = "",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.parent.name,
    locate = _locate,
)
