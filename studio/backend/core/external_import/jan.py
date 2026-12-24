# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Jan: ``<data folder>/threads/<id>/{thread.json,messages.jsonl}``. Chats outside a Jan project land in Recents."""

from __future__ import annotations

import json
from pathlib import Path

from core.external_import import (
    Machine,
    Source,
    SourceProject,
    Transcript,
    file_times_ms,
    linear_transcript,
    read_jsonl,
    text_part,
    tool_call,
)


def _locate(machine: Machine) -> Path:
    if folder := (machine.env.get("JAN_DATA_FOLDER") or "").strip():
        return Path(folder).expanduser()
    if root := (machine.env.get("JAN_DATA_ROOT") or "").strip():
        app = Path(root) / "Jan"
    elif machine.os == "macos":
        app = machine.app_support / "Jan"
    elif machine.os == "windows":
        app = machine.roaming_app_data / "Jan"
    else:
        app = machine.xdg_data / "Jan"
    try:
        settings = json.loads((app / "settings.json").read_text(encoding = "utf-8-sig"))
        custom = settings.get("data_folder")
    except (OSError, ValueError, AttributeError):
        custom = None
    # Jan's built-in default is the relative "./data".
    return (machine.path(custom.strip()) if isinstance(custom, str) else None) or app / "data"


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


def _meta(path: Path) -> dict:
    try:
        meta = json.loads((path.parent / "thread.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def list_projects(home: Path) -> list[SourceProject]:
    projects: dict[str | None, SourceProject] = {}
    for path in _threads(home):
        metadata = _meta(path).get("metadata")
        project = metadata.get("project") if isinstance(metadata, dict) else None
        project = project if isinstance(project, dict) else {}
        slug = str(project.get("id") or "") or None
        if slug not in projects:
            name = str(project.get("name") or "Project") if slug else ""
            projects[slug] = SourceProject(slug, name, [])
        projects[slug].sessions.append(path)
    return list(projects.values())


def count_sessions(home: Path) -> int:
    return len(_threads(home))


def _text(part: dict) -> str:
    text = part.get("text")
    return str(text.get("value") or "") if isinstance(text, dict) else str(text or "")


def _parts(role: str, content) -> list[dict]:
    parts: list[dict] = []
    for part in content if isinstance(content, list) else []:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            parts += text_part(_text(part))
        elif kind == "reasoning" and role == "assistant":
            parts += [{**thought, "type": "reasoning"} for thought in text_part(_text(part))]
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
    # Thinking alone adds no turn, as in with_reasoning.
    return parts if any(part["type"] != "reasoning" for part in parts) else []


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    meta = _meta(path)
    turns = [
        (
            str(record.get("id") or index),
            str(record.get("role") or ""),
            _parts(str(record.get("role") or ""), record.get("content")),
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
