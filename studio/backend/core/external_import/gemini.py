# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemini CLI: ``<home>/.gemini/tmp/<project>/chats/session-*.jsonl`` (legacy ``.json``). A JSONL file is
replayed in order: repeated ids replace, ``$rewindTo`` truncates, ``$set`` merges."""

from __future__ import annotations

import json
import os
from pathlib import Path

from core.external_import import (
    Source,
    SourceProject,
    Transcript,
    clean_text,
    file_times_ms,
    folder_projects,
    iso_ms,
    linear_transcript,
    read_jsonl,
    text_part,
    tool_call,
)


def _locate() -> Path:
    home = (os.environ.get("GEMINI_CLI_HOME") or "").strip()
    return (Path(home).expanduser() if home else Path.home()) / ".gemini"


def _project_folders(home: Path) -> dict[str, str]:
    """{tmp folder name: project path}: projects.json maps paths to slugs; .project_root names one folder."""
    folders: dict[str, str] = {}
    try:
        projects = json.loads((home / "projects.json").read_text(encoding = "utf-8")).get("projects")
    except (OSError, ValueError, AttributeError):
        projects = None
    if isinstance(projects, dict):
        folders.update((str(slug), str(path)) for path, slug in projects.items())
    tmp = home / "tmp"
    for marker in tmp.glob("*/.project_root") if tmp.is_dir() else []:
        try:
            folders.setdefault(marker.parent.name, marker.read_text(encoding = "utf-8").strip())
        except OSError:
            continue
    return folders


def _replay(path: Path) -> tuple[dict, list[dict], int, set[str]]:
    """(meta, messages, rewrites, ids no rewrite touched): rewinds, removals and content patches
    rewrite the tail, so a re-import replays everything past the untouched prefix."""
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding = "utf-8"))
        data = data if isinstance(data, dict) else {}
        return data, [m for m in data.get("messages") or [] if isinstance(m, dict)], 0, set()
    meta: dict = {}
    messages: dict[str, dict] = {}
    rewrites, kept = 0, set()

    def rewrite(untouched: set[str]) -> None:
        nonlocal rewrites, kept
        kept = untouched if rewrites == 0 else kept & untouched
        rewrites += 1

    for record in read_jsonl(path):
        if "$rewindTo" in record:
            ids = list(messages)
            target = record["$rewindTo"]
            for stale in ids[ids.index(target) :] if target in messages else ids:
                messages.pop(stale)
            rewrite(set(messages))
        elif isinstance(record.get("$set"), dict):
            update = record["$set"]
            if isinstance(update.get("messages"), list):
                messages = {str(m.get("id")): m for m in update["messages"] if isinstance(m, dict)}
                rewrite(set())
            meta.update({k: v for k, v in update.items() if k != "messages"})
        elif isinstance(record.get("$patch"), dict):
            patch = record["$patch"]
            ids = list(messages)
            touched = [str(r) for r in patch.get("removeIds") or [] if str(r) in messages]
            for removed in touched:
                messages.pop(removed)
            target = messages.get(str(patch.get("id")))
            if (
                target is not None
                and "content" in patch
                and patch["content"] != target.get("content")
            ):
                target["content"] = patch["content"]
                touched.append(str(patch.get("id")))
            if touched:
                rewrite(set(ids[: min(ids.index(t) for t in touched)]))
            if target is not None:
                results = {
                    str(c.get("id")): c.get("result")
                    for c in patch.get("toolCalls") or []
                    if isinstance(c, dict)
                }
                for call in target.get("toolCalls") or []:
                    if isinstance(call, dict) and str(call.get("id")) in results:
                        call["result"] = results[str(call.get("id"))]
        elif "sessionId" in record:
            meta.update(record)
        elif record.get("id") is not None:
            key = str(record["id"])
            if key in messages and messages[key] != record:
                ids = list(messages)
                rewrite(set(ids[: ids.index(key)]))
            messages[key] = record
    return meta, list(messages.values()), rewrites, kept


def _sessions(home: Path) -> list[tuple[Path, str]]:
    tmp = home / "tmp"
    if not tmp.is_dir():
        return []
    folders = _project_folders(home)
    found = []
    for chats in sorted(tmp.glob("*/chats")):
        names = {p.stem for p in chats.glob("session-*.jsonl")}
        for path in sorted(chats.glob("session-*.json*")):
            # A resumed legacy .json continues as .jsonl beside it.
            if path.suffix == ".json" and path.stem in names:
                continue
            if path.suffix not in (".json", ".jsonl"):
                continue
            found.append((path, folders.get(chats.parent.name, "")))
    return found


def list_projects(home: Path) -> list[SourceProject]:
    sessions = []
    for path, folder in _sessions(home):
        try:
            meta = next(read_jsonl(path), {}) if path.suffix == ".jsonl" else {}
        except OSError:
            continue
        if meta.get("kind") == "subagent":
            continue
        sessions.append((path, folder))
    return folder_projects(sessions)


def count_sessions(home: Path) -> int:
    return len(_sessions(home))


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(str(p.get("text") or "") for p in content or [] if isinstance(p, dict))


def _result(result) -> str:
    texts = []
    for part in result if isinstance(result, list) else []:
        response = (
            (part.get("functionResponse") or {}).get("response") if isinstance(part, dict) else None
        )
        if isinstance(response, dict):
            output = response.get("output", response.get("error", response))
            texts.append(output if isinstance(output, str) else json.dumps(output))
        elif isinstance(part, dict) and part.get("text"):
            texts.append(str(part["text"]))
    return clean_text("\n\n".join(texts))


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    meta, messages, rewrites, kept = _replay(path)
    turns = []
    for message in messages:
        kind = message.get("type")
        if kind not in ("user", "gemini"):
            continue  # info, error and warning are the CLI's own notices
        parts = text_part(_text(message.get("content")))
        for call in message.get("toolCalls") or [] if kind == "gemini" else []:
            if not isinstance(call, dict):
                continue
            args = call.get("args")
            part = tool_call(
                str(call.get("id") or len(parts)),
                {"name": call.get("name"), "input": args if isinstance(args, dict) else {}},
            )
            if call.get("result") is not None:
                part["result"] = _result(call["result"])
            parts.append(part)
        turns.append(
            (
                str(message.get("id")),
                "user" if kind == "user" else "assistant",
                parts,
                iso_ms(message.get("timestamp")),
            )
        )
    transcript = linear_transcript(
        "gemini",
        session_id,
        thread_id,
        turns,
        title = str(meta.get("summary") or ""),
        default_title = "Gemini CLI session",
        created_ms = iso_ms(meta.get("startTime")) or created,
        updated_ms = max(iso_ms(meta.get("lastUpdated")) or 0, updated),
    )
    if rewrites:
        # A rewind replaces turns, so the ledger re-bases on what it kept instead of slicing by count.
        transcript.revision = f"rewind{rewrites}"
        transcript.inherited = sum(1 for turn in turns if turn[0] in kept and turn[2])
    return transcript


SOURCE = Source(
    key = "gemini",
    label = "Gemini CLI",
    home_env = ("UNSLOTH_GEMINI_HOME",),
    default_home = ".gemini",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    locate = _locate,
)
