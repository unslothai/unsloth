# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LM Studio: ``<home>/conversations/**/<ms>.conversation.json``. The format is undocumented (read from
real files), so unknown parts are skipped rather than trusted. Chats outside a folder land in Recents."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from core.external_import import (
    Machine,
    Source,
    SourceProject,
    Transcript,
    clean_text,
    file_times_ms,
    linear_transcript,
    text_part,
    tool_call,
)
from utils.device_sync_settings import sniff_image_type

_CONTROL_TOKEN = re.compile(r"<\|[a-z_]+\|>")
_FINAL = "<|channel|>final<|message|>"


def _strip_channels(text: str) -> str:
    """Some models leak their channel markup into stored text: keep the final channel, drop the tokens."""
    if _FINAL in text:
        text = text.rsplit(_FINAL, 1)[1]
    return _CONTROL_TOKEN.sub("", text)


def _locate(machine: Machine) -> Path:
    try:
        pointer = (machine.home / ".lmstudio-home-pointer").read_text(encoding = "utf-8-sig").strip()
    except OSError:
        pointer = ""
    if pointer and (pointed := machine.path(pointer)):
        return pointed
    legacy = machine.home / ".cache" / "lm-studio"
    return legacy if legacy.is_dir() else machine.home / ".lmstudio"


def _conversations(home: Path) -> list[Path]:
    root = home / "conversations"
    return sorted(root.rglob("*.conversation.json")) if root.is_dir() else []


def list_projects(home: Path) -> list[SourceProject]:
    """A folder made in LM Studio is a folder on disk; it becomes a project."""
    root = home / "conversations"
    projects: dict[str, SourceProject] = {}
    for path in _conversations(home):
        folder = path.parent.relative_to(root).as_posix()
        slug = None if folder == "." else folder
        if folder not in projects:
            projects[folder] = SourceProject(slug, folder.replace("/", " / ") if slug else "", [])
        projects[folder].sessions.append(path)
    return list(projects.values())


def count_sessions(home: Path) -> int:
    return len(_conversations(home))


def _image(home: Path, identifier: object) -> list[dict]:
    if not isinstance(identifier, str) or "/" in identifier or "\\" in identifier:
        return []
    try:
        data = (home / "user-files" / identifier).read_bytes()
    except OSError:
        return []
    mime = sniff_image_type(data)
    return (
        [{"type": "image", "image": f"data:{mime};base64,{base64.b64encode(data).decode()}"}]
        if mime
        else []
    )


def _user_parts(home: Path, content) -> list[dict]:
    images: list[dict] = []
    parts: list[dict] = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "text":
            parts += text_part(item.get("text"))
        elif item.get("type") == "file" and item.get("fileType") == "image":
            images += _image(home, item.get("fileIdentifier") or item.get("identifier"))
    return images + parts


def _assistant_parts(steps) -> list[dict]:
    parts: list[dict] = []
    calls: dict[str, dict] = {}
    for step in steps if isinstance(steps, list) else []:
        if not isinstance(step, dict) or step.get("type") != "contentBlock":
            continue
        style = step.get("style") if isinstance(step.get("style"), dict) else {}
        if style.get("type") == "thinking":
            thought = "".join(
                str(item.get("text") or "")
                for item in step.get("content") or []
                if isinstance(item, dict) and item.get("type") == "text"
            )
            if thought := clean_text(_strip_channels(thought)):
                parts.append({"type": "reasoning", "text": thought})
            continue
        for item in step.get("content") or []:
            if not isinstance(item, dict):
                continue
            kind = item.get("type")
            if kind == "text":
                parts += text_part(_strip_channels(str(item.get("text") or "")))
            elif kind == "toolCallRequest":
                request = (
                    item.get("toolCallRequest")
                    if isinstance(item.get("toolCallRequest"), dict)
                    else item
                )
                call_id = str(item.get("toolCallRequestId") or request.get("id") or len(parts))
                args = request.get("parameters", request.get("arguments"))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {"input": args}
                calls[call_id] = tool_call(
                    call_id,
                    {"name": request.get("name"), "input": args if isinstance(args, dict) else {}},
                )
                parts.append(calls[call_id])
            elif kind == "toolCallResult":
                call = calls.get(str(item.get("toolCallRequestId")))
                if call is not None:
                    content = item.get("content")
                    call["result"] = clean_text(content) if isinstance(content, str) else ""
    # Thinking alone adds no turn, as in with_reasoning.
    return parts if any(part["type"] != "reasoning" for part in parts) else []


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    created, updated = file_times_ms(path)
    data = json.loads(path.read_text(encoding = "utf-8"))
    data = data if isinstance(data, dict) else {}
    home = next((p.parent for p in path.parents if p.name == "conversations"), path.parent)
    turns = []
    selections, first_choice = [], None
    for index, message in enumerate(data.get("messages") or []):
        versions = message.get("versions") if isinstance(message, dict) else None
        if not isinstance(versions, list) or not versions:
            continue
        chosen = message.get("currentlySelected")
        selected = chosen if isinstance(chosen, int) and 0 <= chosen < len(versions) else 0
        version = versions[selected]
        if not isinstance(version, dict):
            continue
        if len(versions) > 1:
            selections.append(f"{index}.{selected}")
            first_choice = len(turns) if first_choice is None else first_choice
        role = str(version.get("role") or "")
        parts = (
            _user_parts(home, version.get("content"))
            if role == "user"
            else _assistant_parts(version.get("steps"))
            if version.get("type") == "multiStep"
            else _user_parts(home, version.get("content"))
        )
        turns.append((str(index) if selected == 0 else f"{index}.{selected}", role, parts, None))
    started = data.get("createdAt")
    last = data.get("userLastMessagedAt")
    transcript = linear_transcript(
        "lmstudio",
        session_id,
        thread_id,
        turns,
        title = str(data.get("name") or ""),
        default_title = "LM Studio chat",
        created_ms = started if isinstance(started, int) else created,
        updated_ms = max(last if isinstance(last, int) else 0, updated),
    )
    if selections:
        transcript.revision = "v" + "_".join(selections)
        transcript.inherited = sum(1 for turn in turns[:first_choice] if turn[2])
    return transcript


SOURCE = Source(
    key = "lmstudio",
    label = "LM Studio",
    home_env = ("UNSLOTH_LMSTUDIO_HOME",),
    default_home = ".lmstudio",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name.split(".", 1)[0],
    locate = _locate,
)
