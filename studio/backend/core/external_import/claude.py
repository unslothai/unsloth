# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.external_import import (
    NO_FOLDER,
    Source,
    SourceProject,
    Transcript,
    clean_text,
    dashed,
    display_name,
    file_stamp,
    file_times_ms,
    first_user_text,
    folder_name,
    iso_ms,
    project_root,
    read_jsonl,
    stable_id,
    title_from,
    tool_call,
)

# Not anchored: Claude Code pads these tags with whitespace.
_COMMAND = re.compile(r"<command-(?:name|message|args)>")
_TYPED_COMMAND = re.compile(r"<command-(name|args)>(.*?)</command-\1>", re.DOTALL)
_LOCAL_STDOUT = re.compile(r"</?local-command-stdout>")
_INJECTED = re.compile(
    r"<(system-reminder|local-command-caveat)>.*?</\1>|^\s*\[Request interrupted by user[^\]]*\]\s*$",
    re.DOTALL | re.MULTILINE,
)
_BASH_INPUT = re.compile(r"<bash-input>(.*?)</bash-input>", re.DOTALL)
_BASH_OUTPUT = re.compile(r"<bash-(?:stdout|stderr)>(.*?)</bash-(?:stdout|stderr)>", re.DOTALL)
_TASK_NOTIFICATION = re.compile(r"^\s*<task-notification>")
_REVISION = "queued"
NO_FOLDER_SLUG = "no-folder"


def _read_cwd(path: Path) -> str:
    cwd = relocated = ""
    with path.open("rb") as handle:
        for line in handle:
            if (not cwd and b'"cwd"' in line) or b'"relocatedCwd"' in line:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("type") == "relocated" and record.get("relocatedCwd"):
                    relocated = str(record["relocatedCwd"])
                elif not cwd and isinstance(record.get("cwd"), str):
                    cwd = record["cwd"]
    return relocated or cwd


@lru_cache(maxsize = 16384)
def _known_cwd(path: Path, stamp: tuple) -> str:
    return _read_cwd(path)


def _session_cwd(path: Path) -> str:
    stamp = file_stamp(path)
    try:
        return _known_cwd(path, stamp) if stamp else _read_cwd(path)
    except OSError:
        return ""


def _is_session(path: Path) -> bool:
    return path.suffix == ".jsonl" and not path.name.startswith("agent-") and path.is_file()


def list_projects(home: Path) -> list[SourceProject]:
    root = home / "projects"
    if not root.is_dir():
        return []
    projects: dict[str, SourceProject] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        for session in sorted(p for p in entry.iterdir() if _is_session(p)):
            cwd = _session_cwd(session)
            folder = project_root(cwd) if cwd else ""
            if folder is None:
                slug, name = NO_FOLDER_SLUG, NO_FOLDER
            elif folder and (folder != cwd or dashed(folder).lower() == entry.name.lower()):
                slug, name = dashed(folder), folder_name(folder)
            else:
                # The folder name stays the key, so projects from earlier builds keep their id.
                slug, name = entry.name, folder_name(cwd) if cwd else display_name(entry.name)
            project = projects.get(slug)
            if project is None:
                legacy = display_name(slug) if slug != NO_FOLDER_SLUG else ""
                project = projects[slug] = SourceProject(slug, name, [], legacy_name = legacy)
            project.sessions.append(session)
            if slug != entry.name:
                project.moved_from[session] = entry.name
    return list(projects.values())


def count_sessions(home: Path) -> int:
    root = home / "projects"
    if not root.is_dir():
        return 0
    return sum(
        1
        for entry in root.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
        for p in entry.iterdir()
        if _is_session(p)
    )


def _user_text(text: str, expanded: bool) -> str:
    # Only commands that expanded into a prompt are the user's.
    if _COMMAND.search(text):
        if not expanded:
            return ""
        return clean_text(" ".join(value.strip() for _, value in _TYPED_COMMAND.findall(text)))
    return clean_text(_LOCAL_STDOUT.split(text)[0])


def _shell_turn(text: str) -> str:
    text = _INJECTED.sub("", text)
    if typed := _BASH_INPUT.search(text):
        output = "\n".join(o.strip() for o in _BASH_OUTPUT.findall(text) if o.strip())
        return f"!{typed.group(1).strip()}" + (f"\n\n```\n{output}\n```" if output else "")
    if _BASH_OUTPUT.search(text) and not _BASH_OUTPUT.sub("", text).strip():
        output = "\n".join(o.strip() for o in _BASH_OUTPUT.findall(text) if o.strip())
        return f"```\n{output}\n```" if output else ""
    return clean_text(text)


def _queued_prompt(attachment: Any) -> str | list | None:
    if not isinstance(attachment, dict) or attachment.get("type") != "queued_command":
        return None
    origin = attachment.get("origin")
    if isinstance(origin, dict) and origin.get("kind") != "human":
        return None
    if attachment.get("commandMode") != "prompt" or attachment.get("isMeta"):
        return None
    prompt = attachment.get("prompt")
    return prompt if isinstance(prompt, (str, list)) else None


def _visible(parts: list[dict], record: dict) -> list[dict]:
    if record.get("type") != "user":
        return parts
    origin = record.get("origin")
    if isinstance(origin, dict) and origin.get("kind") == "task-notification":
        return []
    visible = []
    for part in parts:
        if part.get("type") == "text":
            if _TASK_NOTIFICATION.match(part["text"]):
                continue
            part = {**part, "text": _shell_turn(part["text"])}
            if not part["text"]:
                continue
        visible.append(part)
    return visible


def _image(block: dict) -> dict | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    media = str(source.get("media_type") or "")
    if source.get("type") == "base64" and media.startswith("image/") and source.get("data"):
        return {"data": str(source["data"]), "mimeType": media}
    return None


def _result(content: Any) -> str | dict:
    if not isinstance(content, list):
        return clean_text(content) if isinstance(content, str) else ""
    blocks = [block for block in content if isinstance(block, dict)]
    text = clean_text(
        "\n\n".join(block.get("text") or "" for block in blocks if block.get("type") == "text")
    )
    images = [
        image for block in blocks if block.get("type") == "image" and (image := _image(block))
    ]
    return {"text": text, "images": images} if images else text


def _parts(
    record: dict, message_id: str, expanded: bool
) -> tuple[list[dict], dict[str, str | dict], bool]:
    """Returns (parts, {tool_use_id: result}, whether revision "" kept the record)."""
    content = record.get("message", {}).get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [], {}, False
    user = record.get("type") == "user"
    parts, results, legacy = [], {}, False
    for position, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            raw = block.get("text") or ""
            text = _user_text(raw, expanded) if user else clean_text(raw)
            if text:
                parts.append({"type": "text", "text": text})
                legacy = legacy or not (user and _COMMAND.search(raw))
        elif kind == "image" and user and (image := _image(block)):
            parts.append(
                {"type": "image", "image": f"data:{image['mimeType']};base64,{image['data']}"}
            )
        elif kind == "tool_use" and not user:
            legacy = True
            parts.append(tool_call(str(block.get("id") or f"{message_id}-{position}"), block))
        elif kind == "tool_result" and user and block.get("tool_use_id"):
            # empty output still marks a finished call; Studio replays "" differently from none
            results[str(block["tool_use_id"])] = _result(block.get("content"))
    return parts, results, legacy


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    file_created, file_updated = file_times_ms(path)
    # File order preserves the append-only import ledger.
    records: list[tuple[dict[str, Any], int | None, int | None, bool]] = []
    parents: list[int | None] = []
    latest: dict[str, int] = {}
    # a line can be written before its parent; it waits for the parent's line.
    waiting: dict[str, list[int]] = {}
    previous_node = None
    expanded = set()
    # /rename beats the AI title, which keeps being appended; an empty rename clears it.
    custom_title = ai_title = ""
    titles = set()
    for line in read_jsonl(path):
        if line.get("type") == "custom-title":
            custom_title = str(line.get("customTitle") or "").strip()
            titles.add(title_from(custom_title, ""))
        elif line.get("type") == "ai-title" and str(line.get("aiTitle") or "").strip():
            ai_title = str(line["aiTitle"]).strip()
            titles.add(title_from(ai_title, ""))
        parent_uuid = str(line.get("parentUuid") or "")
        parent_node = latest.get(parent_uuid)
        node = None
        if line.get("uuid"):
            compacted = line.get("subtype") == "compact_boundary" and not line.get("parentUuid")
            if compacted:
                logical = str(line.get("logicalParentUuid") or "")
                parent_node = latest[logical] if logical in latest else previous_node
            node = len(parents)
            parents.append(parent_node)
            latest[str(line["uuid"])] = node
            for child in waiting.pop(str(line["uuid"]), ()):
                parents[child] = node
            if parent_node is None and parent_uuid:
                waiting.setdefault(parent_uuid, []).append(node)
            previous_node = node
        kind = line.get("type")
        if line.get("isMeta") and kind == "user":
            expanded.add(line.get("parentUuid"))
        if line.get("isSidechain") or line.get("isMeta"):
            continue
        if kind == "attachment":
            if not (prompt := _queued_prompt(line.get("attachment"))):
                continue
            line["type"] = "user"
            line["message"] = {"role": "user", "content": prompt}
        elif kind not in ("user", "assistant") or not isinstance(line.get("message"), dict):
            continue
        records.append((line, node, parent_node, kind == "attachment"))
    imported: dict[int, str] = {}
    forward: list[tuple[int, int]] = []
    # Parallel tool results hang off their own call; continue from the reply's last block.
    tail_of: dict[int, int] = {}
    active_reply = None
    active_blocks: list[int] = []
    open_calls: dict[str, dict] = {}
    messages: list[dict] = []
    legacy_ends = [0]
    command_ends = [0]
    note_ends = [0]
    first_prompt = ""
    for index, (record, node, parent_node, queued) in enumerate(records):
        if node is not None:
            parent_node = parents[node]
        uuid = str(record.get("uuid") or "")
        reply = record.get("message", {}).get("id") if record["type"] == "assistant" else None
        continues_reply = record["type"] == "assistant" and reply and reply == active_reply
        if continues_reply and active_blocks:
            ancestor, seen = parent_node, set()
            while ancestor is not None and ancestor not in imported and ancestor not in seen:
                seen.add(ancestor)
                ancestor = parents[ancestor]
            continues_reply = ancestor == active_blocks[-1]
        if not queued and not continues_reply:
            if active_blocks:
                tail_of.update((block, active_blocks[-1]) for block in active_blocks)
            active_reply = reply
            active_blocks = []
        message_id = stable_id("claude", session_id, uuid or f"index:{index}", length = 16)
        kept, results, legacy = _parts(record, message_id, uuid in expanded)
        for call_id, result in results.items():
            if call_id in open_calls:
                open_calls.pop(call_id)["result"] = result
        if not first_prompt and record["type"] == "user":
            first_prompt = next((p["text"] for p in kept if p["type"] == "text"), "")
        parts = _visible(kept, record)
        if kept and not queued:
            end = len(messages) + bool(parts)
            if legacy:
                legacy_ends.append(end)
            command_ends.append(end)
            if parts:
                note_ends.append(end)
        if not parts:
            continue
        open_calls.update((p["toolCallId"], p) for p in parts if p["type"] == "tool-call")
        # use the nearest imported ancestor so rewinds stay on their original branch.
        parent, seen = parent_node, set()
        while parent is not None and parent not in imported and parent not in seen:
            seen.add(parent)
            parent = parents[parent]
        if (
            node is not None
            and parent not in seen
            and ((queued and active_blocks) or (seen and max(seen) > node))
        ):
            forward.append((len(messages), node))
        parent = tail_of.get(parent, parent)
        timestamp = iso_ms(record.get("timestamp"))
        messages.append(
            {
                "id": message_id,
                "threadId": thread_id,
                "parentId": imported.get(parent) if parent is not None else None,
                "role": record["type"],
                "content": parts,
                "createdAt": timestamp if timestamp is not None else file_created + index,
                "metadata": {"importedFrom": "claude", "claudeSessionId": session_id},
            }
        )
        if node is not None:
            imported[node] = message_id
            if reply:
                active_blocks.append(node)
    if active_blocks:
        tail_of.update((block, active_blocks[-1]) for block in active_blocks)
    # A queued prompt can precede its parent in the file. Keep the ledger in file order.
    forward_parents = {}
    for index, node in forward:
        parent = parents[node]
        while parent is not None and parent not in imported:
            parent = parents[parent]
        if parent is None:
            continue
        message = messages[index]
        if parent > node or message["role"] == "user":
            message["parentId"] = imported[tail_of.get(parent, parent)]
        forward_parents[message["id"]] = message["parentId"]
    fallback = title_from(first_user_text(messages), "Claude session")
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = title_from(custom_title or ai_title, fallback),
        created_at_ms = messages[0]["createdAt"] if messages else file_created,
        updated_at_ms = max(messages[-1]["createdAt"] if messages else 0, file_updated),
        messages = messages,
        revision = _REVISION,
        forward_parents = forward_parents,
        earlier = {"": legacy_ends, "commands": command_ends, "notes": note_ends},
        auto_titles = frozenset(
            {fallback, title_from(first_prompt, "Claude session"), *titles} - {""}
        ),
    )


SOURCE = Source(
    key = "claude",
    label = "Claude",
    home_env = ("UNSLOTH_CLAUDE_HOME", "CLAUDE_CONFIG_DIR"),
    default_home = ".claude",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    stamp = file_stamp,
)
