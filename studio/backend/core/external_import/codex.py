# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Codex text comes from message events or completed items; response_item is injected context, except ! shell."""

from __future__ import annotations

import base64
import binascii
import json
import re
from itertools import islice
from pathlib import Path

from core.external_import import (
    NO_FOLDER,
    Source,
    SourceProject,
    Transcript,
    clean_text,
    display_name,
    file_stamp,
    file_times_ms,
    first_user_text,
    folder_name,
    iso_ms,
    project_root,
    read_jsonl,
    session_id_of,
    stable_id,
    title_from,
    tool_call,
)
from utils.device_sync_settings import sniff_image_type
from utils.paths import auth_root

_UNKNOWN_FOLDER = "unknown-folder"


_META: dict[Path, dict] = {}
# {home: {rollout id: path}} for fork bases, built once per list_projects run.
_BY_ROLLOUT_ID: dict[Path, dict[str, Path]] = {}
_NAMES: dict[Path, dict[str, list[str]]] = {}
_NAMES_TAIL_BYTES = 8 << 20
_SUBAGENT = re.compile(rb'"source"\s*:\s*\{\s*"subagent"')
_SHELL = re.compile(
    r"<user_shell_command>\n<command>\n(.*?)\n</command>\n<result>\nExit code: (-?\d+)\n"
    r"(?:.*?\n)?Output:\n(.*)\n</result>\n</user_shell_command>",
    re.S,
)


def _meta(path: Path) -> dict:
    """The rollout's session_meta payload ({} when the file cannot say), cached per path."""
    if path not in _META:
        try:
            first = next(islice(read_jsonl(path), 1), {})
        except (OSError, ImportError):
            first = {}
        payload = first.get("payload") if first.get("type") == "session_meta" else None
        payload = payload if isinstance(payload, dict) else {}
        # Only what is read below: the payload also carries the full base instructions.
        _META[path] = {
            k: payload[k]
            for k in ("id", "cwd", "source", "history_base", "history_mode")
            if k in payload
        }
    return _META[path]


def _rollouts(home: Path) -> list[Path]:
    # archived_sessions holds threads archived in Codex; a rollout in both counts once.
    found: dict[str, Path] = {}
    for root in (home / "archived_sessions", home / "sessions"):
        if root.is_dir():
            for path in root.rglob("rollout-*.jsonl*"):
                if path.name.endswith((".jsonl", ".jsonl.zst")):
                    found[session_id_of(path)] = path
    return sorted(found.values(), key = lambda p: p.name)


def _rollout_id(path: Path) -> str:
    """``rollout-<YYYY-MM-DDThh-mm-ss>-<thread id>[_<rollout id>]``: a revert names its own rollout."""
    return session_id_of(path)[len("rollout-YYYY-MM-DDThh-mm-ss-") :].rsplit("_", 1)[-1]


def _rollout_path(home: Path, rollout: str) -> Path | None:
    """The first rollout (by name) with this id; rescans if it is new or moved since the last scan."""
    found = _BY_ROLLOUT_ID.get(home)
    path = found.get(rollout) if found is not None else None
    if path is None or not path.is_file():
        found = {}
        for candidate in _rollouts(home):
            found.setdefault(_rollout_id(candidate), candidate)
        _BY_ROLLOUT_ID[home] = found
        path = found.get(rollout)
    return path


def _thread_id(path: Path) -> str:
    return str(_meta(path).get("id") or session_id_of(path))


def count_sessions(home: Path) -> int:
    threads: dict[str, Path] = {}
    for path in _rollouts(home):
        name = session_id_of(path)[len("rollout-YYYY-MM-DDThh-mm-ss-") :]
        threads[name.split("_", 1)[0]] = path
    return sum(not _is_subagent(path) for path in threads.values())


def _is_subagent(path: Path) -> bool:
    if path.suffix != ".jsonl":
        return False
    try:
        with path.open("rb") as handle:
            return _SUBAGENT.search(handle.read(4096)) is not None
    except OSError:
        return False


def _by_thread(home: Path) -> dict[str, list[Path]]:
    """Rollouts per Codex thread, oldest first: a revert writes a new file under the same id."""
    threads: dict[str, list[Path]] = {}
    for path in _rollouts(home):
        threads.setdefault(_thread_id(path), []).append(path)
    return threads


def _home_of(path: Path) -> Path | None:
    return next(
        (p.parent for p in path.parents if p.name in ("sessions", "archived_sessions")), None
    )


def _thread_names(home: Path | None) -> dict[str, list[str]]:
    """{thread id: names oldest first} from Codex's append-only title index; the newest is current."""
    if home is None:
        return {}
    if home not in _NAMES:
        names: dict[str, list[str]] = {}
        try:
            with (home / "session_index.jsonl").open("rb") as handle:
                size = handle.seek(0, 2)
                handle.seek(max(0, size - _NAMES_TAIL_BYTES))
                lines = handle.read().splitlines()
            for line in lines[1:] if size > _NAMES_TAIL_BYTES else lines:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and str(entry.get("thread_name") or "").strip():
                    names.setdefault(str(entry.get("id")), []).append(
                        str(entry["thread_name"]).strip()
                    )
        except OSError:
            pass
        _NAMES[home] = names
    return _NAMES[home]


def list_projects(home: Path) -> list[SourceProject]:
    _META.clear()
    _BY_ROLLOUT_ID.clear()
    _NAMES.clear()
    projects: dict[str, SourceProject] = {}
    for paths in _by_thread(home).values():
        path = paths[-1]  # the thread's current state
        meta = _meta(path)
        # Subagent threads repeat work their parent already shows.
        source = meta.get("source")
        if isinstance(source, dict) and "subagent" in source:
            continue
        # The raw folder is the identity (hashed into the project id); "a-b" and "a/b" stay apart.
        cwd = str(meta.get("cwd") or "")
        folder = project_root(cwd)
        slug = folder or _UNKNOWN_FOLDER
        project = projects.get(slug)
        if project is None:
            project = projects[slug] = SourceProject(
                slug,
                folder_name(folder) if folder else NO_FOLDER,
                [],
                legacy_name = display_name(re.sub(r"[^A-Za-z0-9]+", "-", slug)),
            )
        project.sessions.append(path)
        if (cwd or _UNKNOWN_FOLDER) != slug:
            project.moved_from[path] = cwd or _UNKNOWN_FOLDER
    return list(projects.values())


def _records(path: Path, seen: frozenset[Path] = frozenset()) -> list[tuple[str, int, dict]]:
    """A fork's prefix comes from the rollout named by ``history_base.thread_id``, not session_meta.id."""
    resolved = path.resolve(strict = False)
    if resolved in seen:
        return []
    own = list(read_jsonl(path))
    origin = session_id_of(path)
    tagged = []
    for index, record in enumerate(own):
        raw_ordinal = record.get("ordinal")
        ordinal = (
            raw_ordinal
            if isinstance(raw_ordinal, int) and not isinstance(raw_ordinal, bool)
            else index
        )
        tagged.append((origin, ordinal, record))
    base = _meta(path).get("history_base")
    if not isinstance(base, dict):
        return tagged
    home = _home_of(path)
    rollout = str(base.get("thread_id"))
    base_path = _rollout_path(home, rollout) if home else None
    if base_path is None or base_path == path:
        return tagged  # base rollout deleted: the tail is all there is
    cut = base.get("end_ordinal_exclusive")
    has_cut = isinstance(cut, int) and not isinstance(cut, bool)
    prefix = [t for t in _records(base_path, seen | {resolved}) if not has_cut or t[1] < cut]
    return prefix + tagged


def _mime(data: str) -> str | None:
    try:
        return sniff_image_type(base64.b64decode(data[:16]))
    except (binascii.Error, ValueError):
        return None


def _image(url) -> dict | None:
    head, _, data = str(url or "").partition(";base64,")
    mime = head.removeprefix("data:")
    # view_image sends the file's bytes as application/octet-stream.
    mime = mime if mime.startswith("image/") else _mime(data)
    return {"data": data, "mimeType": mime} if head.startswith("data:") and data and mime else None


def _output(output) -> str | dict:
    if not isinstance(output, list):
        return clean_text(output) if isinstance(output, str) else ""
    items = [item for item in output if isinstance(item, dict)]
    text = clean_text("\n\n".join(item.get("text") or "" for item in items))
    images = [
        image
        for item in items
        if item.get("type") == "input_image" and (image := _image(item.get("image_url")))
    ]
    return {"text": text, "images": images} if images else text


def _call(payload: dict, message_id: str) -> dict:
    raw = payload.get("arguments") if payload["type"] == "function_call" else payload.get("input")
    try:
        args = json.loads(raw) if payload["type"] == "function_call" else {"input": raw}
    except (TypeError, ValueError):
        args = {"input": raw}
    return tool_call(
        str(payload.get("call_id") or message_id),
        {"name": payload.get("name"), "input": args},
    )


def _turn(text: str, images: list[str]) -> list[dict]:
    text = clean_text(text)
    return [{"type": "image", "image": url} for url in images] + (
        [{"type": "text", "text": text}] if text else []
    )


def _shell(record: str) -> str | None:
    match = _SHELL.fullmatch(record.strip())
    if match is None:
        return None
    command, code, output = match.groups()
    output = output.strip("\n")
    fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", output)), default = 0))
    text = f"!{command}" + (f"\n\n{fence}\n{output}\n{fence}" if output.strip() else "")
    return text + (f"\n\nCommand exited with code {code}" if code != "0" else "")


def _prompt_text(line: dict) -> str | None:
    payload = line.get("payload")
    if not isinstance(payload, dict):
        return None
    if (line.get("type"), payload.get("type")) == ("event_msg", "user_message"):
        return str(payload.get("message") or "").strip()
    item = payload.get("item")
    if isinstance(item, dict) and item.get("type") == "UserMessage":
        content = [part for part in item.get("content") or [] if isinstance(part, dict)]
        return "".join(str(part.get("text") or "") for part in content).strip()
    return None


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    file_created, file_updated = file_times_ms(path)
    revision = session_id_of(path)
    messages: list[dict] = []
    inherited = 0
    open_calls: dict[str, dict] = {}
    reread: set[str] = set()
    images: list[str] = []
    pictured: set[str] = set()
    made: set[str] = set()
    shells: set[str] = set()
    ends = [0]
    drawn = [0]
    records = _records(path)
    for position, (origin, ordinal, line) in enumerate(records):
        payload = line.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = (line.get("type"), payload.get("type"))
        # Reverts keep inherited message ids; forks get new ones, as ids are unique across threads.
        message_id = stable_id("codex", session_id, origin, str(ordinal), length = 16)
        item = payload.get("item") if kind == ("event_msg", "item_completed") else None
        if kind == ("response_item", "message") and payload.get("role") == "user":
            content = [part for part in payload.get("content") or [] if isinstance(part, dict)]
            text = "".join(str(part.get("text") or "") for part in content)
            meta = payload.get("internal_chat_message_metadata_passthrough")
            kinds = meta.get("content_item_kinds") if isinstance(meta, dict) else None
            # A pasted record is a prompt: newer rollouts tag its kinds; older ones may repeat it in the next event.
            typed = isinstance(kinds, list) and "shell.user_command" not in kinds
            following = records[position + 1][2] if position + 1 < len(records) else {}
            if not isinstance(kinds, list) and _prompt_text(following) == text.strip():
                typed = True
            if typed or (shell := _shell(text)) is None:
                images = [
                    str(part["image_url"])
                    for part in content
                    if part.get("type") == "input_image"
                    and str(part.get("image_url") or "").startswith("data:image/")
                ]
                continue
            # Kept verbatim: blank lines in a command or its output are part of it.
            role, parts = "user", [{"type": "text", "text": shell}]
            shells.add(message_id)
        elif kind in (("event_msg", "user_message"), ("event_msg", "agent_message")):
            role = "user" if payload["type"] == "user_message" else "assistant"
            attached = payload.get("images") or payload.get("local_images")
            parts = _turn(str(payload.get("message") or ""), images if attached else [])
        elif isinstance(item, dict) and item.get("type") in ("UserMessage", "AgentMessage"):
            role = "user" if item["type"] == "UserMessage" else "assistant"
            content = [part for part in item.get("content") or [] if isinstance(part, dict)]
            text = "".join(str(part.get("text") or "") for part in content)
            attached = any(part.get("type") in ("image", "local_image") for part in content)
            parts = _turn(text, images if attached else [])
        elif kind in (("response_item", "function_call"), ("response_item", "custom_tool_call")):
            role, parts = "assistant", [_call(payload, message_id)]
            open_calls[parts[0]["toolCallId"]] = parts[0]
        elif kind in (
            ("response_item", "function_call_output"),
            ("response_item", "custom_tool_call_output"),
        ):
            call = open_calls.pop(str(payload.get("call_id")), None)
            result = _output(payload.get("output"))
            if call is not None:
                # An empty output is still a finished call; Studio replays "" differently from none.
                call["result"] = result
            continue
        elif kind == ("response_item", "image_generation_call") and payload.get("result"):
            image = str(payload["result"])
            role, parts = (
                "assistant",
                [
                    {
                        **tool_call(
                            str(payload.get("id") or message_id),
                            {
                                "name": "image_generation",
                                "input": {
                                    "prompt": str(payload.get("revised_prompt") or ""),
                                    "_server_tool": True,
                                },
                            },
                        ),
                        "result": {"image_b64": image, "image_mime": _mime(image) or "image/png"},
                    }
                ],
            )
            made.add(message_id)
        else:
            continue
        if not parts:
            continue
        if item is not None:
            reread.add(message_id)
        timestamp = iso_ms(line.get("timestamp"))
        inherited += origin != revision
        messages.append(
            {
                "id": message_id,
                "threadId": thread_id,
                "parentId": messages[-1]["id"] if messages else None,
                "role": role,
                "content": parts,
                "createdAt": timestamp if timestamp is not None else file_created + position,
                "metadata": {"importedFrom": "codex", "codexSessionId": session_id},
            }
        )
        images = []
        if parts[-1]["type"] == "image" or message_id in made:
            pictured.add(message_id)
        else:
            ends.append(len(messages))
        if message_id not in made:
            drawn.append(len(messages))
    # Keyed on the file's own mode: a deleted base rollout must not drop the tag.
    if reread or _meta(path).get("history_mode") == "paginated":
        revision = f"{revision}:items"
    base = revision.partition(":")[0]
    # An ":images" mark predates generated images.
    earlier = {revision: ends, f"{base}:images": drawn} if made else {revision: ends}
    prompts = [m for m in messages if m["id"] not in shells]
    fallback = title_from(first_user_text(prompts) or first_user_text(messages), "Codex session")
    names = [title_from(name, "") for name in _thread_names(_home_of(path)).get(session_id, [])]
    tag = "shell" if shells else "generated" if made else "images" if pictured else ""
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = names[-1] if names else fallback,
        auto_titles = frozenset({fallback, title_from(first_user_text(messages), ""), *names}),
        created_at_ms = messages[0]["createdAt"] if messages else file_created,
        updated_at_ms = max(messages[-1]["createdAt"] if messages else 0, file_updated),
        messages = messages,
        revision = f"{base}:{tag}" if tag else revision,
        inherited = inherited,
        reread = frozenset(shells or reread | pictured),
        skipped = {
            reader: frozenset(shells | ids)
            for reader, ids in (("", reread | pictured), ("items", pictured), ("images", made))
        }
        if shells
        else {},
        earlier = earlier if pictured and not shells else {},
    )


def _stamp(path: Path) -> tuple | None:
    home = _home_of(path)
    stamps: list = [_thread_names(home).get(_thread_id(path), [])]
    seen: set[Path] = set()
    current: Path | None = path
    while current is not None and current not in seen:
        seen.add(current)
        if (stamp := file_stamp(current)) is None:
            return None
        meta = _meta(current)
        stamps.append((current, stamp, meta))
        base, home = meta.get("history_base"), _home_of(current)
        current = (
            _rollout_path(home, str(base.get("thread_id")))
            if home and isinstance(base, dict)
            else None
        )
    return tuple(stamps)


SOURCE = Source(
    key = "codex",
    label = "Codex",
    home_env = ("CODEX_HOME",),
    default_home = ".codex",
    list_projects = list_projects,
    read_transcript = read_transcript,
    session_key = _thread_id,
    stamp = _stamp,
    count_sessions = count_sessions,
    managed_homes = lambda: [auth_root() / "agents" / "codex"],
)
