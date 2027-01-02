# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Optional

from core.external_import.homes import Machine, elsewhere, here
from loggers import get_logger
from storage import studio_db
from utils.datasets.remote_images import is_network_share

_BLANK_LINE_RUN = re.compile(r"\n\n\n+")

logger = get_logger(__name__)

TITLE_MAX_CHARS = 120


@dataclass
class ImportSummary:
    projects: int = 0
    chats: int = 0
    new_chats: int = 0
    messages: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory = list)
    missing_documents: list[str] = field(default_factory = list)
    indexing_documents: dict[str, str] = field(default_factory = dict)  # {job id: name}
    cited_documents: set[str] = field(default_factory = set)
    new_chat_rows: dict[str, str] = field(default_factory = dict)
    new_project_rows: dict[str, str] = field(default_factory = dict)


@dataclass
class SourceProject:
    slug: Optional[str]
    name: str
    sessions: list[Path]
    instructions: str = ""
    archived: bool = False
    memory_mode: str = "default"
    # {session: slug an earlier build filed it under}; its chat moves here unless the user moved it.
    moved_from: dict[Path, str] = field(default_factory = dict)
    legacy_name: str = ""
    studio_db: Optional[Path] = None


@dataclass
class Transcript:
    session_id: str
    thread_id: str
    title: str
    created_at_ms: int
    updated_at_ms: int
    messages: list[dict]
    # First-prompt titles this or an earlier build derived: a stored one was never renamed in Studio.
    auto_titles: frozenset[str] = frozenset()
    thread: dict = field(default_factory = dict)
    # Source file (``:<tag>`` names the reader); a change re-bases at ``inherited``. ``reread``: ids untagged skipped.
    revision: str = ""
    inherited: int = 0
    reread: frozenset[str] = frozenset()
    skipped: dict[str, frozenset[str]] = field(default_factory = dict)
    # {older revision: index after its n-th turn}; resuming at turns would re-send edited ones.
    earlier: dict[str, list[int]] = field(default_factory = dict)
    # Monotonic source row ids (Hermes); the mark then holds the highest imported one.
    cursors: tuple[int, ...] = ()
    # Mutable histories (another Unsloth, Ollama) lose messages; the mark then holds the newest createdAt.
    by_time: bool = False
    # The source renumbers its messages; stored ones are recognised by createdAt and role.
    new_ids: bool = False
    # {message id: what an older reader stored}; a row still holding it is upgraded.
    superseded: dict[str, list[dict]] = field(default_factory = dict)
    on_new: Optional[Callable[[], None]] = None
    on_messages: Optional[Callable[[list[dict], list[dict], ImportSummary], None]] = None
    forward_parents: dict[str, str] = field(default_factory = dict)
    sidebar_id: Optional[str] = None


@dataclass(frozen = True)
class Source:
    # Ledger key and id prefix; changing it duplicates every imported chat.
    key: str
    label: str
    home_env: tuple[str, ...]
    default_home: str
    list_projects: Callable[[Path], list[SourceProject]]
    read_transcript: Callable[[Path, str, str], Transcript]
    count_sessions: Optional[Callable[[Path], int]] = None
    # Codex keys by session_meta.id: a revert writes a new file.
    session_key: Optional[Callable[[Path], str]] = None
    locate: Optional[Callable[[Machine], Path]] = None
    # False for another Unsloth, whose projects keep their names.
    prefix_projects: bool = True
    managed_homes: Optional[Callable[[], list[Path]]] = None
    # Outside state read_transcript uses; None if a change could go unseen. Unset if it also reads DB/attachments.
    stamp: Optional[Callable[[Path], Optional[tuple]]] = None
    # (project, is it new, {chat with new messages: is it new}, summary, what holds back indexing)
    copy_documents: Optional[
        Callable[[SourceProject, bool, dict[Path, bool], ImportSummary, threading.Semaphore], None]
    ] = None
    copy_sections: Optional[Callable[[Path, ImportSummary], None]] = None

    def session_id(self, path: Path) -> str:
        return self.session_key(path) if self.session_key else session_id_of(path)

    def session_count(self) -> int:
        if self.count_sessions is not None:
            return sum(self.count_sessions(home) for home in self.homes())
        return sum(len(project.sessions) for project in self.projects())

    def homes(self, override: Optional[Path] = None) -> list[Path]:
        if override is not None:
            return [self.home(override)]
        found: dict[Path, Path] = {}
        managed = [
            home for home in (self.managed_homes() if self.managed_homes else ()) if home.is_dir()
        ]
        other = [] if self._env_home() else [self._home_on(machine) for machine in elsewhere()]
        for home in (self.home(), *managed, *(home for home in other if home.is_dir())):
            found.setdefault(home.resolve(), home)
        return list(found.values())

    def projects(self, override: Optional[Path] = None) -> list[SourceProject]:
        listed = [self.list_projects(home) for home in self.homes(override)]
        if len(listed) == 1:
            return listed[0]
        # A thread in several homes is read from the home holding its most recently written copy.
        newest: dict[str, tuple[int, int]] = {}
        for index, projects in enumerate(listed):
            for path in (path for project in projects for path in project.sessions):
                try:
                    mtime = path.stat().st_mtime_ns
                except OSError:
                    mtime = -1
                key, stamp = self.session_id(path), (mtime, -index)
                newest[key] = max(newest.get(key, stamp), stamp)
        merged: dict[str, SourceProject] = {}
        for index, projects in enumerate(listed):
            for project in projects:
                sessions = [p for p in project.sessions if newest[self.session_id(p)][1] == -index]
                if not sessions:
                    continue
                into = merged.setdefault(
                    project.slug,
                    SourceProject(project.slug, project.name, [], legacy_name = project.legacy_name),
                )
                into.sessions.extend(sessions)
                into.instructions = into.instructions or project.instructions
                into.moved_from.update(
                    (p, slug) for p, slug in project.moved_from.items() if p in sessions
                )
        return list(merged.values())

    def home(self, override: Optional[Path] = None) -> Path:
        if override is not None:
            return Path(override).expanduser()
        return self._env_home() or self._home_on(here())

    def _env_home(self) -> Optional[Path]:
        found = next(
            (v for name in self.home_env if (v := (os.environ.get(name) or "").strip())), ""
        )
        return Path(found).expanduser() if found else None

    def _home_on(self, machine: Machine) -> Path:
        return self.locate(machine) if self.locate else machine.home / self.default_home


def stable_id(
    prefix: str,
    *parts: str,
    length: int = 12,
) -> str:
    digest = hashlib.sha1("\x00".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}-{digest[:length]}"


def project_id_for(source: Source, slug: str) -> str:
    return stable_id(source.key, slug)


def session_id_of(path: Path) -> str:
    # Not path.stem: Codex compresses old x.jsonl to x.jsonl.zst, same session.
    return path.name.split(".", 1)[0]


def thread_id_for(source: Source, session_id: str) -> str:
    return stable_id(f"{source.key}-thread", session_id)


def display_name(slug: str) -> str:
    """Dashes in a slug are lossy, so the real path is unknowable."""
    folded = re.sub("-+", "-", slug).strip("-")
    try:
        home = re.sub(r"[^A-Za-z0-9]+", "-", str(Path.home())).strip("-")
    except (OSError, RuntimeError):
        home = ""
    if home and folded.lower().startswith(f"{home.lower()}-"):
        return folded[len(home) + 1 :]
    return folded or slug


NO_FOLDER = "No folder"

# Per-chat folders desktop agent apps make, and temp folders: a project each would bury real ones.
_SCRATCH = re.compile(
    r"[/\\](?:Claude[/\\]scratch-workspaces|Documents[/\\]Codex|\.zeron[/\\]scratch"
    r"|AppData[/\\]Local[/\\]Temp)[/\\]|^(?:/private)?/var/folders/|^/(?:private/)?tmp/",
    re.IGNORECASE,
)
_CLAUDE_WORKTREE = re.compile(r"^(.+?)[/\\]\.claude[/\\]worktrees[/\\][^/\\]+(.*)$")
_GITDIR = re.compile(r"gitdir:\s*(.+?)[/\\]\.git[/\\]worktrees[/\\]")


_DRIVE = re.compile(r"^(?:\\\\\?\\)?([A-Za-z]):[\\/]+")


def dashed(path: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", path)


def one_spelling(cwd: str) -> str:
    match = _DRIVE.match(cwd)
    if match is None:
        return cwd
    rest = cwd[match.end() :].replace("/", "\\").rstrip("\\")
    return f"{match[1].upper()}:\\{rest}"


def project_root(cwd: str) -> Optional[str]:
    """None for a scratch folder; a linked worktree joins its checkout."""
    cwd = one_spelling(cwd)
    if not cwd or _SCRATCH.search(cwd):
        return None
    if is_network_share(cwd):
        return cwd  # looking inside would sign in to whatever server a chat names
    if match := _CLAUDE_WORKTREE.match(cwd):
        return match.group(1) + match.group(2)
    try:
        dot_git = Path(cwd) / ".git"
        if dot_git.is_file():
            with dot_git.open(encoding = "utf-8", errors = "replace") as handle:
                if match := _GITDIR.match(handle.read(4096).strip()):
                    return match.group(1)
    except OSError:
        pass
    return cwd


def respelled(cwd: str, folder: Optional[str]) -> Optional[str]:
    return cwd if folder and cwd != folder == one_spelling(cwd) else None


def folder_name(path: str) -> str:
    try:
        relative = Path(path).relative_to(Path.home())
    except (ValueError, RuntimeError):
        return path
    return str(relative) if str(relative) != "." else "Home"


def title_from(text: str, default: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not first_line:
        return default
    if len(first_line) <= TITLE_MAX_CHARS:
        return first_line
    return first_line[: TITLE_MAX_CHARS - 1].rstrip() + "…"


def file_times_ms(path: Path) -> tuple[int, int]:
    info = path.stat()
    created = getattr(info, "st_birthtime", None) or info.st_ctime
    return int(created * 1000), int(max(info.st_mtime, created) * 1000)


# A file written this recently may be written again without its times moving (FAT keeps 2 s steps).
_STAMP_SETTLE_NS = 3 * 10**9


def file_stamp(path: Path) -> Optional[tuple]:
    """() if the file is missing, None while another write could go unseen."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return ()
    except OSError:
        return None
    if info.st_mtime_ns > time.time_ns() - _STAMP_SETTLE_NS:
        return None
    # The inode and ctime catch a same-size replacement that kept the old modification time.
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _zstd_reader(raw):
    """(stream, mid-read decode errors): each backend has its own ZstdError; a truncated frame is EOFError."""
    try:
        # novermin -- 3.14; the ImportError fallbacks below are the guard, which vermin cannot see.
        from compression import zstd  # novermin
    except ImportError:
        try:
            from backports import zstd
        except ImportError:
            import zstandard  # ImportError here means the caller skips the file
            return zstandard.ZstdDecompressor().stream_reader(raw), (EOFError, zstandard.ZstdError)
    return zstd.ZstdFile(raw), (EOFError, zstd.ZstdError)


def read_jsonl(path: Path) -> Iterator[dict]:
    """A half-written last line is normal for a live session."""
    with path.open("rb") as raw:
        # Plain files catch nothing: the except clause also runs on GeneratorExit for every early close.
        stream, corrupt = _zstd_reader(raw) if path.suffix in (".zst", ".zstd") else (raw, ())
        try:
            for line in io.TextIOWrapper(stream, encoding = "utf-8", errors = "replace"):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    yield record
        except corrupt as exc:
            logger.warning("external_import_corrupt_archive", path = str(path), error = str(exc))


def iso_ms(value) -> Optional[int]:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo = timezone.utc)
    return int(parsed.timestamp() * 1000)


def clean_text(text: str) -> str:
    return _BLANK_LINE_RUN.sub("\n\n", text).strip()


def tool_call(tool_id: str, block: dict) -> dict:
    arguments = block.get("input")
    return {
        "type": "tool-call",
        "toolCallId": tool_id,
        "toolName": str(block.get("name") or "unknown"),
        "args": arguments if isinstance(arguments, dict) else {},
    }


def folder_projects(sessions: list[tuple[Path, str]]) -> list[SourceProject]:
    projects: dict[str, SourceProject] = {}
    for path, cwd in sessions:
        folder = project_root(cwd)
        slug = folder or "unknown-folder"
        if slug not in projects:
            projects[slug] = SourceProject(slug, folder_name(folder) if folder else NO_FOLDER, [])
        projects[slug].sessions.append(path)
        if earlier := respelled(cwd, folder):
            projects[slug].moved_from[path] = earlier
    return list(projects.values())


def linear_transcript(
    source_key: str,
    session_id: str,
    thread_id: str,
    turns: list[tuple[str, str, list[dict], Optional[int]]],
    *,
    title: str,
    default_title: str,
    created_ms: int,
    updated_ms: int,
) -> Transcript:
    messages: list[dict] = []
    for index, (message_id, role, parts, created) in enumerate(turns):
        if not parts or role not in ("user", "assistant"):
            continue
        messages.append(
            {
                "id": stable_id(source_key, session_id, message_id, length = 16),
                "threadId": thread_id,
                "parentId": messages[-1]["id"] if messages else None,
                "role": role,
                "content": parts,
                "createdAt": int(created)
                if isinstance(created, (int, float))
                else created_ms + index,
                "metadata": {"importedFrom": source_key, f"{source_key}SessionId": session_id},
            }
        )
    fallback = title_from(first_user_text(messages), default_title)
    return Transcript(
        session_id = session_id,
        thread_id = thread_id,
        title = title_from(title, fallback),
        created_at_ms = messages[0]["createdAt"] if messages else created_ms,
        updated_at_ms = max(messages[-1]["createdAt"] if messages else 0, updated_ms),
        messages = messages,
        auto_titles = frozenset({fallback}),
    )


def text_part(text: object) -> list[dict]:
    cleaned = clean_text(text) if isinstance(text, str) else ""
    return [{"type": "text", "text": cleaned}] if cleaned else []


def fenced(output: str) -> str:
    """Command output as a code block, its fence longer than any run of backticks inside."""
    fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", output)), default = 0))
    return f"{fence}\n{output}\n{fence}"


def with_reasoning(parts: list[dict], reasoning: object) -> list[dict]:
    """Thinking alone adds no turn: a re-import counts turns, and earlier builds skipped those."""
    cleaned = clean_text(reasoning) if isinstance(reasoning, str) else ""
    return [{"type": "reasoning", "text": cleaned}, *parts] if cleaned and parts else parts


def first_user_text(messages: list[dict]) -> str:
    return next(
        (
            part["text"]
            for message in messages
            if message["role"] == "user"
            for part in message["content"]
            if part.get("type") == "text"
        ),
        "",
    )


def _thread_row(
    transcript: Transcript, existing: dict, project_id: Optional[str], moved_from: Optional[str]
) -> dict:
    # Upsert nulls unset columns; stored row is the base, so sandbox, compare, fork survive.
    title = existing.get("title")
    if not title or title in transcript.auto_titles:
        title = transcript.title
    if not existing or (moved_from and existing.get("projectId") == moved_from):
        project = project_id
    else:
        project = existing.get("projectId")  # None for a chat the user moved to Recents
    base = existing or transcript.thread
    return {
        **base,
        "id": transcript.thread_id,
        "title": title,
        # An empty model id lets the user pick one when they continue the chat.
        "modelType": base.get("modelType") or "base",
        "modelId": base.get("modelId") or "",
        "projectId": project,
        "archived": bool(base.get("archived")),
        "createdAt": existing.get("createdAt") or transcript.created_at_ms,
        "updatedAt": max(transcript.updated_at_ms, int(existing.get("updatedAt") or 0)),
    }


def _reread_messages(
    transcript: Transcript, turns: int, revision: str, stored: list[dict]
) -> list[dict]:
    reread = transcript.skipped.get(revision.partition(":")[2], transcript.reread)
    old = [m for m in transcript.messages if m["id"] not in reread]
    if revision.partition(":")[0] == transcript.revision.partition(":")[0]:
        start = turns
    else:
        start = sum(m["id"] not in reread for m in transcript.messages[: transcript.inherited])
    fresh = reread | {m["id"] for m in old[start:]}
    rows = {m["id"]: m for m in stored}
    late = {m["id"]: m for m in _late_tool_results(transcript, stored)}
    pending = []
    for message in transcript.messages:
        row = rows.get(message["id"])
        if row is None:
            if message["id"] in fresh:
                pending.append(message)
        elif row.get("parentId") != message.get("parentId"):
            pending.append({**late.get(row["id"], row), "parentId": message.get("parentId")})
    return pending


def _reader(revision: str) -> str:
    # ":images" and ":generated" only mark image turns; both read completed items like ":items".
    tag = revision.partition(":")[2]
    return "items" if tag in ("images", "generated") else tag


def _undone_ids(revision: str) -> frozenset[int]:
    if not revision.startswith("id:"):
        return frozenset()
    return frozenset(int(part) for part in revision[3:].split(",") if part.isdigit())


def _reseat_parent(
    parent: Optional[str], present: set[str], by_id: dict[str, dict]
) -> Optional[str]:
    seen = set()
    while parent and parent not in present and parent not in seen:
        seen.add(parent)
        parent = by_id.get(parent, {}).get("parentId")
    return None if parent in seen else parent


def _cursor_messages(
    transcript: Transcript, turns: int, revision: str, stored: list[dict]
) -> list[dict]:
    rows = {m["id"]: m for m in stored}
    present = set(rows)
    by_id = {m["id"]: m for m in transcript.messages}
    late = {m["id"]: m for m in _late_tool_results(transcript, stored)}
    superseded = {m["id"]: m for m in _superseded_rows(transcript, stored)}
    is_cursor_mark = revision == "id" or revision.startswith("id:")
    revision_changed = revision != transcript.revision
    reactivated = (
        _undone_ids(revision) - _undone_ids(transcript.revision)
        if is_cursor_mark and revision_changed
        else frozenset()
    )
    # Legacy marks ("" or "undo<max>") count turns; if history changed, re-add rather than drop.
    curr_undone = _undone_ids(transcript.revision)
    legacy_undo_max = (
        int(revision[4:])
        if not is_cursor_mark and revision.startswith("undo") and revision[4:].isdigit()
        else None
    )
    ids = set(by_id)
    same_legacy_undo = (
        legacy_undo_max is not None
        and max(curr_undone, default = None) == legacy_undo_max
        and not any(m["id"] in rows for m in transcript.messages[turns:])
        and not any(
            (m.get("metadata") or {}).get("importedFrom") and m["id"] not in ids for m in stored
        )
    )
    positional_legacy = (revision == "" and transcript.revision == "id") or same_legacy_undo
    legacy_start = turns if positional_legacy else min(turns, transcript.inherited)
    pending = []
    for index, (message, cursor) in enumerate(zip(transcript.messages, transcript.cursors)):
        row = rows.get(message["id"])
        if row is not None:
            if revision_changed:
                parent = _reseat_parent(message.get("parentId"), present, by_id)
                if row.get("parentId") != parent:
                    base = superseded.get(row["id"], late.get(row["id"], row))
                    pending.append({**base, "parentId": parent})
            continue
        should_import = (
            (cursor > turns or cursor in reactivated)
            if is_cursor_mark
            else (
                index >= legacy_start
                or (
                    not positional_legacy
                    and legacy_undo_max is not None
                    and cursor <= legacy_undo_max
                )
            )
        )
        if should_import:
            parent = _reseat_parent(message.get("parentId"), present, by_id)
            pending.append({**message, "parentId": parent})
            present.add(message["id"])
    return pending


def _pending_messages(
    transcript: Transcript, existing: bool, stored: list[dict], mark: Optional[tuple[int, str]]
) -> list[dict]:
    # Only turns past the ledger count are new; a message deleted in Studio leaves no row.
    if not existing:
        return list(transcript.messages)
    if mark is None:
        # No rows and no mark = shell thread from an interrupted import.
        return [] if stored else list(transcript.messages)
    turns, revision = mark
    if transcript.cursors:
        return _cursor_messages(transcript, turns, revision, stored)
    if transcript.by_time and revision == transcript.revision:
        pending = [m for m in transcript.messages if m["createdAt"] > turns]
    elif revision == transcript.revision:
        pending = transcript.messages[turns:]
    elif revision in transcript.earlier:
        ends = transcript.earlier[revision]
        pending = transcript.messages[ends[min(turns, len(ends) - 1)] :]
    # ":shell" reads everything, so a revert that drops the tag has nothing to backfill.
    elif _reader(revision) not in (_reader(transcript.revision), "shell"):
        pending = _reread_messages(transcript, turns, revision, stored)
    elif revision.partition(":")[0] == transcript.revision.partition(":")[0]:
        pending = transcript.messages[turns:]
    else:
        pending = transcript.messages[transcript.inherited :]
    # Hang new turns off the nearest existing ancestor (frontend refuses a missing parent).
    present = {message["id"] for message in stored}
    if transcript.forward_parents:
        present.update(message["id"] for message in pending)
    by_id = {message["id"]: message for message in transcript.messages}
    reseated = []
    for message in pending:
        parent = _reseat_parent(message.get("parentId"), present, by_id)
        reseated.append({**message, "parentId": parent})
        present.add(message["id"])
    return reseated


def _with_stored_ids(messages: list[dict], stored: list[dict]) -> list[dict]:
    rows = {(m["createdAt"], m["role"]): m["id"] for m in stored}
    ids = {m["id"]: rows.get((m["createdAt"], m["role"]), m["id"]) for m in messages}
    return [{**m, "id": ids[m["id"]], "parentId": ids.get(m["parentId"])} for m in messages]


def _stale_result(part: dict, result: object) -> bool:
    # A stored string equal to the new text was imported before tool images were kept.
    return "result" not in part or (
        isinstance(result, dict) and part["result"] == result.get("text")
    )


def _late_tool_results(transcript: Transcript, stored_rows: list[dict]) -> list[dict]:
    stored = {m["id"]: m for m in stored_rows}
    patched = []
    for message in transcript.messages:
        current = stored.get(message["id"])
        results = {
            part["toolCallId"]: part["result"]
            for part in message["content"]
            if part.get("type") == "tool-call" and "result" in part
        }
        if current is None or not results:
            continue
        content = [
            {**part, "result": results[part["toolCallId"]]}
            if part.get("type") == "tool-call"
            and part.get("toolCallId") in results
            and _stale_result(part, results[part["toolCallId"]])
            else part
            for part in current["content"]
        ]
        if content != current["content"]:
            patched.append({**current, "content": content})
    return patched


def _superseded_rows(transcript: Transcript, stored_rows: list[dict]) -> list[dict]:
    if not transcript.superseded:
        return []
    stored = {m["id"]: m for m in stored_rows}
    return [
        {**stored[message["id"]], "content": message["content"]}
        for message in transcript.messages
        if message["id"] in stored
        and stored[message["id"]]["content"] == transcript.superseded.get(message["id"])
        and stored[message["id"]]["content"] != message["content"]
    ]


def _keep_final_rows(
    transcript: Transcript, pending: list[dict], stored_rows: list[dict]
) -> list[dict]:
    if not transcript.superseded:
        return pending
    stored = {m["id"]: m for m in stored_rows}
    return [
        {**message, "content": stored[message["id"]]["content"]}
        if message["id"] in transcript.superseded
        and message["id"] in stored
        and stored[message["id"]]["content"] != transcript.superseded[message["id"]]
        else message
        for message in pending
    ]


def _mark_write_is_noop(
    stored: Optional[tuple[int, str]], mark: studio_db.ExternalImportMark
) -> bool:
    return (
        stored is not None
        and stored[1] == mark.revision
        and type(stored[0]) is int
        and stored[0] >= mark.turns
    )


def _import_session(
    source: Source,
    path: Path,
    project_id: Optional[str],
    summary: ImportSummary,
    moved_from: Optional[str] = None,
) -> bool:
    session_id = source.session_id(path)
    thread_id = thread_id_for(source, session_id)
    try:
        transcript = source.read_transcript(path, thread_id, session_id)
    except OSError as exc:
        summary.warnings.append(f"{path.name}: could not be read ({exc.strerror or exc}).")
        return False
    except ImportError:
        summary.warnings.append(f"{path.name}: compressed; install zstandard to import it.")
        return False
    if not transcript.messages:
        summary.skipped += 1
        return False

    from core.inference import moved_chats

    existing, stored_row = studio_db.get_chat_thread_with_row(thread_id)
    existing = existing or {}
    thread = _thread_row(transcript, existing, project_id, moved_from)
    # Rewriting an identical row still fires the revision triggers, so every open tab re-reads.
    if not existing or not studio_db.chat_thread_upsert_is_noop(thread, stored_row):
        try:
            with moved_chats.files_follow(thread_id, thread["projectId"]):
                studio_db.upsert_chat_thread(
                    thread,
                    external_import_session = (source.key, session_id) if not existing else None,
                )
        except studio_db.ChatThreadDeletedError:
            summary.skipped += 1
            return False
    if not existing and transcript.on_new:
        transcript.on_new()
    stored = studio_db.list_chat_messages(thread_id) if existing else []
    stored_mark = studio_db.get_external_import_mark(source.key, session_id) if existing else None
    if transcript.new_ids:
        transcript.messages = _with_stored_ids(transcript.messages, stored)
    pending = _pending_messages(transcript, bool(existing), stored, stored_mark)
    if existing:
        pending = _keep_final_rows(transcript, pending, stored)
        replayed = {message["id"] for message in pending}
        upgraded = [m for m in _superseded_rows(transcript, stored) if m["id"] not in replayed]
        late = [
            m
            for m in _late_tool_results(transcript, stored)
            if not (transcript.cursors and m["id"] in replayed)
        ]
        if transcript.forward_parents:
            updates = {m["id"]: m for m in late}
            available = replayed.union(m["id"] for m in stored)
            for row in stored:
                parent = transcript.forward_parents.get(row["id"])
                if (
                    parent in available
                    and row["id"] not in replayed
                    and (row.get("parentId") is None or parent in replayed)
                ):
                    updates[row["id"]] = {**updates.get(row["id"], row), "parentId": parent}
            late = list(updates.values())
        pending = upgraded + late + pending
    mark = studio_db.ExternalImportMark(
        source = source.key,
        session_id = session_id,
        turns = max(m["createdAt"] for m in transcript.messages)
        if transcript.by_time
        else max(transcript.cursors)
        if transcript.cursors
        else len(transcript.messages),
        revision = transcript.revision,
    )
    if pending:
        if transcript.on_messages:
            transcript.on_messages(pending, stored, summary)
        studio_db.sync_chat_messages(
            thread_id,
            pending,
            prune_missing = False,
            external_import_mark = mark,
            return_rows = False,
        )
    elif not _mark_write_is_noop(stored_mark, mark):
        studio_db.record_external_import_mark(*mark)
    if not existing and (row := transcript.sidebar_id):
        pair_id = thread.get("pairId")
        # The other pane may have been imported, and unfiled, on an earlier run.
        if (
            not pair_id
            or row in summary.new_chat_rows
            or len(studio_db.list_chat_threads(pair_id = pair_id)) == 1
        ):
            summary.new_chat_rows[row] = pair_id or thread_id
    summary.new_chats += 0 if existing else 1
    summary.messages += len(pending)
    return True


# {source: {file: (what its last pass depended on, imported, skipped)}}; guarded by sync._lock.
_SETTLED: dict[str, dict[Path, tuple[tuple, bool, int]]] = {}


@dataclass
class _Settled:
    before: dict[Path, tuple[tuple, bool, int]]
    chats: dict[str, int]
    marks: dict[str, tuple[int, str]]
    now: dict[Path, tuple[tuple, bool, int]] = field(default_factory = dict)
    # Chats this sync has already read a file into, so ``chats`` may be out of date for them.
    touched: set[str] = field(default_factory = set)


def _import_session_if_changed(
    source: Source,
    path: Path,
    project_id: Optional[str],
    summary: ImportSummary,
    moved_from: Optional[str],
    settled: _Settled,
) -> bool:
    # Read before the files are: a write during the pass then differs from what is remembered.
    files = source.stamp(path)
    session_id = source.session_id(path)
    thread_id = thread_id_for(source, session_id)
    stored = (settled.chats.get(thread_id), settled.marks.get(session_id))
    key = (files, project_id, moved_from, stored)
    last = settled.before.get(path)
    if files and last and last[0] == key and thread_id not in settled.touched:
        settled.now[path] = last
        summary.skipped += last[2]
        return last[1]
    settled.touched.add(thread_id)
    skipped, counts = summary.skipped, (summary.messages, len(summary.warnings))
    imported = _import_session(source, path, project_id, summary, moved_from)
    if files and counts == (summary.messages, len(summary.warnings)):
        settled.now[path] = (key, imported, summary.skipped - skipped)
    return imported


def _all_filed(source: Source, project: SourceProject) -> bool:
    return not project.moved_from and all(
        studio_db.get_chat_thread(thread_id_for(source, source.session_id(path)))
        for path in project.sessions
    )


def _import_project(
    source: Source,
    project: SourceProject,
    summary: ImportSummary,
    now_ms: int,
    indexing: threading.Semaphore,
    settled: Optional[_Settled] = None,
    revive: bool = False,
) -> None:
    if project.slug is None:
        project_id, existing = None, {}
    else:
        project_id = project_id_for(source, project.slug)
        existing = studio_db.get_chat_project(project_id) or {}
    standalone = project.studio_db is not None and not project.sessions
    mark = f"project:{project.slug}"
    marked = (
        project.studio_db is not None
        and studio_db.get_external_import_mark(source.key, mark) is not None
    )
    if marked and not existing and not revive:
        retained = [
            path
            for path in project.sessions
            if studio_db.get_chat_thread(thread_id_for(source, source.session_id(path)))
        ]
        if not retained:
            return
        project = SourceProject(None, "", retained, studio_db = project.studio_db)
        project_id = None
    if project_id and not existing and not standalone and _all_filed(source, project):
        project_id = None
    if project_id and not (existing and project.studio_db is not None):
        prefix = f"{source.label} · " if source.prefix_projects else ""
        name = existing.get("name")
        if not name or (project.legacy_name and name == f"{prefix}{project.legacy_name}"):
            name = f"{prefix}{project.name}"
        studio_db.upsert_chat_project(
            {
                "id": project_id,
                "name": name,
                "instructions": existing["instructions"] if existing else project.instructions,
                "archived": bool(existing.get("archived")) if existing else project.archived,
                "memoryMode": project.memory_mode,
                "createdAt": existing.get("createdAt") or now_ms,
                "updatedAt": existing.get("updatedAt") or now_ms,
            }
        )
    before = (summary.new_chats, summary.messages)
    imported = 0
    changed = {}
    for path in project.sessions:
        new_chats, messages = summary.new_chats, summary.messages
        moved_from = project.moved_from.get(path)
        if moved_from is not None:
            moved_from = project_id_for(source, moved_from)
        try:
            if settled is None:
                imported += _import_session(source, path, project_id, summary, moved_from)
            else:
                imported += _import_session_if_changed(
                    source, path, project_id, summary, moved_from, settled
                )
        except sqlite3.Error:
            raise  # storage failure, not a corrupt file
        except Exception as exc:
            summary.warnings.append(f"{path.name}: could not be imported ({exc}).")
        if (summary.new_chats, summary.messages) != (new_chats, messages):
            changed[path] = summary.new_chats > new_chats
    new_project = bool(project_id) and not existing
    if source.copy_documents and (changed or (standalone and new_project)):
        source.copy_documents(project, new_project, changed, summary, indexing)
    if project_id is None:
        summary.chats += imported
    elif standalone or studio_db.list_chat_threads(project_id = project_id):
        # updatedAt only moves when something landed, so a no-op click does not re-sort the sidebar.
        if (summary.new_chats, summary.messages) != before:
            studio_db.update_chat_project(project_id, {"updatedAt": now_ms})
        if project.studio_db is not None and not marked:
            studio_db.record_external_import_mark(source.key, mark, 0)
        summary.projects += 1
        summary.chats += imported
        if source.copy_sections and not existing:
            summary.new_project_rows[project.slug] = project_id
    elif not existing:
        studio_db.delete_chat_project(project_id)


def _drop_emptied_projects(project_ids: set[str]) -> None:
    for project_id in sorted(project_ids):
        project = studio_db.get_chat_project(project_id)
        if (
            project
            and not (project.get("instructions") or "").strip()
            and not project.get("instructionsFile")
            and not studio_db.list_chat_threads(project_id = project_id)
        ):
            studio_db.delete_chat_project(project_id)


def project_key(project: SourceProject) -> str:
    return project.slug or ""


def _imported_elsewhere(source: Source, automatic: bool) -> set[str]:
    from core.external_import import t3code
    try:
        return t3code.imported_elsewhere(source, automatic)
    except (OSError, sqlite3.Error):
        return set()


def run_import(
    source: Source,
    *,
    home: Optional[Path] = None,
    exclude: frozenset[str] = frozenset(),
    lift_tombstones: bool = True,
    skip_unchanged: bool = False,
) -> ImportSummary:
    summary = ImportSummary()
    before = _SETTLED.pop(source.key, {})
    settled = None
    if skip_unchanged and source.stamp:
        settled = _Settled(before, *studio_db.get_external_import_states(source.key))
    now_ms = int(time.time() * 1000)
    projects = [p for p in source.projects(home) if project_key(p) not in exclude]
    # Empty Studio lifts only this source's tombstones; others still stop stale-tab revival.
    revive = lift_tombstones and not studio_db.list_chat_threads()
    if revive:
        studio_db.lift_chat_thread_tombstones(
            thread_id_for(source, source.session_id(p))
            for project in projects
            for p in project.sessions
        )
    if home is None and (twins := _imported_elsewhere(source, automatic = not lift_tombstones)):
        for project in projects:
            project.sessions = [p for p in project.sessions if source.session_id(p) not in twins]
        projects = [p for p in projects if p.sessions]
    indexing = threading.Semaphore(0)
    try:
        for project in projects:
            _import_project(source, project, summary, now_ms, indexing, settled, revive)
    finally:
        indexing.release(2)
    if settled is not None:
        _SETTLED[source.key] = settled.now
    _drop_emptied_projects(
        {
            project_id_for(source, slug)
            for project in projects
            for slug in project.moved_from.values()
        }
        - {project_id_for(source, project.slug) for project in projects if project.slug is not None}
    )
    if source.copy_sections and (summary.new_chat_rows or summary.new_project_rows):
        source.copy_sections(source.home(home), summary)
    logger.info(
        "external_import_finished",
        source = source.key,
        projects = summary.projects,
        chats = summary.chats,
        new_chats = summary.new_chats,
        messages = summary.messages,
        skipped = summary.skipped,
    )
    return summary


def sources() -> dict[str, Source]:
    from core.external_import import (
        claude,
        codex,
        cursor,
        dsh,
        gemini,
        hermes,
        lmstudio,
        ollama,
        opencode,
        pi,
        strata,
        t3code,
        unsloth,
    )
    return {
        source.key: source
        for source in (
            cursor.SOURCE,
            claude.SOURCE,
            codex.SOURCE,
            opencode.SOURCE,
            dsh.SOURCE,
            lmstudio.SOURCE,
            ollama.SOURCE,
            strata.SOURCE,
            t3code.SOURCE,
            pi.SOURCE,
            gemini.SOURCE,
            hermes.SOURCE,
            unsloth.SOURCE,
        )
    }


def _open_read_only(path: Path) -> Optional[sqlite3.Connection]:
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)
    except sqlite3.Error:
        return None
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    except sqlite3.Error:
        conn.close()
        return None
    return conn


@contextmanager
def read_only_db(path: Path) -> Iterator[sqlite3.Connection]:
    with tempfile.TemporaryDirectory(prefix = "unsloth-import-") as scratch:
        conn = _open_read_only(path)
        if conn is None:
            copy = Path(scratch) / path.name
            for suffix in ("", "-wal"):
                if Path(f"{path}{suffix}").is_file():
                    shutil.copyfile(f"{path}{suffix}", f"{copy}{suffix}")
            try:
                conn = sqlite3.connect(copy)
            except sqlite3.Error as exc:
                raise OSError(f"{path.name} could not be opened ({exc})") from exc
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        except sqlite3.Error as exc:
            raise OSError(f"{path.name} could not be read ({exc})") from exc
        finally:
            conn.close()


def table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
