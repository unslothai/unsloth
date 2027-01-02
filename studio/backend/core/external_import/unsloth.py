# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Another Unsloth install's chats and projects, merged under fresh ids; a re-import only adds what is new."""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import shutil
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional
from urllib.parse import parse_qs, unquote
from uuid import uuid4

from pydantic import ValidationError

from core import chat_originals
from core.characters import cards, starters
from core.characters.chats import CHARACTER_CHAT_SETTINGS
from core.external_import import (
    ImportSummary,
    Source,
    SourceProject,
    Transcript,
    project_id_for,
    read_only_db,
    stable_id,
    table_names,
    thread_id_for,
    title_from,
)
from loggers import get_logger
from storage import characters_db, studio_db
from utils.paths.storage_roots import studio_db_path

logger = get_logger(__name__)

_TABLES = {"chat_threads", "chat_messages", "chat_projects"}

# Mirrors RESTORABLE_SETTING_KEYS in studio-backup-import.ts.
_RESTORABLE_SETTING_KEYS = frozenset(
    {
        "temperature",
        "topP",
        "topK",
        "minP",
        "minPMode",
        "repetitionPenalty",
        "presencePenalty",
        "seed",
        "maxTokens",
        "compare",
        "reasoningEnabled",
        "reasoningEffort",
    }
)


def resolve_db(home: Path) -> Optional[Path]:
    """``studio.db`` itself, a Studio folder holding it, or the ``.unsloth`` folder above one."""
    for candidate in (home, home / "studio.db", home / "studio" / "studio.db"):
        if candidate.is_file() and candidate.name == "studio.db":
            return candidate
    return None


def is_this_install(db: Path) -> bool:
    try:
        return db.resolve() == studio_db_path().resolve()
    except OSError:
        return False


def candidates() -> list[Path]:
    roots = [Path.home() / ".unsloth" / "studio"]
    found = []
    for root in roots:
        db = resolve_db(root)
        if db is not None and not is_this_install(db):
            found.append(db.parent)
    return found


def _db(home: Path) -> Path:
    db = resolve_db(home)
    if db is None:
        raise FileNotFoundError(f"No Unsloth chats (studio.db) found in {home}.")
    if is_this_install(db):
        raise ValueError("That is this install's own folder; pick another Unsloth folder.")
    return db


def list_projects(home: Path) -> list[SourceProject]:
    db = _db(home)
    with read_only_db(db) as conn:
        if not _TABLES <= table_names(conn):
            return []
        # Older installs have no memory_mode column; their projects use the default.
        has_mode = any(
            row[1] == "memory_mode" for row in conn.execute("PRAGMA table_info(chat_projects)")
        )
        mode_column = "memory_mode" if has_mode else "'default' AS memory_mode"
        projects = {
            row["id"]: SourceProject(
                row["id"],
                str(row["name"] or "Project"),
                [],
                studio_db = db,
                instructions = row["instructions"] or "",
                archived = bool(row["archived"]),
                memory_mode = row["memory_mode"]
                if row["memory_mode"] in ("project_only", "off")
                else "default",
            )
            for row in conn.execute(
                f"SELECT id, name, instructions, archived, {mode_column} FROM chat_projects"
            )
        }
        recents = SourceProject(None, "", [])
        for row in conn.execute("SELECT id, project_id FROM chat_threads ORDER BY created_at, id"):
            projects.get(row["project_id"], recents).sessions.append(db / row["id"])
    return ([recents] if recents.sessions else []) + list(projects.values())


def count_sessions(home: Path) -> int:
    db = resolve_db(home)
    if db is None or is_this_install(db):
        return 0
    with read_only_db(db) as conn:
        if not _TABLES <= table_names(conn):
            return 0
        return conn.execute("SELECT COUNT(*) FROM chat_threads").fetchone()[0]


def _mapped(message_id: Optional[str]) -> Optional[str]:
    return stable_id("unsloth", message_id, length = 16) if message_id else None


def _restorable_settings(settings: object) -> Optional[dict]:
    if not isinstance(settings, dict):
        return None
    from routes.chat_history import ChatThreadSettings

    restored = {}
    for key, value in settings.items():
        if key not in _RESTORABLE_SETTING_KEYS:
            continue
        try:
            validated = ChatThreadSettings.model_validate({key: value})
        except ValidationError:
            continue
        restored[key] = validated.model_dump(exclude_unset = True)[key]
    return restored or None


def copy_sections(home: Path, summary: ImportSummary) -> None:
    """Merge a single layout across Recents and all selected projects."""
    from routes.sidebar_sections import Layout
    from storage.sidebar_sections import get_sidebar_layout, save_sidebar_layout

    try:
        with read_only_db(_db(home)) as conn:
            tables = table_names(conn)
            if "chat_settings" in tables and summary.new_chat_rows:
                try:
                    pins, _ = studio_db._load_chat_pins_in_conn(conn)
                except (sqlite3.Error, ValueError, TypeError, RecursionError):
                    logger.warning("external_import_pins_unreadable", exc_info = True)
                else:
                    rows = summary.new_chat_rows
                    incoming = [rows[key] for key in pins or [] if key in rows]
                    if incoming:
                        studio_db.migrate_chat_pins(incoming)
            if "app_settings" not in tables:
                return
            saved = Layout.model_validate(get_sidebar_layout(conn))
    except (OSError, ValueError, TypeError, RecursionError):
        logger.warning("external_import_sections_unreadable", exc_info = True)
        return

    ids = {}
    ranks = {}

    def assignments(filings, mapping):
        result = {}
        for old, new in mapping.items():
            section = filings.get(old)
            if section not in saved.sections or section in ("pinned", "projects"):
                continue
            if section not in ids:
                ids[section] = stable_id("unsloth-section", section)
            result[new] = ids[section]
            ranks.setdefault(section, {})[old] = new
        return result

    by_chat = assignments(saved.sectionByChatId, summary.new_chat_rows)
    by_project = assignments(saved.sectionByProjectId, summary.new_project_rows)
    if not ids:
        return
    current = get_sidebar_layout()
    kept = {key: stable_id("unsloth-section", key) for key in saved.sections}
    kept = {old: new for old, new in kept.items() if new in current.get("sections", {})}
    order = {"pinned": "pinned", "projects": "projects", **kept, **ids}

    def ranked(section, rows):
        placed = set(current.get("rowOrder", {}).get(ids[section], ()))
        for row in rows:
            earlier = (
                thread_id_for(SOURCE, row),
                stable_id("unsloth-pair", row),
                project_id_for(SOURCE, row),
            )
            if new := ranks[section].get(row) or next((x for x in earlier if x in placed), None):
                yield new

    layout = Layout(
        sections = {new: saved.sections[old] for old, new in ids.items()},
        sectionByChatId = by_chat,
        sectionByProjectId = by_project,
        sectionOrder = [order[key] for key in saved.sectionOrder if key in order],
        rowOrder = {
            ids[key]: list(ranked(key, values))
            for key, values in saved.rowOrder.items()
            if key in ids
        },
    )
    save_sidebar_layout(
        str(uuid4()),
        Layout().model_dump(exclude_none = True),
        layout.model_dump(exclude_none = True),
        importing = True,
    )


def _thread_fields(thread: dict, tools_off: bool) -> dict:
    fork = thread["forkedFromThreadId"]
    settings = _restorable_settings(thread["settings"])
    return {
        **{k: thread[k] for k in ("modelType", "modelId", "modelGgufVariant", "archived")},
        "pairId": stable_id("unsloth-pair", thread["pairId"]) if thread["pairId"] else None,
        "forkedFromThreadId": thread_id_for(SOURCE, fork) if fork else None,
        "forkedFromMessageId": _mapped(thread["forkedFromMessageId"]) if fork else None,
        "forkBoundaryMessageId": _mapped(thread["forkBoundaryMessageId"]),
        "forkTitleBase": thread["forkTitleBase"],
        "settings": {**CHARACTER_CHAT_SETTINGS, **(settings or {})} if tools_off else settings,
    }


def _copy_originals(db: Path, messages: list[dict]) -> None:
    """Uploaded documents live beside the database by hash; re-saving checks the bytes still match."""
    source = db.parent / "chat-originals"
    for message in messages:
        for attachment in message.get("attachments") or []:
            sha256 = chat_originals.attachment_sha256(attachment)
            if not sha256 or chat_originals.path_for(attachment) is not None:
                continue
            try:
                with (source / sha256).open("rb") as handle:
                    chat_originals.save(
                        iter(lambda: handle.read(1 << 20), b""), chat_originals.TOOL_ONLY_MAX_BYTES
                    )
            except (OSError, chat_originals.TooLarge):
                continue


_CHARACTER_TABLES = {"characters", "chat_cast", "chat_scene", "character_starters", "personas"}
_DEFINITION = (
    *cards.EDITABLE_TEXT_FIELDS,
    *("talkativeness", "alternate_greetings_json", "tags_json"),
    *("depth_prompt_json", "character_book_json", "extensions_json"),
)


def _without_local_links(character: sqlite3.Row) -> dict:
    extensions = characters_db._loads(character["extensions_json"], {})
    extensions = {k: v for k, v in extensions.items() if k not in cards.LOCAL_EXTENSIONS}
    if isinstance(assistant := extensions.get(cards.ASSISTANT_EXTENSION), dict):
        assistant.pop("knowledgeBaseId", None)
        assistant.pop("projectId", None)
    return {**dict(character), "extensions_json": characters_db._dumps(extensions)}


def _id_here(character: dict, taken: set[str]) -> Optional[str]:
    starters.seed_starters()
    with studio_db.connection() as conn:
        rows = conn.execute(
            "SELECT ch.*, s.starter_id FROM characters ch"
            " LEFT JOIN character_starters s"
            " ON s.seeded_at = ch.created_at AND ch.updated_at = ch.created_at"
            " WHERE ch.id = :id OR ch.name = :name OR s.starter_id = :starter_id"
            " ORDER BY ch.id = :id DESC, ch.rowid",
            character,
        ).fetchall()
    for row in map(_without_local_links, rows):
        if row["id"] == character["id"]:
            return row["id"]
        if row["id"] not in taken and (
            (row["starter_id"] and row["starter_id"] == character["starter_id"])
            or all(row[key] == character[key] for key in _DEFINITION)
        ):
            return row["id"]
    return None


def _scene(conn: sqlite3.Connection, session_id: str) -> Optional[dict]:
    if not _CHARACTER_TABLES <= table_names(conn):
        return None
    scene = conn.execute("SELECT * FROM chat_scene WHERE thread_id = ?", (session_id,)).fetchone()
    if scene is None:
        return None
    persona = conn.execute("SELECT * FROM personas WHERE id = ?", (scene["persona_id"],)).fetchone()
    # A starter the user edited is their own character, no longer the built-in one.
    cast = conn.execute(
        "SELECT ch.*, c.position, c.muted, s.starter_id FROM chat_cast c"
        " JOIN characters ch ON ch.id = c.character_id"
        " LEFT JOIN character_starters s"
        " ON s.seeded_at = ch.created_at AND ch.updated_at = ch.created_at"
        " WHERE c.thread_id = ? ORDER BY c.position",
        (session_id,),
    ).fetchall()
    members = [_without_local_links(member) for member in cast]
    # Two copies of one character stay two members of their group.
    taken = {member["id"] for member in members}
    for member in members:
        member["id_here"] = _id_here(member, taken)
        taken.add(member["id_here"])
    return {**dict(scene), "persona": dict(persona) if persona else None, "cast": members}


def _copy_row(conn: sqlite3.Connection, table: str, row: dict) -> None:
    known = {column[1] for column in conn.execute(f"PRAGMA table_info({table})")}
    row = {key: value for key, value in row.items() if key in known}
    conn.execute(
        f"INSERT OR IGNORE INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
        list(row.values()),
    )


def _copy_with_picture(conn: sqlite3.Connection, db: Path, table: str, row: dict) -> str:
    try:
        picture = cards.checked_avatar((db.parent / table / f"{row['id']}.img").read_bytes())
        if picture:
            characters_db.write_avatar(table, row["id"], picture[0])
    except (OSError, ValueError):
        picture = None
    _copy_row(conn, table, {**row, "avatar_type": picture[1] if picture else None})
    return row["id"]


def _persona_here(conn: sqlite3.Connection, db: Path, persona: dict) -> str:
    here = conn.execute(
        "SELECT id FROM personas WHERE id = :id OR (name = :name AND description = :description)"
        " ORDER BY id = :id DESC",
        persona,
    ).fetchone()
    if here:
        return here["id"]
    if conn.execute("SELECT 1 FROM personas WHERE is_default = 1").fetchone():
        persona = {**persona, "is_default": 0}
    return _copy_with_picture(conn, db, "personas", persona)


def _save_scene(db: Path, thread_id: str, scene: dict) -> None:
    with studio_db.connection("BEGIN IMMEDIATE") as conn:
        persona_id = _persona_here(conn, db, scene["persona"]) if scene["persona"] else None
        _copy_row(conn, "chat_scene", {**scene, "thread_id": thread_id, "persona_id": persona_id})
        for member in scene["cast"]:
            character_id = member["id_here"] or _copy_with_picture(conn, db, "characters", member)
            row = {"thread_id": thread_id, "character_id": character_id}
            _copy_row(conn, "chat_cast", {**member, **row})


def _cited_documents(value):
    if isinstance(value, str):
        from core.inference.tool_loop_controller import _split_rag_sources
        value = _split_rag_sources(value)[1]
    if isinstance(value, dict):
        if isinstance(value.get("documentId"), str):
            yield value["documentId"]
        value = value.values()
    elif not isinstance(value, list):
        return
    for part in value:
        yield from _cited_documents(part)


def _added_since_legacy_import(document):
    from core.external_import import sync

    state = sync.source_states().get(SOURCE.key) or {}
    last = state.get("documentsCutoff") or state.get("lastImportedAt")
    added = str(document.get("created_at") or "")
    return bool(last) and added > datetime.fromtimestamp(last / 1000, timezone.utc).isoformat()


def _document_here(scope, document, previous):
    from core.rag import ingestion, store
    with closing(ingestion.rag_db.get_connection()) as conn:
        local = store.get_document(conn, previous) if previous else None
        failed = local and local["scope"] == scope and local["status"] == "failed"
        if local and local["scope"] == scope and not failed:
            return previous, False
        match = store.document_by_hash(conn, scope, document.get("sha256"), document["filename"])
        return match, bool(failed)


def _copy_project_data(db: Path, slug: str, project_id: str, summary: ImportSummary) -> None:
    from core import chat_memory
    from core.memory import store

    old = {}
    try:
        with read_only_db(db) as conn:
            row = conn.execute("SELECT * FROM chat_projects WHERE id=?", (slug,)).fetchone()
            old = dict(row) if row else {}
            memory = eligible = None
            tables = table_names(conn)
            if "learned_memory" in tables:
                memory = conn.execute(
                    "SELECT entries FROM learned_memory WHERE scope=? AND project_id=?",
                    ("project:" + slug, slug),
                ).fetchone()
                if memory and "memory_records" in tables:
                    eligible = store.eligible_facts(conn, "project", slug, store.DEFAULT_PROFILE)
        if memory:
            chat_memory.import_project(
                project_id,
                json.loads(memory["entries"]),
                lambda tid: thread_id_for(SOURCE, tid),
                eligible = eligible,
            )
    except (OSError, ValueError, TypeError, RecursionError):
        summary.warnings.append("Could not import the saved memories of a project.")
    if old.get("instructions_file"):
        _copy_instructions(db.parent, old, project_id, summary)


def _managed_sandbox(home: Path, root: object) -> Optional[Path]:
    from core.backup.contents import is_plain_name

    # Only the leaf travels; never follow the recorded absolute path.
    path = PureWindowsPath(root) if isinstance(root, str) else PureWindowsPath()
    if not is_plain_name(path.name):
        return None
    legacy = home / "Projects" / path.name / "sandbox"
    docker = home / "documents" / "Unsloth Studio" / "Projects" / path.name / "sandbox"
    in_docker = path.parent.match("documents/Unsloth Studio/Projects")
    folders = (docker, legacy) if in_docker else (legacy, docker)
    return next((folder for folder in folders if folder.is_dir()), None)


def _copy_instructions(home: Path, old: dict, project_id: str, summary: ImportSummary) -> None:
    from core import project_files, project_instructions

    project = studio_db.get_chat_project(project_id)
    if not project:
        return
    try:
        if not isinstance(old["instructions_file"], str):
            raise ValueError("Invalid instructions file")
        relative = project_instructions.normalize_instructions_file(old["instructions_file"])
        folder = _managed_sandbox(home.resolve(), old.get("root_path"))
        if not relative or not folder or old.get("working_folder") or project.get("workingFolder"):
            raise ValueError("No managed instructions file")
        target = Path(project["sandboxPath"]) / relative
        source = folder / relative
        if source.resolve() != source or target.parent.resolve() != target.parent:
            raise OSError("Linked instructions path")
        fd, _ = project_files.open_file(str(folder), relative)
        with os.fdopen(fd, "rb") as handle:
            if os.fstat(fd).st_nlink > 1:
                raise ValueError("Linked instructions file")
            head = handle.read(project_instructions.MAX_INSTRUCTIONS_FILE_BYTES)
            if not head.decode("utf-8-sig", errors = "ignore").strip():
                raise ValueError("Empty instructions")
            target.parent.mkdir(parents = True, exist_ok = True)
            output = target.open("xb")
            try:
                with output:
                    output.write(head)
                    shutil.copyfileobj(handle, output)
                studio_db.update_chat_project(
                    project_id, {"instructionsFile": relative, "instructionsFileFor": None}
                )
            except (OSError, sqlite3.Error, studio_db.ProjectWorkingFolderConflictError):
                target.unlink(missing_ok = True)
                raise
    except (OSError, RuntimeError, TypeError, ValueError):
        summary.missing_documents.append(f"{project['name']}: {old['instructions_file']}")


def copy_documents(
    project: SourceProject,
    new_project: bool,
    chats: dict[Path, bool],
    summary: ImportSummary,
    indexing: threading.Semaphore,
) -> None:
    from core.rag import ingestion, store

    db = project.studio_db or next(iter(chats)).parent
    if new_project and project.slug is not None:
        _copy_project_data(db, project.slug, project_id_for(SOURCE, project.slug), summary)
    rag = db.parent / "rag"
    threads = {path: thread_id_for(SOURCE, path.name) for path in chats}
    scopes = [
        (store.thread_scope(path.name), store.thread_scope(new), new, None, chats[path])
        for path, new in threads.items()
    ]
    if project.slug is not None:
        project_id = project_id_for(SOURCE, project.slug)
        new_scope = store.project_scope(project_id)
        scopes.append((store.project_scope(project.slug), new_scope, None, project_id, new_project))
    documents = {}
    if (rag / "rag.db").is_file():
        try:
            with read_only_db(rag / "rag.db") as conn:
                for old_scope, *_ in scopes:
                    rows = conn.execute(
                        "SELECT * FROM documents WHERE scope = ? ORDER BY created_at", (old_scope,)
                    )
                    documents[old_scope] = [dict(row) for row in rows]
        except OSError:
            logger.warning("external_import_documents_unreadable", path = str(rag), exc_info = True)
            if "rag.db" not in summary.missing_documents:
                summary.missing_documents.append("rag.db")
            return
    else:
        # Only new scopes need an empty baseline when the source has no document store.
        scopes = [item for item in scopes if item[-1]]
        if not scopes:
            return
    with studio_db.connection() as conn:
        marks = dict(
            conn.execute(
                "SELECT session_id, revision FROM external_import_sessions "
                "WHERE source = 'unsloth:documents' AND session_id IN (SELECT value FROM json_each(?))",
                (json.dumps([scope for _, scope, *_ in scopes]),),
            )
        )
    copies, recovered, updated = {}, {}, []
    for old_scope, scope, thread_id, project_id, is_new in scopes:
        # A known ID whose local copy is missing stays removed; do not revive it.
        mark = marks.get(scope)
        known = json.loads(mark) if mark and not is_new else {}
        for document in documents.get(old_scope, []):
            if document.get("linked_folder_id") or document.get("status") == "failed":
                continue
            old = document["id"]
            previous = known.get(old)
            if not is_new:
                try:
                    match, failed = _document_here(scope, document, previous)
                except Exception:
                    logger.warning("external_import_document_lookup_failed", exc_info = True)
                    if previous:
                        copies[old] = previous
                    elif not mark and not _added_since_legacy_import(document):
                        known[old] = None
                    elif old not in known and old in summary.cited_documents:
                        summary.missing_documents.append(document["filename"])
                    continue
                if match:
                    copies[old] = known[old] = match
                    continue
                if not mark and not _added_since_legacy_import(document):
                    known[old] = None
                    continue
                if old not in summary.cited_documents or (old in known and not failed):
                    continue
            stored = None
            try:
                # Another install's path may be Windows-style; use only the name.
                name = PureWindowsPath(document["stored_path"] or "").name
                stored = ingestion._copy_upload(str(rag / "uploads" / name))
                if stored:
                    copies[old], job_id = ingestion.start_ingestion(
                        scope,
                        None,
                        thread_id,
                        document["filename"],
                        stored,
                        project_id = project_id,
                        stage_slots = indexing,
                    )
                    summary.indexing_documents[job_id] = document["filename"]
            except Exception:
                logger.warning("external_import_document_failed", exc_info = True)
                ingestion._remove_upload(stored)
            if old not in copies:
                summary.missing_documents.append(document["filename"])
            else:
                known[old] = copies[old]
                if previous:
                    copies[previous] = copies[old]
                if project_id and not is_new:
                    recovered.update({old: copies[old], previous or old: copies[old]})
        revision = json.dumps(known)
        if mark != revision:
            updated.append(
                studio_db.ExternalImportMark("unsloth:documents", scope, len(known), revision)
            )
    if updated:
        with studio_db.connection() as conn:
            for mark in updated:
                studio_db._record_external_import_mark(conn, mark)
    if not copies:
        return
    for path in project.sessions if recovered else chats:
        studio_db.remap_chat_thread_document_ids(
            thread_id_for(SOURCE, path.name), copies if path in chats else recovered
        )


def _relative_routes(text, session, folder):
    from core.backup.contents import is_plain_name
    from core.research.citations import _mask_code, _restore_placeholders

    scopes = {session}
    if session.startswith("project-"):
        scopes.add(f"{session}@{folder or 0}")

    def relative(match):
        prefix, owner, target = match.groups()
        path, _, query = target.partition("#")[0].partition("?")
        named = parse_qs(query).get("session", [unquote(owner)])[0]
        if named not in scopes or "%2f" in path.lower() or not is_plain_name(unquote(path)):
            return match[0]
        # "./" keeps a name such as 12:30.csv from reading as a URL scheme.
        return prefix + ("./" if ":" in path.partition("/")[0] else "") + path

    code = {}
    masked = _mask_code(text, code)
    updated = re.sub(
        r"(\]\(<?|^ {0,3}\[[^\]\n]+\]:[ \t]*<?|<img\s[^<>]*?\bsrc=[\"'])"
        r"/api/inference/sandbox/([^/\s]+)/([^\s)>\"']+)",
        relative,
        masked,
        flags = re.MULTILINE,
    )
    return _restore_placeholders(updated, code) if updated != masked else text


_HOST = re.compile(
    r"(?:[\w-]+\.)+(?:[^\W\d_]{2,}(?::\d+)?/|(?:com|org|net|io|ai|dev|app|co|gov|edu)(?::\d+)?$)",
    re.IGNORECASE,
)


def _reply_links(
    message,
    session,
    folder = None,
    *,
    native_only = False,
):
    from core.backup.contents import is_plain_name
    from markdown_it import MarkdownIt
    for part in message["content"] or []:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        text = part.get("text")
        if not isinstance(text, str) or ("]" not in text and "<img" not in text):
            continue
        if "/api/inference/sandbox/" in text:
            text = _relative_routes(text, session, folder)
        if native_only and text == part["text"]:
            continue
        part["text"] = text
        for link, href in _destinations(MarkdownIt().parse(text)):
            path = href.partition("?")[0].partition("#")[0]
            if (
                re.match(r"[a-z][a-z0-9+.-]*:|/|www\.", path, re.I)
                or "%2f" in path.lower()
                or (link and _HOST.match(path))
            ):
                continue
            name = unquote(path.removeprefix("./"))
            if is_plain_name(name) and "." in name.rsplit("/", 1)[-1]:
                yield name


def _destinations(tokens):
    for token in tokens:
        if token.type in ("html_block", "html_inline"):
            for src in re.findall(r"<img\s[^<>]*?\bsrc=[\"']([^\"'<>]+)", token.content):
                yield False, html.unescape(src)
        elif token.type == "link_open":
            yield True, token.attrGet("href") or ""
        elif token.type == "image":
            yield False, token.attrGet("src") or ""
        else:
            yield from _destinations(token.children or ())


def _retained_project(db, project_id):
    from core import library
    from core.inference import tools

    record = (
        db.parent.resolve() / "orphaned-projects" / tools._orphan_record_name("project", project_id)
    )
    try:
        with library._open_regular(str(record)) as handle:
            kept = json.loads(handle.read(4096))
        if kept["id"] == project_id and not kept["chat"] and isinstance(kept["rootPath"], str):
            return {
                "rootPath": kept["rootPath"],
                "unmarkedFolder": 0,
                "folders": [{"workingFolder": None}],
            }
    except (OSError, LookupError, TypeError, ValueError):
        pass
    return None


def _add_response_details(message, session):
    metadata = message.get("metadata")
    if metadata is None:
        metadata = message["metadata"] = {}
    if isinstance(metadata, dict) and isinstance(metadata.get("custom"), dict):
        metadata = metadata["custom"]
    if not isinstance(metadata, dict):
        return None
    details = metadata.get("responseDetails")
    if details is not None and not isinstance(details, dict):
        return None
    details = metadata["responseDetails"] = {**(details or {}), "sessionId": session}
    return details


def _file_refs(message, session = None):
    metadata = message.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("custom"), dict):
        metadata = metadata["custom"]
    details = metadata.get("responseDetails") if isinstance(metadata, dict) else None
    fallback = details.get("folder") if isinstance(details, dict) else None
    links = session is not None and message.get("role") == "assistant"
    if isinstance(details, dict) and isinstance(details.get("sessionId"), str):
        yield (
            None,
            details,
            set(_reply_links(message, details["sessionId"], fallback)) if links else set(),
            fallback,
        )
        links = False
    for index, part in enumerate(message["content"] or []):
        if isinstance(part, dict) and part.get("type") == "tool-call":
            result = part.get("result")
            if (
                isinstance(result, dict)
                and isinstance(result.get("sessionId"), str)
                and (
                    isinstance(result.get("files"), list) or isinstance(result.get("images"), list)
                )
            ):
                files, images = result.get("files"), result.get("images")
                names = {
                    file["name"]
                    for file in (files if isinstance(files, list) else ())
                    if isinstance(file, dict) and isinstance(file.get("name"), str)
                }
                if isinstance(images, list):
                    names.update(image for image in images if isinstance(image, str))
                if links:
                    names.update(
                        _reply_links(message, result["sessionId"], result.get("folder", fallback))
                    )
                    links = False
                if part.get("toolName") == "edit_file" and isinstance(result.get("text"), str):
                    receipt = re.match(
                        r"Edited \./([^\r\n]+) \([1-9]\d* replacements?\)(?:\n|$)", result["text"]
                    )
                    if receipt:
                        names.add(receipt[1])
                yield index, result, names, fallback
    if links and (names := set(_reply_links(message, session, native_only = True))):
        if details := _add_response_details(message, session):
            yield None, details, names, fallback


def _file_conflict(folder: Path, name: str) -> bool:
    from core.backup.contents import is_plain_name

    if not is_plain_name(name):
        return False
    path = folder
    for part in name.split("/"):
        if path.is_symlink() or not path.is_dir():
            return True
        path = path / part
        if not path.exists():
            return path.is_symlink()
    return True


def _copy_chat_files(
    db: Path,
    original: list[dict],
    session_id: str,
    thread_id: str,
    messages: list[dict],
    stored: list[dict],
    summary: ImportSummary,
) -> None:
    from core.inference import tools

    for message in messages:
        summary.cited_documents.update(_cited_documents(message.get("content")))
        summary.cited_documents.update(_cited_documents(message.get("metadata")))

    projects = {}
    prefix = tools.project_session_id("")
    files: dict[str, set[str]] = {}
    written: dict[str, set[str]] = {}
    refs: dict[str, list[dict]] = {}

    previous = {}
    used = {}
    local_refs = set()

    def unavailable(old):
        # Without a scope of their own, links open a local file of the same name.
        return f"{thread_id}@{stable_id('workspace', old, 'unavailable')}"

    if stored:
        by_id = {message["id"]: message for message in stored}
        for message in original:
            saved = by_id.get(message["id"])
            if not saved:
                continue
            local = {}
            for i, ref, _, _ in _file_refs(saved):
                local[i] = ref["sessionId"]
                local_refs.add(id(ref))
            for i, result, names, _ in _file_refs(message, session_id):
                if (
                    names
                    and i in local
                    and local[i] != unavailable(result["sessionId"])
                    and studio_db.split_import_session(local[i])[0] == thread_id
                ):
                    previous[result["sessionId"]] = local[i]
                    used.setdefault(result["sessionId"], set()).update(names)

    def destination(old):
        if old in previous:
            return previous[old]
        owner, workspace = studio_db.split_import_session(old)
        if owner == session_id:
            return thread_id + (f"@{workspace}" if workspace else "")
        return f"{thread_id}@{stable_id('workspace', old)}"

    def remap(record: dict, fallback = None) -> Optional[str]:
        old = record["sessionId"]
        if not old.startswith(prefix) or old == session_id:
            refs.setdefault(old, []).append(record)
            record.pop("folder", None)
            return old
        if old not in projects:
            with read_only_db(db) as conn:
                row = conn.execute(
                    "SELECT * FROM chat_projects WHERE id=?", (old[len(prefix) :],)
                ).fetchone()
            projects[old] = (
                studio_db._chat_project_from_row(row)
                if row
                else _retained_project(db, old[len(prefix) :])
            )
        project = projects[old]
        slot = record.pop("folder", fallback)
        if project:
            if slot is None:
                slot = project["unmarkedFolder"]
            folders = project["folders"]
            entry = folders[slot] if type(slot) is int and 0 <= slot < len(folders) else None
            if entry and not entry.get("unsure") and not entry.get("workingFolder"):
                refs.setdefault(old, []).append(record)
                return old
        record["sessionId"] = unavailable(old)
        return None

    for message in messages:
        late_details, settled = None, False
        for index, result, names, fallback in _file_refs(message, session_id):
            if id(result) in local_refs:
                settled = True
                if index is None:
                    late_details = result
                continue
            old = remap(result, fallback)
            if old:
                if index is not None:
                    written.setdefault(old, set()).update(names)
                    if settled and names:
                        late_details = late_details or _add_response_details(message, old)
                        if late_details:
                            refs[old].append(late_details)
                files.setdefault(old, set()).update(names)
            else:
                summary.missing_documents.extend(sorted(names))
    for old, records in refs.items():
        downloads = files.get(old, set())
        target = destination(old)
        carry = {}
        if only_linked := (downloads - written.get(old, set())) & used.get(old, set()):
            local = Path(tools.reply_workdir(target))
            downloads -= {
                name
                for name in only_linked
                if not _newer_in_source(db, old, projects.get(old), session_id, name, local / name)
            }
        if downloads:
            folder = Path(tools.reply_workdir(target))
            if folder.exists() and any(_file_conflict(folder, name) for name in downloads):
                while Path(tools.reply_workdir(target)).exists():
                    target = f"{thread_id}@{stable_id('workspace', target, messages[0]['id'])}"
                retained = used.get(old, set()) - downloads
                if retained:
                    carry = dict.fromkeys(_present(folder, retained), folder)
        for record in records:
            record["sessionId"] = target
        if downloads:
            _copy_downloads(
                db, old, projects.get(old), session_id, target, downloads, carry, summary
            )


def _saved_versions(home: Path, folder: Path, project, chat: str, files: set[str]) -> dict:
    from core.inference.file_history import FileHistory

    index = home / "file_history" / "index.sqlite"
    if not project or not index.is_file():
        return {}
    if index.resolve() != index:
        raise OSError("Linked history")
    root = project["rootPath"]
    workdir = str(folder)
    if root:
        path = PurePosixPath(root) if root.startswith("/") else PureWindowsPath(root)
        workdir = str(path / "sandbox")
    versions = {}
    with read_only_db(index) as conn:
        # Imported histories can predate rewrites and trimmed_writes.
        tables = table_names(conn)
        for name in files:
            wrote = FileHistory.last_write(conn, workdir, name, chat, tables = tables)
            if not wrote:
                continue
            checkpoint, digest = wrote
            if digest is None and not FileHistory.later_write(
                conn, workdir, name, checkpoint, tables = tables
            ):
                state = conn.execute(
                    "SELECT mtime_ns, size FROM workdir_state WHERE workdir=? AND rel_path=?",
                    (workdir, name),
                ).fetchone()
                if state:
                    versions[name] = tuple(state)
                    continue
            versions[name] = digest
    return versions


def _download_source(home: Path, folder: Path, versions: dict, name: str):
    from core import library
    from core.inference.file_history import FileHistory, MAX_FILE_BYTES

    if name not in versions:
        return library._open_regular(str(folder / name))
    digest = versions[name]
    if isinstance(digest, tuple):
        info = (folder / name).stat()
        if digest == (info.st_mtime_ns, info.st_size):
            return library._open_regular(str(folder / name))
        raise OSError("The live file changed")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise OSError("No saved copy")
    blob = home / "file_history" / "objects" / digest[:2] / digest[2:]
    try:
        with library._open_regular(str(blob)) as handle:
            payload = handle.read(MAX_FILE_BYTES + (1 << 20))
        return io.BytesIO(FileHistory.unpack(digest, payload, MAX_FILE_BYTES))
    except (OSError, LookupError):
        with library._open_regular(str(folder / name)) as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES or hashlib.sha256(data).hexdigest() != digest:
            raise OSError("No matching live copy")
        return io.BytesIO(data)


def _download_folder(db: Path, session_id: str, project: Optional[dict]) -> tuple[Path, Path]:
    from core.backup import contents
    from core.inference import tools

    home = db.parent.resolve()
    owner, workspace = studio_db.split_import_session(session_id)
    folder = home / contents.CHAT_FILES / tools._sandbox_name(owner) / workspace
    if project:
        folder = _managed_sandbox(home, project["rootPath"]) or folder
    if folder.resolve() != folder:
        raise OSError("Linked chat directory")
    return home, folder


def _present(folder: Path, names: set[str]) -> set[str]:
    """The names the chat can download; looked up one by one, as a folder listing is capped."""
    from core.backup.contents import is_plain_name
    from core.inference.tools import _INTERNAL_SANDBOX_FILES, _servable_segment

    def servable(name):
        *folders, _ = parts = name.split("/")
        return (
            is_plain_name(name)
            and name not in _INTERNAL_SANDBOX_FILES
            and all(map(_servable_segment, parts))
            and not any(part.startswith(".") for part in folders)
        )

    return {name for name in names if servable(name) and os.path.isfile(folder / name)}


def _newer_in_source(
    db: Path, session_id: str, project: Optional[dict], chat: str, name: str, local: Path
) -> bool:
    from core import library
    try:
        with library._open_regular(str(local)) as copy:
            here = _sha256(copy)
    except (OSError, LookupError):
        return True
    try:
        home, folder = _download_folder(db, session_id, project)
        versions = _saved_versions(home, folder, project, chat, {name})
        with _download_source(home, folder, versions, name) as source:
            return _sha256(source) != here
    except (OSError, RuntimeError, LookupError):
        return False


def _sha256(handle) -> bytes:
    digest = hashlib.sha256()
    for chunk in iter(partial(handle.read, 1 << 20), b""):
        digest.update(chunk)
    return digest.digest()


def _copy_downloads(
    db: Path,
    session_id: str,
    project: Optional[dict],
    chat: str,
    thread_id: str,
    files: set[str],
    carry: dict[str, Path],
    summary: ImportSummary,
) -> None:
    from core.backup import contents, restore
    from core.inference.os_sandbox import TOOL_TEMP_DIRNAME

    try:
        home, folder = _download_folder(db, session_id, project)
        versions = _saved_versions(home, folder, project, chat, files)
        names = {name for name, digest in versions.items() if isinstance(digest, str)}
        names |= _present(folder, files - names)
        include = contents.chat_file_filter(include_media = True)
        owner, workspace = studio_db.split_import_session(thread_id)
        destination = restore._chat_folder(owner) / workspace
    except (OSError, RuntimeError):
        summary.missing_documents.extend(sorted(files))
        return
    summary.missing_documents.extend(sorted(files - names))
    for name in [*sorted(files & names), *sorted(carry)]:
        if name in carry and destination.exists() and _file_conflict(destination, name):
            continue
        source_folder = carry.get(name, folder)
        if (
            name.startswith((f"{TOOL_TEMP_DIRNAME}/", "Library/Caches/"))
            or Path(name).name.startswith(".")
            or not include(source_folder, name)
        ):
            continue
        target = destination / name
        try:
            if target.parent.resolve() != target.parent:
                raise OSError("Missing or linked file")
            target.parent.mkdir(parents = True, exist_ok = True)
            with _download_source(home, source_folder, versions, name) as source:
                try:
                    output = target.open("xb")
                except FileExistsError:
                    continue
                try:
                    with output:
                        shutil.copyfileobj(source, output)
                except OSError:
                    target.unlink(missing_ok = True)
                    raise
        except (OSError, RuntimeError, LookupError):
            summary.missing_documents.append(name)


def read_transcript(path: Path, thread_id: str, session_id: str) -> Transcript:
    db = path.parent
    with read_only_db(db) as conn:
        row = conn.execute("SELECT * FROM chat_threads WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise OSError(f"chat {session_id} is gone")
        thread = studio_db._chat_thread_from_row(row)
        rows = conn.execute(
            "SELECT * FROM chat_messages WHERE thread_id = ? ORDER BY created_at, id", (session_id,)
        ).fetchall()
        scene = _scene(conn, session_id)
    messages = []
    for row in rows:
        # A copy belongs to no run of this install, like a fork or a restored backup.
        data = dict(row)
        for member in scene["cast"] if scene and data["metadata_json"] else ():
            data["metadata_json"] = data["metadata_json"].replace(
                member["id"], member["id_here"] or member["id"]
            )
        data["content_json"], data["metadata_json"] = studio_db._detach_research_message_json(
            data["content_json"], data["metadata_json"]
        )
        message = studio_db._chat_message_from_row(data)
        messages.append(
            {
                **message,
                "id": _mapped(message["id"]),
                "threadId": thread_id,
                "parentId": _mapped(message.get("parentId")),
            }
        )
    _copy_originals(db, messages)
    return Transcript(
        session_id = session_id,
        sidebar_id = thread["pairId"] or session_id,
        thread_id = thread_id,
        title = title_from(thread["title"] or "", "Unsloth chat"),
        created_at_ms = int(thread["createdAt"]),
        updated_at_ms = max(
            int(thread["updatedAt"] or 0), messages[-1]["createdAt"] if messages else 0
        ),
        messages = messages,
        thread = _thread_fields(thread, tools_off = scene is not None),
        by_time = True,
        on_new = partial(_save_scene, db, thread_id, scene) if scene else None,
        on_messages = partial(_copy_chat_files, db, messages, session_id, thread_id),
    )


SOURCE = Source(
    key = "unsloth",
    label = "Unsloth",
    home_env = ("UNSLOTH_IMPORT_STUDIO_HOME",),
    default_home = ".unsloth/studio",
    list_projects = list_projects,
    read_transcript = read_transcript,
    count_sessions = count_sessions,
    session_key = lambda path: path.name,
    prefix_projects = False,
    copy_documents = copy_documents,
    copy_sections = copy_sections,
)
