# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Copies a chat's files along when it joins or leaves a project, since its tools then run in another
folder. Copied, not moved: older replies, and forks, name the folder their files were written in."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import BinaryIO, Iterator, Optional

from loggers import get_logger
from utils.account_context import account_thread
from utils.upload_limits import SANDBOX_UPLOAD_MAX_BYTES

logger = get_logger(__name__)

# The move waits for the copy, and a browser gives up on it after 30 seconds.
MAX_BYTES = SANDBOX_UPLOAD_MAX_BYTES
_POLL_S = 0.5
# A folder or a link holds this one file's place. Any other error is the disk's, and stops the move.
_ONE_FILE = frozenset(
    {None, errno.EEXIST, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG, errno.EINVAL, errno.EILSEQ}
)


@dataclass
class MovedFiles:
    kept: list[str] = field(default_factory = list)
    renamed: dict[str, str] = field(default_factory = dict)
    own_folder: bool = False
    _dest: str = ""
    _made: list[str] = field(default_factory = list)
    _replaced: dict[str, str] = field(default_factory = dict)
    _rows: list[tuple] = field(default_factory = list)

    def undo(self) -> None:
        from core.inference import file_history
        for rel in self._made:
            with contextlib.suppress(OSError):
                file_history._safe_unlink(self._dest, rel)
        for rel, spare in self._replaced.items():
            with contextlib.suppress(OSError):
                file_history.rename_beside(self._dest, spare, rel)

    def finish(self) -> None:
        from core.inference import file_history
        for spare in self._replaced.values():
            with contextlib.suppress(OSError):
                file_history._safe_unlink(self._dest, spare)


@contextlib.contextmanager
def files_follow(thread_id: str, project_id: Optional[str]) -> Iterator[Optional[MovedFiles]]:
    """Wraps the write that changes a chat's project, so the files and the project change together."""
    from storage.studio_db import get_chat_thread

    thread = get_chat_thread(thread_id)
    old, new = (thread or {}).get("projectId") or None, project_id or None
    if thread is None or old == new:
        yield None
        return
    late = _busy(thread_id)
    moved = _copy_files(thread_id, old, new)
    try:
        yield moved
    except BaseException:
        moved.undo()
        raise
    moved.finish()
    _history("note_moved", thread_id, moved._rows)
    if late:
        account_thread(
            target = _copy_late_files, args = (thread_id, old), name = "moved-chat-files", daemon = True
        ).start()


def _busy(thread_id: str) -> bool:
    from core.inference import tool_tasks
    from hub.services.models import account_access
    from state import active_generations

    return thread_id in active_generations.active_thread_ids(account_access.account_scope()) or any(
        task.running() for task in tool_tasks.thread_tasks(thread_id)
    )


def _copy_late_files(thread_id: str, old: Optional[str]) -> None:
    from storage.studio_db import get_chat_thread
    try:
        while _busy(thread_id):
            time.sleep(_POLL_S)
        thread = get_chat_thread(thread_id)
        new = (thread or {}).get("projectId") or None
        if thread is not None and new != old:
            moved = _copy_files(thread_id, old, new)
            moved.finish()
            _history("note_moved", thread_id, moved._rows)
    except Exception:
        logger.warning("Could not copy the late files of chat %s", thread_id, exc_info = True)


def _history(method: str, *args):
    from core.inference import file_history
    try:
        return getattr(file_history.store(), method)(*args)
    except Exception:
        logger.warning("moved chat: could not use the file history", exc_info = True)
        return {}


def _copy_files(thread_id: str, old: Optional[str], new: Optional[str]) -> MovedFiles:
    from core.inference import tools
    from storage.studio_db import ProjectWorkspaceUnavailableError, get_chat_project

    source, target = (tools.project_session_id(p) if p else thread_id for p in (old, new))
    with tools._session_in_flight(source), tools._session_in_flight(target):
        try:
            root = os.path.realpath(tools.resolve_sandbox_workdir(source))
        except ProjectWorkspaceUnavailableError:
            return MovedFiles()
        if not os.path.isdir(root):
            return MovedFiles()
        files, stays = _chat_files(thread_id, root, old)
        if not files and not stays:
            return MovedFiles()
        own_folder = bool(new and (get_chat_project(new) or {}).get("workingFolder"))
        moved = MovedFiles(kept = stays, own_folder = own_folder)
        try:
            dest = os.path.realpath(tools.get_sandbox_workdir(target))
        except ProjectWorkspaceUnavailableError:
            if not own_folder:
                raise
            moved.kept += sorted(files)
            return moved
        if dest == root:
            return MovedFiles()
        moved._dest = dest
        left = _history("moved_files", thread_id, target)
        room = MAX_BYTES
        # Registered as a call, so a tool call running meanwhile does not offer the copies as its own files.
        token = tools._call_started(dest)
        try:
            for rel, (name, size, ours) in sorted(files.items(), key = lambda f: (f[1][1], f[0])):
                hidden = rel.startswith(tools._ATTACHMENTS_DIR + "/")
                if (own_folder and not hidden) or size > room:
                    moved.kept.append(rel)
                    continue
                try:
                    placed, digest, placed_ours = _copy_file(moved, root, rel, name, left)
                except (OSError, LookupError) as exc:
                    if getattr(exc, "errno", None) not in _ONE_FILE:
                        moved.undo()
                        raise
                    if os.path.lexists(os.path.join(root, rel)):
                        moved.kept.append(rel)
                    continue
                room -= size
                if placed != name:
                    moved.renamed[rel] = placed
                # Without a digest the file is this chat's to take along, never to replace.
                moved._rows += [
                    (source, rel, digest if ours else "", name),
                    (target, placed, digest if placed_ours else "", name),
                ]
            if own_folder and moved._rows:
                tools._git_ignore_dir(os.path.join(dest, tools._ATTACHMENTS_DIR))
        finally:
            tools._call_finished(token)
        return moved


def _chat_files(
    thread_id: str, root: str, project_id: Optional[str]
) -> "tuple[dict[str, tuple[str, int, bool]], list[str]]":
    """This chat's files in *root*, rel -> (name to give it, size, made by this chat), and what stays."""
    from core.inference import compaction_transcript, tools

    session = tools.project_session_id(project_id) if project_id else thread_id
    brought = _history("moved_files", thread_id, session)
    created = _history("created_by", thread_id, root)
    if project_id:
        names = {rel: rel for rel, unsure in created.items() if not unsure}
        names.update((rel, name) for rel, (_, name) in brought.items())
        stays = [r for r in created.keys() - names.keys() if os.path.isfile(os.path.join(root, r))]
    else:
        walked, complete = tools._history_walk(root)
        if not complete:
            return {}, sorted(entry for entry in os.listdir(root) if not entry.startswith("."))
        names = {rel: rel for rel in (*created, *walked, *brought)}
        # Named, not copied: dependencies, which tools install again, and a clone's history.
        stays = [
            entry.name
            for entry in os.scandir(root)
            if entry.is_dir(follow_symlinks = False)
            and entry.name != "__pycache__"
            and (entry.name == ".git" or tools._snapshot_skips_dir(root, entry.name))
        ]
    if os.path.isdir(os.path.join(root, tools._ATTACHMENTS_DIR)):
        for sha256 in _attachment_hashes(thread_id):
            folder = f"{tools._ATTACHMENTS_DIR}/{sha256[: tools._ATTACHMENT_PREFIX_LEN]}"
            with contextlib.suppress(OSError):
                for entry in os.listdir(os.path.join(root, folder)):
                    if f"{folder}/{entry}" not in names.values():
                        names.setdefault(f"{folder}/{entry}", f"{folder}/{entry}")
    names.pop(compaction_transcript.file_name(thread_id), None)
    files = {}
    for rel, name in names.items():
        path = os.path.join(root, *rel.split("/"))
        ours = not project_id or bool(brought[rel][0] if rel in brought else rel in created)
        # The next turn puts an untouched attachment there from its original.
        if os.path.isfile(path) and not tools._is_attachment_copy(root, *os.path.split(path)):
            files[rel] = (name, os.path.getsize(path), ours)
    return files, sorted(stays)


def _attachment_hashes(thread_id: str) -> set[str]:
    from core import chat_originals
    from storage.studio_db import list_chat_messages
    return {
        sha256
        for message in list_chat_messages(thread_id)
        for attachment in message.get("attachments") or []
        if (sha256 := chat_originals.attachment_sha256(attachment))
    }


def _copy_file(
    moved: MovedFiles, root: str, rel: str, name: str, left: dict
) -> tuple[str, str, bool]:
    """(name it got, digest, whether this chat put it there)."""
    from core import library
    from core.inference import tools

    stem, ext = os.path.splitext(name)
    digest = None
    with library._open_regular(os.path.join(root, *rel.split("/"))) as source:
        for number in range(1, 1000):
            placed = name if number == 1 else f"{stem} ({number}){ext}"
            path = os.path.join(moved._dest, *placed.split("/"))
            ours = left.get(placed, ("",))[0]
            older = False
            if os.path.lexists(path):
                digest = digest or _digest(source)
                there = tools._file_digest(path)
                if there == digest:
                    return placed, digest, bool(ours)
                older = there is not None and there == ours
                if not older:
                    continue
            try:
                copied = hashlib.sha256()
                spare = f".tmp-{uuid.uuid4().hex[:12]}"
                replaced = tools._install_upload(
                    moved._dest, placed, _chunks(source, copied), older, spare
                )
            except tools.SandboxUploadExists:
                continue
            if replaced:
                moved._replaced[placed] = "/".join([*placed.split("/")[:-1], spare])
            else:
                moved._made.append(placed)
            _keep_mode_and_time(source, path)
            return placed, copied.hexdigest(), True
    raise FileExistsError(errno.EEXIST, "every name is taken", name)


def _chunks(source: BinaryIO, digest) -> Iterator[bytes]:
    source.seek(0)
    while chunk := source.read(1 << 20):
        digest.update(chunk)
        yield chunk


def _digest(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for _chunk in _chunks(source, digest):
        pass
    return digest.hexdigest()


def _keep_mode_and_time(source: BinaryIO, path: str) -> None:
    from core import library
    info = os.fstat(source.fileno())
    with contextlib.suppress(OSError, LookupError), library._open_regular(path) as made:
        if os.utime in os.supports_fd:
            os.fchmod(made.fileno(), info.st_mode & 0o777)
            os.utime(made.fileno(), ns = (info.st_atime_ns, info.st_mtime_ns))
        else:
            os.utime(path, ns = (info.st_atime_ns, info.st_mtime_ns))
