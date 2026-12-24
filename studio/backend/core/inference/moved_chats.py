# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Copies a chat's files along when it joins or leaves a project, since its tools then run in another
folder. Copied, not moved: older replies, and forks, name the folder their files were written in."""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import itertools
import json
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import BinaryIO, Callable, Iterator, Optional

from loggers import get_logger
from utils.account_context import account_thread, current_account_id
from utils.upload_limits import SANDBOX_UPLOAD_MAX_BYTES

logger = get_logger(__name__)

# The move waits for the copy, and a browser gives up on it after 30 seconds.
MAX_BYTES = SANDBOX_UPLOAD_MAX_BYTES
_POLL_S = 0.5
# A folder or a link holds this one file's place. Any other error is the disk's, and stops the move.
_ONE_FILE = frozenset(
    {None, errno.EEXIST, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG, errno.EINVAL, errno.EILSEQ}
)

# What programs keep in the home folder, which is the chat's folder for them.
_HOME_FOLDERS = frozenset(
    ".cache .cargo .conda .config .dotnet .gnupg .gradle .ipython .java .jupyter .keras .local .m2 .npm"
    " .nv .pki .rustup .triton .yarn".split()
)


@dataclass
class MovedFiles:
    kept: list[str] = field(default_factory = list)
    renamed: dict[str, str] = field(default_factory = dict)
    own_folder: bool = False
    _dest: str = ""
    _made: dict[str, str] = field(default_factory = dict)  # path -> digest of the copy
    _placed: set[str] = field(default_factory = set)
    _replaced: dict[str, tuple[str, str]] = field(default_factory = dict)  # path -> backup, digest
    _rows: list[tuple] = field(default_factory = list)
    _seen: dict[str, Optional[str]] = field(default_factory = dict)
    _source: str = ""
    _since: int = 0

    def undo(self) -> None:
        from core.inference import file_history
        for rel in dict.fromkeys([*self._made, *self._replaced]):
            with contextlib.suppress(OSError):
                if rel in self._made and (mark := self._unedited(rel, self._made[rel])):
                    # Out of the way first: an edit made since comes along, and goes back.
                    aside = _beside(rel)
                    file_history.rename_beside(self._dest, rel, aside)
                    self._drop(aside, mark, rel)
            with contextlib.suppress(OSError):
                if rel in self._replaced:
                    self.put_back(self._replaced[rel][0], rel)

    def finish(self) -> None:
        for rel, (spare, digest) in self._replaced.items():
            with contextlib.suppress(OSError):
                self._drop(spare, self._unedited(spare, digest), rel)

    def put_back(self, spare: str, rel: str) -> None:
        from core.inference import file_history, tools
        for name in _numbered(rel):
            dir_fd, leaf, _path = file_history._open_parent(self._dest, name, create_dirs = False)
            try:
                tools._link_in(
                    os.path.join(os.path.dirname(leaf), os.path.basename(spare)), leaf, dir_fd
                )
                return
            except FileExistsError:
                continue
            finally:
                if dir_fd is not None:
                    os.close(dir_fd)

    def _unedited(self, rel: str, digest: str) -> Optional[tuple]:
        """The file's mark while it holds the text this move knows."""
        from core.inference import tools

        path = os.path.join(self._dest, *rel.split("/"))
        mark = _mark(path)
        return mark if tools._file_digest(path) == digest and _mark(path) == mark else None

    def _drop(self, spare: str, mark: Optional[tuple], rel: str) -> None:
        from core.inference import file_history
        if mark and _mark(os.path.join(self._dest, *spare.split("/"))) == mark:
            file_history._safe_unlink(self._dest, spare)
        else:
            self.put_back(spare, rel)


@dataclass(eq = False)
class _Chat:
    lock: threading.Lock = field(default_factory = threading.Lock)
    # Folders left while a reply was running, oldest first, and how each file was then.
    late: list[tuple[Optional[str], dict]] = field(default_factory = list)


_chats: "weakref.WeakValueDictionary[tuple, _Chat]" = weakref.WeakValueDictionary()
_chats_lock = threading.Lock()


def _chat(thread_id: str) -> _Chat:
    with _chats_lock:
        return _chats.setdefault((current_account_id(), thread_id), _Chat())


@contextlib.contextmanager
def files_follow(thread_id: str, project_id: Optional[str]) -> Iterator[Optional[MovedFiles]]:
    from storage.studio_db import get_chat_thread
    chat = _chat(thread_id)
    with chat.lock:
        thread = get_chat_thread(thread_id)
        old, new = (thread or {}).get("projectId") or None, project_id or None
        if thread is None or old == new:
            yield None
            return
        moved = _copy_files(thread_id, old, new)
        try:
            yield moved
        except BaseException:
            moved.undo()
            raise
        moved.finish()
        _history("note_moved", thread_id, moved._rows, moved._source, moved._since)
        # Looked at after the write: a reply may have started, or even ended, during the copy.
        chat.late.append((old, moved._seen))
        if len(chat.late) > 1:
            return
        if _busy(thread_id):
            account_thread(
                target = _wait_for_late_files,
                args = (thread_id, chat),
                name = "moved-chat-files",
                daemon = True,
            ).start()
        else:
            _copy_late_files(thread_id, chat, replied = False)


def bring_edits(project_id: str, folder: Optional[str]) -> None:
    """Just before a project works in *folder* (None: Studio's own), the attached files its chats edited are copied
    there, where no copy is yet. Nothing there is touched."""
    from core.inference import tools
    from storage.studio_db import project_attachments

    try:
        session = tools.project_session_id(project_id)
        left = os.path.realpath(tools.resolve_sandbox_workdir(session))
        target = os.path.realpath(folder or tools.managed_workdir(session))
        if left == target or _tool_in(left):
            return
        room = MAX_BYTES
        for sha256, name in project_attachments(project_id):
            rel = tools.sandbox_attachment_path(sha256, name)
            path = os.path.join(left, *rel.split("/"))
            stamp = tools._spill_stamp(path)
            size = tools._stamp_size(stamp) if stamp and os.path.realpath(path) == path else None
            taken = os.path.lexists(os.path.join(target, *rel.split("/")))
            if taken or size is None or size > room:
                continue
            # Looking takes as long as copying.
            room -= size
            if tools._file_digest(path) == sha256:
                continue
            if time.time() - os.path.getmtime(path) < 1:
                # Another program may be in the middle of saving.
                time.sleep(1)
            with contextlib.suppress(OSError, tools.SandboxUploadExists):
                _copy_in(path, target, rel, stamp)
                if folder:
                    tools._git_ignore_dir(os.path.join(target, tools._ATTACHMENTS_DIR))
    except Exception:  # noqa: BLE001 - without them, the next turn starts from the originals
        logger.warning("could not bring edited attachments along", exc_info = True)


def _tool_in(root: str) -> bool:
    from core.inference import tools
    from utils.paths.path_utils import is_path_within

    with tools._calls_lock:
        folders = list(tools._workdir_calls)
    return any(is_path_within(os.path.realpath(at), root, allow_root = True) for at in folders)


def _copy_in(path: str, target: str, rel: str, stamp: Optional[str]) -> None:
    """SandboxUploadExists when the name is taken, or *path* is not the file it was at *stamp*."""
    from core import library
    from core.inference import tools

    def chunks() -> Iterator[bytes]:
        yield from _chunks(source, hashlib.sha256())
        if tools._spill_stamp(path) != stamp:
            raise tools.SandboxUploadExists(path)

    token = tools._call_started(target)
    try:
        with library._open_regular(path) as source:
            tools._install_upload(target, rel, chunks(), overwrite = False)
            _keep_mode_and_time(source, os.path.join(target, *rel.split("/")))
    finally:
        tools._call_finished(token)


def edits_outlive(root: str, project_id: str) -> dict[str, str]:
    """Before a worktree is deleted: every edited attachment in it that Studio's own folder of a project using it
    does not hold is copied there. {its path: the one it got}. GitRefused when that is not possible."""
    from core.inference import tools
    from core.project_git import GitRefused
    from storage import studio_db
    from utils.paths.path_utils import is_path_within

    if _tool_in(root):
        raise GitRefused("tools_busy")
    users = {root: {project_id}}
    for project in studio_db.list_chat_projects(include_archived = True):
        for folder in (project, *project["folders"]):
            path = folder["workingFolder"] and os.path.realpath(folder["workingFolder"])
            if path and is_path_within(path, root, allow_root = True):
                users.setdefault(path, set()).add(project["id"])
    files, saved = {folder: _attachment_stamps(folder) for folder in users}, {}
    for folder, rel in [(folder, rel) for folder, found in files.items() for rel in found]:
        path, prefix = os.path.join(folder, *rel.split("/")), rel.split("/")[1]
        digest = tools._file_digest(path)
        if digest and digest.startswith(prefix):
            continue
        using = {id for id in users[folder] if studio_db.project_shares_attachment(id, "", prefix)}
        for user in using or {project_id}:
            try:
                home = os.path.realpath(tools.managed_workdir(tools.project_session_id(user)))
                for name in _numbered(rel):
                    there = os.path.join(home, *name.split("/"))
                    if not os.path.lexists(there):
                        _copy_in(path, home, name, files[folder][rel])
                    elif not digest or tools._file_digest(there) != digest:
                        continue
                    break
            except (OSError, LookupError, tools.SandboxUploadExists) as exc:
                raise GitRefused("edits", paths = [rel.rpartition("/")[2]]) from exc
            saved[rel] = name
    if any(_attachment_stamps(folder) != found for folder, found in files.items()):
        raise GitRefused("changed")
    return saved


def _attachment_stamps(root: str) -> dict[str, str]:
    from core.inference import tools

    hidden, found = os.path.join(root, tools._ATTACHMENTS_DIR), {}
    for base, _, names in os.walk(hidden) if os.path.realpath(hidden) == hidden else ():
        for name in names:
            stamp = tools._spill_stamp(os.path.join(base, name))
            if stamp and name != ".gitignore":
                found[os.path.relpath(os.path.join(base, name), root).replace(os.sep, "/")] = stamp
    return found


def note_generated(session_id: Optional[str], result: str) -> None:
    """The file history does not see the picture and video tools, so a project would not know whose file it is."""
    from core.inference import file_history, tools

    turn, (_, _, files) = file_history.current_turn(), result.partition("\n__FILES__:")
    if not (turn and files and session_id and session_id.startswith(tools._PROJECT_SESSION_PREFIX)):
        return
    folder = tools.get_sandbox_workdir(session_id)
    rows = [
        (session_id, rel, tools._file_digest(os.path.join(folder, rel)) or "", _another(rel))
        for rel in (made["name"] for made in json.loads(files.partition("\n")[0]))
    ]
    _history("note_moved", turn[0], rows, session_id, _history("latest") or 0)


def _busy(thread_id: str) -> bool:
    from core.inference import tool_tasks
    from hub.services.models import account_access
    from state import active_generations

    return thread_id in active_generations.active_thread_ids(account_access.account_scope()) or any(
        task.running() for task in tool_tasks.thread_tasks(thread_id)
    )


def _wait_for_late_files(thread_id: str, chat: _Chat) -> None:
    while True:
        while _busy(thread_id):
            time.sleep(_POLL_S)
        with chat.lock:
            if not _busy(thread_id):
                return _copy_late_files(thread_id, chat)


def _copy_late_files(
    thread_id: str,
    chat: _Chat,
    replied: bool = True,
) -> None:
    from storage.studio_db import get_chat_thread
    folders, chat.late = chat.late, []
    for old, seen in folders:
        try:
            thread = get_chat_thread(thread_id)
            new = (thread or {}).get("projectId") or None
            if thread is not None and new != old:
                moved = _copy_files(thread_id, old, new, seen, replied)
                moved.finish()
                _history("note_moved", thread_id, moved._rows, moved._source, moved._since)
        except Exception:
            logger.warning("Could not copy the late files of chat %s", thread_id, exc_info = True)


def _history(method: str, *args):
    from core.inference import file_history
    try:
        return getattr(file_history.store(), method)(*args)
    except Exception:
        logger.warning("moved chat: could not use the file history", exc_info = True)
        return {}


def _copy_files(
    thread_id: str,
    old: Optional[str],
    new: Optional[str],
    seen: Optional[dict] = None,
    replied: bool = False,
) -> MovedFiles:
    """With *seen*, only what changed in the old folder since: the rest may be older than the copy.
    With *replied*, a reply ran on there: a change counts as the chat's own unless another chat may have made it."""
    from core.inference import file_history, tools
    from storage.studio_db import ProjectWorkspaceUnavailableError, get_chat_project

    source, target = (tools.project_session_id(p) if p else thread_id for p in (old, new))
    with tools._session_in_flight(source), tools._session_in_flight(target):
        try:
            root = os.path.realpath(tools.resolve_sandbox_workdir(source))
        except ProjectWorkspaceUnavailableError:
            return MovedFiles()
        if not os.path.isdir(root):
            return MovedFiles()
        since = _history("latest") or 0
        files, stays, stamps = _chat_files(thread_id, root, old, seen or {})
        left = _history("moved_files", thread_id, target)
        places = {name: rel for rel, (_, name) in left.items() if name is not None}
        others = _history("others_texts", thread_id, source)
        if not files and not stays and (seen is not None or not left):
            return MovedFiles()
        own_folder = bool(new and (get_chat_project(new) or {}).get("workingFolder"))
        moved = MovedFiles(
            kept = stays, own_folder = own_folder, _seen = stamps, _source = source, _since = since
        )
        try:
            dest = os.path.realpath(tools.get_sandbox_workdir(target))
        except ProjectWorkspaceUnavailableError:
            if not own_folder and (files or stays):
                raise
            moved.kept += sorted(files)
            return moved
        if dest == root:
            return MovedFiles()
        moved._dest = dest
        room = MAX_BYTES
        # Keeps a tool call running meanwhile from offering the copies as its own files.
        token = tools._call_started(dest)
        try:
            for rel, (name, size, own) in sorted(
                files.items(), key = lambda f: ("//" in f[1][0], f[1][1], f[0])
            ):
                hidden = rel.startswith(tools._ATTACHMENTS_DIR + "/")
                if (own_folder and not hidden) or size > room:
                    same = _path_of(name)
                    there = tools._file_digest(os.path.join(dest, *same.split("/")), size)
                    if (
                        there is None
                        or places.get(name, same) != same
                        or there != tools._file_digest(os.path.join(root, rel))
                    ):
                        moved.kept.append(rel)
                        continue
                    if own_folder:
                        moved._placed.add(same)
                        continue
                mine = functools.partial(
                    _is_mine, thread_id, root, rel, own, others.get(rel), replied
                )
                try:
                    # The next turn has changed its copy: that one keeps the name, and this is another file.
                    if seen is not None and _changed_there(dest, root, rel, places.get(name), left):
                        name = _another(rel)
                    placed, digest, placed_ours = _copy_file(
                        moved,
                        root,
                        rel,
                        name,
                        mine,
                        left,
                        places.get(name),
                    )
                except (OSError, LookupError) as exc:
                    if getattr(exc, "errno", None) not in _ONE_FILE:
                        moved.undo()
                        raise
                    if os.path.lexists(os.path.join(root, rel)):
                        moved.kept.append(rel)
                    continue
                if placed in moved._made:
                    room -= size
                if placed != _path_of(name):
                    moved.renamed[rel] = placed
                text = digest if mine(digest) else file_history.OTHERS + digest
                # Without a digest the file is this chat's to take along, never to replace.
                moved._rows += [
                    (source, rel, text if own is None or digest in own else "", name),
                    (target, placed, text if placed_ours else "", name),
                ]
            moved._rows += [
                (source, rel, file_history.KEPT, files[rel][0])
                for rel in moved.kept
                if rel in files
            ]
            if seen is None:
                moved._rows += _no_longer_ours(moved, files, left, target)
            if own_folder and moved._rows:
                tools._git_ignore_dir(os.path.join(dest, tools._ATTACHMENTS_DIR))
        finally:
            tools._call_finished(token)
        return moved


def _is_mine(
    thread_id: str,
    root: str,
    rel: str,
    own: Optional[set],
    other: Optional[str],
    replied: bool,
    digest: str,
) -> bool:
    if digest == other:
        return False
    if own is None or digest in own:
        return True
    # Nothing is known of a file with an empty set, such as an attachment two chats share.
    return bool(replied and own) and bool(
        _history("no_other_chat_wrote", thread_id, root, rel, digest)
    )


def _changed_there(dest: str, root: str, rel: str, place: Optional[str], left: dict) -> bool:
    from core.inference import tools
    there = tools._file_digest(os.path.join(dest, *place.split("/"))) if place else None
    return there not in (None, left.get(place, ("",))[0]) and there != tools._file_digest(
        os.path.join(root, *rel.split("/"))
    )


def _no_longer_ours(moved: MovedFiles, files: dict, left: dict, target: str) -> list[tuple]:
    """What the chat left in the folder earlier, where someone else's version or a newer one that could not
    be copied has taken its place."""
    from core.inference import file_history, tools

    placed = {name for session, _, _, name in moved._rows if session == target}
    kept = {files[rel][0] for rel in moved.kept if rel in files}
    return [
        (target, rel, "", None)
        for rel, (digest, name) in left.items()
        if name is not None
        and digest != file_history.KEPT
        and name not in placed
        and rel not in moved._placed
        and (
            name in kept
            or not digest
            or tools._file_digest(os.path.join(moved._dest, *rel.split("/"))) != digest
        )
    ]


def _another(rel: str) -> str:
    """The name of a file whose path is already the name of another one of the chat."""
    return f"{rel}//{uuid.uuid4().hex}"


def _path_of(name: str) -> str:
    return name.split("//")[0]


def _numbered(name: str) -> Iterator[str]:
    stem, ext = os.path.splitext(name)
    yield name
    for number in range(2, 1000):
        yield f"{stem} ({number}){ext}"
    raise FileExistsError(errno.EEXIST, "every name is taken", name)


def _chat_files(
    thread_id: str, root: str, project_id: Optional[str], seen: dict
) -> "tuple[dict[str, tuple[str, int, Optional[set]]], list[str], dict]":
    """This chat's files in *root*, rel -> (its one name in every folder, size, digests of this chat's own
    text in it, None for any), what stays, and a stamp of every file. One whose stamp is in *seen* is left out."""
    from core.inference import compaction_transcript, tools
    from storage.studio_db import project_shares_attachment

    session = tools.project_session_id(project_id) if project_id else thread_id
    brought = _history("moved_files", thread_id, session)
    owned = _history("owned_by", thread_id, root, session)
    wrote = _history("last_written", thread_id, root)
    names = {
        rel: name
        for rel, (_, name) in brought.items()
        if name is not None and (not project_id or owned.get(rel) is False)
    }
    if project_id:
        found = [rel for rel, unsure in owned.items() if not unsure]
        stays = [r for r in owned.keys() - set(found) if os.path.isfile(os.path.join(root, r))]
    else:
        walked, complete = tools._history_walk(root)
        if not complete:
            return {}, sorted(entry for entry in os.listdir(root) if not entry.startswith(".")), {}
        found = [*owned, *walked, *brought]
        stays = _left_out(root, found)
    attached, taken = {}, set(names.values())
    if os.path.isdir(os.path.join(root, tools._ATTACHMENTS_DIR)):
        for sha256 in _attachment_hashes(thread_id):
            folder = f"{tools._ATTACHMENTS_DIR}/{sha256[: tools._ATTACHMENT_PREFIX_LEN]}"
            with contextlib.suppress(OSError):
                for entry in os.listdir(os.path.join(root, folder)):
                    attached[f"{folder}/{entry}"] = sha256
                    if f"{folder}/{entry}" not in taken:
                        found.append(f"{folder}/{entry}")
    # A file too large to come along keeps its name: a new one here is another file.
    taken |= set(_history("kept_names", thread_id))
    for rel in found:
        if rel not in names:
            names[rel] = _another(rel) if rel in taken or rel in brought else rel
            taken.add(names[rel])
    names.pop(compaction_transcript.file_name(thread_id), None)
    files, stamps = {}, {}
    for rel, name in names.items():
        path = os.path.join(root, *rel.split("/"))
        stamps[rel] = tools._spill_stamp(path)
        if stamps[rel] is None or stamps[rel] == seen.get(rel):
            continue
        # The next turn puts an untouched attachment there from its original.
        if not tools._is_attachment_copy(root, *os.path.split(path)):
            if project_id and brought.get(rel, ("", None))[1] is not None:
                ours = bool(brought[rel][0]) and (
                    rel not in attached
                    or tools._file_digest(path) == brought[rel][0]
                    or not project_shares_attachment(project_id, thread_id, attached[rel])
                )
            elif not project_id or rel in owned:
                ours = True
            else:
                ours = not project_shares_attachment(project_id, thread_id, attached[rel])
            own = None if ours else set()
            # Someone else can have changed it since. The history skips attachments.
            if project_id and ours and rel not in attached:
                own = {brought[rel][0] if rel in brought else None, *wrote.get(rel, ())}
            files[rel] = (name, os.path.getsize(path), own)
    return files, sorted(stays), stamps


def _left_out(root: str, found: list[str]) -> list[str]:
    """The folders the history walk passes over that hold anything not *found*: a clone's history,
    dependencies, which tools install again, and dot folders. Named, not copied."""
    from core.inference import file_history, tools

    left, copied = [], {os.path.join(root, *rel.split("/")) for rel in found}
    for base, dirs, _names in os.walk(root):
        for name in list(dirs):
            path, top = os.path.join(base, name), base == root
            silent = name == "__pycache__" or (
                top and (name in _HOME_FOLDERS or not file_history.tracked(f"{name}/", ()))
            )
            if not (silent or name.startswith(".") or tools._snapshot_skips_dir(base, name)):
                continue
            dirs.remove(name)
            if (
                not silent
                and not os.path.islink(path)
                and any(
                    os.path.join(folder, file) not in copied
                    for folder, _dirs, files in os.walk(path)
                    for file in files
                )
            ):
                left.append(os.path.relpath(path, root).replace(os.sep, "/"))
    return left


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
    moved: MovedFiles,
    root: str,
    rel: str,
    name: str,
    mine: Callable[[str], bool],
    left: dict,
    place: Optional[str],
) -> tuple[str, str, bool]:
    """(name it got, digest, whether this chat put it there)."""
    from core import library
    from core.inference import tools

    digest = None
    if place and not os.path.lexists(os.path.join(moved._dest, *place.split("/"))):
        place = None
    with library._open_regular(os.path.join(root, *rel.split("/"))) as source:
        for placed in itertools.chain([place] if place else [], _numbered(_path_of(name))):
            if placed in moved._placed:
                continue
            path = os.path.join(moved._dest, *placed.split("/"))
            ours, known = left.get(placed, ("", None))
            older = False
            if os.path.lexists(path):
                if known not in (None, name):
                    continue
                digest = digest or _digest(source)
                stamp = tools._spill_stamp(path)
                there = tools._file_digest(path)
                if there == digest:
                    moved._placed.add(placed)
                    return placed, digest, bool(ours)
                older = there is not None and there == ours and mine(digest)
                if not older:
                    continue
            spare = _beside(placed)
            try:
                copied = hashlib.sha256()
                chunks = _chunks(source, copied)
                if older:
                    chunks = _unless_edited(path, stamp, chunks, mine, copied)
                replaced = tools._install_upload(
                    moved._dest, placed, chunks, older, os.path.basename(spare)
                )
            except BaseException as exc:
                taken = isinstance(exc, tools.SandboxUploadExists)
                if older and os.path.lexists(os.path.join(moved._dest, *spare.split("/"))):
                    if taken:
                        moved._replaced[placed] = (spare, ours)
                    else:
                        with contextlib.suppress(OSError):
                            moved.put_back(spare, placed)
                if taken:
                    continue
                raise
            moved._made[placed] = copied.hexdigest()
            if replaced:
                moved._replaced[placed] = (spare, ours)
            _keep_mode_and_time(source, path)
            moved._placed.add(placed)
            return placed, copied.hexdigest(), True


def _beside(rel: str) -> str:
    return "/".join([*rel.split("/")[:-1], f".tmp-{uuid.uuid4().hex[:12]}"])


def _mark(path: str) -> Optional[tuple]:
    """What an edit changes and a rename does not."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _unless_edited(
    path: str, stamp: Optional[str], chunks: Iterator[bytes], mine: Callable[[str], bool], copied
) -> Iterator[bytes]:
    from core.inference import tools
    yield from chunks
    # Someone else may have edited either file during the copy.
    if tools._spill_stamp(path) != stamp or not mine(copied.hexdigest()):
        raise tools.SandboxUploadExists(path)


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
