# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""/rewind file history (processes, packages not restored); index on the tool's worker thread, not event loop."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import os
import sqlite3
import stat as stat_mod
import threading
import time
import uuid
import zlib
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import PurePath, PurePosixPath
from typing import Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

try:
    import zstandard as _zstandard
except ImportError:
    _zstd = None
else:

    class _Zstd(threading.local):
        """A pair per thread: no two threads (or accounts) may use one of these objects at once."""

        def __init__(self):
            self.compress = _zstandard.ZstdCompressor(level = 1).compress
            self.decompress = _zstandard.ZstdDecompressor().decompress

    _zstd = _Zstd()

_RAW, _ZLIB, _ZSTD = b"R", b"Z", b"S"

MAX_FILE_BYTES = 16 << 20
BASELINE_BUDGET_BYTES = 256 << 20
CALL_BUDGET_BYTES = 256 << 20
CHAT_CAP_CHECKPOINTS = 500
GLOBAL_CAP_BYTES = 2 << 30
GC_AFTER_BYTES = 128 << 20
PACK_THREADS = 4
PACK_FILES = 64
PACK_BYTES = 1 << 20
PACK_AHEAD_BYTES = 32 << 20
# Each pass reads every file again; a longer chain of moved text leaves all of them alone.
MAX_PLAN_PASSES = 10
# The coarsest file time step (FAT): a write this soon after the last one can carry the same time.
FRESH_NS = 2_000_000_000
_SKIP_PREFIXES = (".unsloth_attachments/", "unsloth-tmp/", ".unsloth_tool_output/")

# Stands for the digest of a file a move could not copy: it is only there, so no copy may replace it.
KEPT = "?"
# Before the digest of a text someone else wrote, which a move took along.
OTHERS = "~"

# (thread_id, user_message_id) of the turn being served, set once per chat request.
_TURN: ContextVar = ContextVar("unsloth_file_history_turn", default = None)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs(
  hash TEXT PRIMARY KEY, size INTEGER NOT NULL, stored INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints(
  id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT, workdir TEXT NOT NULL, turn_id TEXT,
  kind TEXT NOT NULL, ambiguous INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ck_chat ON checkpoints(chat_id, turn_id);
CREATE TABLE IF NOT EXISTS file_versions(
  checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id) ON DELETE CASCADE,
  rel_path TEXT NOT NULL, before_kind TEXT NOT NULL, before_blob TEXT, before_mode INTEGER,
  after_kind TEXT NOT NULL, after_blob TEXT, after_mode INTEGER,
  PRIMARY KEY(checkpoint_id, rel_path));
CREATE INDEX IF NOT EXISTS fv_before ON file_versions(before_blob);
CREATE INDEX IF NOT EXISTS fv_after ON file_versions(after_blob);
CREATE TABLE IF NOT EXISTS rewrites(
  checkpoint_id INTEGER NOT NULL REFERENCES checkpoints(id) ON DELETE CASCADE,
  rel_path TEXT NOT NULL, blob TEXT, PRIMARY KEY(checkpoint_id, rel_path));
CREATE INDEX IF NOT EXISTS rw_blob ON rewrites(blob);
CREATE TABLE IF NOT EXISTS workdir_state(
  workdir TEXT NOT NULL, rel_path TEXT NOT NULL, mtime_ns INTEGER, size INTEGER, digest TEXT,
  kind TEXT NOT NULL, blob TEXT, mode INTEGER, PRIMARY KEY(workdir, rel_path));
CREATE INDEX IF NOT EXISTS ws_blob ON workdir_state(blob);
CREATE TABLE IF NOT EXISTS workdirs(workdir TEXT PRIMARY KEY, baseline_at REAL);
CREATE TABLE IF NOT EXISTS chat_workdirs(chat_id TEXT NOT NULL, workdir TEXT NOT NULL,
  PRIMARY KEY(chat_id, workdir));
CREATE TABLE IF NOT EXISTS chat_files(
  chat_id TEXT NOT NULL, session_id TEXT NOT NULL, rel_path TEXT NOT NULL, digest TEXT NOT NULL,
  name TEXT, checkpoint_id INTEGER NOT NULL, PRIMARY KEY(chat_id, session_id, rel_path));
CREATE INDEX IF NOT EXISTS cf_name ON chat_files(chat_id, session_id, name);
CREATE TABLE IF NOT EXISTS attachment_writes(
  chat_id TEXT NOT NULL, workdir TEXT NOT NULL, rel_path TEXT NOT NULL, digest TEXT,
  PRIMARY KEY(chat_id, workdir, rel_path));
CREATE TABLE IF NOT EXISTS trimmed_changes(
  workdir TEXT NOT NULL, rel_path TEXT NOT NULL, chat_id TEXT NOT NULL, after_kind TEXT NOT NULL,
  kind TEXT NOT NULL, ambiguous INTEGER NOT NULL, checkpoint_id INTEGER NOT NULL,
  PRIMARY KEY(workdir, rel_path, chat_id, after_kind));
CREATE TABLE IF NOT EXISTS trimmed_writes(
  workdir TEXT NOT NULL, rel_path TEXT NOT NULL, chat_id TEXT NOT NULL,
  checkpoint_id INTEGER NOT NULL, blob TEXT, PRIMARY KEY(workdir, rel_path, chat_id));
"""


class RewindBusy(RuntimeError):
    """A tool call is running in the folder, or another restore is."""


@dataclass
class _Entry:
    mtime_ns: int
    size: int
    digest: Optional[str]
    kind: str  # "blob" or "untracked" (over the size cap or budget, or unreadable)
    blob: Optional[str]
    mode: Optional[int]
    fresh: bool = False  # read within FRESH_NS of its file time


@dataclass
class CallToken:
    chat_id: str
    workdir: str
    turn_id: str
    ambiguous: bool = False
    done: bool = False


@dataclass
class RewindReport:
    has_changes: bool = False
    restored: list = field(default_factory = list)
    deleted: list = field(default_factory = list)
    recreated: list = field(default_factory = list)
    conflicts: list = field(default_factory = list)
    untracked: list = field(default_factory = list)
    errors: list = field(default_factory = list)
    undo_turn_id: Optional[str] = None
    planned: set = field(default_factory = set)
    kept: set = field(default_factory = set)

    def as_dict(self) -> dict:
        return {
            "has_changes": self.has_changes,
            "restored": self.restored,
            "deleted": self.deleted,
            "recreated": self.recreated,
            "conflicts": self.conflicts,
            "untracked": self.untracked,
            "errors": self.errors,
            "undo_turn_id": self.undo_turn_id,
        }


def set_turn(thread_id: Optional[str], user_message_id: Optional[str]) -> None:
    """Without both ids nothing is captured."""
    _TURN.set((thread_id, user_message_id) if thread_id and user_message_id else None)


def current_turn() -> Optional[tuple]:
    return _TURN.get()


def tracked(rel: str, exclude: "Iterable[str]") -> bool:
    return not rel.startswith(_SKIP_PREFIXES) and rel not in exclude


def _key(snap_value) -> tuple:
    # (mtime_ns, size, digest); the digest is None off FAT-like volumes.
    return (snap_value[0], snap_value[1], snap_value[2] if len(snap_value) > 2 else None)


def _probe(
    workdir: str,
    rels: "Iterable[str]",
    *,
    strict: bool = False,
) -> dict:
    """A file behind a linked folder counts as gone."""
    root = os.path.realpath(workdir)
    found = {}
    listings: dict = {}
    for rel in rels:
        path = os.path.join(root, *rel.split("/"))
        parent = os.path.dirname(path)
        try:
            if os.path.realpath(parent) != parent:
                continue
            # A case-insensitive volume finds "Readme.md" after a rename to "README.md".
            if parent not in listings:
                listings[parent] = set(os.listdir(parent))
            if os.path.basename(path) not in listings[parent]:
                continue
            info = os.lstat(path)
        except OSError:
            if strict:
                raise
            continue
        if stat_mod.S_ISREG(info.st_mode):
            found[rel] = (info.st_mtime_ns, info.st_size, None)
    return found


def _holds(workdir: str, rel: str, data: Optional[bytes]) -> bool:
    try:
        key = _probe(workdir, [rel], strict = True).get(rel)
    except (FileNotFoundError, NotADirectoryError):
        # A deleted subfolder undoes a creation; a missing project proves nothing.
        return data is None and os.path.isdir(workdir)
    except OSError:
        return False
    if key is None or data is None:
        return key is None and data is None
    if key[1] != len(data):
        return False
    try:
        fd = os.open(
            os.path.join(workdir, rel),
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
        )
        with os.fdopen(fd, "rb") as fh:
            return fh.read(len(data) + 1) == data
    except OSError:
        return False


class FileHistory:
    """One per account. Every method is blocking: call it from a worker thread."""

    def __init__(self, root: str):
        self.root = root
        self.objects = os.path.join(root, "objects")
        os.makedirs(os.path.join(self.objects, "tmp"), exist_ok = True)
        self._db = sqlite3.connect(
            os.path.join(root, "index.sqlite"), check_same_thread = False, isolation_level = None
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)
        self._lock = threading.RLock()
        self._state: dict = {}  # workdir -> rel -> _Entry, write-through cache of workdir_state
        self._active: dict = {}  # workdir -> [CallToken]
        self._restoring: set = set()
        self._since_gc = 0
        self._added = 0  # bytes stored since the last gc

    def _blob_path(self, digest: str) -> str:
        return os.path.join(self.objects, digest[:2], digest[2:])

    def _put_blob(self, data: bytes) -> str:
        return self._store(*self._pack(data))

    def _pack(self, data: bytes) -> tuple:
        """(digest, size, stored size, payload), the payload None when the store has it. Any thread."""
        digest = hashlib.sha256(data).hexdigest()
        try:
            return digest, len(data), os.path.getsize(self._blob_path(digest)), None
        except OSError:
            pass
        probe = data[: 64 << 10]
        if _zstd is not None:
            codec, compress = _ZSTD, _zstd.compress
        else:
            codec, compress = _ZLIB, lambda chunk: zlib.compress(chunk, 1)
        # Weights and archives do not compress: a probe keeps them from paying for the attempt.
        packed = compress(probe) if probe else b""
        if probe and len(packed) < 0.9 * len(probe):
            payload = codec + (packed if len(probe) == len(data) else compress(data))
        else:
            payload = _RAW + data
        return digest, len(data), len(payload), payload

    def _store(self, digest: str, size: int, stored: int, payload: Optional[bytes]) -> str:
        if payload is not None:
            path = self._blob_path(digest)
            os.makedirs(os.path.dirname(path), exist_ok = True)
            tmp = os.path.join(self.objects, "tmp", uuid.uuid4().hex)
            with open(tmp, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        # Also without a payload: a row lost to a crash or a rolled-back call would leave the file uncounted.
        self._db.execute(
            "INSERT OR IGNORE INTO blobs VALUES(?,?,?,?)", (digest, size, stored, time.time())
        )
        if payload is not None:
            self._added += stored
        return digest

    def _get_blob(self, digest: str) -> bytes:
        with open(self._blob_path(digest), "rb") as fh:
            payload = fh.read()
        return self.unpack(digest, payload)

    @staticmethod
    def unpack(
        digest: str,
        payload: bytes,
        limit: Optional[int] = None,
    ) -> bytes:
        codec, body = payload[:1], payload[1:]
        try:
            if codec == _ZLIB:
                data = (
                    zlib.decompressobj().decompress(body, limit + 1)
                    if limit
                    else zlib.decompress(body)
                )
            elif codec == _ZSTD:
                if _zstd is None:
                    raise OSError("this file was stored with zstd, which is not installed")
                if limit and not 0 <= _zstandard.frame_content_size(body) <= limit:
                    raise OSError("Invalid history frame size")
                data = _zstd.decompress(body)
            else:
                data = body
        except OSError:
            raise
        except Exception as exc:  # zlib.error, zstd.ZstdError: one file's error, not the rewind's
            raise OSError("stored copy is damaged") from exc
        # A torn write after a crash is reported, never restored.
        if (limit and len(data) > limit) or hashlib.sha256(data).hexdigest() != digest:
            raise OSError("stored copy is damaged")
        return data

    def _load_state(self, workdir: str) -> dict:
        state = self._state.get(workdir)
        if state is None:
            state = {
                row[0]: _Entry(*row[1:])
                for row in self._db.execute(
                    "SELECT rel_path, mtime_ns, size, digest, kind, blob, mode FROM workdir_state WHERE workdir=?",
                    (workdir,),
                )
            }
            self._state[workdir] = state
        return state

    def _capture(
        self,
        workdir: str,
        rel: str,
        key: tuple,
        budget: Optional[list],
        saved: Optional[str] = None,
    ) -> tuple:
        mtime_ns, size, digest = key
        data, mode = None, None
        fresh = abs(time.time_ns() - mtime_ns) < FRESH_NS
        if size <= MAX_FILE_BYTES and (saved or budget is None or budget[0] >= size):
            try:
                fd = os.open(
                    os.path.join(workdir, rel),
                    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0),
                )
                with os.fdopen(fd, "rb") as fh:
                    mode = stat_mod.S_IMODE(os.fstat(fh.fileno()).st_mode)
                    data = fh.read(MAX_FILE_BYTES + 1)
            except OSError:
                data = None
        if data is None or len(data) > MAX_FILE_BYTES:
            return _Entry(mtime_ns, size, digest, "untracked", None, mode), None
        if saved:
            if hashlib.sha256(data).hexdigest() == saved:
                return _Entry(mtime_ns, size, digest, "blob", saved, mode, fresh), None
            if budget is not None and len(data) > budget[0]:
                return _Entry(mtime_ns, size, digest, "untracked", None, mode), None
        if budget is not None:
            budget[0] -= len(data)
        return _Entry(mtime_ns, size, digest, "blob", None, mode, fresh), data

    def _capture_all(self, workdir: str, files: list) -> list:
        """Reads and stores stay on this thread; pool threads only pack."""
        entries: list = []
        batch: list = []
        size = ahead = 0
        waiting: deque = deque()
        placed: set = set()
        pool = None

        def pack(blobs):
            return [self._pack(data) for data in blobs]

        def store_oldest():
            nonlocal ahead
            owners, length, packed = waiting.popleft()
            for entry, blob in zip(owners, packed.result()):
                entry.blob = blob[0]
                # Packed together, two files of one content both come with a payload.
                if blob[0] not in placed:
                    placed.add(self._store(*blob))
            ahead -= length

        def hand_over():
            nonlocal ahead
            while waiting and (waiting[0][2].done() or ahead + size > PACK_AHEAD_BYTES):
                store_oldest()
            blobs = [data for _, data in batch]
            try:
                packed = pool.submit(pack, blobs)
            except RuntimeError:
                packed = Future()
                packed.set_result(pack(blobs))
            waiting.append(([entry for entry, _ in batch], size, packed))
            ahead += size

        try:
            for file in files:
                entry, data = self._capture(workdir, *file)
                entries.append(entry)
                if data is None:
                    continue
                if batch and (len(batch) >= PACK_FILES or size + len(data) > PACK_BYTES):
                    if pool is None:
                        threads = min(PACK_THREADS, os.cpu_count() or 1)
                        pool = ThreadPoolExecutor(
                            threads, thread_name_prefix = "unsloth-file-history"
                        )
                    hand_over()
                    batch, size = [], 0
                batch.append((entry, data))
                size += len(data)
            if pool is None:
                for entry, data in batch:
                    entry.blob = self._put_blob(data)
            elif batch:
                hand_over()
            while waiting:
                store_oldest()
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures = True)
        return entries

    def _sync(
        self,
        workdir: str,
        snap: dict,
        paths: Optional[set] = None,
        complete: bool = True,
        budget: Optional[list] = None,
        rewritten: Optional[dict] = None,
    ) -> dict:
        """rel -> (old, new); complete says whether a name missing from snap is really gone."""
        state = self._load_state(workdir)
        if paths is None and complete:
            # edit_file records files no walk lists, such as .github/workflows/ci.yml.
            snap = {**_probe(workdir, [rel for rel in state if rel not in snap]), **snap}
        first = (
            not state
            and self._db.execute("SELECT 1 FROM workdirs WHERE workdir=?", (workdir,)).fetchone()
            is None
        )
        # Per sync, not only the baseline: one call writing thousands of large files must not copy them all.
        budget = budget or [BASELINE_BUDGET_BYTES if first else CALL_BUDGET_BYTES]
        changes: dict = {}
        names = snap.keys() if first or paths is None else paths
        todo, files = [], []
        for rel in names:
            if rel not in snap:
                continue
            key = _key(snap[rel])
            old = state.get(rel)
            same = old is not None and (old.mtime_ns, old.size, old.digest) == key
            if same and not (old.fresh and old.digest is None):
                continue
            # Same time and size but not hashed this time: only its content tells whether it changed.
            unhashed = old is not None and key == (old.mtime_ns, old.size, None)
            todo.append((rel, old, same))
            # A restore clears size. Verify saved bytes without charging them as new content.
            saved = old.blob if old is not None and old.size is None else None
            files.append((rel, key, None if unhashed else budget, saved))
        for (rel, old, same), new in zip(todo, self._capture_all(workdir, files)):
            if same and new.kind == "untracked":
                continue  # unreadable just now, which says nothing about a change
            if old is not None and old.kind == new.kind == "blob" and old.blob == new.blob:
                if rewritten is not None and old.mtime_ns != new.mtime_ns:
                    rewritten[rel] = new.blob
                # Same content, so a known digest still holds; a probe that hashed nothing must not drop it.
                old.mtime_ns, old.size = new.mtime_ns, new.size
                old.mode, old.fresh = new.mode, new.fresh
                old.digest = old.digest if new.digest is None else new.digest
                self._db.execute(
                    "UPDATE workdir_state SET mtime_ns=?, size=?, digest=?, mode=? WHERE workdir=? AND rel_path=?",
                    (old.mtime_ns, old.size, old.digest, old.mode, workdir, rel),
                )
                continue
            changes[rel] = (old, new)
        gone = (paths or set()) if paths is not None else (state.keys() if complete else ())
        for rel in [r for r in gone if r in state and r not in snap]:
            changes[rel] = (state[rel], None)
        for rel, (_old, new) in changes.items():
            if new is None:
                state.pop(rel, None)
                self._db.execute(
                    "DELETE FROM workdir_state WHERE workdir=? AND rel_path=?", (workdir, rel)
                )
            else:
                state[rel] = new
                self._db.execute(
                    "INSERT OR REPLACE INTO workdir_state VALUES(?,?,?,?,?,?,?,?)",
                    (
                        workdir,
                        rel,
                        new.mtime_ns,
                        new.size,
                        new.digest,
                        new.kind,
                        new.blob,
                        new.mode,
                    ),
                )
        if first:
            self._db.execute("INSERT OR IGNORE INTO workdirs VALUES(?,?)", (workdir, time.time()))
            return {}  # the baseline is where history starts, not a change
        if paths is None and not complete:
            # A capped walk missed these: probe them, or a rewind works from stale state.
            missed = {rel for rel in state if rel not in snap}
            if missed:
                changes.update(
                    self._sync(
                        workdir,
                        _probe(workdir, missed),
                        missed,
                        budget = budget,
                        rewritten = rewritten,
                    )
                )
        return changes

    def _walk_sync(
        self,
        workdir: str,
        walk,
        extra = (),
    ) -> dict:
        snap, complete = walk(workdir)
        changes = self._sync(workdir, snap, None, complete)
        missed = {rel for rel in extra if rel not in snap}
        if missed:
            changes.update(self._sync(workdir, _probe(workdir, missed), missed))
        return changes

    def _record(
        self,
        chat_id,
        workdir,
        turn_id,
        kind,
        changes,
        ambiguous = False,
        rewritten = None,
    ) -> Optional[int]:
        if not changes and not rewritten:
            return None
        cur = self._db.execute(
            "INSERT INTO checkpoints(chat_id, workdir, turn_id, kind, ambiguous, created_at) VALUES(?,?,?,?,?,?)",
            (chat_id, workdir, turn_id, kind, int(ambiguous), time.time()),
        )
        rows = []
        for rel, (old, new) in changes.items():
            rows.append(
                (
                    cur.lastrowid,
                    rel,
                    "absent" if old is None else old.kind,
                    old.blob if old else None,
                    old.mode if old else None,
                    "absent" if new is None else new.kind,
                    new.blob if new else None,
                    new.mode if new else None,
                )
            )
        self._db.executemany("INSERT INTO file_versions VALUES(?,?,?,?,?,?,?,?)", rows)
        self._db.executemany(
            "INSERT INTO rewrites VALUES(?,?,?)",
            [(cur.lastrowid, rel, blob) for rel, blob in (rewritten or {}).items()],
        )
        return cur.lastrowid

    def _transaction(self, workdir: str, body):
        self._db.execute("BEGIN")
        try:
            result = body()
            self._db.execute("COMMIT")
            return result
        except BaseException:
            self._db.execute("ROLLBACK")
            self._state.pop(workdir, None)
            raise

    def needs_baseline(self, workdir: str) -> bool:
        workdir = os.path.realpath(workdir)
        with self._lock:
            return (
                not self._load_state(workdir)
                and self._db.execute(
                    "SELECT 1 FROM workdirs WHERE workdir=?", (workdir,)
                ).fetchone()
                is None
            )

    def begin(
        self,
        chat_id,
        workdir,
        turn_id,
        snap,
        paths = None,
        complete = True,
    ) -> CallToken:
        workdir = os.path.realpath(workdir)
        with self._lock:
            if workdir in self._restoring:
                raise RewindBusy("a rewind is running in this folder")
            token = CallToken(chat_id, workdir, turn_id)
            running = self._active.setdefault(workdir, [])

            def body():
                # Kept even when the call changes nothing: deleting the chat releases its folder's images.
                self._db.execute(
                    "INSERT OR IGNORE INTO chat_workdirs VALUES(?,?)", (chat_id, workdir)
                )
                rewritten: dict = {}
                changes = self._sync(workdir, snap, paths, complete, rewritten = rewritten)
                if running:
                    # Concurrent writes cannot be told apart, so the earliest call owns them and both are flagged.
                    owner = running[0]
                    owner.ambiguous = True
                    others = [call for call in running if call.chat_id != chat_id]
                    for call in others:
                        call.ambiguous = True
                    # edit_file writes only the file it names: beside this chat's own server it is ours.
                    token.ambiguous = paths is None or bool(others)
                    self._record(
                        owner.chat_id, workdir, owner.turn_id, "tool", changes, True, rewritten
                    )
                else:
                    self._record(None, workdir, None, "external", changes)

            self._transaction(workdir, body)
            running.append(token)
            return token

    def end(
        self,
        token: CallToken,
        snap,
        paths = None,
        complete = True,
        still_running = False,
        wrote = None,
    ) -> Optional[int]:
        if token.done:
            return None
        token.done = not still_running
        rewritten: dict = {}

        def record():
            changes = self._sync(token.workdir, snap, paths, complete, rewritten = rewritten)
            for rel in (paths or ()) if wrote else ():
                entry = self._load_state(token.workdir).get(rel)
                if entry is not None:
                    # Another chat may have written since the edit.
                    self.note_edit(token.chat_id, token.workdir, rel, entry.blob and wrote)
            return self._record(
                token.chat_id,
                token.workdir,
                token.turn_id,
                "tool",
                changes,
                token.ambiguous,
                rewritten,
            )

        with self._lock:
            try:
                checkpoint = self._transaction(token.workdir, record)
            finally:
                if still_running:
                    # The user works on while it runs: its writes cannot be told apart from theirs.
                    token.ambiguous = True
                else:
                    running = self._active.get(token.workdir, [])
                    if token in running:
                        running.remove(token)
                    if not running:
                        self._active.pop(token.workdir, None)
            if checkpoint is not None:
                self._trim_chat(token.chat_id)
            return checkpoint

    def note_written(self, chat_id, workdir, turn_id, rels, snap, complete) -> None:
        workdir = os.path.realpath(workdir)

        def body():
            self._db.execute("INSERT OR IGNORE INTO chat_workdirs VALUES(?,?)", (chat_id, workdir))
            self._sync(workdir, {**_probe(workdir, rels), **snap}, set(rels), complete)
            state = self._load_state(workdir)
            written = {rel: state[rel].blob for rel in rels if rel in state}
            return self._record(chat_id, workdir, turn_id, "tool", {}, rewritten = written)

        with self._lock:
            if self._transaction(workdir, body) is not None:
                self._trim_chat(chat_id)

    def owned_by(self, chat_id, workdir, session_id) -> dict:
        """Files this chat made or brought, not made anew since -> whether someone else may have made them."""
        workdir = os.path.realpath(workdir)
        since, owner, gone = {}, {}, {}
        with self._lock:
            for rel, name, checkpoint in self._db.execute(
                "SELECT rel_path, name, checkpoint_id FROM chat_files WHERE chat_id=? AND session_id=?",
                (chat_id, session_id),
            ):
                since[rel] = checkpoint
                owner[rel] = None if name is None else False
            versions = self._db.execute(
                "SELECT rel_path, after_kind, chat_id, kind, ambiguous, checkpoint_id AS id"
                " FROM trimmed_changes WHERE workdir=? UNION ALL"
                " SELECT fv.rel_path, fv.after_kind, c.chat_id, c.kind, c.ambiguous, c.id"
                " FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id"
                " WHERE c.workdir=? AND 'absent' IN (fv.before_kind, fv.after_kind) ORDER BY id",
                (workdir, workdir),
            ).fetchall()
        for rel, after, chat, kind, ambiguous, checkpoint in versions:
            if checkpoint <= since.get(rel, 0):
                continue
            if after == "absent":
                gone[rel], owner[rel] = owner.get(rel), None
            elif kind == "rewind":
                owner[rel] = gone.pop(rel, owner.get(rel))
            # A copy a move put there shows up later, as made by nobody.
            elif rel in gone or owner.get(rel) is None:
                gone.pop(rel, None)
                owner[rel] = bool(ambiguous) if (chat, kind) == (chat_id, "tool") else None
        return {rel: unsure for rel, unsure in owner.items() if unsure is not None}

    def last_written(self, chat_id, workdir) -> dict:
        workdir = os.path.realpath(workdir)
        with self._lock:
            last = dict(
                self._db.execute(
                    "SELECT fv.rel_path, fv.after_blob FROM file_versions fv"
                    " JOIN checkpoints c ON c.id=fv.checkpoint_id"
                    " WHERE c.chat_id=? AND c.workdir=? AND c.ambiguous=0 ORDER BY c.id",
                    (chat_id, workdir),
                )
            )
            wrote = {rel: {digest} for rel, digest in last.items()}
            for rel, digest in self._db.execute(
                "SELECT rel_path, digest FROM attachment_writes WHERE chat_id=? AND workdir=?",
                (chat_id, workdir),
            ):
                wrote.setdefault(rel, set()).add(digest)
        return wrote

    _VERSIONS = (
        "FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id"
        " WHERE c.workdir=? AND fv.rel_path=?"
    )
    _REWRITES = (
        "FROM rewrites r JOIN checkpoints c ON c.id=r.checkpoint_id"
        " WHERE c.workdir=? AND r.rel_path=?"
    )

    @classmethod
    def last_write(
        cls,
        db,
        workdir,
        rel,
        chat_id,
        *,
        tables = None,
    ):
        queries = [
            f"SELECT c.id, fv.after_blob {cls._VERSIONS} AND c.chat_id=? AND fv.after_kind<>'absent'"
        ]
        if tables is None or "rewrites" in tables:
            queries.append(f"SELECT c.id, r.blob {cls._REWRITES} AND c.chat_id=?")
        if tables is None or "trimmed_writes" in tables:
            queries.append(
                "SELECT checkpoint_id, blob FROM trimmed_writes"
                " WHERE workdir=? AND rel_path=? AND chat_id=?"
            )
        return db.execute(
            " UNION ALL ".join(queries) + " ORDER BY 1 DESC LIMIT 1",
            (workdir, rel, chat_id) * len(queries),
        ).fetchone()

    @classmethod
    def later_write(
        cls,
        db,
        workdir,
        rel,
        checkpoint,
        *,
        tables = None,
    ):
        queries = [f"SELECT 1 {cls._VERSIONS} AND c.id>?"]
        if tables is None or "rewrites" in tables:
            queries.append(f"SELECT 1 {cls._REWRITES} AND c.id>?")
        if tables is None or "trimmed_writes" in tables:
            queries.append(
                "SELECT 1 FROM trimmed_writes WHERE workdir=? AND rel_path=? AND checkpoint_id>?"
            )
        return db.execute(
            " UNION ALL ".join(queries) + " LIMIT 1",
            (workdir, rel, checkpoint) * len(queries),
        ).fetchone()

    def version_of(self, chat_id, workdir, rel, path) -> "tuple[Optional[bytes], bool]":
        """What this chat last wrote there; without a copy of it, whether *path* is a later version."""
        workdir = os.path.realpath(workdir)
        with self._lock:
            # Ambiguous ones count: beside another chat's server every call is, and it still wrote them.
            wrote = self.last_write(self._db, workdir, rel, chat_id)
            if wrote is None:
                return None, False
            checkpoint, blob = wrote
            now = self._load_state(workdir).get(rel)
            if blob is not None:
                with contextlib.suppress(OSError):
                    return self._get_blob(blob), False
                return None, now is None or now.blob != blob
            changed = self.later_write(self._db, workdir, rel, checkpoint)
        # A write outside Unsloth is recorded only when the next call starts.
        with contextlib.suppress(OSError):
            live = os.stat(path)
            changed = changed or (
                now and (live.st_mtime_ns, live.st_size) != (now.mtime_ns, now.size)
            )
        return None, bool(changed)

    def no_other_chat_wrote(self, chat_id, workdir, rel, digest) -> bool:
        """False too while another chat's call runs there: what it wrote is recorded when it ends."""
        workdir = os.path.realpath(workdir)
        with self._lock:
            if any(token.chat_id != chat_id for token in self._active.get(workdir, [])):
                return False
            return not self._db.execute(
                "SELECT 1 FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id"
                " WHERE c.workdir=? AND c.chat_id<>? AND fv.rel_path=? AND fv.after_blob=? LIMIT 1",
                (workdir, chat_id, rel, digest),
            ).fetchone()

    def note_edit(self, chat_id, workdir, rel, digest) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO attachment_writes VALUES(?,?,?,?)",
                (chat_id, os.path.realpath(workdir), rel, digest),
            )

    def copy_attachment_edit(
        self,
        source,
        rel,
        target,
        name,
        digest,
        chat_id = None,
    ) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO attachment_writes SELECT chat_id, ?, ?, digest"
                " FROM attachment_writes WHERE workdir=? AND rel_path=? AND digest=?"
                " AND (? IS NULL OR chat_id=?)",
                (target, name, source, rel, digest, chat_id, chat_id),
            )

    def last_wrote(self, chat_id, workdir, rel, digest) -> bool:
        workdir = os.path.realpath(workdir)
        with self._lock:
            if rel not in _probe(workdir, [rel]):
                return False
            own = {
                left
                for (left,) in self._db.execute(
                    "SELECT digest FROM chat_files WHERE chat_id=? AND rel_path=?"
                    " UNION SELECT digest FROM attachment_writes WHERE chat_id=? AND rel_path=? AND workdir=?"
                    " UNION SELECT fv.after_blob FROM file_versions fv"
                    " JOIN checkpoints c ON c.id=fv.checkpoint_id WHERE c.chat_id=? AND fv.rel_path=?"
                    " AND c.workdir=? AND c.kind='tool' AND c.ambiguous=0"
                    " UNION SELECT r.blob FROM rewrites r"
                    " JOIN checkpoints c ON c.id=r.checkpoint_id WHERE c.chat_id=? AND r.rel_path=?"
                    " AND c.workdir=? AND c.kind='tool' AND c.ambiguous=0",
                    (chat_id, rel, *(chat_id, rel, workdir) * 3),
                )
            }
            own.discard(None)
            if digest in own:
                return True
            if not self.no_other_chat_wrote(chat_id, workdir, rel, digest):
                return False
            now = self._load_state(workdir).get(rel)
            known = (now.kind, now.blob) if now else ("absent", None)
            for chat, *before, kind, blob in self._db.execute(
                "SELECT c.chat_id, fv.before_kind, fv.before_blob, fv.after_kind, fv.after_blob"
                " FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id"
                " WHERE c.workdir=? AND fv.rel_path=? ORDER BY c.id DESC",
                (workdir, rel),
            ):
                if (kind, blob) != known or kind in ("absent", "untracked"):
                    return False
                if blob in own:
                    return True
                if chat is not None:
                    return False
                known = tuple(before)
            return known[1] in own

    def latest(self) -> int:
        with self._lock:
            return self._db.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM sqlite_sequence WHERE name='checkpoints'"
            ).fetchone()[0]

    def note_moved(self, chat_id, rows, source, since) -> None:
        """since: the last checkpoint before the source session was looked at."""
        with self._lock:

            def body():
                last = self.latest()
                for session, rel, digest, name in rows:
                    seen = since if session == source else last
                    self._db.execute(
                        "UPDATE chat_files SET name=CASE digest WHEN ? THEN ? END, checkpoint_id=?"
                        " WHERE chat_id=? AND session_id=? AND name=? AND rel_path<>?",
                        (KEPT, f"{name}//{uuid.uuid4().hex}", seen, chat_id, session, name, rel),
                    )
                    self._db.execute(
                        "INSERT OR REPLACE INTO chat_files VALUES(?,?,?,?,?,?)",
                        (chat_id, session, rel, digest, name, seen),
                    )

            self._transaction(None, body)

    def moved_files(self, chat_id, session_id) -> dict:
        """rel -> (digest of what this chat last left there, the chat's name for the file)"""
        with self._lock:
            return {
                rel: (digest.removeprefix(OTHERS), name)
                for rel, digest, name in self._db.execute(
                    "SELECT rel_path, digest, name FROM chat_files WHERE chat_id=? AND session_id=?",
                    (chat_id, session_id),
                )
            }

    def others_texts(self, chat_id, session_id) -> dict:
        """rel -> digest of the text someone else wrote, which this chat took along to there."""
        with self._lock:
            return {
                rel: digest.removeprefix(OTHERS)
                for rel, digest in self._db.execute(
                    "SELECT rel_path, digest FROM chat_files WHERE chat_id=? AND session_id=?",
                    (chat_id, session_id),
                )
                if digest.startswith(OTHERS)
            }

    def kept_names(self, chat_id) -> set:
        with self._lock:
            return {
                name
                for (name,) in self._db.execute(
                    "SELECT name FROM chat_files WHERE chat_id=? AND digest=?", (chat_id, KEPT)
                )
            }

    def rewind(
        self,
        chat_id,
        turn_ids,
        walk,
        *,
        dry_run = False,
        force = False,
        busy = None,
    ) -> RewindReport:
        """Only files this chat changed are touched; one changed since by anything else is a conflict."""
        report = RewindReport()
        turn_ids = [t for t in dict.fromkeys(turn_ids) if t]
        if not turn_ids:
            return report
        with self._lock:
            marks = ",".join("?" * len(turn_ids))
            rows = self._db.execute(
                "SELECT c.workdir, fv.rel_path, fv.before_kind, fv.before_blob, fv.before_mode, c.id"
                " FROM file_versions fv"
                f" JOIN checkpoints c ON c.id=fv.checkpoint_id WHERE c.chat_id=? AND c.turn_id IN ({marks})"
                " ORDER BY c.id",
                (chat_id, *turn_ids),
            ).fetchall()
            if not rows:
                return report
            report.has_changes = True
            workdirs = sorted({row[0] for row in rows})
            for workdir in workdirs:
                if (
                    self._active.get(workdir)
                    or workdir in self._restoring
                    or (busy and busy(workdir))
                ):
                    raise RewindBusy("a tool call is running in this chat's folder")
            if not dry_run:
                self._restoring.update(workdirs)
        undo_turn = f"rewind:{uuid.uuid4().hex}"
        try:
            for workdir in workdirs:
                self._rewind_folder(chat_id, workdir, rows, walk, report, dry_run, force, undo_turn)
        finally:
            if not dry_run:
                with self._lock:
                    self._restoring.difference_update(workdirs)
        if not dry_run and (report.restored or report.deleted or report.recreated):
            report.undo_turn_id = undo_turn
        return report

    def with_hidden_turns(
        self,
        chat_id,
        turn_ids,
        hidden_turn_ids,
        walk,
        busy = None,
    ) -> list:
        """Add hidden turns only if that loses no text and restores every file the shown turns alone would."""
        marks = ",".join("?" * len(hidden_turn_ids))
        with self._lock:
            changed = self._db.execute(
                f"SELECT 1 FROM checkpoints WHERE chat_id=? AND turn_id IN ({marks}) LIMIT 1",
                (chat_id, *hidden_turn_ids),
            ).fetchone()
        if not changed:
            return turn_ids
        found, shown = self._found_by_hidden(chat_id, set(turn_ids), set(hidden_turn_ids))
        if not found:
            return turn_ids
        walk = functools.cache(walk)
        both = [*turn_ids, *hidden_turn_ids]
        alone = self.rewind(chat_id, turn_ids, walk, dry_run = True, busy = busy)
        try:
            together = self.rewind(chat_id, both, walk, dry_run = True, busy = busy)
            for (workdir, rel), (kind, blob, _mode) in found.items():
                if (workdir, rel) in together.planned:
                    _require_writable(workdir, rel)
                    if kind == "blob":
                        self._get_blob(blob)
        except (RewindBusy, OSError):
            return turn_ids
        return both if shown & together.kept <= alone.kept else turn_ids

    def _found_by_hidden(self, chat_id, shown, hidden) -> tuple:
        """What the hidden turns changed per (folder, file), and the shown turns' files; {} if unsafe."""
        found: dict = {}
        contents: dict = {}
        left: dict = {}
        on_screen: set = set()
        with self._lock:
            rows = self._db.execute(
                "SELECT c.workdir, fv.rel_path, c.turn_id, c.ambiguous, fv.before_kind, fv.before_blob,"
                " fv.before_mode, fv.after_kind, fv.after_blob, fv.after_mode FROM file_versions fv"
                " JOIN checkpoints c ON c.id=fv.checkpoint_id WHERE c.chat_id=? ORDER BY c.id",
                (chat_id,),
            ).fetchall()
        for workdir, rel, turn, ambiguous, *versions in rows:
            file, before, after = (workdir, rel), tuple(versions[:3]), tuple(versions[3:])
            if ambiguous and (turn in shown or turn in hidden):
                return {}, on_screen
            if file in on_screen:
                continue
            if turn in hidden:
                found.setdefault(file, before)
                contents.setdefault(file, {before}).add(after)
            if turn in shown:
                on_screen.add(file)
            if file in found:
                if before != left.get(file, before) or (
                    turn not in shown and after not in contents[file]
                ):
                    return {}, on_screen
                left[file] = after
        targets = found.keys() | on_screen
        names = {PurePath(wd.casefold(), rel.casefold()) for wd, rel in targets}
        if len(names) != len(targets) or any(up in names for name in names for up in name.parents):
            return {}, on_screen
        return found, on_screen

    def _rewind_folder(self, chat_id, workdir, rows, walk, report, dry_run, force, undo_turn):
        target: dict = {}
        first: dict = {}
        for wd, rel, kind, blob, mode, checkpoint in rows:
            if wd == workdir:
                target.setdefault(rel, (kind, blob, mode))
                first.setdefault(rel, checkpoint)
        with self._lock:
            # Store edits by the user or another chat first, to tell them apart from this chat's own.
            self._transaction(
                workdir,
                lambda: self._record(
                    None, workdir, None, "external", self._walk_sync(workdir, walk, target)
                ),
            )
            last_after = {
                row[0]: (row[1], row[2])
                for row in self._db.execute(
                    "SELECT fv.rel_path, fv.after_kind, fv.after_blob FROM file_versions fv"
                    " JOIN checkpoints c ON c.id=fv.checkpoint_id WHERE c.chat_id=? AND c.workdir=?"
                    " AND c.ambiguous=0 ORDER BY c.id",
                    (chat_id, workdir),
                )
            }
            state = dict(self._load_state(workdir))
            theirs = self._others_edits(chat_id, workdir, first)
        now = {rel: self._version_now(state, rel) for rel in target}
        goal = target if force else self._plan(target, theirs, now, last_after, state)
        back = {rel for rel in target if goal[rel] not in (target[rel], now[rel])}
        spelled = Counter(rel.casefold() for rel in target)
        swapped = any(str(up) in spelled for rel in spelled for up in PurePosixPath(rel).parents)
        if back and swapped:
            # A file and a folder of one name swapped places: no order of writes is safe for the text.
            goal, back = now, set()
        leaving: dict = {}
        for rel in target:
            if goal[rel][0] == "absent" and now[rel][0] == "blob":
                leaving.setdefault(rel.casefold(), []).append(rel)
        blocked = [rel for rel in target if self._folder_stays(workdir, rel, goal[rel], leaving)]
        goal = {**goal, **{rel: now[rel] for rel in blocked}}
        written = {rel.casefold() for rel in target if goal[rel][0] == "blob"}
        # After a failed write, its text may survive in another file: existing files are left alone.
        stuck = bool(blocked)

        def turn(rel):
            # The old spelling goes before the new one comes: they can be one file.
            respelled = goal[rel][0] == "absent" and spelled[rel.casefold()] > 1
            if swapped:
                in_the_way = goal[rel][0] == "absent" and any(
                    str(up).casefold() in written for up in PurePosixPath(rel).parents
                )
                return not respelled, not in_the_way, rel
            return not respelled, rel in state, rel not in back, rel

        for rel in sorted(target, key = turn):
            kind, blob, *mode = goal[rel]
            current = state.get(rel)
            keep = (kind, blob) == now[rel]
            if "untracked" in (kind, now[rel][0]) or (keep and target[rel][0] == "untracked"):
                report.untracked.append(rel)
                report.kept.add((workdir, rel))
                continue
            if keep and target[rel][:2] == now[rel]:
                continue
            if keep or (stuck and current is not None and not force):
                report.conflicts.append(rel)
                report.kept.add((workdir, rel))
                continue
            bucket = (
                report.deleted
                if kind == "absent"
                else report.restored
                if current
                else report.recreated
            )
            report.planned.add((workdir, rel))
            if dry_run:
                bucket.append(rel)
                continue
            try:
                if kind == "absent":
                    _safe_unlink(workdir, rel)
                else:
                    _safe_write(workdir, rel, self._get_blob(blob), *mode)
                bucket.append(rel)
            except OSError as exc:
                report.errors.append(f"{rel}: {exc}")
                stuck = stuck or kind != "absent"
        for listed in (report.restored, report.deleted, report.recreated, report.conflicts):
            listed.sort()
        if dry_run:
            return
        with self._lock:
            self._transaction(
                workdir,
                lambda: self._record(
                    chat_id, workdir, undo_turn, "rewind", self._walk_sync(workdir, walk, target)
                ),
            )

    def _folder_stays(self, workdir, rel, version, leaving) -> bool:
        def unreadable(error):
            raise error

        root = os.path.join(workdir, rel)
        if version[0] != "blob" or os.path.islink(root) or not os.path.isdir(root):
            return False
        if not os.access(os.path.dirname(root), os.W_OK | os.X_OK):
            return True
        try:
            self._get_blob(version[1])
            # os.walk goes into a Windows junction, which islink does not report.
            _require_plain_dir(root, f"'{rel}'")
            for folder, folders, files in os.walk(root, onerror = unreadable):
                if not os.access(folder, os.W_OK | os.X_OK):
                    return True
                for name in folders:
                    _require_plain_dir(os.path.join(folder, name), f"'{name}'")
                for name in files:
                    path = os.path.join(folder, name)
                    inside = os.path.relpath(path, workdir).replace(os.sep, "/")
                    # Another spelling is the same file only where the file system ignores case.
                    if not any(
                        inside == gone
                        or os.path.samestat(os.lstat(path), os.lstat(os.path.join(workdir, gone)))
                        for gone in leaving.get(inside.casefold(), ())
                    ):
                        return True
        except OSError:
            return True
        return False

    def _others_edits(self, chat_id, workdir, first) -> dict:
        """rel -> [(before, after)]: this chat's next change starts from something it did not leave there."""
        theirs: dict = {}
        left: dict = {}
        steps = self._db.execute(
            # An ambiguous call is either chat's; untracked versions all look alike. Both count as theirs.
            "SELECT c.id, c.ambiguous OR c.chat_id IS NOT ?, fv.rel_path,"
            " fv.before_kind, fv.before_blob, fv.before_mode, fv.after_kind, fv.after_blob, fv.after_mode"
            " FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id WHERE c.workdir=? AND c.id>=?"
            " AND (c.chat_id IS ? OR fv.after_kind='untracked') ORDER BY c.id",
            (chat_id, workdir, min(first.values()), chat_id),
        )
        for checkpoint, foreign, rel, *versions in steps:
            if rel not in first or first[rel] > checkpoint:
                continue
            before, after = tuple(versions[:3]), tuple(versions[3:])
            if foreign:
                theirs.setdefault(rel, []).append((before, after))
            elif left.get(rel, before)[:2] != before[:2]:
                theirs.setdefault(rel, []).append((left[rel], before))
            left[rel] = after
        return theirs

    def _plan(self, target, theirs, now, last_after, state) -> dict:
        """No file loses the last copy of a line this chat did not write."""
        goal = {
            rel: version
            if now[rel] == last_after.get(rel) and "untracked" not in (version[0], now[rel][0])
            else now[rel]
            for rel, version in target.items()
        }
        if all(
            goal[rel][:2] == now[rel] and not (rel in theirs and now[rel] == last_after.get(rel))
            for rel in goal
        ):
            return goal
        others: set = set()
        for rel, edits in theirs.items():
            held = self._line_counts(now[rel])
            still_there, known, taken = True, held is not None, Counter()
            for old, new in reversed(edits):
                old, new = self._line_counts(old), self._line_counts(new)
                if old is None or new is None:
                    known = False
                    others.update(new or ())
                    continue
                typed = (new - old) - taken
                taken += old - new
                others.update(typed)
                still_there = still_there and known and bool(typed) and typed <= held
            last = edits[-1][1]
            can_go_back = known and last[0] == "blob" and now[rel] == last_after.get(rel)
            goal[rel] = last if can_go_back and not still_there else now[rel]
        spellings: dict = {}
        for rel in goal.keys() | state.keys():
            spellings.setdefault(rel.casefold(), []).append(rel)

        def shares_a_file(rel):
            # Two spellings can be one file (macOS, Windows), unless both are there now.
            return goal[rel][0] == "blob" and any(
                (other not in goal or goal[other][0] != "absent")
                and not (rel in state and other in state)
                for other in spellings[rel.casefold()]
                if other != rel
            )

        for rel in sorted(goal):
            if goal[rel][:2] != now[rel] and shares_a_file(rel):
                goal[rel] = now[rel]
        displaced = {rel for rel in target if goal[rel] != target[rel]}
        # Keeping a file can leave its original text nowhere else, so repeat until nothing changes.
        passes = 0
        while displaced and any(goal[rel][:2] != now[rel] for rel in goal):
            passes += 1
            if passes > MAX_PLAN_PASSES:
                return now
            for rel in displaced:
                others.update(self._line_counts(target[rel]) or ())
            displaced = set()
            after = {
                line
                for rel in goal
                for line in self._line_counts(goal[rel]) or ()
                if line in others
            }
            for rel in sorted(goal):
                if goal[rel][:2] == now[rel]:
                    continue
                held = self._line_counts(now[rel]) or Counter()
                if shares_a_file(rel) or any(line in others and line not in after for line in held):
                    goal[rel] = now[rel]
                    displaced.add(rel)
                    after.update(held)
        return goal

    @staticmethod
    def _version_now(state, rel) -> tuple:
        entry = state.get(rel)
        return ("absent", None) if entry is None else (entry.kind, entry.blob)

    def _line_counts(self, version) -> Optional[Counter]:
        if version[0] == "untracked":
            return None
        try:
            text = b"" if version[0] == "absent" else self._get_blob(version[1])
        except OSError:
            return None
        return Counter(line for line in text.splitlines() if line.strip())

    def net_changes(
        self,
        chat_id,
        edits,
        turn_id = None,
    ) -> "Iterator[tuple[str, Optional[bytes], Optional[bytes]]]":
        """(rel, before, after) per file in ``edits`` that the chat, or its turn ``turn_id`` alone, changed;
        None for no file. Files whose part cannot be told are left out; one at a time, to bound memory."""
        shown: dict = {}
        for turn, rel in edits:
            shown.setdefault(rel, Counter())[turn] += 1
        with self._lock:
            trimmed = {
                rel
                for (rel,) in self._db.execute(
                    "SELECT rel_path FROM trimmed_writes WHERE chat_id=?"
                    " UNION SELECT rel_path FROM trimmed_changes WHERE chat_id=?",
                    (chat_id, chat_id),
                )
            }
        for rel, counts in shown.items():
            if rel in trimmed:
                continue
            with self._lock:
                own = [
                    (workdir, turn, unsure, tuple(versions[:2]), tuple(versions[2:]))
                    for workdir, turn, unsure, *versions in self._db.execute(
                        "SELECT c.workdir, c.turn_id, c.ambiguous,"
                        " fv.before_kind, fv.before_blob, fv.after_kind, fv.after_blob"
                        " FROM checkpoints c JOIN file_versions fv"
                        " ON fv.checkpoint_id=c.id AND fv.rel_path=?"
                        " WHERE c.chat_id=? AND c.turn_id IS COALESCE(?, c.turn_id) ORDER BY c.id",
                        (rel, chat_id, turn_id),
                    )
                ]
            recorded = Counter(step[1] for step in own)
            if len({step[0] for step in own}) != 1 or any(
                recorded[turn] < count for turn, count in counts.items()
            ):
                continue
            first, last = own[0][3], own[-1][4]
            if "untracked" in (first[0], last[0]):
                continue
            try:
                before, after = (
                    None if kind == "absent" else self._get_blob(blob)
                    for kind, blob in (first, last)
                )
            except OSError:
                continue
            if _holds(own[0][0], rel, before):
                after = before
            elif any(step[2] for step in own) or any(
                # Untracked versions all look alike, so a step after one cannot be matched.
                one[4] != two[3] or one[4][0] == "untracked"
                for one, two in zip(own, own[1:])
            ):
                continue
            yield rel, before, after

    def _trim_chat(self, chat_id) -> None:
        with self._lock:
            count = self._db.execute(
                "SELECT COUNT(*) FROM checkpoints WHERE chat_id=?", (chat_id,)
            ).fetchone()[0]
            if count > CHAT_CAP_CHECKPOINTS:
                for (oldest,) in self._db.execute(
                    "SELECT id FROM checkpoints WHERE chat_id=? ORDER BY id LIMIT ?",
                    (chat_id, count - CHAT_CAP_CHECKPOINTS),
                ).fetchall():
                    self._drop_checkpoint(oldest)
            self._since_gc += 1
            # By count, or sooner by bytes: a few calls rewriting large files can pass the cap alone.
            if self._since_gc >= 50 or self._added >= GC_AFTER_BYTES:
                self._since_gc = self._added = 0
                self.gc()

    def _drop_checkpoint(self, checkpoint) -> None:
        # A move still needs to know who last made or removed each file.
        self._db.execute(
            "INSERT OR REPLACE INTO trimmed_changes"
            " SELECT c.workdir, fv.rel_path, COALESCE(c.chat_id, ''),"
            " CASE fv.after_kind WHEN 'absent' THEN 'absent' ELSE 'blob' END, c.kind, c.ambiguous, c.id"
            " FROM file_versions fv JOIN checkpoints c ON c.id=fv.checkpoint_id"
            " WHERE c.id=? AND 'absent' IN (fv.before_kind, fv.after_kind)",
            (checkpoint,),
        )
        for table, blob, wrote in (
            ("file_versions", "after_blob", "v.after_kind<>'absent'"),
            ("rewrites", "blob", "1"),
        ):
            self._db.execute(
                "INSERT OR REPLACE INTO attachment_writes"
                f" SELECT c.chat_id, c.workdir, v.rel_path, v.{blob}"
                f" FROM {table} v JOIN checkpoints c ON c.id=v.checkpoint_id"
                " JOIN workdir_state s ON s.workdir=c.workdir AND s.rel_path=v.rel_path"
                f" WHERE c.id=? AND c.kind='tool' AND c.ambiguous=0 AND s.blob=v.{blob}",
                (checkpoint,),
            )
            self._db.execute(
                "INSERT OR REPLACE INTO trimmed_writes"
                f" SELECT c.workdir, v.rel_path, COALESCE(c.chat_id, ''), c.id, v.{blob}"
                f" FROM {table} v JOIN checkpoints c ON c.id=v.checkpoint_id WHERE c.id=? AND {wrote}",
                (checkpoint,),
            )
        self._db.execute("DELETE FROM checkpoints WHERE id=?", (checkpoint,))

    def delete_chat(self, chat_id) -> None:
        with self._lock:
            workdirs = [
                row[0]
                for row in self._db.execute(
                    "SELECT workdir FROM chat_workdirs WHERE chat_id=?"
                    " UNION SELECT workdir FROM checkpoints WHERE chat_id=?",
                    (chat_id, chat_id),
                )
            ]
            self._db.execute("DELETE FROM checkpoints WHERE chat_id=?", (chat_id,))
            self._db.execute("DELETE FROM chat_workdirs WHERE chat_id=?", (chat_id,))
            self._db.execute("DELETE FROM chat_files WHERE chat_id=?", (chat_id,))
            self._db.execute("DELETE FROM attachment_writes WHERE chat_id=?", (chat_id,))
            self._db.execute("DELETE FROM trimmed_changes WHERE chat_id=?", (chat_id,))
            self._db.execute("DELETE FROM trimmed_writes WHERE chat_id=?", (chat_id,))
            for workdir in workdirs:
                if (
                    workdir not in self._active
                    and self._db.execute(
                        "SELECT 1 FROM chat_workdirs WHERE workdir=? UNION ALL"
                        " SELECT 1 FROM checkpoints WHERE workdir=? AND chat_id IS NOT NULL LIMIT 1",
                        (workdir, workdir),
                    ).fetchone()
                    is None
                ):
                    self._forget_workdir(workdir)
            self.gc()

    def _forget_workdir(self, workdir: str) -> None:
        self._db.execute("DELETE FROM checkpoints WHERE workdir=?", (workdir,))
        self._db.execute("DELETE FROM workdir_state WHERE workdir=?", (workdir,))
        self._db.execute("DELETE FROM workdirs WHERE workdir=?", (workdir,))
        self._db.execute("DELETE FROM trimmed_changes WHERE workdir=?", (workdir,))
        self._db.execute("DELETE FROM trimmed_writes WHERE workdir=?", (workdir,))
        self._state.pop(workdir, None)

    def gc(self) -> int:
        with self._lock:
            self._db.execute(
                "DELETE FROM checkpoints WHERE kind='external' AND id NOT IN (SELECT checkpoint_id FROM file_versions)"
            )
            # Counts history only: dropping checkpoints cannot free images of files folders hold now.
            while (
                self._db.execute(
                    "SELECT COALESCE(SUM(stored),0) FROM blobs b"
                    " WHERE NOT EXISTS (SELECT 1 FROM workdir_state WHERE blob=b.hash)"
                ).fetchone()[0]
                > GLOBAL_CAP_BYTES
            ):
                oldest = self._db.execute("SELECT MIN(id) FROM checkpoints").fetchone()[0]
                if oldest is None:
                    break
                self._drop_checkpoint(oldest)
                self._sweep()
            return self._sweep()

    def _sweep(self) -> int:
        dead = [
            row[0]
            for row in self._db.execute(
                "SELECT hash FROM blobs b WHERE NOT EXISTS (SELECT 1 FROM workdir_state WHERE blob=b.hash)"
                " AND NOT EXISTS (SELECT 1 FROM file_versions WHERE before_blob=b.hash)"
                " AND NOT EXISTS (SELECT 1 FROM file_versions WHERE after_blob=b.hash)"
                " AND NOT EXISTS (SELECT 1 FROM rewrites WHERE blob=b.hash)"
            )
        ]
        self._db.executemany("DELETE FROM blobs WHERE hash=?", [(digest,) for digest in dead])
        # After the rows: a crash leaves an orphan file, never a row pointing at nothing.
        for digest in dead:
            try:
                os.unlink(self._blob_path(digest))
            except FileNotFoundError:
                pass
        return len(dead)


def _resolve_inside(workdir: str, rel: str, create_dirs: bool) -> str:
    parts = rel.split("/")
    if os.path.isabs(rel) or any(part in ("", ".", "..") for part in parts):
        raise OSError("not a path inside the chat's folder")
    # The folder itself too: recorded by its real path, so a link there now leads somewhere else.
    _require_plain_dir(workdir, "the chat's folder")
    current = workdir
    for part in parts[:-1]:
        current = os.path.join(current, part)
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not create_dirs:
                raise
            os.mkdir(current)
            continue
        # A parent swapped for a link would carry the write outside the folder.
        _require_plain_dir(current, f"'{part}'", info)
    return os.path.join(current, parts[-1])


def _require_plain_dir(
    path: str,
    name: str,
    info = None,
) -> None:
    info = os.lstat(path) if info is None else info
    if not stat_mod.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise OSError(f"{name} is no longer a plain folder")


def _require_writable(workdir: str, rel: str) -> None:
    _require_plain_dir(workdir, "the chat's folder")
    folders = [workdir]
    for part in rel.split("/")[:-1]:
        if not os.path.lexists(os.path.join(folders[-1], part)):
            break
        folders.append(os.path.join(folders[-1], part))
        _require_plain_dir(folders[-1], f"'{part}'")
    if not all(os.access(folder, os.R_OK | os.X_OK) for folder in folders) or not os.access(
        folders[-1], os.W_OK
    ):
        raise OSError(f"'{rel}' cannot be written")


# Open folder fds stop a parent swapped for a link; os.rename is checked because os.replace is not listed.
DIR_FD_WALK = (
    {os.open, os.mkdir, os.stat, os.chmod, os.rename, os.unlink, os.rmdir} <= os.supports_dir_fd
    and hasattr(os, "O_DIRECTORY")
    and hasattr(os, "O_NOFOLLOW")
)


def open_dir_below(root: str, parts: "Iterable[str]", create_dirs: bool) -> int:
    """Never follows a link at any step; the caller closes the descriptor."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts:
            if create_dirs:
                try:
                    os.mkdir(part, dir_fd = fd)
                except FileExistsError:
                    pass
            child = os.open(part, flags, dir_fd = fd)
            os.close(fd)
            fd = child
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_parent(workdir: str, rel: str, create_dirs: bool) -> "tuple[Optional[int], str, str]":
    """(folder fd or None, name to use with it, full path)"""
    if not DIR_FD_WALK:
        path = _resolve_inside(workdir, rel, create_dirs)
        return None, path, path
    parts = rel.split("/")
    if os.path.isabs(rel) or any(part in ("", ".", "..") for part in parts):
        raise OSError("not a path inside the chat's folder")
    return (
        open_dir_below(workdir, parts[:-1], create_dirs),
        parts[-1],
        os.path.join(workdir, *parts),
    )


def _safe_write(workdir: str, rel: str, data: bytes, mode: Optional[int]) -> None:
    dir_fd, leaf, path = _open_parent(workdir, rel, create_dirs = True)
    try:
        tmp = os.path.join(os.path.dirname(leaf), f".unsloth-rewind-{uuid.uuid4().hex}.tmp")
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(tmp, flags, 0o600, dir_fd = dir_fd)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            if mode is not None:
                os.chmod(tmp, mode, dir_fd = dir_fd)
            try:
                is_file = stat_mod.S_ISREG(os.stat(leaf, dir_fd = dir_fd).st_mode)
                is_folder = stat_mod.S_ISDIR(
                    os.stat(leaf, dir_fd = dir_fd, follow_symlinks = False).st_mode
                )
            except OSError:
                is_file = is_folder = False
            if is_folder:
                _remove_empty_folder(leaf, dir_fd)
            if is_file:
                from core.library import replace_file

                # carries the Library's name and folder over to the new inode
                replace_file(tmp, path, dir_fd = dir_fd)
            else:
                # replaces a link at the name, never writes through it
                os.replace(tmp, leaf, src_dir_fd = dir_fd, dst_dir_fd = dir_fd)
        except BaseException:
            try:
                os.unlink(tmp, dir_fd = dir_fd)
            except OSError:
                pass
            raise
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


def _remove_empty_folder(name: str, dir_fd: Optional[int]) -> None:
    """Fails at the first file or link inside."""
    if dir_fd is None:
        _require_plain_dir(name, f"'{os.path.basename(name)}'")
        for child in os.listdir(name):
            _remove_empty_folder(os.path.join(name, child), None)
    else:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd = dir_fd)
        try:
            for child in os.listdir(fd):
                _remove_empty_folder(child, fd)
        finally:
            os.close(fd)
    os.rmdir(name, dir_fd = dir_fd)


def _safe_unlink(workdir: str, rel: str) -> None:
    dir_fd, leaf, _ = _open_parent(workdir, rel, create_dirs = False)
    try:
        if not stat_mod.S_ISREG(os.stat(leaf, dir_fd = dir_fd, follow_symlinks = False).st_mode):
            raise OSError("no longer a regular file")
        os.unlink(leaf, dir_fd = dir_fd)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


def rename_beside(workdir: str, rel: str, new: str) -> None:
    dir_fd, leaf, _ = _open_parent(workdir, new, create_dirs = False)
    try:
        spare = os.path.join(os.path.dirname(leaf), os.path.basename(rel))
        os.replace(spare, leaf, src_dir_fd = dir_fd, dst_dir_fd = dir_fd)
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


_stores: dict = {}
_stores_lock = threading.Lock()


def close_store(root) -> None:
    """Call before moving an account's folders: an open index blocks the rename on Windows."""
    root = str(root)
    with _stores_lock:
        found = _stores.pop(root, None)
    if found is not None:
        with found._lock:
            found._db.close()


def store() -> FileHistory:
    from utils.paths.storage_roots import account_path
    root = str(account_path("file_history"))
    with _stores_lock:
        found = _stores.get(root)
        if found is None:
            found = _stores[root] = FileHistory(root)
        return found


def begin_call(
    session_id,
    workdir,
    snap,
    paths = None,
    complete = True,
) -> Optional[CallToken]:
    turn = _TURN.get()
    if turn is None or not session_id or not workdir:
        return None
    try:
        return store().begin(turn[0], workdir, turn[1], snap, paths, complete)
    except Exception:
        logger.warning("file history: could not start tracking a tool call", exc_info = True)
        return None


def end_call(
    token: Optional[CallToken],
    snap,
    paths = None,
    complete = True,
    still_running = False,
    wrote = None,
) -> None:
    if token is None:
        return
    try:
        store().end(token, snap, paths, complete, still_running, wrote)
    except Exception:
        logger.warning("file history: could not record a tool call", exc_info = True)
