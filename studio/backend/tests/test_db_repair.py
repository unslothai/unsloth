# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import importlib.util
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from types import SimpleNamespace

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from storage import db_repair, studio_db
from utils.api_errors import install_api_error_handlers
from utils.paths import studio_db_path

INDEX = "idx_chat_messages_thread_id_created_at"
THREADS, TURNS = 12, 40


@pytest.fixture
def chats(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    studio_db.reset_schema_state_for_tests()
    for t in range(THREADS):
        studio_db.upsert_chat_thread(
            {
                "id": f"t{t}",
                "title": f"Chat {t}",
                "modelType": "base",
                "modelId": "m",
                "archived": False,
                "createdAt": 1000 + t,
            }
        )
        studio_db.sync_chat_messages(
            f"t{t}",
            [
                {
                    "id": f"t{t}m{i}",
                    "threadId": f"t{t}",
                    "parentId": f"t{t}m{i - 1}" if i else None,
                    "role": "assistant" if i % 2 else "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"message {i} " + "x" * (9000 if i % 10 == 9 else 300),
                        }
                    ],
                    "createdAt": 2000 + i,
                }
                for i in range(TURNS)
            ],
        )
    path = studio_db_path()
    _checkpoint(path)
    yield path
    studio_db.reset_schema_state_for_tests()


def _checkpoint(path):
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()


def _root(path, name):
    conn = sqlite3.connect(path)
    page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (name,)).fetchone()[0]
    size = conn.execute("PRAGMA page_size").fetchone()[0]
    conn.close()
    return page, size


def _leaves(path, name):
    root, size = _root(path, name)
    data = path.read_bytes()
    found, todo = [], [root]
    while todo:
        page = todo.pop(0)
        at = (page - 1) * size
        kind, cells = data[at], int.from_bytes(data[at + 3 : at + 5], "big")
        if kind in (10, 13):
            found.append(page)
            continue
        for c in range(cells):
            cell = at + int.from_bytes(data[at + 12 + 2 * c : at + 14 + 2 * c], "big")
            todo.append(int.from_bytes(data[cell : cell + 4], "big"))
        todo.append(int.from_bytes(data[at + 8 : at + 12], "big"))
    return found, size


def _zero(path, pages, size):
    with open(path, "r+b") as handle:
        for page in pages:
            handle.seek((page - 1) * size)
            handle.write(b"\0" * size)


def _counts():
    return [len(studio_db.list_chat_messages(f"t{t}")) for t in range(THREADS)]


def test_a_damaged_index_is_repaired_without_losing_a_message(chats):
    pages, size = _leaves(chats, INDEX)
    _zero(chats, pages[:1], size)
    with pytest.raises(sqlite3.DatabaseError) as error:
        _counts()
    assert db_repair.is_corruption_error(error.value)

    kept = db_repair.repair_if_damaged(chats)

    assert kept.is_file()
    assert _counts() == [TURNS] * THREADS


def test_python_3_10_tells_damage_by_the_error_class(chats, tmp_path, monkeypatch):
    for name in ("SQLITE_CORRUPT", "SQLITE_NOTADB"):
        monkeypatch.delattr(sqlite3, name, raising = False)
    spec = importlib.util.spec_from_file_location("db_repair_on_3_10", db_repair.__file__)
    on_3_10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(on_3_10)  # Studio did not start: these names came with Python 3.11
    monkeypatch.setattr(on_3_10, "sys", SimpleNamespace(version_info = (3, 10)))

    def error(path, query):
        with closing(sqlite3.connect(path)) as conn:
            with pytest.raises(sqlite3.Error) as raised:
                conn.execute(query).fetchall()
        return raised.value

    pages, size = _leaves(chats, INDEX)
    _zero(chats, pages[:1], size)
    with pytest.raises(sqlite3.DatabaseError) as damaged:
        _counts()
    assert on_3_10.is_corruption_error(damaged.value)

    text, search = tmp_path / "text.db", tmp_path / "search.db"
    text.write_bytes(b"no database " * 100)
    assert on_3_10.is_corruption_error(error(text, "SELECT * FROM sqlite_master"))
    with closing(sqlite3.connect(search)) as conn:
        conn.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
    page, size = _root(search, "docs_config")
    _zero(search, [page], size)
    assert on_3_10.is_corruption_error(error(search, "SELECT * FROM docs"))

    for query in (
        "SELECT json('{')",
        "SELECT * FROM missing",
        "INSERT INTO sqlite_master VALUES (1)",
    ):
        assert not on_3_10.is_corruption_error(error(":memory:", query))


@pytest.mark.parametrize("where", ["first", "middle", "last", "several"])
def test_damaged_message_pages_cost_only_their_own_rows(chats, where):
    pages, size = _leaves(chats, "chat_messages")
    assert len(pages) > 8
    victims = {
        "first": pages[:1],
        "middle": [pages[len(pages) // 2]],
        "last": pages[-1:],
        "several": pages[2:4] + pages[-3:-2],
    }[where]
    _zero(chats, victims, size)

    assert db_repair.repair_if_damaged(chats)

    lost = TURNS * THREADS - sum(_counts())
    assert 0 < lost <= 14 * len(victims)
    studio_db.upsert_chat_message(
        {
            "id": "new",
            "threadId": "t0",
            "parentId": None,
            "role": "user",
            "content": [],
            "createdAt": 9999,
        }
    )
    assert studio_db.get_chat_message("t0", "new")


def _readable(conn, key, keys):
    found = set()
    for value in keys:
        try:
            found.update(conn.execute(f"SELECT k FROM t NOT INDEXED WHERE {key}=?", (value,)))
        except sqlite3.DatabaseError:
            pass
    return found


@pytest.mark.parametrize("dead", [[-2], [0], [1, 3], [2, 4, -2]])
@pytest.mark.parametrize("keyed", [False, True])
def test_every_row_that_can_still_be_read_survives(tmp_path, keyed, dead):
    path = tmp_path / "studio.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA page_size=512")
    conn.execute(
        "CREATE TABLE t (k INTEGER NOT NULL, v TEXT"
        + (", PRIMARY KEY(k)) WITHOUT ROWID" if keyed else ")")
    )
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, "x" * 40) for i in range(1, 92)])
    conn.commit()
    conn.close()
    pages, size = _leaves(path, "t")
    _zero(path, [pages[i] for i in dead], size)
    conn = sqlite3.connect(path)
    readable = _readable(conn, "k" if keyed else "rowid", range(1, 92))
    conn.close()

    assert db_repair.repair_if_damaged(path)

    conn = sqlite3.connect(path)
    assert 0 < len(readable) < 91
    assert readable <= set(
        conn.execute("SELECT k FROM t WHERE k BETWEEN 1 AND 91 AND length(v)=40")
    )
    conn.close()


@pytest.mark.parametrize("target", ["nowhere", "back to the root"])
def test_a_damaged_page_pointer_costs_only_its_branch(tmp_path, target):
    path = tmp_path / "studio.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA page_size=512")
    conn.execute("CREATE TABLE t (k INTEGER NOT NULL, v TEXT)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, "x" * 40) for i in range(1, 1201)])
    conn.commit()
    conn.close()
    root, size = _root(path, "t")
    data = bytearray(path.read_bytes())
    pointer = {"nowhere": 0, "back to the root": root}[target].to_bytes(4, "big")
    branches = [
        p for p in range(2, len(data) // size + 1) if data[(p - 1) * size] == 5 and p != root
    ]
    assert len(branches) > 1
    at = (branches[0] - 1) * size
    for i in range(int.from_bytes(data[at + 3 : at + 5], "big")):
        cell = at + int.from_bytes(data[at + 12 + 2 * i : at + 14 + 2 * i], "big")
        data[cell : cell + 4] = pointer
    path.write_bytes(data)

    assert db_repair.repair_if_damaged(path)

    conn = sqlite3.connect(path)
    assert conn.execute("SELECT count(*) FROM t WHERE k > 600").fetchone()[0] == 600
    conn.close()


def test_a_large_row_with_a_dead_overflow_page_costs_only_itself(tmp_path):
    path = tmp_path / "studio.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA page_size=512")
    conn.execute("CREATE TABLE t (r TEXT, k INTEGER, v TEXT, PRIMARY KEY(r, k)) WITHOUT ROWID")
    conn.executemany(
        "INSERT INTO t VALUES (?, ?, ?)",
        [(f"run-{i // 30}", i, "x" * (40 if i % 7 else 700)) for i in range(90)],
    )
    conn.commit()
    conn.close()
    sound = path.read_bytes()
    # Pages that point onward: SQLite cannot tell a zeroed last page from text.
    heads = {p: sound[(p - 1) * 512 : (p - 1) * 512 + 4] for p in range(2, len(sound) // 512 + 1)}
    overflow = [p for p, head in heads.items() if head[0] == 0 and any(head)]
    assert len(overflow) >= 10
    for page in overflow:
        path.write_bytes(sound)
        db_repair.request_check(path)
        _zero(path, [page], 512)
        assert db_repair.repair_if_damaged(path)
        conn = sqlite3.connect(path)
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] >= 89
        conn.close()


def test_chats_survive_the_loss_of_their_project(chats):
    conn = sqlite3.connect(chats)
    conn.execute(
        "INSERT INTO chat_projects (id, name, created_at, updated_at) VALUES ('p', 'P', 1, 1)"
    )
    conn.execute("UPDATE chat_threads SET project_id='p'")
    conn.commit()
    conn.close()
    pages, size = _leaves(chats, "chat_projects")
    _zero(chats, pages, size)

    assert db_repair.repair_if_damaged(chats)

    assert _counts() == [TURNS] * THREADS
    assert {thread["title"] for thread in studio_db.list_chat_threads()} >= {"Chat 0", "Chat 1"}


def test_messages_survive_the_loss_of_their_chat_row(chats):
    pages, size = _leaves(chats, "chat_threads")
    _zero(chats, pages, size)

    assert db_repair.repair_if_damaged(chats)

    assert _counts() == [TURNS] * THREADS
    assert {row["title"] for row in studio_db.list_chat_threads()} == {"Recovered chat"}
    conn = sqlite3.connect(chats)
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    conn.close()


def test_a_sound_database_is_checked_once_and_left_alone(chats, monkeypatch):
    before = chats.read_bytes()
    assert db_repair.repair_if_damaged(chats) is None
    assert chats.read_bytes() == before
    monkeypatch.setattr(db_repair, "_check_and_repair", lambda _path: pytest.fail("checked again"))
    assert db_repair.repair_if_damaged(chats) is None
    assert sorted(p.name for p in chats.parent.glob("studio.db*")) == [
        "studio.db",
        "studio.db.verified",
    ]


@pytest.fixture
def reads(chats, monkeypatch):
    """What the check does with the file, in order: ("read", bytes) and ("connect", None)."""
    seen = []

    class _File:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.file.close()

        def readinto(self, buffer):
            count = self.file.readinto(buffer)
            seen.append(("read", bytes(buffer[:count])))
            return count

    def opened(path, *args, **kwargs):
        file = open(path, *args, **kwargs)
        return _File(file) if path == chats else file

    connect = db_repair.sqlite_gate.connect

    def connected(*args, **kwargs):
        seen.append(("connect", None))
        return connect(*args, **kwargs)

    monkeypatch.setattr(db_repair, "open", opened, raising = False)
    monkeypatch.setattr(db_repair.sqlite_gate, "connect", connected)
    # A file size above half of the free memory of a busy CI machine would skip the read.
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": 1 << 40}))
    studio_db.reset_schema_state_for_tests()
    return seen


def test_the_check_reads_the_file_from_front_to_back_first(chats, reads):
    assert db_repair.repair_if_damaged(chats) is None
    kinds = [kind for kind, _ in reads]
    assert kinds.index("connect") == len(kinds) - 1
    assert b"".join(data for _, data in reads if data) == chats.read_bytes()
    reads.clear()
    assert db_repair.repair_if_damaged(chats) is None
    assert reads == []


def test_a_file_too_large_for_the_memory_is_not_read_ahead(chats, reads, monkeypatch):
    size = chats.stat().st_size
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": size}))
    assert db_repair.repair_if_damaged(chats) is None
    assert reads == [("connect", None)]
    assert db_repair._sibling(chats, ".verified").exists()


def test_a_failing_read_ahead_leaves_the_check_alone(chats, monkeypatch):
    def failing(*_args, **_kwargs):
        raise OSError("bad sector")

    monkeypatch.setattr(db_repair, "open", failing, raising = False)
    assert db_repair.repair_if_damaged(chats) is None
    assert db_repair._sibling(chats, ".verified").exists()


@pytest.mark.skipif(os.name == "nt", reason = "Windows locks belong to the handle")
def test_the_check_does_not_drop_the_locks_of_an_open_connection(chats):
    held = sqlite3.connect(chats, isolation_level = None)
    held.execute("PRAGMA journal_mode=DELETE")
    held.execute("BEGIN")
    held.execute("SELECT count(*) FROM chat_messages").fetchone()
    held.execute("SELECT 1 FROM chat_messages").fetchone()
    assert db_repair.repair_if_damaged(chats) is None
    other = (
        "import sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], timeout = 0, isolation_level = None)\n"
        "conn.execute('BEGIN EXCLUSIVE')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", other, str(chats)], capture_output = True, text = True
    )
    held.close()
    assert "database is locked" in result.stderr


def test_rows_that_break_a_rule_are_not_damage(chats):
    conn = sqlite3.connect(chats)
    conn.execute("CREATE TABLE old (a, b)")
    conn.execute("INSERT INTO old VALUES (NULL, 5)")
    conn.execute("PRAGMA writable_schema=ON")
    conn.execute(
        "UPDATE sqlite_master SET sql='CREATE TABLE old (a NOT NULL, b CHECK (b < 3))' WHERE name='old'"
    )
    conn.commit()
    conn.close()
    before = chats.read_bytes()
    assert db_repair.repair_if_damaged(chats) is None
    assert chats.read_bytes() == before


def test_a_failed_repair_changes_nothing_and_leaves_no_copy(chats, monkeypatch):
    _zero(chats, [_root(chats, "chat_messages")[0]], 4096)
    before = chats.read_bytes()

    def fail(*_args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db_repair, "_restore_references", fail)
    assert db_repair.repair_if_damaged(chats) is None
    assert chats.read_bytes() == before
    assert [p.name for p in chats.parent.glob("studio.db*")] == ["studio.db"]


@pytest.mark.parametrize("age,checked", [(-3600, True), (3600, False)])
def test_only_a_wal_from_before_the_reboot_is_checked_again(chats, monkeypatch, age, checked):
    db_repair.repair_if_damaged(chats)
    wal = chats.with_name("studio.db-wal")
    wal.write_bytes(b"x")
    stamp = psutil.boot_time() + age
    os.utime(wal, (stamp, stamp))
    seen = []
    monkeypatch.setattr(db_repair, "_check_and_repair", seen.append)
    db_repair.repair_if_damaged(chats)
    assert bool(seen) is checked


def test_a_file_in_use_waits_for_a_later_start(chats, monkeypatch):
    pages, size = _leaves(chats, INDEX)
    _zero(chats, pages[:1], size)
    connect = db_repair.sqlite_gate.connect
    monkeypatch.setattr(
        db_repair.sqlite_gate, "connect", lambda path, **kw: connect(path, **{**kw, "timeout": 0.1})
    )
    other = sqlite3.connect(chats)
    other.execute("SELECT * FROM chat_threads").fetchall()
    assert db_repair.repair_if_damaged(chats) is None
    other.close()
    assert not list(chats.parent.glob("*.damaged-*"))
    assert db_repair.repair_if_damaged(chats)


def test_nothing_else_writes_while_a_repair_runs(chats, monkeypatch):
    _zero(chats, [_leaves(chats, "chat_messages")[0][3]], 4096)
    # A process of its own: SQLite's POSIX locks do not hold within one.
    write = (
        "import sqlite3, sys; c = sqlite3.connect(sys.argv[1], timeout=0.1);"
        "c.execute(\"UPDATE chat_threads SET title='late'\"); c.commit()"
    )
    outcomes = []
    restore = db_repair._restore_references

    def restore_while_another_writes(*args):
        done = subprocess.run([sys.executable, "-c", write, str(chats)], capture_output = True)
        outcomes.append(b"database is locked" in done.stderr)
        restore(*args)

    monkeypatch.setattr(db_repair, "_restore_references", restore_while_another_writes)
    assert db_repair.repair_if_damaged(chats)
    assert outcomes == [True]


def test_a_request_that_meets_damage_says_so_and_books_a_check(chats):
    db_repair.repair_if_damaged(chats)
    pages, size = _leaves(chats, INDEX)
    _zero(chats, pages, size)
    app = FastAPI()
    install_api_error_handlers(app)

    @app.get("/messages")
    def messages():
        return studio_db.list_chat_messages("t0")

    @app.get("/busy")
    def busy():
        raise sqlite3.OperationalError("database is locked")

    client = TestClient(app, raise_server_exceptions = False)
    reply = client.get("/messages")
    assert reply.status_code == 500
    assert reply.json() == {"detail": db_repair.DAMAGED_DETAIL}
    assert not chats.with_name("studio.db.verified").exists()
    assert client.get("/busy").text == "Internal Server Error"
    assert db_repair.repair_if_damaged(chats)
    assert len(client.get("/messages").json()) == TURNS


def test_old_copies_are_pruned(chats, monkeypatch):
    monkeypatch.setattr(time, "strftime", lambda _fmt: next(stamps))
    stamps = iter(f"2026010{i}-000000" for i in range(1, 6))
    for _ in range(5):
        db_repair._keep_copy(chats)
    names = sorted(p.name[-15:] for p in chats.parent.glob("*.damaged-*"))
    assert names == ["20260101-000000", "20260104-000000", "20260105-000000"]


def test_clearing_the_history_removes_the_kept_copies(chats):
    pages, size = _leaves(chats, INDEX)
    _zero(chats, pages[:1], size)
    assert db_repair.repair_if_damaged(chats)
    studio_db.delete_chat_threads(["t0"])
    assert list(chats.parent.glob("*.damaged-*"))
    studio_db.clear_chat_history()
    assert not list(chats.parent.glob("*.damaged-*"))
