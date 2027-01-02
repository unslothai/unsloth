# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Release-gate regressions for Memory V2 (M01-M07, X1-X6). Synthetic data only."""

import json
import socket
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from core.memory import dreaming, extraction, store
from .test_memory_v2 import _conn, _maintain, _ready, db  # noqa: F401 - fixture


def _thread(
    conn,
    thread_id,
    project_id = None,
):
    conn.execute(
        "INSERT INTO chat_threads(id, title, model_type, project_id, archived, created_at, updated_at) "
        "VALUES(?,?,?,?,0,1,1)",
        (thread_id, "Chat", "local", project_id),
    )
    conn.commit()


def _message(
    conn,
    message_id,
    thread_id,
    text,
    created_at = 1,
):
    conn.execute(
        "INSERT INTO chat_messages(id, thread_id, role, content_json, created_at) VALUES(?,?,?,?,?)",
        (message_id, thread_id, "user", json.dumps([{"type": "text", "text": text}]), created_at),
    )
    conn.commit()


def _facts(conn, profile = "default"):
    return sorted(
        row["fact"]
        for row in store.list_records(conn, scopes = [("personal", None)], profile = profile)
    )


# M01: the resident-only encoder never reaches a remote, loading or fallback path.


class _Stub:
    def __init__(
        self,
        vector,
        on_encode = None,
    ):
        self.vector = vector
        self.on_encode = on_encode

    def encode(self, texts, **kwargs):
        if self.on_encode:
            self.on_encode()
        return np.array([self.vector] * len(texts), dtype = np.float16)


@pytest.fixture
def sentinel(monkeypatch):
    from core.rag import config, embed_connection, embeddings

    calls = []

    def trap(name):
        def fail(*args, **kwargs):
            calls.append(name)
            raise AssertionError("forbidden embedding path: " + name)

        return fail

    for name in ("_get", "_get_backend", "encode", "encode_with_identity", "warm"):
        monkeypatch.setattr(embeddings, name, trap(name))
    monkeypatch.setattr(embed_connection.ConnectionEmbeddingBackend, "encode", trap("connection"))
    monkeypatch.setattr(socket, "create_connection", trap("connect"))
    monkeypatch.setattr(socket, "getaddrinfo", trap("dns"))
    configured = {"name": "local-a"}
    monkeypatch.setattr(config, "effective_embedding_model", lambda *a, **k: configured["name"])
    monkeypatch.setattr(
        config, "is_connection_model", lambda name: str(name).startswith("connection:")
    )
    monkeypatch.setattr(embeddings, "_backend", None)
    monkeypatch.setattr(embeddings, "_model", _Stub([1.0, 0.0]))
    monkeypatch.setattr(embeddings, "_name", "local-a")
    return embeddings, configured, calls


def test_m01_resident_encoder_is_local_only(sentinel, monkeypatch):
    embeddings, configured, calls = sentinel
    vectors, identity = embeddings.encode_resident_local(["query"])
    assert vectors.dtype == np.float32 and vectors.shape == (1, 2)
    assert identity == "st:local-a:normalized"
    # Effective model is a connection, another local model, or nothing resident.
    configured["name"] = "connection:sentinel"
    assert embeddings.encode_resident_local(["query"]) is None
    configured["name"] = "local-b"
    assert embeddings.encode_resident_local(["query"]) is None
    configured["name"] = "local-a"
    monkeypatch.setattr(embeddings, "_backend", object())
    assert embeddings.encode_resident_local(["query"]) is None
    monkeypatch.setattr(embeddings, "_backend", None)
    # A configuration race cannot redirect the actual encoder.
    resident = _Stub([1.0, 0.0], lambda: configured.update(name = "connection:sentinel"))
    monkeypatch.setattr(embeddings, "_model", resident)
    _, identity = embeddings.encode_resident_local(["private"])
    assert identity == "st:local-a:normalized"
    assert embeddings.encode_resident_local(["next"]) is None
    configured["name"] = "local-a"
    # Unloaded or switched while encoding: the result is discarded.
    swap = lambda: setattr(embeddings, "_model", _Stub([0.0, 1.0]))  # noqa: E731
    monkeypatch.setattr(embeddings, "_model", _Stub([1.0, 0.0], swap))
    assert embeddings.encode_resident_local(["query"]) is None
    monkeypatch.setattr(embeddings, "_model", None)
    assert embeddings.encode_resident_local(["query"]) is None
    assert calls == []


def test_m01_store_paths_use_only_the_resident_encoder(db, sentinel, monkeypatch):
    embeddings, configured, calls = sentinel
    db[1]["memory_semantic_enabled"] = True
    monkeypatch.setattr(store, "_local_embeddings", lambda: True)
    conn = _conn(db)
    record, _ = store.add(conn, scope = "personal", fact = "User likes tea.", key = "drink")
    conn.commit()
    configured["name"] = "connection:sentinel"
    assert store.semantic_store_committed(record) is False
    assert store.retrieve(conn, query = "tea", scopes = [("personal", None)])
    assert store.embed_pending(conn) == 0
    configured["name"] = "local-a"
    assert store.semantic_store_committed(record) is True
    assert calls == []
    conn.close()


# M07: vector shape, dtype, finiteness, size and identity are validated.


def test_m07_vector_validation():
    ok = store._one_vector(np.array([[3.0, 4.0]], dtype = np.float32))
    assert ok == [3.0, 4.0]
    assert store._one_vector([[1, 0]]) == [1.0, 0.0]
    for bad in (
        np.zeros((1, 2), dtype = np.float32),
        np.array([[1.0, np.nan]]),
        np.array([[1.0, np.inf]]),
        np.ones((2, 2)),
        np.ones(2),
        np.array([[1 + 1j, 0]]),
        np.array([["a", "b"]]),
        [[True, False]],
        [[1.0], [2.0]],
        "1,0",
        None,
    ):
        assert store._one_vector(bad) is None, bad
    blob = np.array([1.0, 0.0], dtype = np.float32).tobytes()
    assert store._blob_to_vector(blob, 2) == [1.0, 0.0]
    assert store._blob_to_vector(blob, 3) == []
    assert store._blob_to_vector(blob[:-1]) == []
    assert store._blob_to_vector(np.array([np.nan, 1.0], dtype = np.float32).tobytes()) == []


def test_m07_stale_vector_write_is_discarded(db, monkeypatch):
    from core.rag import embeddings

    monkeypatch.setattr(store, "_local_embeddings", lambda: True)
    monkeypatch.setattr(
        embeddings,
        "encode_resident_local",
        lambda texts: (np.array([[0.6, 0.8]], dtype = np.float32), "st:m:normalized"),
    )
    conn = _conn(db)
    record, _ = store.add(conn, scope = "personal", fact = "User likes tea.", key = "drink")
    conn.commit()
    assert store.semantic_store_committed(record)
    row = conn.execute(
        "SELECT embedding, embedding_model FROM memory_records WHERE id=?", (record["id"],)
    ).fetchone()
    assert row["embedding_model"] == "v1|st:m:normalized|d2" and len(row["embedding"]) == 8
    edited = store.update_record(
        conn, record["id"], {"fact": "User likes green tea."}, actor = "user"
    )
    conn.commit()
    conn.execute("UPDATE memory_records SET embedding=NULL WHERE id=?", (record["id"],))
    conn.commit()
    # The old snapshot no longer matches the row; nothing is written.
    assert not store.semantic_store_committed(record)
    assert (
        conn.execute("SELECT embedding FROM memory_records WHERE id=?", (record["id"],)).fetchone()[
            0
        ]
        is None
    )
    assert edited["revision"] != record["revision"]
    conn.close()


def test_m07_rerank_orders_by_cosine_and_ignores_other_identities(db, monkeypatch):
    from core.rag import embeddings

    conn = _conn(db)
    ids = []
    for suffix in ("aa", "bb", "cc"):
        record, _ = store.add(
            conn, scope = "personal", fact = f"Tea flavour {suffix}.", key = "tea_" + suffix
        )
        ids.append(record["id"])
    a, b, c = sorted(ids)
    vectors = {a: [0.0, 1.0], b: [1.0, 0.0], c: [0.6, 0.8]}
    identity = "v1|st:m:normalized|d2"
    for record_id, vector in vectors.items():
        conn.execute(
            "UPDATE memory_records SET embedding=?, embedding_model=? WHERE id=?",
            (np.array(vector, dtype = np.float32).tobytes(), identity, record_id),
        )
    conn.commit()
    scopes = [("personal", None)]
    query = "tea flavour"
    assert [r["id"] for r in store.retrieve(conn, query = query, scopes = scopes)] == [a, b, c]
    monkeypatch.setattr(store, "_local_embeddings", lambda: True)
    monkeypatch.setattr(
        embeddings,
        "encode_resident_local",
        lambda texts: (np.array([[1.0, 0.0]], dtype = np.float32), "st:m:normalized"),
    )
    assert [r["id"] for r in store.retrieve(conn, query = query, scopes = scopes)] == [b, c, a]
    # Under a one-fact budget the best semantic match is the one packed.
    for budget in range(200, 600, 4):
        block = store.context_block(conn, scopes = scopes, query = query, budget_bytes = budget)
        if block["facts"]:
            assert [f["key"] for f in block["facts"]] == [store.get(conn, b)["key"]]
            break
    else:
        pytest.fail("no budget selected a fact")
    # A vector from another model or size never receives dense rank.
    monkeypatch.setattr(
        embeddings,
        "encode_resident_local",
        lambda texts: (np.array([[1.0, 0.0]], dtype = np.float32), "st:other:normalized"),
    )
    assert [r["id"] for r in store.retrieve(conn, query = query, scopes = scopes)] == [a, b, c]
    conn.close()


# M03: capture needs its own consent and writes only to the admitted profile.


def test_m03_capture_requires_auto_capture_and_keeps_its_profile(db):
    conn = _conn(db)
    store.ensure_schema(conn)
    conn.commit()
    db[1]["memory_auto_capture"] = False
    _thread(conn, "t1")
    _message(conn, "m1", "t1", "I prefer dark mode.")
    _ready(conn)
    assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 0
    assert dreaming.run_once(budget_seconds = None)["added"] == 0
    # Turning capture on later never backfills earlier turns.
    db[1]["memory_auto_capture"] = True
    assert dreaming.run_once(budget_seconds = None)["added"] == 0
    # Capture does not need maintenance consent.
    db[1]["memory_dreaming_enabled"] = False
    _message(conn, "m2", "t1", "I prefer tea.", 2)
    _ready(conn)
    store.upsert_profile(conn, "work", "Work")
    conn.commit()
    db[1]["memory_active_profile"] = "work"
    result = dreaming.run_once(budget_seconds = None)
    assert result["added"] == 0 and _facts(conn, "work") == []
    assert conn.execute("SELECT profile FROM memory_pending").fetchone()[0] == "default"
    db[1]["memory_active_profile"] = "default"
    assert dreaming.run_once(budget_seconds = None)["added"] == 1
    assert _facts(conn) == ["User prefers tea."]
    assert _facts(conn, "work") == []
    # Turning capture off drops queued work instead of keeping it for later.
    _message(conn, "m3", "t1", "I prefer cocoa.", 3)
    db[1]["memory_auto_capture"] = False
    assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 0
    conn.close()


# M04: workers start at boot for enabled accounts and stop at shutdown.


def test_m04_the_app_lifespan_starts_and_stops_the_workers(monkeypatch):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes.settings import router

    calls = []

    def resume():
        calls.append("resume")
        raise RuntimeError("a memory failure must not stop the boot")

    @asynccontextmanager
    async def app_lifespan(_app):
        calls.append("boot")
        yield
        calls.append("shutdown")

    monkeypatch.setattr(dreaming, "resume_accounts", resume)
    monkeypatch.setattr(dreaming, "stop_all", lambda: calls.append("stop"))
    app = FastAPI(lifespan = app_lifespan)
    app.include_router(router, prefix = "/api/settings")
    with TestClient(app):
        assert calls == ["boot", "resume"]
    assert calls == ["boot", "resume", "stop", "shutdown"]


def test_m04_account_hooks_are_wired():
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    main = (backend / "main.py").read_text(encoding = "utf-8")
    accounts = (backend / "routes" / "accounts.py").read_text(encoding = "utf-8")
    jobs = (backend / "core" / "training" / "account_jobs.py").read_text(encoding = "utf-8")
    assert "app.include_router(settings_router" in main
    assert "resume_account(account_id)" in accounts and "stop_memory_worker(account_id)" in accounts
    assert "retire_account_memory(account.account_id)" in jobs


def test_m04_fresh_process_worker_captures_and_stops(tmp_path):
    setup = """
import sys, time
from pathlib import Path
from storage import studio_db
from core.memory import dreaming, store
studio_db.studio_db_path = lambda: Path(sys.argv[1])
dreaming._inference_running = lambda: False
"""
    seed = """
studio_db.upsert_app_settings({'learned_memory_enabled': True, 'memory_auto_capture': True,
                               'memory_dreaming_enabled': False})
studio_db.upsert_chat_thread(dict(id='t', title='t', modelType='base', modelId='stub', createdAt=1))
studio_db.upsert_chat_message(dict(id='m', threadId='t', role='user',
    content=[dict(type='text', text='I prefer dark mode.')], createdAt=1))
with studio_db.connection(begin='BEGIN IMMEDIATE') as conn:
    conn.execute("UPDATE memory_pending SET ready=1")
"""
    restart = """
from core.training import account_jobs
from utils import account_context
from utils.paths import storage_roots
storage_roots.studio_db_path = studio_db.studio_db_path
account_jobs.job_accounts = lambda: [account_context.current_account()]
assert not dreaming.worker_running()
assert dreaming.resume_accounts() == 1
assert dreaming.resume_accounts() == 1
assert not dreaming.ensure_worker()
deadline = time.time() + 20
while time.time() < deadline:
    with studio_db.connection() as conn:
        if conn.execute("SELECT COUNT(*) FROM memory_records").fetchone()[0]:
            break
    time.sleep(0.05)
with studio_db.connection() as conn:
    assert [r[0] for r in conn.execute('SELECT fact FROM memory_records')] == ['User prefers dark mode.']
dreaming.stop_all()
assert not dreaming.worker_running()
studio_db.upsert_app_settings({'memory_auto_capture': False})
assert not dreaming.resume() and not dreaming.worker_running()
"""
    for phase in (seed, restart):
        subprocess.run(
            [sys.executable, "-c", setup + phase, str(tmp_path / "studio.db")],
            check = True,
            timeout = 120,
        )


# M05: project-only facts never land in personal memory.


def test_m05_project_fact_without_project_is_not_personal(db):
    conn = _conn(db)
    ops = extraction.extract_explicit("This project uses Indigo.", message_id = "m1")
    assert all(op.scope != "personal" or op.category not in ("project", "decision") for op in ops)
    op = extraction.Operation(op = "ADD", fact = "The project uses Indigo.", category = "project")
    result = extraction.apply_operations(conn, [op], thread_id = None)
    assert not result[0]["ok"]
    assert _facts(conn) == []
    conn.close()


# M06: one instant and one validity predicate on every read path.


def test_m06_validity_window_applies_to_every_read_path(db):
    conn = _conn(db)
    now = store.now_ns()
    hour = 3600 * 10**9
    for name, extra in (
        ("live", {}),
        ("expired", {"expires_at": now - hour}),
        ("future", {"valid_from": now + hour}),
        ("ended", {"valid_to": now - hour}),
    ):
        record, _ = store.add(
            conn,
            scope = "personal",
            fact = f"Cobalt note {name}.",
            key = "cobalt_" + name,
            pinned = True,
            provenance = "user",
        )
        if extra:
            conn.execute(
                "UPDATE memory_records SET "
                + ", ".join(f"{column}=?" for column in extra)
                + " WHERE id=?",
                (*extra.values(), record["id"]),
            )
    conn.commit()
    scopes = [("personal", None)]
    expected = ["Cobalt note live."]
    assert [r["fact"] for r in store.retrieve(conn, query = "cobalt", scopes = scopes)] == expected
    # The manager listing shows every stored row; readers see the same instant.
    assert len(store.list_records(conn, scopes = scopes)) == 4
    assert [
        r["fact"] for r in store.list_records(conn, scopes = scopes, now = store.now_ns())
    ] == expected
    for query in ("", "cobalt note", "What do you remember about me?"):
        block = store.context_block(conn, scopes = scopes, query = query, budget_bytes = 8192)
        assert [f["value"] for f in block["facts"]] == expected, query
        assert block["omitted"] == 0
    tiny = store.context_block(conn, scopes = scopes, budget_bytes = 8, thread_id = None)
    assert tiny["omitted"] == 1
    assert store.count_active(conn, scopes = scopes) == 1
    assert "expired" not in store.summary(conn, scope = "personal")["text"]

    from core import chat_memory

    for row in store.list_records(conn, scopes = scopes):
        store.mirror_legacy_record(conn, row)
    conn.commit()
    db[1]["memory_retrieval_enabled"] = False
    legacy = chat_memory.context("t", 32768, {"projectId": None})
    assert [f["value"] for f in legacy["facts"]] == expected
    conn.close()


# M02: manager writes reach only the profile the caller displayed.


def test_m02_manager_mutations_target_the_displayed_profile(db):
    from fastapi import HTTPException
    from routes import memory as routes

    conn = _conn(db)
    store.upsert_profile(conn, "work", "Work")
    store.bind_profile(conn, subject_type = "thread", subject_id = "t1", profile_id = "work")
    a, _ = store.add(conn, scope = "personal", fact = "Work note.", key = "note", profile = "work")
    b, _ = store.add(conn, scope = "personal", fact = "Default note.", key = "note")
    conn.commit()
    kw = dict(current_subject = "alice", _ui_session = None)
    listing = routes.get_memory_records(
        project_id = None,
        thread_id = "t1",
        profile = None,
        q = "",
        status = "active",
        category = None,
        include_archived = False,
        limit = 100,
        offset = 0,
        **kw,
    )
    assert listing["profile"] == "work" and [r["id"] for r in listing["records"]] == [a["id"]]
    assert int(listing["binding_version"]) > 2**53
    for call in (
        lambda: routes.put_memory_settings(
            routes.MemorySettingsPatch(auto_capture = False),
            expected_account = "other-account",
            **kw,
        ),
        lambda: routes.put_memory_profile(
            "work", name = "Wrong account", expected_account = "other-account", **kw
        ),
        lambda: routes.clear_memory_scope(
            routes.MemoryClearPatch(scope = "all"),
            thread_id = "t1",
            profile = "work",
            expected_account = "other-account",
            **kw,
        ),
        lambda: routes.clear_memory_scope(
            routes.MemoryClearPatch(scope = "all"),
            thread_id = "t1",
            profile = "work",
            binding_version = int(listing["binding_version"]) - 1,
            **kw,
        ),
        # Omitted or stale profile: refused, never redirected to the active one.
        lambda: routes.delete_memory_record(a["id"], thread_id = "t1", revision = a["revision"], **kw),
        lambda: routes.delete_memory_record(
            b["id"], thread_id = "t1", profile = "default", revision = b["revision"], **kw
        ),
        lambda: routes.clear_memory_scope(
            routes.MemoryClearPatch(scope = "personal"), thread_id = "t1", **kw
        ),
        lambda: routes.memory_record_action(
            a["id"],
            routes.MemoryActionPatch(action = "pin", revision = a["revision"]),
            thread_id = "t1",
            **kw,
        ),
        lambda: routes.delete_memory_record(
            a["id"], thread_id = "t1", profile = "work", revision = a["revision"] + 1, **kw
        ),
    ):
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 409
    removed = routes.clear_memory_scope(
        routes.MemoryClearPatch(scope = "all"), thread_id = "t1", profile = "work", **kw
    )
    assert removed["profile"] == "work" and removed["deleted"] == 1
    assert _facts(conn) == ["Default note."] and _facts(conn, "work") == []
    store.bind_profile(
        conn, subject_type = "thread", subject_id = "t1", profile_id = "work", can_write = False
    )
    conn.commit()
    with pytest.raises(HTTPException) as exc:
        routes.clear_memory_scope(
            routes.MemoryClearPatch(scope = "personal"), thread_id = "t1", profile = "work", **kw
        )
    assert exc.value.status_code == 403
    conn.close()


# X1: queued turns are durable; failures retry instead of completing.


def test_x1_equal_time_turns_all_capture_and_failures_retry(db, monkeypatch):
    conn = _conn(db)
    store.ensure_schema(conn)
    conn.commit()
    _thread(conn, "t1")
    for index in range(81):
        _message(conn, f"m{index:03d}", "t1", f"I prefer synthetic tool {index}.", created_at = 5)
    _ready(conn)
    total = 0
    for _ in range(20):
        result = dreaming.run_once(budget_seconds = None)
        total += result["added"]
        if not result["more"]:
            break
    assert total == 81
    assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 0
    _message(conn, "late", "t1", "I prefer late tea.", created_at = 1)
    _ready(conn)
    real = extraction.apply_capture

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("injected")

    clock = store.now_ns()
    monkeypatch.setattr(store, "now_ns", lambda: clock)
    monkeypatch.setattr(extraction, "apply_capture", boom)
    result = dreaming.run_once(budget_seconds = None)
    assert result["retrying"] == 1 and result["added"] == 0
    row = conn.execute(
        "SELECT attempts, retry_at FROM memory_pending WHERE message_id='late'"
    ).fetchone()
    assert row["attempts"] == 1 and row["retry_at"] == clock + 10**9
    assert store.status(conn)["retrying"] == 1
    monkeypatch.setattr(extraction, "apply_capture", real)
    clock = row["retry_at"]
    assert dreaming.run_once(budget_seconds = None)["added"] == 1
    conn.close()


# X2: expiry runs while idle; an unchanged pass reads little and writes nothing.


def test_x2_idle_maintenance_and_quiet_steady_state(db):
    conn = _conn(db)
    past = store.now_ns() - 1
    for index in range(12):
        store.add(
            conn, scope = "personal", fact = f"Trip note {index}.", key = f"trip_{index}", expires_at = past
        )
    store.add(conn, scope = "personal", fact = "User prefers tea.", key = "drink")
    conn.commit()
    result = dreaming.run_once(budget_seconds = None)
    assert result["expired"] == 12
    assert _facts(conn) == ["User prefers tea."]
    assert conn.execute("SELECT COUNT(*) FROM memory_dirty").fetchone()[0] == 0
    before = conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0]
    for _ in range(3):
        quiet = dreaming.run_once(budget_seconds = None)
        assert quiet["expired"] == quiet["messages"] == quiet["scopes"] == 0
    assert (conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0]) == before
    conn.close()


def test_x2_future_expiry_is_scheduled_without_new_messages(db):
    conn = _conn(db)
    soon = store.now_ns() + 3 * 10**9
    store.add(conn, scope = "personal", fact = "Short note.", key = "short", expires_at = soon)
    conn.commit()
    result = dreaming.run_once(budget_seconds = None)
    assert 0 < result["next_seconds"] <= 3.5
    conn.close()


# X3: duplicates merge only when key and wording agree; authority is never folded.


def test_x3_dedupe_keeps_keys_authority_and_evidence(db):
    conn = _conn(db)
    pinned = [
        store.add(
            conn,
            scope = "personal",
            fact = "User likes tea.",
            key = f"k{index}",
            pinned = True,
            provenance = "user",
        )[0]
        for index in range(3)
    ]
    automatic = []
    for index in range(3):
        record, _ = store.add(
            conn,
            scope = "personal",
            fact = "User likes cocoa.",
            key = f"cocoa_{index}",
            provenance = "dreaming",
        )
        automatic.append(record)
    for index, record in enumerate(automatic):
        conn.execute(
            "UPDATE memory_records SET key='cocoa', source_message_ids=? WHERE id=?",
            (json.dumps([f"ev{index}"]), record["id"]),
        )
    conn.commit()
    assert _maintain(conn) == 2
    assert all(store.get(conn, row["id"])["status"] == "active" for row in pinned)
    survivors = [
        r for r in store.list_records(conn, scopes = [("personal", None)]) if r["key"] == "cocoa"
    ]
    assert len(survivors) == 1
    assert sorted(survivors[0]["source_message_ids"]) == ["ev0", "ev1", "ev2"]
    conn.close()


# X4: a conflict resolves exactly its own proposal against its own incumbent.


def test_x4_conflict_resolution_is_exact(db):
    conn = _conn(db)
    first, _ = store.add(
        conn, scope = "personal", fact = "Home is Athens.", key = "home", pinned = True, provenance = "user"
    )
    second, _ = store.add(
        conn,
        scope = "personal",
        fact = "Office is Athens.",
        key = "office",
        pinned = True,
        provenance = "user",
    )
    for key in ("home", "office"):
        proposal, _ = store.add(
            conn, scope = "personal", fact = "City is Rome.", key = key, provenance = "dreaming"
        )
        assert proposal["status"] == "suppressed"
    again, created = store.add(
        conn, scope = "personal", fact = "City is Rome.", key = "office", provenance = "dreaming"
    )
    assert not created
    conn.commit()
    conflicts = {c["key"]: c for c in store.list_conflicts(conn)}
    assert set(conflicts) == {"home", "office"}
    office = conflicts["office"]
    with pytest.raises(ValueError, match = "changed"):
        store.resolve_conflict(
            conn, office["id"], accept = True, incumbent_revision = office["current_revision"] + 1
        )
    assert store.resolve_conflict(
        conn, office["id"], accept = True, incumbent_revision = office["current_revision"]
    )
    conn.commit()
    active = {r["key"]: r["fact"] for r in store.list_records(conn, scopes = [("personal", None)])}
    assert active == {"home": "Home is Athens.", "office": "City is Rome."}
    assert store.get(conn, second["id"])["status"] == "superseded"
    assert store.get(conn, first["id"])["status"] == "active"
    remaining = store.list_conflicts(conn)
    assert [c["key"] for c in remaining] == ["home"]
    assert (
        conn.execute(
            "SELECT COUNT(*) FROM memory_records WHERE status='suppressed' AND key='home'"
        ).fetchone()[0]
        == 1
    )
    # A suppressed proposal cannot be reached through generic edits.
    proposal_id = conn.execute(
        "SELECT id FROM memory_records WHERE status='suppressed'"
    ).fetchone()[0]
    with pytest.raises(ValueError):
        store.update_record(conn, proposal_id, {"status": "active"}, actor = "user")
    with pytest.raises(ValueError):
        store.restore_record(conn, proposal_id)
    conn.close()


# X5: a legacy user edit keeps authority against later tool or capture writes.


def test_x5_legacy_user_edit_is_protected(db):
    from core import chat_memory

    revision = chat_memory.update(None, "editor", "You prefer Vim.", 0, user_edit = True)
    with pytest.raises(ValueError):
        chat_memory.update(None, "editor", "You prefer Emacs.", revision)
    conn = _conn(db)
    active = store.list_records(conn, scopes = [("personal", None)])
    assert [(r["fact"], r["provenance"]) for r in active] == [("You prefer Vim.", "legacy_editor")]
    assert len(store.list_conflicts(conn)) == 1
    proposal, _ = store.add(
        conn, scope = "personal", fact = "You prefer Nano.", key = "editor", provenance = "dreaming"
    )
    assert proposal["status"] == "suppressed"
    conn.close()


# X6: a missing index never injects unrelated stored facts.


def test_x6_fallback_retrieval_is_term_matched(db):
    conn = _conn(db)
    for fact, key in (
        ("User likes green tea.", "drink"),
        ("User runs Kubernetes at work.", "infra"),
        ("User's cat is named Pixel.", "cat"),
    ):
        store.add(conn, scope = "personal", fact = fact, key = key)
    conn.commit()
    scopes = [("personal", None)]
    # Index reported missing, then present in metadata but broken.
    store._meta_set(conn, "fts_available", "0")
    conn.commit()
    assert [r["key"] for r in store.retrieve(conn, query = "kubernetes cluster", scopes = scopes)] == [
        "infra"
    ]
    store._meta_set(conn, "fts_available", "1")
    conn.execute("DROP TABLE memory_fts")
    conn.commit()
    assert [r["key"] for r in store.retrieve(conn, query = "kubernetes cluster", scopes = scopes)] == [
        "infra"
    ]
    assert store.retrieve(conn, query = "quantum chromodynamics", scopes = scopes) == []
    assert store.retrieve(conn, query = "50%_off", scopes = scopes) == []
    block = store.context_block(
        conn, scopes = scopes, query = "quantum chromodynamics", budget_bytes = 8192
    )
    assert block["facts"] == [] and block["omitted"] == 3
    small_talk = store.context_block(conn, scopes = scopes, query = "hi", budget_bytes = 8192)
    assert small_talk["facts"] == []
    found = store.list_records(conn, scopes = scopes, query = "kubernetes")
    assert [row["key"] for row in found] == ["infra"]
    assert store.forget_key(conn, scope = "personal", project_id = None, key = "infra") == 1
    assert store.retrieve(conn, scopes = scopes, query = "kubernetes") == []
    conn.close()


def test_upgrade_from_each_version_and_interrupted_upgrade(db):
    conn = _conn(db)
    store.ensure_schema(conn)
    conn.commit()
    for version in ("1", "2", "3", "4"):
        conn.execute("DROP TABLE IF EXISTS memory_pending")
        conn.execute("DROP TABLE IF EXISTS memory_dirty")
        store._meta_set(conn, "schema_version", version)
        conn.commit()
        store.ensure_schema(conn)
        conn.commit()
        assert store._meta_get(conn, "schema_version") == str(store.SCHEMA_VERSION)
        assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 0
    # Personal empty strings in historical stores must not escape an epoch cutoff.
    conn.execute("INSERT INTO chat_projects(id, name) VALUES('', 'legacy')")
    for key in ("a", "b"):
        store.add(conn, scope = "personal", key = key, fact = "User likes " + key)
    conn.execute("UPDATE memory_records SET project_id='' WHERE key='a'")
    conn.execute(
        "INSERT INTO memory_tombstones(fact_hash,scope,project_id,profile,created_at) "
        "VALUES('old','personal','','default',1)"
    )
    conn.execute("INSERT INTO memory_source_epochs VALUES('historical',17)")
    conn.commit()
    # A failure mid-upgrade leaves the old version and no partial tables.
    conn.execute("DROP TABLE memory_pending")
    store._meta_set(conn, "schema_version", "3")
    conn.commit()
    real = store._upgrade

    def broken(*args, **kwargs):
        real(*args, **kwargs)
        raise sqlite3.OperationalError("injected")

    store._upgrade = broken
    try:
        with pytest.raises(sqlite3.OperationalError):
            store.ensure_schema(conn)
    finally:
        store._upgrade = real
    assert store._meta_get(conn, "schema_version") == "3"
    assert conn.execute("SELECT project_id FROM memory_records WHERE key='a'").fetchone()[0] == ""
    assert (
        conn.execute("SELECT 1 FROM sqlite_master WHERE name='memory_pending'").fetchone() is None
    )
    store.ensure_schema(conn)
    conn.commit()
    assert store._meta_get(conn, "schema_version") == str(store.SCHEMA_VERSION)
    assert (
        conn.execute("SELECT COUNT(*) FROM memory_records WHERE project_id IS NULL").fetchone()[0]
        == 2
    )
    assert store.forget_epoch(conn, "personal", None, "default") == 1
    assert (
        conn.execute(
            "SELECT epoch FROM memory_source_epochs WHERE message_id='historical'"
        ).fetchone()[0]
        == 17
    )
    before = conn.total_changes
    store.ensure_schema(conn)
    assert conn.total_changes == before
    store._meta_set(conn, "schema_version", str(store.SCHEMA_VERSION + 1))
    conn.commit()
    with pytest.raises(Exception):
        store.ensure_schema(conn)
    conn.close()


@pytest.mark.parametrize(
    "switch", ["memory_auto_capture", "learned_memory_enabled", "memory_disabled:t"]
)
def test_m03_revoke_between_selection_and_writer_is_final(db, monkeypatch, switch):
    conn = _conn(db)
    store.ensure_schema(conn)
    _thread(conn, "t")
    _message(conn, "ev", "t", "I prefer dark mode.")
    _ready(conn)
    select = dreaming._select_pending

    def revoke(*args):
        units = select(*args)
        assert units
        db[1][switch] = switch.startswith("memory_disabled:")
        db[1][switch] = not db[1][switch]
        return units

    monkeypatch.setattr(dreaming, "_select_pending", revoke)
    result = dreaming.run_once(budget_seconds = None)
    assert result["errors"] == result["added"] == 0
    assert not _facts(conn)
    assert not conn.execute("SELECT 1 FROM memory_pending").fetchone()
    conn.close()


def test_capture_identity_cache_is_tick_local(db, monkeypatch):
    conn = _conn(db)
    store.ensure_schema(conn)
    _thread(conn, "t")
    store.add(conn, scope = "personal", fact = "User likes cinnamon.", key = "spice")
    conn.commit()
    original = extraction._fact_identity
    seen = []

    def counted(fact):
        if fact == "User likes cinnamon.":
            seen.append(fact)
        return original(fact)

    monkeypatch.setattr(extraction, "_fact_identity", counted)
    for i in range(2):
        for j in range(3):
            _message(conn, f"{i}-{j}", "t", f"I prefer tea number {i} with milk {j}.")
        _ready(conn)
        assert dreaming.run_once(budget_seconds = None)["added"] == 3
        assert len(seen) == i + 1
    assert len(_facts(conn)) == 7
    conn.close()


def test_expiration_batches_default_mirror_and_preserves_other_profile(db):
    conn = _conn(db)
    for key in ("red", "green", "blue"):
        record, _ = store.add(conn, scope = "personal", fact = "User likes " + key, key = key)
        store.mirror_legacy_record(conn, record)
    conn.execute("UPDATE memory_records SET expires_at=1 WHERE key!='blue'")
    store.add(conn, scope = "personal", profile = "work", key = "blue", fact = "Work color.", expires_at = 1)
    conn.commit()
    assert dreaming.run_once(budget_seconds = None)["expired"] == 3
    revision, entries = store._legacy_load(conn, "personal")
    assert revision == 5
    assert list(entries) == ["blue"]
    conn.close()


def test_busy_writer_preserves_pending_and_requests_prompt_retry(db):
    conn = _conn(db)
    store.ensure_schema(conn)
    _thread(conn, "t")
    _message(conn, "ev", "t", "I prefer maple tea.")
    _ready(conn)
    conn.execute("BEGIN IMMEDIATE")
    try:
        tick = dreaming.run_once()
        assert tick["more"] and tick["next_seconds"] == dreaming.CONTINUE_SECONDS
        assert conn.execute("SELECT COUNT(*) FROM memory_pending").fetchone()[0] == 1
        assert not _facts(conn)
    finally:
        conn.rollback()
    assert dreaming.run_once(budget_seconds = None)["added"] == 1
    assert not conn.execute("SELECT 1 FROM memory_pending").fetchone()
    assert _facts(conn) == ["User prefers maple tea."]
    conn.close()


@pytest.mark.parametrize("ranked", [True, False])
def test_scheduled_and_interactive_recall_obey_smallest_budget(db, ranked):
    from core import chat_memory
    from types import SimpleNamespace

    conn = _conn(db)
    for key in ("alpha", "beta", "gamma"):
        record, _ = store.add(conn, scope = "personal", fact = key + " tea" * 55, key = key)
        store.mirror_legacy_record(conn, record)
    conn.commit()
    conn.close()
    db[1]["memory_retrieval_enabled"] = ranked
    db[1]["memory_context_bytes"] = 512
    thread = {"projectId": None}
    if ranked:
        assert not chat_memory.context("t", 32768, thread, query = "Hi")["facts"]
    result = chat_memory.context("t", 32768, thread)
    assert 0 < len(result["text"].encode()) <= 512 and result["omitted"] > 0
    payload = SimpleNamespace(
        thread_id = "t",
        messages = [],
        compaction_threshold = 32768,
        _scheduled_memory = thread,
        _scheduled_memory_limit = 8192,
    )
    assert not chat_memory.apply_to_request(payload, resident_context_length = 1024)


@pytest.mark.parametrize("mode", ["off", "project_only"])
def test_project_capture_respects_mode_at_save_and_at_write(db, mode):
    conn = _conn(db)
    store.ensure_schema(conn)
    _thread(conn, "t", "p")
    conn.execute("UPDATE chat_projects SET memory_mode=? WHERE id='p'", (mode,))
    _message(conn, "private", "t", "I prefer dark mode.")
    _message(conn, "project", "t", "This project uses Rust.")
    _ready(conn)
    assert dreaming.run_once(budget_seconds = None)["errors"] == 0
    assert not _facts(conn)
    records = store.list_records(conn, scopes = [("project", "p")], profile = "default")
    assert len(records) == int(mode == "project_only")
    _message(conn, "before", "t", "I prefer tea.")
    conn.execute("UPDATE chat_projects SET memory_mode='default' WHERE id='p'")
    _message(conn, "during", "t", "I prefer coffee.")
    conn.execute("UPDATE chat_projects SET memory_mode=? WHERE id='p'", (mode,))
    conn.execute("UPDATE chat_projects SET memory_mode='default' WHERE id='p'")
    _ready(conn)
    assert dreaming.run_once(budget_seconds = None)["errors"] == 0
    assert not _facts(conn)
    conn.close()


@pytest.mark.parametrize("run_id", [None, "mcp-run"])
def test_scheduled_recall_uses_target_profile_and_live_consent(db, run_id):
    from core import chat_memory
    from core.scheduled_tasks.scheduler import _run_memory
    from types import SimpleNamespace

    chat_memory.update(None, "editor", "Default editor", 0)
    conn = _conn(db)
    _thread(conn, "target")
    store.upsert_profile(conn, "work", "Work")
    store.bind_profile(conn, subject_type = "thread", subject_id = "target", profile_id = "work")
    store.add(conn, scope = "personal", profile = "work", key = "editor", fact = "Work editor")
    conn.commit()
    conn.close()
    selected = _run_memory({"threadId": "target"})
    assert selected["id"] == "target"

    def recall(snapshot):
        payload = SimpleNamespace(thread_id = run_id, messages = [], _scheduled_memory = snapshot)
        return chat_memory.apply_to_request(payload, 32768)

    text = recall(selected)
    assert "Work editor" in text and "Default editor" not in text
    db[1]["memory_disabled:target"] = True
    assert not recall(selected)
    standalone = _run_memory({"projectId": "p"})
    assert "Default editor" in recall(standalone)
    db[1]["learned_memory_enabled"] = False
    assert not recall(standalone)


def test_project_only_rechecked_inside_tool_writer(db, monkeypatch):
    from core import chat_memory

    monkeypatch.setattr(store.studio_db, "get_chat_thread", lambda _: {"projectId": "p"})
    monkeypatch.setattr(
        store.studio_db, "get_chat_project", lambda _: {"memoryMode": "project_only"}
    )
    with pytest.raises(ValueError, match = "unavailable"):
        chat_memory.update(
            None, "editor", "Neovim", 0, "t", expected_profile = "default", tool_project = "p"
        )


@pytest.mark.parametrize("retrieval", [False, True])
def test_omitted_lookup_preserves_live_account_profile_and_validity(db, monkeypatch, retrieval):
    from core import chat_memory
    from utils.account_context import AccountContext, run_as

    monkeypatch.setattr(store.studio_db, "get_chat_thread", lambda _: {"projectId": None})
    db[1]["memory_retrieval_enabled"] = retrieval
    chat_memory.update(None, "editor", "Vim", 0)
    chat_memory.update(None, "theme", "Dark", 1)
    args = {"scope": "personal", "lookup": "editor"}
    assert chat_memory.context("t", 16)["omitted"] == 2
    assert "lookup" in chat_memory.offer("t")[0]["function"]["parameters"]["properties"]
    assert "Vim" in chat_memory.execute(args, "t")
    other = AccountContext("bob", "bob")
    assert run_as(other, chat_memory.execute, args, "t").startswith("Error:")
    conn = _conn(db)
    conn.execute("UPDATE memory_records SET expires_at=1 WHERE key='editor'")
    conn.commit()
    assert "Vim" not in chat_memory.execute(args, "t")
    assert chat_memory.context("t", 16)["omitted"] == 1
    assert chat_memory.execute(args, "t") == "No matching memory."
    store.upsert_profile(conn, "work", "Work")
    store.add(conn, scope = "personal", profile = "work", key = "editor", fact = "Emacs")
    store.bind_profile(
        conn, subject_type = "thread", subject_id = "t", profile_id = "work", can_write = False
    )
    conn.commit()
    assert chat_memory.execute(args, "t").startswith("Error:")
    assert chat_memory.context("t", 16)["omitted"] == 1
    assert "Emacs" in chat_memory.execute(args, "t")
    assert "read-only" in chat_memory.execute(
        {"scope": "personal", "key": "editor", "value": "Other"}, "t"
    )
    conn.close()


def test_omitted_lookup_rechecks_unmirrored_structured_facts(db, monkeypatch):
    from core import chat_memory

    monkeypatch.setattr(store.studio_db, "get_chat_thread", lambda _: {"projectId": "p"})
    conn = _conn(db)
    record, _ = store.add(conn, scope = "project", project_id = "p", key = "stack", fact = "Rust")
    conn.commit()
    args = {"scope": "project", "lookup": "stack"}
    assert chat_memory.context("t", 16)["omitted"] == 1
    assert "Rust" in chat_memory.execute(args, "t")
    assert chat_memory.execute({**args, "scope": "personal"}, "t") == "No matching memory."
    store.update_record(conn, record["id"], {"fact": "Go"})
    conn.commit()
    assert chat_memory.execute(args, "t").startswith("Error:")
    assert chat_memory.context("t", 16)["omitted"] == 1
    assert "Go" in chat_memory.execute(args, "t")
    db[1]["memory_retrieval_enabled"] = False
    assert chat_memory.execute(args, "t").startswith("Error:")
    assert not chat_memory.context("t", 16)["omitted"]
    assert chat_memory.execute(args, "t").startswith("Error:")
    conn.close()


def test_omitted_lookup_rechecks_consent_after_opening_storage(db, monkeypatch):
    from core import chat_memory

    monkeypatch.setattr(store.studio_db, "get_chat_thread", lambda _: {"projectId": None})
    chat_memory.update(None, "editor", "Vim", 0)
    assert chat_memory.context("t", 16)["omitted"] == 1
    connect = chat_memory._connection

    def revoke():
        conn = connect()
        db[1]["memory_disabled:t"] = True
        return conn

    monkeypatch.setattr(chat_memory, "_connection", revoke)
    assert chat_memory.execute({"scope": "personal", "lookup": "editor"}, "t").startswith("Error:")


@pytest.mark.parametrize("retrieval", [False, True])
@pytest.mark.parametrize(
    "change",
    ["thread_disabled", "settings_disabled", "project_only", "project_disabled", "missing_thread"],
)
def test_context_rechecks_consent_after_opening_storage(tmp_path, monkeypatch, retrieval, change):
    from core import chat_memory
    from storage import studio_db

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    studio_db.upsert_app_settings(
        {"learned_memory_enabled": True, "memory_retrieval_enabled": retrieval}
    )
    with studio_db.connection() as conn:
        conn.execute("INSERT INTO chat_projects(id,name,created_at,updated_at) VALUES('p','P',1,1)")
    studio_db.upsert_chat_thread(
        dict(id = "t", title = "T", modelType = "base", modelId = "local", createdAt = 1, projectId = "p")
    )
    chat_memory.update(None, "editor", "Neovim", 0)
    chat_memory.update("p", "stack", "Rust", 0)
    assert chat_memory.context("t", 16)["omitted"] == 2
    connect = chat_memory._connection

    def revoke():
        conn = connect()
        if change == "project_only":
            studio_db.update_chat_project("p", {"memoryMode": "project_only"})
        elif change == "project_disabled":
            studio_db.update_chat_project("p", {"archived": True})
        elif change == "missing_thread":
            studio_db.update_chat_thread("t", {"archived": True})
        elif change == "thread_disabled":
            studio_db.upsert_app_settings({"memory_disabled:t": True})
        else:
            studio_db.upsert_app_settings({"learned_memory_enabled": False})
        return conn

    monkeypatch.setattr(chat_memory, "_connection", revoke)
    block = chat_memory.context("t", 65536)
    assert "Neovim" not in str(block)
    if change == "project_only":
        assert "Rust" in block["text"]
    else:
        assert block["status"] == change
        assert block["text"] == "" and not block["facts"] and not block["omitted"]
        assert chat_memory._snapshot.get() is None
        assert not chat_memory.offer("t")


def test_newer_memory_tables_leave_chats_and_settings_usable(tmp_path, monkeypatch):
    # A downgrade turns memory off. It must not lock the user out of their chats.
    from core import chat_memory
    from fastapi import HTTPException
    from routes.memory import get_memory_maintenance, get_memory_records, get_memory_settings
    from routes.settings import get_learned_memory
    from storage import studio_db

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    chat = dict(id = "t", title = "kept", modelType = "base", modelId = "m", createdAt = 1)
    studio_db.upsert_chat_thread(chat)
    studio_db.upsert_app_settings({"learned_memory_enabled": True})
    with studio_db.connection() as conn:
        store._meta_set(conn, "schema_version", str(store.SCHEMA_VERSION + 1))
        conn.commit()
    studio_db._schema_ready.clear()

    assert studio_db.get_chat_thread("t")["title"] == "kept"
    studio_db.upsert_chat_message(dict(id = "m1", threadId = "t", role = "user", content = [], createdAt = 2))
    assert [m["id"] for m in studio_db.list_chat_messages("t")] == ["m1"]
    block = chat_memory.context("t")
    assert (block["status"], block["text"]) == ("unsupported_schema", "")
    for read in (
        get_memory_records,
        get_memory_maintenance,
        get_memory_settings,
        get_learned_memory,
    ):
        with pytest.raises(HTTPException) as refused:
            read(current_subject = "alice")
        assert refused.value.status_code == 409 and "newer" in refused.value.detail
    studio_db.close_settings_readers()


def test_a_fact_added_in_the_manager_reaches_every_reader(tmp_path, monkeypatch):
    from core import chat_memory
    from routes.memory import MemoryRecordPatch, put_memory_record
    from storage import studio_db

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_project(dict(id = "p", name = "P", createdAt = 1, updatedAt = 1))
    chat = dict(id = "t", title = "t", modelType = "base", modelId = "m", createdAt = 1)
    studio_db.upsert_chat_thread({**chat, "projectId": "p"})

    def add():
        patch = MemoryRecordPatch(scope = "project", project_id = "p", fact = "Uses pytest.")
        return put_memory_record(patch, profile = "default", current_subject = "alice")

    record = add()
    assert record["key"]
    assert add()["id"] == record["id"], "the same text twice is one fact"
    entries = chat_memory.read("p")["entries"]
    assert [entry["value"] for entry in entries.values()] == ["Uses pytest."]
    assert chat_memory.read()["entries"] == {}
    # Recall without ranking reads the same list.
    studio_db.upsert_app_settings(
        {"learned_memory_enabled": True, "memory_retrieval_enabled": False}
    )
    assert "Uses pytest." in chat_memory.context("t")["text"]
    studio_db.close_settings_readers()


@pytest.mark.parametrize("scope, admitted", [("inference", 0), ("full", 1)])
def test_an_inference_only_caller_never_starts_capture(tmp_path, monkeypatch, scope, admitted):
    # Upstream keeps saved memory from these callers; capture writes to it.
    from core import chat_memory
    from models.inference import ChatCompletionRequest
    from storage import studio_db
    from utils import keyless_api_access
    from utils.account_context import OWNER, as_api_caller, run_as

    monkeypatch.setattr(studio_db, "studio_db_path", lambda: tmp_path / "studio.db")
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(keyless_api_access, "get_keyless_api_access_scope", lambda: scope)
    studio_db.upsert_app_settings({"learned_memory_enabled": True, "memory_auto_capture": True})
    studio_db.upsert_chat_thread(
        dict(id = "t", title = "t", modelType = "base", modelId = "m", createdAt = 1)
    )
    text = "Remember that I use Emacs."
    studio_db.sync_chat_messages(
        "t", [dict(id = "u", role = "user", content = [dict(type = "text", text = text)], createdAt = 2)]
    )
    payload = ChatCompletionRequest(
        messages = [dict(role = "user", content = text)], thread_id = "t", user_message_id = "u"
    )
    run_as(as_api_caller(OWNER), chat_memory.apply_to_request, payload)
    with studio_db.connection() as conn:
        rows = conn.execute("SELECT ready FROM memory_pending WHERE message_id='u'").fetchall()
    assert [row["ready"] for row in rows] == [admitted]
    studio_db.close_settings_readers()


def test_a_repaired_database_keeps_memories_and_their_search(tmp_path, monkeypatch):
    from core import chat_memory
    from storage import db_repair, studio_db

    path = tmp_path / "studio.db"
    monkeypatch.setattr(studio_db, "studio_db_path", lambda: path)
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_app_settings({"learned_memory_enabled": True})
    studio_db.upsert_chat_project(dict(id = "p", name = "P", createdAt = 1, updatedAt = 1))
    studio_db.upsert_chat_thread(
        dict(id = "t", title = "t", modelType = "base", modelId = "m", createdAt = 1)
    )
    chat_memory.update(None, "editor", "Uses Emacs daily.", 0, user_edit = True)
    chat_memory.update("p", "stack", "Uses FastAPI here.", 0, user_edit = True)
    studio_db.close_settings_readers()
    with studio_db.connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        size = conn.execute("PRAGMA page_size").fetchone()[0]
        page = conn.execute(
            "SELECT rootpage FROM sqlite_master WHERE name='chat_projects'"
        ).fetchone()[0]
    with open(path, "r+b") as handle:
        handle.seek((page - 1) * size)
        handle.write(b"\0" * size)

    db_repair.request_check(path)
    assert db_repair.repair_if_damaged(path)
    studio_db._schema_ready.clear()

    assert "Emacs" in chat_memory.context("t", 65536, query = "Which emacs do I use?")["text"]
    # The project is lost, and its facts must not become personal.
    assert list(chat_memory.read()["entries"]) == ["editor"]
    assert "FastAPI" not in chat_memory.context("t", 65536, query = "fastapi here")["text"]
    revision = chat_memory.read()["revision"]
    chat_memory.update(None, "shell", "Prefers the fish shell.", revision, user_edit = True)
    assert "fish" in chat_memory.context("t", 65536, query = "fish shell")["text"]
    studio_db.close_settings_readers()
