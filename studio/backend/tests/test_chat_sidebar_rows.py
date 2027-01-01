# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Paged sidebar rows: parity with the frontend's groupThreads + applyManualOrder."""

import inspect
import os
import sys

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from auth.authentication import get_current_subject
from routes import chat_history
from storage import studio_db


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    yield tmp_path


@pytest.fixture
def client(db):
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _insert_threads(threads: list[dict]) -> None:
    conn = studio_db.get_connection()
    try:
        conn.executemany(
            """
            INSERT INTO chat_threads (id, title, model_type, model_id, pair_id, project_id, archived,
                                      created_at, updated_at, forked_from_thread_id, modified_at)
            VALUES (:id, :title, :model_type, :model_id, :pair_id, :project_id, :archived,
                    :created_at, :updated_at, :forked_from_thread_id, :modified_at)
            """,
            [
                {
                    "title": t["id"],
                    "model_type": "base",
                    "model_id": None,
                    "pair_id": None,
                    "project_id": None,
                    "archived": 0,
                    "updated_at": None,
                    "forked_from_thread_id": None,
                    "modified_at": None,
                    **t,
                }
                for t in threads
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _insert_project(
    project_id: str,
    *,
    created_at: int,
    updated_at: int,
    name = None,
) -> None:
    conn = studio_db.get_connection()
    try:
        conn.execute(
            "INSERT INTO chat_projects (id, name, instructions, archived, created_at, updated_at) "
            "VALUES (?, ?, '', 0, ?, ?)",
            (project_id, name or project_id, created_at, updated_at),
        )
        conn.commit()
    finally:
        conn.close()


def _singles(n: int, *, start: int = 1_000) -> list[dict]:
    return [{"id": f"t{i:04d}", "created_at": start + i, "updated_at": start + i} for i in range(n)]


def _group_threads(threads: list[dict], archived: bool = False) -> list[dict]:
    """Python port of use-chat-sidebar-items.ts groupThreads, fed what GET /threads returns."""
    items: list[dict] = []
    pairs: dict[str, dict] = {}
    for t in threads:
        if bool(t.get("archived")) != archived:
            continue
        activity = t.get("updatedAt") if t.get("updatedAt") is not None else t["createdAt"]
        if t.get("pairId"):
            existing = pairs.get(t["pairId"])
            if existing:
                existing["createdAt"] = max(existing["createdAt"], t["createdAt"])
                existing["updatedAt"] = max(existing["updatedAt"], activity)
                if t.get("modifiedAt"):
                    existing["modifiedAt"] = max(existing.get("modifiedAt") or 0, t["modifiedAt"])
                if t.get("modelId") and t["modelId"] not in existing.get("modelIds", []):
                    existing["modelIds"] = [*existing.get("modelIds", []), t["modelId"]]
                existing["threadIds"].append(t["id"])
                continue
            item = {
                "type": "compare",
                "id": t["pairId"],
                "threadIds": [t["id"]],
                "title": t["title"],
                "createdAt": t["createdAt"],
                "updatedAt": activity,
                **({"modifiedAt": t["modifiedAt"]} if t.get("modifiedAt") else {}),
                **({"modelIds": [t["modelId"]]} if t.get("modelId") else {}),
                "projectId": t.get("projectId"),
            }
            pairs[t["pairId"]] = item
            items.append(item)
        else:
            items.append(
                {
                    "type": "single",
                    "id": t["id"],
                    "threadIds": [t["id"]],
                    "title": t["title"],
                    "createdAt": t["createdAt"],
                    "updatedAt": activity,
                    **({"modifiedAt": t["modifiedAt"]} if t.get("modifiedAt") else {}),
                    **({"modelIds": [t["modelId"]]} if t.get("modelId") else {}),
                    "isFork": bool(t.get("forkedFromThreadId")),
                    "projectId": t.get("projectId"),
                }
            )
    return sorted(items, key = lambda item: -item["updatedAt"])


def _apply_manual_order(items: list[dict], order: list[str]) -> list[dict]:
    if not order:
        return items
    rank = {row_id: index for index, row_id in enumerate(order)}
    return sorted(items, key = lambda item: rank.get(item["id"], -1))


def _page_all(client, body: dict) -> list[dict]:
    rows, cursor, pages = [], None, 0
    while True:
        response = client.post("/api/chat/sidebar/rows", json = {**body, "cursor": cursor})
        assert response.status_code == 200, response.text
        data = response.json()
        assert len(data["rows"]) <= body.get("limit", 20)
        rows += data["rows"]
        pages += 1
        assert data["hasMore"] == (data["nextCursor"] is not None)
        if not data["hasMore"]:
            return rows
        cursor = data["nextCursor"]
        assert pages < 1000


@pytest.mark.parametrize("n", [0, 1, 19, 20, 21, 40, 41])
def test_page_edges(client, n):
    _insert_threads(_singles(n))
    first = client.post("/api/chat/sidebar/rows", json = {}).json()
    assert len(first["rows"]) == min(n, 20)
    assert first["total"] == n
    assert first["hasMore"] == (n > 20)
    rows = _page_all(client, {})
    assert [row["id"] for row in rows] == [f"t{i:04d}" for i in reversed(range(n))]


def test_equal_timestamps_page_exactly_once(client):
    _insert_threads([{"id": f"t{i:03d}", "created_at": 5, "updated_at": 5} for i in range(45)])
    rows = _page_all(client, {"limit": 7})
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids)) == 45
    assert ids == [f"t{i:03d}" for i in range(45)]


def test_full_traversal_matches_get_threads_and_group_threads(client):
    threads = []
    for i in range(70):
        base = {"created_at": 1_000 + i * 10, "updated_at": 1_000 + i * 10 + 3}
        if i % 7 == 0:
            threads.append(
                {
                    **base,
                    "id": f"p{i}a",
                    "pair_id": f"pair{i}",
                    "title": f"old {i}",
                    "model_id": "m1",
                }
            )
            threads.append(
                {
                    **base,
                    "id": f"p{i}b",
                    "pair_id": f"pair{i}",
                    "title": f"new {i}",
                    "model_id": "m2",
                    "updated_at": base["updated_at"] + 5,
                    "modified_at": 77 if i % 2 else None,
                    "project_id": None,
                }
            )
        else:
            threads.append(
                {
                    **base,
                    "id": f"s{i}",
                    "model_id": "m1" if i % 3 else "",
                    "updated_at": None if i % 5 == 0 else base["updated_at"],
                    "forked_from_thread_id": "s1" if i % 4 == 0 else None,
                    "modified_at": 9 if i % 6 == 0 else None,
                    "archived": 1 if i % 11 == 0 else 0,
                }
            )
    _insert_threads(threads)
    listed = client.get("/api/chat/threads?include_archived=true").json()["threads"]
    for archived in (False, True):
        expected = _group_threads(listed, archived = archived)
        rows = _page_all(client, {"archived": archived, "limit": 6})
        title_of = {t["id"]: t["title"] for t in listed}
        for row in rows:
            titles = row.pop("threadTitles", None)
            assert titles == (
                [title_of[t] for t in row["threadIds"]] if row["type"] == "compare" else None
            )
        assert rows == expected


def test_pair_is_never_split_and_takes_newest_member_title_and_project(client, db):
    _insert_project("proj", created_at = 1, updated_at = 1)
    threads = _singles(19)
    threads += [
        {"id": "pa", "pair_id": "pair", "title": "A", "created_at": 50, "updated_at": 60},
        {
            "id": "pb",
            "pair_id": "pair",
            "title": "B",
            "project_id": "proj",
            "created_at": 40,
            "updated_at": 9_000,
        },
    ]
    _insert_threads(threads)
    first = client.post("/api/chat/sidebar/rows", json = {"limit": 1}).json()
    assert first["rows"][0]["id"] == "pair"
    assert first["rows"][0]["threadIds"] == ["pb", "pa"]
    assert first["rows"][0]["title"] == "B"
    assert first["rows"][0]["threadTitles"] == ["B", "A"]
    assert first["rows"][0]["projectId"] == "proj"
    assert first["rows"][0]["createdAt"] == 50
    assert first["rows"][0]["type"] == "compare"
    assert "isFork" not in first["rows"][0]
    assert first["total"] == 20


def test_archived_null_reads_as_unarchived(client, db):
    _insert_threads(_singles(3))
    conn = studio_db.get_connection()
    try:
        # The column is NOT NULL today; an older table may not be, so rebuild it without the check.
        conn.execute("ALTER TABLE chat_threads RENAME TO chat_threads_old")
        conn.execute("CREATE TABLE chat_threads AS SELECT * FROM chat_threads_old WHERE 0")
        conn.execute("INSERT INTO chat_threads SELECT * FROM chat_threads_old")
        conn.execute("DROP TABLE chat_threads_old")
        conn.execute("UPDATE chat_threads SET archived = NULL WHERE id = 't0001'")
        conn.commit()
    finally:
        conn.close()
    ids = [row["id"] for row in _page_all(client, {})]
    assert ids == ["t0002", "t0001", "t0000"]
    assert _page_all(client, {"archived": True}) == []


def test_include_exclude_project_and_unfiled(client, db):
    _insert_project("proj", created_at = 1, updated_at = 1)
    threads = _singles(30)
    for t in threads[:10]:
        t["project_id"] = "proj"
    _insert_threads(threads)
    pinned = ["t0003", "t0025", "missing"]
    included = _page_all(client, {"includeIds": pinned})
    assert [row["id"] for row in included] == ["t0025", "t0003"]
    assert _page_all(client, {"includeIds": []}) == []

    recents = _page_all(client, {"excludeIds": ["t0025", "t0029"], "unfiledOnly": True})
    assert [row["id"] for row in recents] == [
        f"t{i:04d}" for i in reversed(range(10, 30)) if i not in (25, 29)
    ]
    folder = client.post(
        "/api/chat/sidebar/rows",
        json = {"projectId": "proj", "excludeIds": ["t0003"], "limit": 4},
    ).json()
    assert [row["id"] for row in folder["rows"]] == ["t0009", "t0008", "t0007", "t0006"]
    assert folder["total"] == 9
    assert all(row["projectId"] == "proj" for row in folder["rows"])


def test_include_ids_match_a_compare_pair_through_a_pane_thread(client):
    _insert_threads(
        [
            {"id": "pane-a", "pair_id": "pair", "created_at": 1},
            {"id": "pane-b", "pair_id": "pair", "created_at": 2},
            {"id": "solo", "created_at": 3},
        ]
    )
    rows = _page_all(client, {"includeIds": ["pane-b", "solo", "pair"]})
    assert [(row["id"], sorted(row["threadIds"])) for row in rows] == [
        ("solo", ["solo"]),
        ("pair", ["pane-a", "pane-b"]),
    ]


def test_manual_sort_matches_apply_manual_order(client):
    _insert_threads(_singles(45))
    listed = client.get("/api/chat/threads").json()["threads"]
    order = ["t0002", "t0040", "missing", "t0010", "t0002", "t0033"]
    expected = _apply_manual_order(_group_threads(listed), order)
    rows = _page_all(client, {"sort": "manual", "manualOrder": order, "limit": 20})
    assert rows == expected
    assert [row["id"] for row in rows[-4:]] == ["t0040", "t0010", "t0002", "t0033"]
    assert _page_all(client, {"sort": "manual"}) == _group_threads(listed)


@pytest.mark.parametrize(
    "cursor",
    [
        "!!!",
        "bm90IGpzb24",  # "not json"
        studio_db.encode_sidebar_cursor({"s": "manual", "o": 3}),  # another sort's cursor
        studio_db.encode_sidebar_cursor({"s": "updated", "u": "x", "i": "t"}),
        studio_db.encode_sidebar_cursor({"s": "updated", "u": 2**63, "c": 0, "r": 0}),
        studio_db.encode_sidebar_cursor({"s": "updated", "u": 0, "c": 0, "r": -(2**63)}),
    ],
)
def test_malformed_cursor_is_400(client, cursor):
    _insert_threads(_singles(3))
    response = client.post("/api/chat/sidebar/rows", json = {"cursor": cursor})
    assert response.status_code == 400
    with pytest.raises(HTTPException) as raised:
        chat_history.list_sidebar_rows(
            chat_history.ChatSidebarRowsRequest(cursor = cursor), current_subject = "t"
        )
    assert raised.value.status_code == 400


def test_id_lists_past_ten_thousand_are_accepted(client):
    _insert_threads(_singles(30))
    order = [f"t{i:04d}" for i in reversed(range(30))] + [f"gone{i}" for i in range(20_000)]
    exclude = ["t0000"] + [f"gone{i}" for i in range(20_000)]
    response = client.post(
        "/api/chat/sidebar/rows",
        json = {"sort": "manual", "manualOrder": order, "excludeIds": exclude, "limit": 5},
    )
    assert response.status_code == 200
    page = response.json()
    assert [row["id"] for row in page["rows"]] == ["t0029", "t0028", "t0027", "t0026", "t0025"]
    assert page["total"] == 29


@pytest.mark.parametrize("limit", [0, 201])
def test_limit_is_bounded(client, limit):
    assert client.post("/api/chat/sidebar/rows", json = {"limit": limit}).status_code == 422


def test_projects_last_activity(client, db):
    _insert_project("a", created_at = 10, updated_at = 10, name = "beta")
    _insert_project("b", created_at = 20, updated_at = 500, name = "Alpha")
    _insert_project("c", created_at = 30, updated_at = 30, name = "gamma")
    _insert_threads(
        [
            {"id": "x", "project_id": "a", "created_at": 900, "updated_at": 1_000},
            {"id": "y", "project_id": "c", "created_at": 9_999, "archived": 1},
            {"id": "z", "project_id": "c", "created_at": 40, "updated_at": None},
        ]
    )
    data = client.get("/api/chat/projects").json()
    by_id = {p["id"]: p for p in data["projects"]}
    assert {k: v["lastActivityAt"] for k, v in by_id.items()} == {"a": 1_000, "b": 500, "c": 40}
    assert [p["id"] for p in data["projects"]] == ["b", "c", "a"]


def test_projects_last_activity_follows_the_pair_grouping(client, db):
    _insert_project("old", created_at = 1, updated_at = 1)
    _insert_project("new", created_at = 1, updated_at = 1)
    _insert_threads(
        [
            {
                "id": "pa",
                "pair_id": "pair",
                "project_id": "old",
                "created_at": 5,
                "updated_at": 900,
            },
            {"id": "pb", "pair_id": "pair", "project_id": "new", "created_at": 5, "updated_at": 50},
        ]
    )
    by_id = {
        p["id"]: p["lastActivityAt"] for p in client.get("/api/chat/projects").json()["projects"]
    }
    rows = client.post("/api/chat/sidebar/rows", json = {"limit": 5}).json()["rows"]
    assert rows[0]["projectId"] == "old"
    assert by_id == {"old": 900, "new": 1}


def test_thread_rows_lookup(client):
    _insert_threads(
        [
            {"id": "pa", "pair_id": "pair", "created_at": 1},
            {"id": "pb", "pair_id": "pair", "created_at": 2},
            {"id": "s", "created_at": 3, "archived": 1},
        ]
    )
    response = client.get(
        "/api/chat/sidebar/thread-rows?thread_ids=pa&thread_ids=pb&thread_ids=s&thread_ids=gone"
    )
    assert response.json() == {"rowIdByThreadId": {"pa": "pair", "pb": "pair", "s": "s"}}
    too_many = "&".join(f"thread_ids=t{i}" for i in range(501))
    assert client.get(f"/api/chat/sidebar/thread-rows?{too_many}").status_code == 400


def test_sidebar_handlers_stay_sync():
    """Sync handlers run in the threadpool; the async-handler inventory test pins the rest."""
    assert not inspect.iscoroutinefunction(chat_history.list_sidebar_rows)
    assert not inspect.iscoroutinefunction(chat_history.sidebar_thread_rows)


def test_include_ids_pane_follows_the_archive_filter(client):
    # one pane archived, one not: each side finds the pair only through its own pane
    _insert_threads(
        [
            {"id": "live", "pair_id": "mixed", "title": "L", "created_at": 1, "updated_at": 2},
            {
                "id": "gone",
                "pair_id": "mixed",
                "title": "G",
                "created_at": 1,
                "updated_at": 3,
                "archived": 1,
            },
        ]
    )

    def ids(archived, include):
        body = {"limit": 20, "archived": archived, "includeIds": include}
        return [
            row["id"] for row in client.post("/api/chat/sidebar/rows", json = body).json()["rows"]
        ]

    assert ids(False, ["gone"]) == []
    assert ids(True, ["live"]) == []
    assert ids(False, ["live"]) == ["mixed"]
    assert ids(True, ["gone"]) == ["mixed"]


def _sleep_rows(client, **body):
    response = client.post("/api/chat/sidebar/rows", json = {"limit": 20, **body})
    assert response.status_code == 200, response.text
    return response.json()


def _patch(client, thread_id, **patch):
    response = client.patch(f"/api/chat/threads/{thread_id}", json = patch)
    assert response.status_code == 200, response.text
    return response.json()


def test_sleeping_chat_leaves_the_list_until_its_time(client, monkeypatch):
    _insert_threads(_singles(3))
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    assert _patch(client, "t0001", sleepUntil = 200_000)["sleepUntil"] == 200_000

    awake = _sleep_rows(client)
    assert awake["sleep"] is True
    assert [row["id"] for row in awake["rows"]] == ["t0002", "t0000"]
    assert awake["total"] == 2
    asleep = _sleep_rows(client, sleeping = True)["rows"]
    assert [(row["id"], row["sleepUntil"]) for row in asleep] == [("t0001", 200_000)]

    monkeypatch.setattr(studio_db.time, "time", lambda: 200.0)
    woken = {row["id"]: row for row in _sleep_rows(client)["rows"]}
    assert woken["t0001"]["wokeAt"] == 200_000
    assert "sleepUntil" not in woken["t0001"] and "wokeAt" not in woken["t0000"]
    assert _sleep_rows(client, sleeping = True)["rows"] == []

    _patch(client, "t0001", sleepUntil = None)
    assert all("wokeAt" not in row for row in _sleep_rows(client)["rows"])


def test_event_sleep_holds_until_cleared(client):
    _insert_threads(_singles(2))
    assert _patch(client, "t0000", sleepEvent = "run")["sleepEvent"] == "run"
    assert [row["id"] for row in _sleep_rows(client)["rows"]] == ["t0001"]
    (row,) = _sleep_rows(client, sleeping = True)["rows"]
    assert row["sleepEvent"] == "run" and "sleepUntil" not in row
    _patch(client, "t0000", sleepEvent = None)
    assert len(_sleep_rows(client)["rows"]) == 2
    assert client.patch("/api/chat/threads/t0000", json = {"sleepEvent": "nope"}).status_code == 422


def test_sleep_hides_included_rows_and_whole_pairs(client, monkeypatch):
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    _insert_threads(
        [
            {"id": "a", "pair_id": "pair", "created_at": 1, "updated_at": 2},
            {"id": "b", "pair_id": "pair", "created_at": 1, "updated_at": 3},
            {"id": "solo", "created_at": 1, "updated_at": 1},
        ]
    )
    _patch(client, "a", sleepUntil = 900_000)
    assert [row["id"] for row in _sleep_rows(client)["rows"]] == ["solo"]
    assert _sleep_rows(client, includeIds = ["pair", "b"])["rows"] == []
    assert [row["id"] for row in _sleep_rows(client, sleeping = True)["rows"]] == ["pair"]


def test_archiving_wakes_and_archived_lists_ignore_sleep(client, monkeypatch):
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    _insert_threads(_singles(1))
    _patch(client, "t0000", sleepUntil = 900_000, sleepEvent = "run")
    assert _patch(client, "t0000", archived = True)["sleepUntil"] is None
    assert [row["id"] for row in _sleep_rows(client, archived = True)["rows"]] == ["t0000"]
    assert [row["id"] for row in _sleep_rows(client, archived = True, sleeping = True)["rows"]] == [
        "t0000"
    ]
    thread = _patch(client, "t0000", archived = False)
    assert thread["sleepUntil"] is None and thread["sleepEvent"] is None
    assert [row["id"] for row in _sleep_rows(client)["rows"]] == ["t0000"]


def test_a_woken_chat_leads_the_list_from_any_depth(client, monkeypatch):
    _insert_threads(_singles(30))
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    _patch(client, "t0000", sleepUntil = 200_000)
    assert _sleep_rows(client, limit = 5)["rows"][0]["id"] == "t0029"

    monkeypatch.setattr(studio_db.time, "time", lambda: 300.0)
    first = _sleep_rows(client, limit = 5)["rows"][0]
    assert (first["id"], first["wokeAt"], first["updatedAt"]) == ("t0000", 200_000, 200_000)
    ids = [row["id"] for row in _page_all(client, {"limit": 7})]
    assert ids[0] == "t0000" and sorted(ids) == [f"t{i:04d}" for i in range(30)]

    _patch(client, "t0000", sleepUntil = None)
    assert _sleep_rows(client, limit = 5)["rows"][0]["id"] == "t0029"


def test_a_new_user_message_wakes_the_chat(client, monkeypatch):
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    _insert_threads(_singles(3))
    _patch(client, "t0000", sleepUntil = 900_000)
    _patch(client, "t0001", sleepEvent = "run")

    def message(thread_id, message_id, role):
        return {
            "id": message_id,
            "threadId": thread_id,
            "role": role,
            "content": [{"type": "text", "text": "hi"}],
            "createdAt": 50,
        }

    def sleeping():
        return sorted(row["id"] for row in _sleep_rows(client, sleeping = True)["rows"])

    studio_db.upsert_chat_message(message("t0000", "reply", "assistant"))
    assert sleeping() == ["t0000", "t0001"]

    studio_db.upsert_chat_message(message("t0000", "ask", "user"))
    assert sleeping() == ["t0001"]
    awake = {row["id"]: row for row in _sleep_rows(client)["rows"]}
    assert "wokeAt" not in awake["t0000"]

    _patch(client, "t0000", sleepUntil = 900_000)
    studio_db.upsert_chat_message(message("t0000", "ask", "user"))
    assert sleeping() == ["t0000", "t0001"]

    studio_db.sync_chat_messages("t0001", [message("t0001", "ask-2", "user")])
    assert sleeping() == ["t0000"]


def test_a_message_in_one_pane_wakes_the_whole_compare(client, monkeypatch):
    monkeypatch.setattr(studio_db.time, "time", lambda: 100.0)
    _insert_threads(
        [
            {"id": "a", "pair_id": "pair", "created_at": 1, "updated_at": 2},
            {"id": "b", "pair_id": "pair", "created_at": 1, "updated_at": 3},
            {"id": "solo", "created_at": 1, "updated_at": 1},
        ]
    )
    for thread_id in ("a", "b", "solo"):
        _patch(client, thread_id, sleepUntil = 900_000)
    studio_db.upsert_chat_message(
        {"id": "ask", "threadId": "a", "role": "user", "content": [], "createdAt": 50}
    )
    assert [row["id"] for row in _sleep_rows(client)["rows"]] == ["pair"]
    assert [row["id"] for row in _sleep_rows(client, sleeping = True)["rows"]] == ["solo"]


def _query_steps(**query) -> int:
    """SQLite's own count of the work of one listing, in thousands of steps."""
    steps = 0

    def count():
        nonlocal steps
        steps += 1

    real = studio_db.get_connection

    def counted():
        conn = real()
        conn.set_progress_handler(count, 1000)
        return conn

    studio_db.get_connection = counted
    try:
        studio_db.list_chat_sidebar_rows(now_ms = 10, **query)
    finally:
        studio_db.get_connection = real
    return steps


def test_a_short_list_does_not_read_the_whole_history(db):
    _insert_project("p", created_at = 1, updated_at = 1)
    _insert_threads(
        [
            {
                "id": f"t{i}",
                "pair_id": f"pair{i // 2}" if i < 100 else None,
                "project_id": "p" if i % 500 == 0 else None,
                "created_at": i,
            }
            for i in range(3000)
        ]
    )
    whole = _query_steps()
    for query in (
        {"include_ids": ["t5", "t900", "pair3"]},
        {"project_id": "p", "exclude_ids": ["t500"]},
        {"sleeping": True},
    ):
        assert _query_steps(**query) * 4 < whole, query


def test_a_short_list_keeps_its_compares_whole(db):
    for project in ("p", "q"):
        _insert_project(project, created_at = 1, updated_at = 1)
    _insert_threads(
        [
            {"id": "old", "pair_id": "ab", "project_id": "p", "created_at": 1, "title": "Old"},
            {"id": "new", "pair_id": "ab", "project_id": "q", "created_at": 2, "title": "New"},
            {"id": "left", "pair_id": "cd", "project_id": "p", "created_at": 3},
            {"id": "right", "pair_id": "cd", "created_at": 1},
        ]
    )

    def listed(**query):
        rows = studio_db.list_chat_sidebar_rows(now_ms = 10, **query)["rows"]
        return [(row["id"], row["title"], row["threadIds"], row["projectId"]) for row in rows]

    ab, cd = ("ab", "New", ["new", "old"], "q"), ("cd", "left", ["left", "right"], "p")
    # The newest pane names the row and its project, whichever pane was asked for.
    assert listed(include_ids = ["old"]) == [ab]
    assert listed(project_id = "p") == [cd]
    assert listed(project_id = "q") == [ab]
    assert listed(project_id = "p", include_ids = ["old", "right"]) == [cd]


def test_an_empty_id_lists_no_chat(db):
    _insert_threads([{"id": "solo", "pair_id": "", "created_at": 1}])
    assert studio_db.list_chat_sidebar_rows(now_ms = 10, include_ids = [""])["rows"] == []
