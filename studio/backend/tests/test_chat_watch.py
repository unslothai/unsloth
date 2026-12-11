# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The watch stream pushes a revision frame once another writer moves the counters."""

import asyncio
import json
import os
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from functools import partial

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from auth.authentication import get_current_subject
from routes import chat_history, chat_watch
from routes.chat_watch import chat_watch_frames
from storage import studio_db
from utils.account_context import (
    AccountContext,
    bind_account,
    current_account,
    reset_account,
    run_as,
)

THREAD_ID = "watch-thread"


def _seed_thread() -> None:
    studio_db.upsert_chat_thread(
        {
            "id": THREAD_ID,
            "title": "Watched chat",
            "modelType": "base",
            "modelId": "test-model",
            "pairId": None,
            "archived": False,
            "createdAt": 1_700_000_000_000,
        }
    )


def _seed_message(message_id: str, created_at: int) -> None:
    studio_db.upsert_chat_message(
        {
            "id": message_id,
            "threadId": THREAD_ID,
            "parentId": None,
            "role": "user",
            "content": [{"type": "text", "text": "hello"}],
            "createdAt": created_at,
        }
    )


def _payload(frame: str) -> dict:
    assert frame.startswith("data: "), f"not an SSE data frame: {frame!r}"
    assert frame.endswith("\n\n"), f"frame is not blank-line terminated: {frame!r}"
    return json.loads(frame[len("data: ") :])


def _app(
    *,
    authenticated = True,
    account = None,
    keepalive_ms = None,
) -> FastAPI:
    app = FastAPI()
    app.include_router(chat_watch.router, prefix = "/api/chat")
    # Also the revision route, so the 400 bodies can be compared directly.
    app.include_router(chat_history.router, prefix = "/api/chat")
    if authenticated:
        if account is None:
            app.dependency_overrides[get_current_subject] = lambda: "test-user"
        else:

            async def bind_request_account():
                bind_account(account)
                return account.username

            app.dependency_overrides[get_current_subject] = bind_request_account
    if keepalive_ms is not None:
        app.dependency_overrides[chat_watch.get_keepalive_ms] = lambda: keepalive_ms
    return app


def _client(
    *,
    authenticated = True,
    account = None,
    keepalive_ms = None,
) -> TestClient:
    return TestClient(
        _app(
            authenticated = authenticated,
            account = account,
            keepalive_ms = keepalive_ms,
        )
    )


async def _assert_quiet(frames, timeout = 0.2) -> None:
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(frames), timeout = timeout)


def test_watch_is_post_only(monkeypatch):
    seen = {}

    async def finite(
        thread_ids,
        after,
        *,
        read_revisions = None,
        keepalive_ms = 15_000,
    ):
        seen.update(thread_ids = thread_ids, after = after, keepalive_ms = keepalive_ms)
        yield 'data: {"revision":1,"threads":{"watch-thread":1}}\n\n'

    monkeypatch.setattr(chat_watch, "chat_watch_frames", finite)
    client = _client(keepalive_ms = 5)

    assert client.get("/api/chat/watch?threadId=a").status_code == 405

    # The query value is ignored: only the server-side dependency sets the interval.
    response = client.post("/api/chat/watch?threadId=a&after=3&keepalive_ms=1")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert _payload(response.text) == {"revision": 1, "threads": {"watch-thread": 1}}
    assert seen == {"thread_ids": ["a"], "after": 3, "keepalive_ms": 5}


def test_watch_keepalive_is_not_a_query_parameter():
    operation = _client().get("/openapi.json").json()["paths"]["/api/chat/watch"]["post"]

    assert "keepalive_ms" not in {param["name"] for param in operation.get("parameters", [])}


def test_watch_rejects_unauthenticated(monkeypatch):
    def started(*args, **kwargs):
        raise AssertionError("the generator must not start without a session")

    monkeypatch.setattr(chat_watch, "chat_watch_frames", started)

    response = _client(authenticated = False).post("/api/chat/watch?threadId=a")

    assert response.status_code == 401
    assert not response.text.startswith("data:")


def test_watch_rejects_more_than_50_thread_ids(monkeypatch):
    def started(*args, **kwargs):
        raise AssertionError("a stream started for more ids than the revision route accepts")

    monkeypatch.setattr(chat_watch, "chat_watch_frames", started)
    client = _client()
    query = "&".join(f"threadId=t{i}" for i in range(chat_history._REVISION_THREADS_MAX + 1))

    watch = client.post(f"/api/chat/watch?{query}")
    revision = client.get(f"/api/chat/revision?{query}")

    assert watch.status_code == revision.status_code == 400
    assert watch.json() == revision.json()
    assert watch.json()["detail"] == (
        f"At most {chat_history._REVISION_THREADS_MAX} thread ids per request"
    )


def test_watch_pins_the_request_account_for_a_managed_install(monkeypatch):
    alice = AccountContext("account-alice", "alice", "user")
    monkeypatch.setattr(chat_watch.policy, "installation_has_managed_accounts", lambda: True)
    real_run_as = chat_watch.run_as
    pinned = []

    def spy_run_as(account, target, /, *args, **kwargs):
        pinned.append((account, target))
        return real_run_as(account, target, *args, **kwargs)

    monkeypatch.setattr(chat_watch, "run_as", spy_run_as)
    read_accounts = []

    def read_revisions(thread_ids):
        read_accounts.append(current_account())
        return (7, {THREAD_ID: 7})

    monkeypatch.setattr(chat_watch, "get_chat_history_revisions", read_revisions)

    async def finite(
        thread_ids,
        after,
        *,
        read_revisions,
        keepalive_ms = 15_000,
    ):
        assert read_revisions(thread_ids) == (7, {THREAD_ID: 7})
        yield 'data: {"revision":7,"threads":{}}\n\n'

    monkeypatch.setattr(chat_watch, "chat_watch_frames", finite)

    response = _client(account = alice).post("/api/chat/watch?threadId=a")

    assert response.status_code == 200
    # The read must be pinned to Alice, not left on the streaming task's own context.
    assert pinned == [(alice, read_revisions)]
    assert read_accounts == [alice]


def test_watch_frames_read_the_pinned_account_across_the_thread_hop():
    """Drive the real generator with the reader the route builds for a managed install.

    The route-level pinning test replaces the generator, so it never crosses the
    ``asyncio.to_thread`` hop or resolves a database path. Here Alice's pinned reader
    must resolve Alice's database inside the worker thread while Bob stays the
    ambient account for the whole stream.
    """
    alice = AccountContext("account-alice", "alice", "user")
    bob = AccountContext("account-bob", "bob", "user")

    token = bind_account(alice)
    try:
        _seed_thread()
        _seed_message("alice-1", 1_700_000_000_001)
        _seed_message("alice-2", 1_700_000_000_002)
        alice_snapshot = studio_db.get_chat_history_revisions([THREAD_ID])
    finally:
        reset_account(token)

    token = bind_account(bob)
    try:
        _seed_thread()
        _seed_message("bob-1", 1_700_000_000_001)
        bob_snapshot = studio_db.get_chat_history_revisions([THREAD_ID])
    finally:
        reset_account(token)

    # The two databases must actually disagree, or the frame below proves nothing.
    assert alice_snapshot != bob_snapshot

    # Exactly the reader the route builds for a managed install, pinned to Alice.
    read_revisions = partial(run_as, alice, studio_db.get_chat_history_revisions)

    async def first_frame():
        token = bind_account(bob)
        try:
            frames = chat_watch_frames(
                [THREAD_ID],
                0,
                read_revisions = read_revisions,
                poll_ms = 1,
                keepalive_ms = 60_000,
            )
            try:
                return await anext(frames)
            finally:
                await frames.aclose()
        finally:
            reset_account(token)

    frame = asyncio.run(first_frame())
    assert _payload(frame) == {"revision": alice_snapshot[0], "threads": alice_snapshot[1]}


def test_watch_caps_concurrent_streams_and_frees_on_close(monkeypatch):
    async def held(
        thread_ids,
        after,
        *,
        read_revisions = None,
        keepalive_ms = 15_000,
    ):
        yield 'data: {"revision":1,"threads":{}}\n\n'
        await asyncio.Event().wait()

    monkeypatch.setattr(chat_watch, "chat_watch_frames", held)
    client = _client()
    streams = []
    try:
        for _ in range(chat_watch._MAX_WATCH_STREAMS):
            manager = client.stream("POST", "/api/chat/watch?threadId=a")
            response = manager.__enter__()
            assert response.status_code == 200
            # Keep the line iterator alive, or dropping it closes the response and frees the slot.
            lines = response.iter_lines()
            streams.append((manager, lines))
            assert next(lines).startswith("data: ")

        blocked = client.post("/api/chat/watch?threadId=a")
        assert blocked.status_code == 429
        assert blocked.json()["detail"] == (
            f"At most {chat_watch._MAX_WATCH_STREAMS} concurrent watch streams per server"
        )
        assert not blocked.text.startswith("data:")

        # A client that goes away returns its slot for the next watcher.
        manager, _lines = streams.pop()
        manager.__exit__(None, None, None)

        async def finite(
            thread_ids,
            after,
            *,
            read_revisions = None,
            keepalive_ms = 15_000,
        ):
            yield 'data: {"revision":1,"threads":{}}\n\n'

        monkeypatch.setattr(chat_watch, "chat_watch_frames", finite)
        freed = client.post("/api/chat/watch?threadId=a")
        assert freed.status_code == 200
        assert _payload(freed.text) == {"revision": 1, "threads": {}}
    finally:
        for manager, _lines in streams:
            manager.__exit__(None, None, None)


@pytest.mark.parametrize("keepalive_ms", [0, -5])
def test_watch_rejects_nonpositive_keepalive(keepalive_ms, monkeypatch):
    def started(*args, **kwargs):
        raise AssertionError("the generator must not start for an invalid keepalive")

    monkeypatch.setattr(chat_watch, "chat_watch_frames", started)
    # The interval is server-side now, so the invalid value arrives through the dependency.
    client = _client(keepalive_ms = keepalive_ms)

    response = client.post("/api/chat/watch?threadId=a")

    assert response.status_code == 422


def test_watch_route_streams_a_baseline_frame():
    # The real generator: a cursor ahead of the database snapshots once, then idles.
    _seed_thread()
    _seed_message("message-1", 1)
    revision, threads = studio_db.get_chat_history_revisions([THREAD_ID])

    frames = []
    with _client().stream(
        "POST", f"/api/chat/watch?threadId={THREAD_ID}&after={revision + 1}"
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                frames.append(json.loads(line[len("data: ") :]))
                break
    # Leaving the block closes the client, which closes the stream after one frame.

    assert frames == [{"revision": revision, "threads": threads}]


def test_watch_emits_a_frame_after_a_write():
    # conftest's autouse _isolate_studio_home gives each test its own studio.db.
    _seed_thread()
    _seed_message("message-1", 1)
    revision, threads = studio_db.get_chat_history_revisions([THREAD_ID])
    assert threads[THREAD_ID] == revision > 0

    reads = {"count": 0}

    def read_revisions(thread_ids):
        # The second poll performs the write, so the test needs no sleep and no race.
        reads["count"] += 1
        if reads["count"] == 2:
            _seed_message("message-2", 2)
        return studio_db.get_chat_history_revisions(thread_ids)

    async def first_frame():
        frames = chat_watch_frames(
            [THREAD_ID],
            revision,
            read_revisions = read_revisions,
            poll_ms = 1,
        )
        try:
            return await asyncio.wait_for(anext(frames), timeout = 5)
        finally:
            await frames.aclose()

    frame = _payload(asyncio.run(first_frame()))
    # An unchanged first poll must stay silent, or this frame would still carry `revision`.
    assert frame["threads"][THREAD_ID] > revision
    # The counter covers every thread, so it is never below a per-thread value.
    assert frame["revision"] >= max(frame["threads"].values(), default = frame["revision"])


def test_watch_emits_one_frame_per_change():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    reads = {"count": 0}

    def read_revisions(thread_ids):
        reads["count"] += 1
        if reads["count"] == 2:
            _seed_message("message-2", 2)
        return studio_db.get_chat_history_revisions(thread_ids)

    async def run():
        frames = chat_watch_frames([THREAD_ID], revision, read_revisions = read_revisions, poll_ms = 1)
        try:
            frame = _payload(await asyncio.wait_for(anext(frames), timeout = 5))
            await _assert_quiet(frames)
            return frame
        finally:
            await frames.aclose()

    frame = asyncio.run(run())
    assert frame["threads"][THREAD_ID] > revision


def test_watch_unchanged_start_emits_nothing():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    async def run():
        frames = chat_watch_frames([THREAD_ID], revision, poll_ms = 1)
        try:
            await _assert_quiet(frames)
        finally:
            await frames.aclose()

    # The default 15 s keepalive is well past the 0.2 s window, so silence means no frame.
    asyncio.run(run())


def test_watch_emits_a_baseline_when_after_is_ahead():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, threads = studio_db.get_chat_history_revisions([THREAD_ID])

    async def run():
        frames = chat_watch_frames([THREAD_ID], revision + 1_000, poll_ms = 1)
        try:
            frame = _payload(await asyncio.wait_for(anext(frames), timeout = 5))
            await _assert_quiet(frames)
            return frame
        finally:
            await frames.aclose()

    # A cursor from a reset or reinstalled database snapshots once instead of stalling.
    frame = asyncio.run(run())
    assert frame == {"revision": revision, "threads": threads}
    assert frame["revision"] >= max(frame["threads"].values(), default = frame["revision"])


def test_watch_baselines_existing_history_at_after_zero():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    async def run():
        frames = chat_watch_frames([THREAD_ID], 0, poll_ms = 1)
        try:
            return await asyncio.wait_for(anext(frames), timeout = 5)
        finally:
            await frames.aclose()

    frame = _payload(asyncio.run(run()))
    assert frame["threads"][THREAD_ID] == revision > 0
    assert frame["revision"] >= max(frame["threads"].values(), default = frame["revision"])


def test_watch_baseline_then_a_later_write_emits_again():
    # No quiet-window helper here: cancelling anext would close the generator.
    scripted = [
        (50, {THREAD_ID: 50}),
        (50, {THREAD_ID: 50}),
        (60, {THREAD_ID: 60}),
    ]
    reads = []

    def read_revisions(thread_ids):
        assert thread_ids == [THREAD_ID]
        reads.append(thread_ids)
        return scripted[len(reads) - 1]

    async def run():
        frames = chat_watch_frames([THREAD_ID], 100, read_revisions = read_revisions, poll_ms = 1)
        try:
            first = _payload(await asyncio.wait_for(anext(frames), timeout = 5))
            second = _payload(await asyncio.wait_for(anext(frames), timeout = 5))
            return first, second
        finally:
            await frames.aclose()

    first, second = asyncio.run(run())
    # The ahead cursor snapshots 50 once; the unchanged second read is silent; 60 is a change.
    assert first == {"revision": 50, "threads": {THREAD_ID: 50}}
    assert second == {"revision": 60, "threads": {THREAD_ID: 60}}
    assert len(reads) == 3


def test_two_watchers_both_see_one_write():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    written = {"done": False}

    def read_revisions(thread_ids):
        # One scripted write, performed by whichever watcher polls first.
        if not written["done"]:
            written["done"] = True
            _seed_message("message-2", 2)
        return studio_db.get_chat_history_revisions(thread_ids)

    async def run():
        watchers = [
            chat_watch_frames([THREAD_ID], revision, read_revisions = read_revisions, poll_ms = 1)
            for _ in range(2)
        ]
        try:
            frames = await asyncio.wait_for(
                asyncio.gather(*(anext(watcher) for watcher in watchers)), timeout = 5
            )
            return [_payload(frame) for frame in frames]
        finally:
            for watcher in watchers:
                await watcher.aclose()

    first, second = asyncio.run(run())
    updated, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    # A module-level cursor would let the first watcher consume the change for both.
    assert updated > revision
    for frame in (first, second):
        assert frame == {"revision": updated, "threads": {THREAD_ID: updated}}


def test_watch_keeps_alive_without_changes():
    _seed_thread()
    _seed_message("message-1", 1)
    revision, _ = studio_db.get_chat_history_revisions([THREAD_ID])

    async def run():
        frames = chat_watch_frames([THREAD_ID], revision, poll_ms = 1, keepalive_ms = 20)
        try:
            return await asyncio.wait_for(anext(frames), timeout = 5)
        finally:
            await frames.aclose()

    frame = asyncio.run(run())
    assert frame == ": keep-alive\n\n"
    assert not frame.startswith("data:")
