# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The watch stream pushes a revision frame once another writer moves the counters."""

import asyncio
import json
import os
import sys

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

from routes.chat_watch import chat_watch_frames
from storage import studio_db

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
    assert frame["revision"] == max(frame["threads"].values(), default = frame["revision"])
