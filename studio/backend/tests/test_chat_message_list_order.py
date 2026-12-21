# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from storage import studio_db


def _reset(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())


def test_equal_timestamps_list_the_user_turn_before_the_assistant_reply(tmp_path, monkeypatch):
    _reset(tmp_path, monkeypatch)
    studio_db.upsert_chat_thread(
        {
            "id": "t",
            "title": "t",
            "modelType": "base",
            "modelId": "m",
            "pairId": None,
            "archived": False,
            "createdAt": 1,
        }
    )
    studio_db.sync_chat_messages(
        "t",
        [
            {
                "id": "z-user",
                "threadId": "t",
                "parentId": None,
                "role": "user",
                "content": [{"type": "text", "text": "hi"}],
                "createdAt": 100,
            },
            {
                "id": "a-asst",
                "threadId": "t",
                "parentId": "z-user",
                "role": "assistant",
                "content": [{"type": "text", "text": "yo"}],
                "createdAt": 100,
            },
        ],
    )

    assert [m["id"] for m in studio_db.list_chat_messages("t")] == ["z-user", "a-asst"]
    assert [m["id"] for m in studio_db.list_chat_messages_for_threads(["t"])] == [
        "z-user",
        "a-asst",
    ]
    _projects, _threads, exported = studio_db.build_chat_history_export()
    assert [m["id"] for m in exported] == ["z-user", "a-asst"]
