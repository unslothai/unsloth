# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import hashlib
import json
import time
from pathlib import Path

import pytest

from routes.chat_generation_runs import (
    CreateChatGenerationRun,
    _contains_sensitive_json_key_text,
    _contains_sensitive_key,
    _event_cursor,
    _sanitize_request,
    _value_error_http_exception,
)
from storage import chat_generation_runs_db as runs_db
from storage import studio_db
from state.tool_policy import reset_tool_policy, set_tool_policy, set_tool_policy_default
from utils.paths import studio_db_path


@pytest.fixture(autouse = True)
def _clean_tool_policy():
    reset_tool_policy()
    yield
    reset_tool_policy()


def _seed_thread(
    thread_id = "thread-1",
    user_id = "user-1",
    text = "Hello",
    created_at = 1,
):
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "Chat",
            "modelType": "base",
            "modelId": "local",
            "createdAt": created_at,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": user_id,
            "threadId": thread_id,
            "role": "user",
            "content": [{"type": "text", "text": text}],
            "createdAt": created_at + 1,
        }
    )


@pytest.fixture
def chat_home():
    _seed_thread()


def _request(**overrides):
    request = {"model": "local", "messages": [{"role": "user", "content": "Hello"}], "stream": True}
    request.update(overrides)
    return request


def _model(**overrides):
    return CreateChatGenerationRun(
        runId = "run-1",
        threadId = "thread-1",
        userMessageId = "user-1",
        assistantMessageId = "assistant-1",
        requestPayload = _request(**overrides),
    )


def _tool_messages(arguments):
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": arguments},
                }
            ],
        }
    ]


def _assert_protected(message):
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.upsert_chat_message(message)


def _create(
    run_id = "run-1",
    owner = "alice",
    request = None,
):
    return runs_db.create_run(
        run_id = run_id,
        owner_subject = owner,
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1" if run_id == "run-1" else f"assistant-{run_id}",
        request_payload = request or _request(),
    )


def test_create_with_unpersisted_user_message_raises_exact_value_error(chat_home):
    # The route maps this exact message to a structured
    # `user_message_not_persisted` 400 so the UI can retry instead of
    # falling back to the legacy stream. Nothing is inserted on the way out.
    _seed_thread()
    with pytest.raises(ValueError) as exc_info:
        runs_db.create_run(
            run_id = "run-1",
            owner_subject = "alice",
            thread_id = "thread-1",
            user_message_id = "user-not-yet-saved",
            assistant_message_id = "assistant-1",
            request_payload = _request(),
        )
    assert str(exc_info.value) == "userMessageId must identify a user message in the thread"
    assert runs_db.get_run("run-1", "alice") is None


def test_unpersisted_user_message_maps_to_structured_400():
    exc = _value_error_http_exception(ValueError(runs_db.USER_MESSAGE_NOT_PERSISTED_MESSAGE))
    assert exc.status_code == 400
    assert exc.detail == {
        "code": "user_message_not_persisted",
        "message": runs_db.USER_MESSAGE_NOT_PERSISTED_MESSAGE,
    }
    other = _value_error_http_exception(ValueError("some other rejection"))
    assert other.status_code == 400
    assert other.detail == "some other rejection"


def test_wrong_thread_or_role_is_a_plain_400_not_retryable(chat_home):
    # Only a missing row is the retryable autosave race; a message that
    # exists but belongs elsewhere (or isn't a user message) is a client
    # bug, so the route must not tag it as `user_message_not_persisted`.
    _seed_thread(user_id = "user-1")
    _seed_thread(thread_id = "other-thread", user_id = "other-user", created_at = 2)
    studio_db.upsert_chat_message(
        {
            "id": "assistant-ish",
            "threadId": "thread-1",
            "role": "assistant",
            "content": [{"type": "text", "text": "not a user message"}],
            "createdAt": 3,
        }
    )
    expected = {
        "other-user": "userMessageId does not belong to this thread",
        "assistant-ish": "userMessageId does not identify a user message",
    }
    for user_id, message in expected.items():
        with pytest.raises(ValueError) as exc_info:
            runs_db.create_run(
                run_id = f"run-{user_id}",
                owner_subject = "alice",
                thread_id = "thread-1",
                user_message_id = user_id,
                assistant_message_id = f"assistant-{user_id}",
                request_payload = _request(),
            )
        assert str(exc_info.value) == message
        assert str(exc_info.value) != runs_db.USER_MESSAGE_NOT_PERSISTED_MESSAGE
        exc = _value_error_http_exception(exc_info.value)
        assert exc.status_code == 400
        assert isinstance(exc.detail, str)


def test_create_is_owner_scoped_idempotent_and_binds_placeholder(chat_home):
    run, created = _create()
    replay, replay_created = _create()
    assert created is True and replay_created is False
    assert replay == run
    assert runs_db.get_run("run-1", "bob") is None
    assert [run["id"] for run in runs_db.list_active("thread-1")] == ["run-1"]
    message = studio_db.get_chat_message("thread-1", "assistant-1")
    assert message["metadata"] == {
        "generationRunId": "run-1",
        "generationSeq": 0,
        "generationStatus": "queued",
        "serverManaged": True,
    }
    _assert_protected({**message, "content": [{"type": "text", "text": "stale overwrite"}]})

    synced = studio_db.sync_chat_messages("thread-1", [], prune_missing = True)
    assert {message["id"] for message in synced} == {"user-1", "assistant-1"}
    assert runs_db.get_run("run-1", "alice") is not None
    explicitly_pruned = studio_db.sync_chat_messages(
        "thread-1",
        [],
        prune_missing = True,
        deleted_message_ids = {"assistant-1"},
    )
    assert {message["id"] for message in explicitly_pruned} == {"user-1", "assistant-1"}
    assert runs_db.get_run("run-1", "alice") is not None
    with pytest.raises(runs_db.ChatGenerationConflictError):
        _create(owner = "bob")
    with pytest.raises(runs_db.ChatGenerationConflictError):
        _create(request = _request(max_tokens = 9))


@pytest.mark.parametrize("admit_before_route", [True, False])
def test_fork_refuses_durable_run_before_supervisor_registration(
    chat_home, monkeypatch, admit_before_route
):
    from fastapi import HTTPException
    from routes import chat_history
    from state import active_generations

    assert "thread-1" not in active_generations.active_thread_ids()
    if admit_before_route:
        _create()
    else:
        original_fork = chat_history.fork_chat_thread

        def admit_then_fork(**kwargs):
            _create()
            return original_fork(**kwargs)

        monkeypatch.setattr(chat_history, "fork_chat_thread", admit_then_fork)

    with pytest.raises(HTTPException) as exc:
        chat_history.fork_thread(
            "thread-1",
            chat_history.ChatForkRequest(newThreadId = "fork-1", createdAt = 10),
            current_subject = "alice",
        )
    assert exc.value.status_code == 409
    assert "still generating" in exc.value.detail
    assert studio_db.get_chat_thread("fork-1") is None


def test_fork_resolves_tip_after_concurrent_generation_completes(chat_home, monkeypatch):
    from routes import chat_history

    original_fork = chat_history.fork_chat_thread

    def complete_then_fork(**kwargs):
        _create()
        token = runs_db.get_worker_token("run-1")
        assert runs_db.mark_running("run-1", token)
        message = studio_db.get_chat_message("thread-1", "assistant-1")
        message["content"] = [{"type": "text", "text": "Finished reply"}]
        message["metadata"].update({"generationSeq": 1, "generationStatus": "running"})
        studio_db.upsert_chat_message(message)
        runs_db.finish_run("run-1", worker_token = token, status = "completed")
        return original_fork(**kwargs)

    monkeypatch.setattr(chat_history, "fork_chat_thread", complete_then_fork)
    response = chat_history.fork_thread(
        "thread-1",
        chat_history.ChatForkRequest(newThreadId = "fork-1", createdAt = 10),
        current_subject = "alice",
    )
    assert response.thread.forkedFromMessageId == "assistant-1"
    assert response.messages[-1].content == [{"type": "text", "text": "Finished reply"}]


def test_shared_thread_rejects_a_second_subjects_active_generation(chat_home):
    _create()
    with pytest.raises(runs_db.ChatGenerationConflictError, match = "active generation"):
        _create("run-2", owner = "bob")
    assert [run["id"] for run in runs_db.list_active("thread-1")] == ["run-1"]
    assert studio_db.get_chat_message("thread-1", "assistant-run-2") is None


def test_explicit_prune_deletes_terminal_generation_messages(chat_home):
    user = studio_db.get_chat_message("thread-1", "user-1")
    user["attachments"] = [{"id": "file-1", "name": "notes.txt"}]
    studio_db.upsert_chat_message(user)
    _create()
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.delete_chat_attachment("user-1", "file-1")
    stale_assistant = studio_db.get_chat_message("thread-1", "assistant-1")
    active = studio_db.sync_chat_messages("thread-1", [], prune_missing = True)
    assert {message["id"] for message in active} == {"user-1", "assistant-1"}

    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    runs_db.finish_run("run-1", worker_token = token, status = "completed")
    assert studio_db.delete_chat_attachment("user-1", "file-1") is True
    user = studio_db.get_chat_message("thread-1", "user-1")
    assert user.get("attachments") == []

    retained = studio_db.sync_chat_messages("thread-1", [user], prune_missing = True)
    assert {message["id"] for message in retained} == {"user-1", "assistant-1"}
    assert runs_db.get_run("run-1", "alice") is not None

    deleted = studio_db.sync_chat_messages(
        "thread-1",
        [user],
        prune_missing = True,
        deleted_message_ids = {"assistant-1"},
    )
    assert [message["id"] for message in deleted] == ["user-1"]
    assert studio_db.get_chat_message("thread-1", "assistant-1") is None
    assert runs_db.get_run("run-1", "alice") is None

    stale_sync = studio_db.sync_chat_messages(
        "thread-1", [user, stale_assistant], prune_missing = True
    )
    assert [message["id"] for message in stale_sync] == ["user-1"]
    assert studio_db.get_chat_message("thread-1", "assistant-1") is None
    _assert_protected(stale_assistant)


def test_terminal_run_does_not_unprotect_a_message_shared_with_an_active_run(chat_home):
    user = studio_db.get_chat_message("thread-1", "user-1")
    user["attachments"] = [{"id": "file-1", "name": "notes.txt"}]
    studio_db.upsert_chat_message(user)
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    runs_db.finish_run("run-1", worker_token = token, status = "completed")
    _create("run-2")

    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.delete_chat_attachment("user-1", "file-1")
    studio_db.sync_chat_messages(
        "thread-1",
        [],
        prune_missing = True,
        deleted_message_ids = {"user-1"},
    )

    assert studio_db.get_chat_message("thread-1", "user-1") is not None
    assert runs_db.get_run("run-2") is not None


def test_generation_message_writes_are_run_bound_and_monotonic(chat_home):
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    runs_db.append_events("run-1", token, [("chunk", {"text": "A"})])
    message = studio_db.get_chat_message("thread-1", "assistant-1")
    message["content"] = [{"type": "text", "text": "A"}]
    message["metadata"].update({"generationSeq": 3, "generationStatus": "running"})
    studio_db.upsert_chat_message(message)

    forged_terminal = {
        **message,
        "metadata": {
            **message["metadata"],
            "generationStatus": "completed",
            "generationSettled": True,
        },
    }
    _assert_protected(forged_terminal)
    for metadata in (
        {**message["metadata"], "generationSeq": 2},
        {**message["metadata"], "generationRunId": "other-run"},
    ):
        _assert_protected(
            {**message, "content": [{"type": "text", "text": "stale"}], "metadata": metadata}
        )
    runs_db.finish_run("run-1", worker_token = token, status = "completed", finish_reason = "length")
    stale = {
        **message,
        "content": [{"type": "text", "text": "downgraded"}],
        "metadata": {**message["metadata"], "generationStatus": "running"},
    }
    _assert_protected(stale)
    studio_db.sync_chat_messages("thread-1", [stale])
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["content"] == [{"type": "text", "text": "A"}]
    assert stored["metadata"]["generationStatus"] == "completed"
    stored["metadata"]["generationSettled"] = True
    _assert_protected(stored)
    stored["metadata"].update(
        {"generationSeq": 4, "generationSettled": True, "responseDetails": {"durationMs": 1}}
    )
    studio_db.upsert_chat_message(stored)
    stored["metadata"]["generationSettled"] = False
    _assert_protected(stored)
    authoritative = studio_db.get_chat_message("thread-1", "assistant-1")
    stale = {
        **authoritative,
        "metadata": {
            key: value
            for key, value in authoritative["metadata"].items()
            if key not in {"incomplete", "responseDetails"}
        },
    }
    _assert_protected(stale)
    studio_db.sync_chat_messages("thread-1", [stale])
    preserved = studio_db.get_chat_message("thread-1", "assistant-1")["metadata"]
    assert preserved["incomplete"] == {"reason": "length"}
    assert preserved["responseDetails"] == {"durationMs": 1}


def _settled_by_another_window():
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    assert runs_db.finish_run("run-1", worker_token = token, status = "completed", finish_reason = "stop")
    row = studio_db.get_chat_message("thread-1", "assistant-1")
    row["metadata"].update(
        {
            "generationSeq": runs_db.get_run("run-1", "alice")["lastEventSeq"],
            "generationStatus": "completed",
            "generationSettled": True,
            "timing": {"totalStreamTime": 1098, "totalChunks": 22},
            "responseDetails": {"modelId": "model", "durationMs": 1098},
        }
    )
    studio_db.upsert_chat_message(row)
    return studio_db.get_chat_message("thread-1", "assistant-1")


_SENDER_FINISH = {
    "modelStamp": {"modelId": "model", "label": "Model"},
    "reasoningDuration": 3,
    "timing": {"totalStreamTime": 1378, "totalChunks": 22, "tokensPerSecond": 18.9},
    "responseDetails": {"modelId": "model", "durationMs": 1378, "tools": {"search": False}},
}


def test_sending_window_adds_its_finish_details_to_a_reply_another_window_settled(chat_home):
    settled = _settled_by_another_window()
    sender = {**settled, "metadata": {**settled["metadata"], **_SENDER_FINISH}}
    for _ in range(2):
        saved = studio_db.upsert_chat_message(sender)
        assert saved["metadata"] == sender["metadata"]
        assert saved["content"] == settled["content"]

    # The other window has nothing to add, so it cannot take them back.
    _assert_protected(settled)
    assert studio_db.get_chat_message("thread-1", "assistant-1")["metadata"] == sender["metadata"]


@pytest.mark.parametrize(
    "change",
    [
        {"content": [{"type": "text", "text": "rewritten"}]},
        {"parentId": "other"},
        {"createdAt": 99},
        {"attachments": [{"id": "a"}]},
        {"generationRunId": "other-run"},
        {"generationSeq": 0},
        {"generationStatus": "failed"},
        {"generationSettled": False},
        {"incomplete": {"reason": "empty"}},
        {"serverManaged": False},
    ],
)
def test_finish_details_are_only_added_to_the_same_settled_reply(chat_home, change):
    settled = _settled_by_another_window()
    row_fields = {"content", "parentId", "createdAt", "attachments"}
    _assert_protected(
        {
            **settled,
            **{k: v for k, v in change.items() if k in row_fields},
            "metadata": {
                **settled["metadata"],
                **_SENDER_FINISH,
                **{k: v for k, v in change.items() if k not in row_fields},
            },
        }
    )
    assert studio_db.get_chat_message("thread-1", "assistant-1") == settled


def test_settled_generation_response_can_be_explicitly_edited(chat_home):
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    assert runs_db.finish_run("run-1", worker_token = token, status = "completed", finish_reason = "stop")
    run = runs_db.get_run("run-1", "alice")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    stored["metadata"].update(
        {
            "generationSeq": run["lastEventSeq"],
            "generationStatus": "completed",
            "generationSettled": True,
        }
    )
    studio_db.upsert_chat_message(stored)
    authoritative = studio_db.get_chat_message("thread-1", "assistant-1")
    edited = {key: value for key, value in authoritative.items() if key != "metadata"}
    edited["content"] = [{"type": "text", "text": "edited"}]

    _assert_protected(edited)
    saved = studio_db.upsert_chat_message(edited, allow_generation_edit = True)
    assert saved["content"] == [{"type": "text", "text": "edited"}]
    assert saved.get("metadata") is None
    assert runs_db.get_run("run-1", "alice") is None
    _assert_protected(authoritative)


def test_explicit_edit_keeps_display_metadata_but_not_the_run_claim(chat_home):
    """An explicit edit keeps display metadata but drops the run claim so the edited turn detaches."""
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    streamed = studio_db.get_chat_message("thread-1", "assistant-1")
    streamed["metadata"].update(
        {
            "generationStatus": "running",
            "timing": {"tokensPerSecond": 42.5, "durationMs": 1200},
            "contextUsage": {"promptTokens": 900, "contextLength": 4096},
        }
    )
    studio_db.upsert_chat_message(streamed)
    assert runs_db.finish_run(
        "run-1", worker_token = token, status = "completed", finish_reason = "length"
    )
    run = runs_db.get_run("run-1", "alice")
    settled = studio_db.get_chat_message("thread-1", "assistant-1")
    settled["metadata"].update(
        {
            "generationSeq": run["lastEventSeq"],
            "generationStatus": "completed",
            "generationSettled": True,
        }
    )
    studio_db.upsert_chat_message(settled)
    authoritative = studio_db.get_chat_message("thread-1", "assistant-1")
    assert authoritative["metadata"]["incomplete"] == {"reason": "length"}

    edited = {**authoritative, "content": [{"type": "text", "text": "edited"}]}
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.upsert_chat_message(edited, allow_generation_edit = True)

    edited["metadata"] = {
        key: value
        for key, value in authoritative["metadata"].items()
        if key
        not in {
            "serverManaged",
            "generationRunId",
            "generationSeq",
            "generationStatus",
            "generationSettled",
        }
    }
    saved = studio_db.upsert_chat_message(edited, allow_generation_edit = True)
    assert saved["content"] == [{"type": "text", "text": "edited"}]
    assert saved["metadata"] == {
        "incomplete": {"reason": "length"},
        "timing": {"tokensPerSecond": 42.5, "durationMs": 1200},
        "contextUsage": {"promptTokens": 900, "contextLength": 4096},
    }
    assert runs_db.get_run("run-1", "alice") is None


@pytest.mark.parametrize(
    "finish_reason, tab_reason",
    [("stop", "empty"), ("length", "context_window")],
)
def test_finished_generation_whose_settle_was_refused_can_still_be_edited(
    chat_home, finish_reason, tab_reason
):
    """#13938: a finished run must detach on edit even if its settle was refused."""
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    assert runs_db.finish_run(
        "run-1", worker_token = token, status = "completed", finish_reason = finish_reason
    )
    run = runs_db.get_run("run-1", "alice")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    settle = json.loads(json.dumps(stored))
    settle["metadata"].update(
        {
            "generationSeq": run["lastEventSeq"],
            "generationStatus": "completed",
            "generationSettled": True,
            "incomplete": {"reason": tab_reason},
        }
    )
    studio_db.sync_chat_messages("thread-1", [settle])
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["metadata"].get("generationSettled") is not True, "the settle landed"

    edited = {key: value for key, value in stored.items() if key != "metadata"}
    edited["content"] = [{"type": "text", "text": "edited"}]
    edited["metadata"] = {"incomplete": {"reason": tab_reason}}
    saved = studio_db.upsert_chat_message(edited, allow_generation_edit = True)
    assert saved["content"] == [{"type": "text", "text": "edited"}]
    assert runs_db.get_run("run-1", "alice") is None
    _assert_protected(settle)


def test_running_generation_still_cannot_be_explicitly_edited(chat_home):
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    edited = {key: value for key, value in stored.items() if key != "metadata"}
    edited["content"] = [{"type": "text", "text": "edited"}]
    with pytest.raises(studio_db.ChatMessageProtectedError):
        studio_db.upsert_chat_message(edited, allow_generation_edit = True)
    assert runs_db.get_run("run-1", "alice")["status"] == "running"


def test_refreshed_generation_can_be_edited_when_tab_created_at_differs(chat_home):
    """#15004: create_run's assistant created_at differs from the tab's; edits must still detach."""
    _create()
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    assert runs_db.finish_run("run-1", worker_token = token, status = "completed", finish_reason = "stop")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["createdAt"] != 1
    edited = {key: value for key, value in stored.items() if key != "metadata"}
    edited["content"] = [{"type": "text", "text": "edited after refresh"}]
    edited["createdAt"] = 1
    edited["metadata"] = {"incomplete": {"reason": "stop"}}
    saved = studio_db.upsert_chat_message(edited, allow_generation_edit = True)
    assert saved["content"] == [{"type": "text", "text": "edited after refresh"}]
    assert runs_db.get_run("run-1", "alice") is None


def test_batched_events_have_gapless_cursor_and_terminal_flush(chat_home):
    run, _created = _create()
    worker_token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", worker_token) is True
    assert runs_db.append_events(
        "run-1", worker_token, [("chunk", {"i": 1}), ("chunk", {"i": 2})]
    ) == [3, 4]
    cancelling = runs_db.request_cancel("run-1", "alice")
    assert cancelling["status"] == "cancelling"
    terminal = runs_db.finish_run(
        "run-1",
        worker_token = worker_token,
        status = "completed",
        finish_reason = "stop",
        pending_events = [("chunk", {"i": 3})],
    )
    assert terminal["status"] == "cancelled"
    events = runs_db.list_events("run-1")
    assert [event["seq"] for event in events] == list(range(1, 8))
    assert [event["payload"].get("i") for event in events if event["type"] == "chunk"] == [1, 2, 3]
    assert runs_db.list_events("run-1", after = 4)[0]["seq"] == 5
    assert runs_db.request_cancel("run-1", "alice")["lastEventSeq"] == 7


def test_batched_events_preserve_receipt_timestamps(chat_home):
    _create()
    worker_token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", worker_token) is True
    runs_db.append_events(
        "run-1",
        worker_token,
        [("chunk", {"i": 1}, 1001), ("chunk", {"i": 2}, 1002)],
    )
    chunks = [event for event in runs_db.list_events("run-1") if event["type"] == "chunk"]
    assert [event["createdAt"] for event in chunks] == [1001, 1002]


def test_stream_batches_do_not_rewrite_studio_db_while_the_keeper_holds_the_wal(chat_home):
    """#9934: each event batch closed the last connection, checkpointing studio.db."""
    _create()
    worker_token = runs_db.get_worker_token("run-1")
    db_path = Path(str(studio_db_path()))
    wal_path = Path(f"{db_path}-wal")

    assert studio_db.open_wal_keeper() is True
    try:
        before = hashlib.sha256(db_path.read_bytes()).hexdigest()
        for index in range(5):
            runs_db.append_events("run-1", worker_token, [("chunk", {"text": str(index)})])
            assert wal_path.is_file()
        assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    finally:
        studio_db.close_wal_keeper()
    assert not wal_path.exists()
    assert len(runs_db.list_events("run-1")) >= 5


def test_cancel_before_registration_and_startup_orphan_reconciliation(chat_home):
    queued, _created = _create("queued")
    cancelled = runs_db.request_cancel("queued", "alice")
    assert cancelled["status"] == "cancelled"
    assert runs_db.mark_running("queued", runs_db.get_worker_token("queued")) is False
    orphan, _created = _create("orphan", request = _request(seed = 2))
    assert runs_db.mark_running("orphan", runs_db.get_worker_token("orphan")) is True
    assert runs_db.reconcile_orphaned_runs() == 1
    orphan = runs_db.get_run("orphan", "alice")
    assert (orphan["status"], orphan["finishReason"]) == ("failed", "interrupted")
    assert runs_db.list_events("orphan")[-1]["payload"]["interrupted"] is True


def test_a_stop_in_flight_survives_a_restart_as_a_cancellation(chat_home):
    """A stop in flight across a restart settles as cancelled, not as a backend failure."""
    _create()
    runs_db.mark_running("run-1", runs_db.get_worker_token("run-1"))
    assert runs_db.request_cancel("run-1", "alice")["status"] == "cancelling"

    assert runs_db.reconcile_orphaned_runs() == 1

    run = runs_db.get_run("run-1", "alice")
    assert (run["status"], run["finishReason"]) == ("cancelled", "cancelled")
    assert run["error"] is None
    assert runs_db.list_events("run-1")[-1]["type"] == "run.cancelled"


def test_an_uncancelled_run_still_reconciles_as_interrupted(chat_home):
    """The cancellation branch above must not swallow a genuine restart."""
    _create()
    runs_db.mark_running("run-1", runs_db.get_worker_token("run-1"))

    assert runs_db.reconcile_orphaned_runs() == 1

    run = runs_db.get_run("run-1", "alice")
    assert (run["status"], run["finishReason"]) == ("failed", "interrupted")
    assert run["error"] == "Unsloth restarted during generation"
    assert runs_db.list_events("run-1")[-1]["payload"]["interrupted"] is True


def test_deleted_run_id_is_tombstoned_against_stale_tabs(chat_home):
    _original, _created = _create()
    studio_db.delete_chat_threads(["thread-1"])
    _seed_thread("thread-2", "user-2", "Next", 3)
    with pytest.raises(runs_db.ChatGenerationConflictError, match = "already been used"):
        runs_db.create_run(
            run_id = "run-1",
            owner_subject = "alice",
            thread_id = "thread-2",
            user_message_id = "user-2",
            assistant_message_id = "assistant-2",
            request_payload = _request(seed = 2),
        )
    assert runs_db.get_run("run-1", "alice") is None


_SYNC_USER = {
    "id": "user-1",
    "threadId": "thread-1",
    "role": "user",
    "content": [{"type": "text", "text": "Hello"}],
    "createdAt": 2,
}


def _edited_generated_assistant():
    """Settle a generated reply, edit it, and return the stale pre-edit copy another tab holds."""
    studio_db.upsert_chat_message(
        {
            "id": "assistant-1",
            "threadId": "thread-1",
            "role": "assistant",
            "parentId": "user-1",
            "content": [],
            "createdAt": 3,
            "metadata": {},
        }
    )
    _create()
    token = runs_db.get_worker_token("run-1")
    runs_db.mark_running("run-1", token)
    runs_db.finish_run("run-1", worker_token = token, status = "completed", finish_reason = "stop")

    metadata = dict(studio_db.get_chat_message("thread-1", "assistant-1")["metadata"])
    metadata["generationSeq"] = int(runs_db.get_run("run-1", "alice")["lastEventSeq"])
    metadata["generationSettled"] = True
    settled = {
        "id": "assistant-1",
        "threadId": "thread-1",
        "role": "assistant",
        "parentId": "user-1",
        "content": [{"type": "text", "text": "generated answer"}],
        "createdAt": 3,
        "metadata": metadata,
    }
    studio_db.sync_chat_messages("thread-1", [_SYNC_USER, settled])
    assert (
        studio_db.get_chat_message("thread-1", "assistant-1")["metadata"]["generationSettled"]
        is True
    ), "the settle write did not land, so anything built on it would prove nothing"
    stale_tab_copy = json.loads(json.dumps(settled))

    studio_db.upsert_chat_message(
        {
            "id": "assistant-1",
            "threadId": "thread-1",
            "role": "assistant",
            "parentId": "user-1",
            "content": [{"type": "text", "text": "edited by hand"}],
            "createdAt": 3,
            "metadata": {},
        },
        allow_generation_edit = True,
    )
    assert runs_db.get_run("run-1", "alice") is None, "the edit did not detach the run"
    return stale_tab_copy


def test_a_stale_tab_sync_cannot_prune_an_edited_generated_assistant(chat_home):
    """A stale tab's sync must not prune an edited generated reply, whose run row the edit dropped."""
    stale_tab_copy = _edited_generated_assistant()

    studio_db.sync_chat_messages("thread-1", [_SYNC_USER, stale_tab_copy], prune_missing = True)

    survivor = studio_db.get_chat_message("thread-1", "assistant-1")
    assert survivor is not None, "the stale tab's sync deleted the user's edited message"
    assert survivor["content"] == [{"type": "text", "text": "edited by hand"}]


def test_an_explicit_delete_still_removes_a_detached_generated_assistant(chat_home):
    """The retention above is snapshot-pruning only; naming the id must still delete it."""
    stale_tab_copy = _edited_generated_assistant()

    studio_db.sync_chat_messages(
        "thread-1",
        [_SYNC_USER, stale_tab_copy],
        prune_missing = True,
        deleted_message_ids = ["assistant-1"],
    )
    assert studio_db.get_chat_message("thread-1", "assistant-1") is None


@pytest.mark.parametrize(
    "override,detail",
    [
        # No caller to check the saved-key gate against, so it stays on the live stream.
        ({"provider_id": "external"}, "legacy streaming path"),
        ({"rag_scope": {"access_token": "secret"}}, "Credentials"),
        ({"rag_scope": {"signing_key": "secret"}}, "Credentials"),
        ({"rag_scope": {"ssh_key": "secret"}}, "Credentials"),
        ({"rag_scope": {"encryption_key": "secret"}}, "Credentials"),
        ({"rag_scope": {"secret_key": "secret"}}, "Credentials"),
        ({"rag_scope": {"api_token": "secret"}}, "Credentials"),
        (
            {
                "messages": [
                    {"role": "user", "content": "Hello", "extra_content": {"api_key": "secret"}}
                ]
            },
            "Credentials",
        ),
        (
            {"messages": _tool_messages('{"api_key":"secret"}')},
            "Credentials",
        ),
    ],
)
def test_request_sanitization_rejects_nonlocal_or_sensitive_payloads(override, detail):
    with pytest.raises(Exception, match = detail):
        _sanitize_request(_model(**override))


def test_request_sanitization_pins_server_owned_fields():
    sanitized = _sanitize_request(_model(stream = False, cancel_id = "legacy", thread_id = "wrong"))
    assert sanitized["stream"] is True
    assert sanitized["cancel_id"] == "run-1"
    assert sanitized["thread_id"] == "thread-1"


def test_run_automatically_replays_with_the_no_sandbox_gate_armed():
    from models.inference import ChatCompletionRequest

    sanitized = _sanitize_request(_model(permission_mode = "off"))
    assert "confirm_tool_calls" not in sanitized
    replayed = ChatCompletionRequest.model_validate(sanitized)
    assert replayed.permission_mode == "off" and replayed.confirm_tool_calls is False
    assert replayed._off_confirm_opt_out is False


def test_an_explicit_off_opt_out_survives_the_replay():
    from models.inference import ChatCompletionRequest

    sanitized = _sanitize_request(_model(permission_mode = "off", confirm_tool_calls = False))
    replayed = ChatCompletionRequest.model_validate(sanitized)
    assert replayed._off_confirm_opt_out is True


def test_request_sanitization_treats_message_text_as_data():
    sanitized = _sanitize_request(
        _model(messages = [{"role": "user", "content": '{"api_key":"example"}'}])
    )
    assert sanitized["messages"][0]["content"] == '{"api_key":"example"}'


@pytest.mark.parametrize("key", ["key", "lookup_key", "monkey", "hockey", "keyboard"])
def test_request_sanitization_accepts_benign_tool_argument_keys(key):
    arguments = json.dumps({key: "value"})
    sanitized = _sanitize_request(_model(messages = _tool_messages(arguments)))
    assert sanitized["messages"][0]["tool_calls"][0]["function"]["arguments"] == arguments


@pytest.mark.parametrize(
    "key",
    ["api_key", "access_key", "private_key", "secret_key", "signing_key", "ssh_key"],
)
def test_request_sanitization_rejects_known_credential_keys(key):
    arguments = json.dumps({key: "secret"})
    with pytest.raises(Exception, match = "Credentials"):
        _sanitize_request(_model(messages = _tool_messages(arguments)))


@pytest.mark.parametrize("value", ['{"api_key":"secret"', '"{\\"api_key\\":\\"secret\\"}"'])
def test_request_sanitization_scans_json_string_envelopes(value):
    assert _contains_sensitive_key(value) is True


def test_request_sanitization_bounds_nested_envelopes():
    nested = {"value": None}
    for _ in range(100):
        nested = {"value": nested}
    assert _contains_sensitive_key(nested) is True
    assert _contains_sensitive_key("[" * 5000 + "0" + "]" * 5000) is True
    with pytest.raises(Exception, match = "Credentials"):
        _sanitize_request(
            _model(messages = [{"role": "user", "content": "hello", "extra_content": nested}])
        )


def _agent_messages(calls, argument):
    return [
        {"role": "user", "content": "hello"},
        *(message for _ in range(calls) for message in _tool_messages(argument)[-1:]),
    ]


def test_a_long_agent_chat_can_be_kept():
    code = json.dumps({"code": "print('a line of a script')\n" * 300})
    sanitized = _sanitize_request(_model(messages = _agent_messages(800, code)))
    assert len(sanitized["messages"]) == 801
    messages = _agent_messages(800, code)
    messages += _agent_messages(1, json.dumps({"api_key": "secret"}))
    with pytest.raises(Exception, match = "Credentials"):
        _sanitize_request(_model(messages = messages))
    with pytest.raises(Exception, match = "Credentials"):
        _sanitize_request(_model(messages = _agent_messages(1200, code)))


def test_a_cut_off_script_is_searched_once():
    line = 'd = {"name": "x", "value": f("a")}\n'
    cut_off = json.dumps({"code": line * 10_000})[:-2]
    started = time.perf_counter()
    assert not _contains_sensitive_json_key_text(cut_off)
    assert time.perf_counter() - started < 5
    assert _contains_sensitive_json_key_text(cut_off + '", "api_key": "x')


@pytest.mark.parametrize("messages", [None, 1, [{"role": "user", "content": None}]])
def test_request_sanitization_returns_json_safe_validation_errors(messages):
    with pytest.raises(Exception) as exc_info:
        _sanitize_request(_model(messages = messages))
    assert exc_info.value.status_code == 422
    json.dumps(exc_info.value.detail)


@pytest.mark.parametrize(
    "overrides",
    [{"provider_id": ""}, {"provider_id": None, "encrypted_api_key": None}, {"tools": []}],
)
def test_request_sanitization_accepts_empty_optional_routing(overrides):
    assert _sanitize_request(_model(**overrides))["stream"] is True


# Tool turns are durable by default; UNSLOTH_STUDIO_DURABLE_TOOL_TURNS=0 restores refusal.


def test_request_sanitization_admits_a_tool_enabled_turn_by_default():
    assert _sanitize_request(_model(tools = [{"type": "function"}]))["stream"] is True
    assert _sanitize_request(_model(enable_tools = True))["stream"] is True


def test_request_sanitization_refuses_a_tool_enabled_turn_when_the_toggle_is_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DURABLE_TOOL_TURNS", "0")
    with pytest.raises(Exception, match = "Tool-enabled chat runs use the legacy streaming path"):
        _sanitize_request(_model(tools = [{"type": "function"}]))
    with pytest.raises(Exception, match = "Tool-enabled chat runs use the legacy streaming path"):
        _sanitize_request(_model(enable_tools = True))


def test_a_launcher_default_tool_policy_is_admitted_by_default_and_refused_under_the_toggle(
    monkeypatch,
):
    set_tool_policy_default(True)
    assert _sanitize_request(_model())["stream"] is True
    monkeypatch.setenv("UNSLOTH_STUDIO_DURABLE_TOOL_TURNS", "0")
    with pytest.raises(Exception, match = "Tool-enabled chat runs use the legacy streaming path"):
        _sanitize_request(_model())


def test_a_cli_tools_override_is_admitted_even_when_the_request_disables_tools(monkeypatch):
    set_tool_policy(True)
    assert _sanitize_request(_model(enable_tools = False))["stream"] is True
    monkeypatch.setenv("UNSLOTH_STUDIO_DURABLE_TOOL_TURNS", "0")
    with pytest.raises(Exception, match = "Tool-enabled chat runs use the legacy streaming path"):
        _sanitize_request(_model(enable_tools = False))


def test_a_checkpoint_recall_tool_loop_is_admitted_by_default_and_refused_under_the_toggle(
    monkeypatch,
):
    import routes.inference as inference_routes

    monkeypatch.setattr(
        inference_routes, "_checkpoint_recall_may_enable_tools", lambda request: True, raising = False
    )
    assert _sanitize_request(_model(enable_tools = False))["stream"] is True
    monkeypatch.setenv("UNSLOTH_STUDIO_DURABLE_TOOL_TURNS", "0")
    with pytest.raises(Exception, match = "Tool-enabled chat runs use the legacy streaming path"):
        _sanitize_request(_model(enable_tools = False))


def test_event_cursor_rejects_values_outside_sqlite_integer_range():
    with pytest.raises(Exception, match = "cursor is too large"):
        _event_cursor(10**30, None)
    with pytest.raises(Exception, match = "cursor is too large"):
        _event_cursor(None, str(10**30))
    with pytest.raises(Exception, match = "must be an integer"):
        _event_cursor(None, "²")
    with pytest.raises(Exception, match = "cursor is too large"):
        _event_cursor(None, "9" * 4301)


@pytest.mark.parametrize("field", ["image_base64", "audio_base64", "video_base64"])
def test_request_sanitization_rejects_inline_media(field):
    """Inline media is refused on the durable path, since request_json would persist the base64 blob."""
    with pytest.raises(Exception, match = "legacy streaming path"):
        _sanitize_request(_model(**{field: "iVBORw0KGgo="}))


class TestEmbeddedImagesStayOffTheDurablePath:
    """Nested inline images must be refused too, or every follow-up turn re-persists the blob."""

    _PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

    def _msg(self, parts):
        from models.inference import ChatMessage
        return ChatMessage(role = "user", content = parts)

    def test_an_inline_data_url_image_in_history_is_detected(self):
        from routes.inference import _messages_have_embedded_image
        messages = [
            self._msg(
                [
                    {"type": "text", "text": "what is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{self._PNG}"},
                    },
                ]
            ),
            self._msg([{"type": "text", "text": "and what colour was it?"}]),
        ]
        assert _messages_have_embedded_image(messages) is True

    def test_a_remote_image_url_is_not_treated_as_embedded(self):
        """A remote URL is short, so it must not force a turn off the durable path."""
        from routes.inference import _messages_have_embedded_image

        messages = [
            self._msg(
                [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                ]
            )
        ]
        assert _messages_have_embedded_image(messages) is False

    def test_a_plain_text_thread_is_not_treated_as_media(self):
        from routes.inference import _messages_have_embedded_image

        assert (
            _messages_have_embedded_image([self._msg([{"type": "text", "text": "hello"}])]) is False
        )
        from models.inference import ChatMessage

        assert _messages_have_embedded_image([ChatMessage(role = "user", content = "hello")]) is False


_INLINE_PNG_PART = {
    "type": "image_url",
    "image_url": {
        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAA"
        "DUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
    },
}


def _image_thread(*follow_up):
    return [
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, _INLINE_PNG_PART]},
        {"role": "assistant", "content": "A red square."},
        *follow_up,
    ]


def test_a_text_follow_up_to_an_inline_image_is_admitted_without_storing_the_blob():
    from core.inference.chat_generation_runs import detach_embedded_media

    messages = _image_thread(
        {"role": "user", "content": [{"type": "text", "text": "and what colour was it again?"}]}
    )
    sanitized = _sanitize_request(_model(messages = messages))
    images = detach_embedded_media(sanitized)
    url = _INLINE_PNG_PART["image_url"]["url"]
    assert url not in json.dumps(sanitized)
    assert list(images.values()) == [url]


def test_a_recording_on_an_earlier_turn_is_rehydrated_in_place():
    from core.inference.chat_generation_runs import _attach_embedded_media, detach_embedded_media
    from core.inference.context_window import (
        estimate_message_tokens_with_priced_images,
        messages_with_priced_images,
    )
    from models.inference import ChatCompletionRequest
    from routes.inference import (
        _normalise_chat_content_parts,
        _openai_llama_admission_media_tokens,
        _openai_messages_for_gguf_chat,
    )

    audio = "c2F2ZWQtcmVjb3JkaW5n"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Listen"},
                {"type": "input_audio", "input_audio": {"data": audio}, "studio_replay": True},
            ],
        },
        {"role": "assistant", "content": "I heard it."},
        {"role": "user", "content": "What was said?"},
    ]
    sanitized = _sanitize_request(_model(messages = messages))
    media = detach_embedded_media(sanitized)
    assert list(media.values()) == [audio]
    assert audio not in json.dumps(sanitized)

    _attach_embedded_media(sanitized, media)
    payload = ChatCompletionRequest.model_validate(sanitized)
    _normalise_chat_content_parts(payload)
    rendered, _ = _openai_messages_for_gguf_chat(payload, True)
    part = rendered[0]["content"][-1]
    assert part["input_audio"]["data"] == audio
    assert "studio_replay" not in part
    assert payload.audio_base64 is None
    assert rendered[-1]["content"] == messages[-1]["content"]
    tokens = part["studio_audio_tokens"]
    assert tokens > 0
    assert _openai_llama_admission_media_tokens(payload, fitted_messages = rendered) == tokens
    assert _openai_llama_admission_media_tokens(payload, fitted_messages = rendered[1:]) == 0
    priced = messages_with_priced_images(rendered, lambda _: 0)
    assert priced[0]["content"][-1] == {"type": "text", "text": " the" * tokens}
    assert estimate_message_tokens_with_priced_images(rendered[0], lambda _: 0) == (
        estimate_message_tokens_with_priced_images(
            {"role": "user", "content": rendered[0]["content"][:-1]}, lambda _: 0
        )
        + tokens
    )


@pytest.mark.parametrize(
    "clip",
    [
        "data:video/mp4;base64,AAAAIGZ0eXBpc29t",
        "DATA:video/mp4;base64,AAAAIGZ0eXBpc29t",
        "AAAAIGZ0eXBpc29t",
    ],
)
def test_a_clip_on_an_earlier_turn_is_admitted_without_storing_it(clip):
    from core.inference.chat_generation_runs import _attach_embedded_media, detach_embedded_media

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Watch this"},
                {"type": "video_url", "video_url": {"url": clip}},
            ],
        },
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "What color was it?"},
    ]
    sanitized = _sanitize_request(_model(messages = messages))
    media = detach_embedded_media(sanitized)
    assert list(media.values()) == [clip]
    assert clip not in json.dumps(sanitized)
    _attach_embedded_media(sanitized, media)
    assert sanitized["messages"][0]["content"][1]["video_url"] == {"url": clip}


def test_a_clip_on_the_latest_turn_stays_legacy():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}],
        },
    ]
    with pytest.raises(Exception, match = "legacy streaming path"):
        _sanitize_request(_model(messages = messages))


def test_durable_audio_replay_cannot_mark_a_new_recording_as_history():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": "YQ=="}, "studio_replay": True},
            ],
        },
    ]
    with pytest.raises(Exception, match = "one earlier user message"):
        _sanitize_request(_model(messages = messages))


def test_a_different_image_is_a_different_stored_request():
    from core.inference.chat_generation_runs import detach_embedded_media

    follow_up = {"role": "user", "content": "again"}
    first = _sanitize_request(_model(messages = _image_thread(follow_up)))
    other = _image_thread(follow_up)
    other[0]["content"][1] = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAAA"},
    }
    second = _sanitize_request(_model(messages = other))
    detach_embedded_media(first)
    detach_embedded_media(second)
    assert first != second


def test_an_image_on_the_latest_turn_stays_legacy():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": [{"type": "text", "text": "what is this?"}, _INLINE_PNG_PART]},
    ]
    with pytest.raises(Exception, match = "Media chat runs use the legacy streaming path"):
        _sanitize_request(_model(messages = messages))


def test_a_remote_image_url_does_not_force_a_turn_off_the_durable_path():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ],
        },
    ]
    assert _sanitize_request(_model(messages = messages))["stream"] is True


def test_an_ordinary_text_thread_is_still_admitted():
    messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert _sanitize_request(_model(messages = messages))["stream"] is True


def test_a_character_reply_keeps_its_speaker_through_a_cancel(chat_home):
    speaker = {
        "roleplay": {
            "kind": "reply",
            "speakerId": "mira",
            "speakerName": "Mira",
            "plan": ["mira", "bo"],
        }
    }
    runs_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = _request(),
        roleplay = speaker["roleplay"],
    )
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["metadata"]["roleplay"] == speaker["roleplay"]
    assert stored["metadata"]["generationRunId"] == "run-1"
    runs_db.request_cancel("run-1", "alice")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["metadata"]["roleplay"] == speaker["roleplay"]


def test_a_speaker_record_is_validated():
    fields = dict(
        runId = "run-1",
        threadId = "thread-1",
        userMessageId = "user-1",
        assistantMessageId = "assistant-1",
        requestPayload = _request(),
    )
    with pytest.raises(ValueError):
        CreateChatGenerationRun(
            **fields, assistantRoleplay = {"kind": "reply", "speakerId": "", "speakerName": "x"}
        )
    model = CreateChatGenerationRun(
        **fields, assistantRoleplay = {"kind": "reply", "speakerId": "mira", "speakerName": "Mira"}
    )
    assert model.assistantRoleplay.speakerId == "mira"


def _speaker_client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes.chat_generation_runs import router

    app = FastAPI()
    app.include_router(router, prefix = "/api/chat-generation-runs")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    return TestClient(app)


def _run_body(**overrides):
    body = {
        "runId": "run-1",
        "threadId": "thread-1",
        "userMessageId": "user-1",
        "assistantMessageId": "assistant-1",
        "requestPayload": _request(),
    }
    body.update(overrides)
    return body


def test_the_route_stores_the_speaker_on_the_reply(chat_home):
    speaker = {"kind": "reply", "speakerId": "mira", "speakerName": "Mira", "plan": ["mira", "bo"]}
    with _speaker_client() as client:
        response = client.post(
            "/api/chat-generation-runs", json = _run_body(assistantRoleplay = speaker)
        )
        assert response.status_code == 202, response.text
        stored = studio_db.get_chat_message("thread-1", "assistant-1")
        assert stored["metadata"]["roleplay"] == speaker
        assert stored["metadata"]["generationRunId"] == "run-1"
        # The same run id with another speaker is a different request, not a silent replay.
        other = {**speaker, "speakerId": "bo", "speakerName": "Bo"}
        retry = client.post("/api/chat-generation-runs", json = _run_body(assistantRoleplay = other))
        assert retry.status_code == 409
        same = client.post("/api/chat-generation-runs", json = _run_body(assistantRoleplay = speaker))
        assert same.status_code == 202 and same.json()["created"] is False


@pytest.mark.parametrize(
    "speaker",
    [
        {"kind": "reply", "speakerId": "mira", "extra": 1},
        {"kind": "reply", "speakerId": "mira", "plan": ["x"] * 17},
        {"kind": "reply", "speakerId": "m" * 65},
        {"kind": "opening", "speakerId": "mira"},
    ],
)
def test_the_route_refuses_a_malformed_speaker(chat_home, speaker):
    with _speaker_client() as client:
        response = client.post(
            "/api/chat-generation-runs", json = _run_body(assistantRoleplay = speaker)
        )
    assert response.status_code == 422


def test_the_route_stores_the_claude_parent_on_the_reply(chat_home):
    parent = "a" * 64
    with _speaker_client() as client:
        response = client.post(
            "/api/chat-generation-runs", json = _run_body(assistantClaudeParent = parent)
        )
    assert response.status_code == 202, response.text
    runs_db.request_cancel("run-1", "alice")
    stored = studio_db.get_chat_message("thread-1", "assistant-1")
    assert stored["metadata"]["claudeParent"] == parent


def test_a_run_without_a_speaker_hashes_as_before():
    args = dict(
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = _request(),
    )
    assert runs_db.canonical_request(**args) == runs_db.canonical_request(**args, roleplay = None)
    assert (
        runs_db.canonical_request(**args)[1]
        != runs_db.canonical_request(**args, roleplay = {"speakerId": "m"})[1]
    )


def test_a_plain_run_drops_a_speaker_left_on_its_reply(chat_home):
    studio_db.upsert_chat_message(
        {
            "id": "assistant-1",
            "threadId": "thread-1",
            "parentId": "user-1",
            "role": "assistant",
            "content": [],
            "metadata": {"roleplay": {"kind": "reply", "speakerId": "old"}, "keep": 1},
            "createdAt": 3,
        }
    )
    runs_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = _request(),
    )
    metadata = studio_db.get_chat_message("thread-1", "assistant-1")["metadata"]
    assert "roleplay" not in metadata and metadata["keep"] == 1


def test_a_speaker_cannot_overwrite_the_run_fields(chat_home):
    runs_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        request_payload = _request(),
        roleplay = {"speakerId": "m", "generationRunId": "forged"},
    )
    metadata = studio_db.get_chat_message("thread-1", "assistant-1")["metadata"]
    assert metadata["generationRunId"] == "run-1"


def test_research_handoff_is_bound_to_armed_generation():
    from fastapi import HTTPException

    request = _model(deep_research_armed = True)
    request.researchSettings = {"inferenceRequest": {"model": "local"}}
    assert _sanitize_request(request)["research_handoff"] == request.researchSettings
    request.researchSettings = {"inferenceRequest": {"api_key": "must not be saved"}}
    with pytest.raises(HTTPException, match = "Invalid research"):
        _sanitize_request(request)


@pytest.mark.parametrize("armed", [True, False])
def test_stop_after_completion_only_fences_a_pending_research_handoff(chat_home, armed):
    from storage import research_runs_db

    request = _request()
    if armed:
        request["research_handoff"] = {"inferenceRequest": {"model": "local"}}
    _create(request = request)
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    event = {
        "type": "tool_end",
        "tool_name": "deep_research",
        "result": "Deep Research has started",
    }
    runs_db.finish_run(
        "run-1",
        worker_token = token,
        status = "completed",
        pending_events = [("chunk", {"_toolEvent": event})] if armed else [],
    )
    stopped = runs_db.request_cancel("run-1", "alice")
    assert stopped["status"] == "completed"
    assert stopped["cancelRequested"] is armed
    if armed:
        with pytest.raises(research_runs_db.ResearchConflictError):
            research_runs_db.create_run(
                run_id = "late-follower",
                owner_subject = "alice",
                thread_id = "thread-1",
                user_message_id = "user-1",
                assistant_message_id = "assistant-1",
                recovered_generation_id = "run-1",
                config = {},
            )
        with pytest.raises(research_runs_db.ResearchConflictError):
            research_runs_db.create_run(
                run_id = "late-live",
                owner_subject = "alice",
                thread_id = "thread-1",
                user_message_id = "user-1",
                assistant_message_id = "assistant-1",
                config = {},
            )
        assert not research_runs_db.has_thread_claim("thread-1")


def test_research_handoff_accepts_json_prompt_text_but_still_checks_config():
    from fastapi import HTTPException

    request = _model(deep_research_armed = True)
    example = '{"token":"placeholder"}'
    request.researchSettings = {"instructions": example, "inferenceRequest": {"model": "local"}}
    assert _sanitize_request(request)["research_handoff"]["instructions"] == example
    for invalid in [{"instructions": {"token": "placeholder"}}, {"inferenceRequest": example}]:
        request.researchSettings = invalid
        with pytest.raises(HTTPException, match = "Invalid research"):
            _sanitize_request(request)


def test_research_handoff_keeps_json_pasted_in_the_user_message():
    from fastapi import HTTPException

    sample = json.dumps(
        {"token": "word", "description": "A word in the sample text.", "count": 127}
    )
    request = _model(
        deep_research_armed = True,
        messages = [{"role": "user", "content": "Explain the counts.\n" + sample}],
    )
    request.researchSettings = {"inlinePastes": [sample, "not in the message"]}
    assert _sanitize_request(request)["research_handoff"]["inlinePastes"] == [sample]
    request.researchSettings = {"inlinePastes": [{"token": "word"}]}
    with pytest.raises(HTTPException, match = "Invalid research"):
        _sanitize_request(request)


@pytest.mark.parametrize(("matching", "retried"), [(True, False), (False, False), (True, True)])
def test_stop_during_replay_cancels_only_the_matching_research_turn(chat_home, matching, retried):
    from types import SimpleNamespace
    from routes.chat_generation_runs import cancel_chat_generation_run
    from storage import research_runs_db

    _create(request = _request(research_handoff = {"inferenceRequest": {"model": "local"}}))
    token = runs_db.get_worker_token("run-1")
    assert runs_db.mark_running("run-1", token)
    event = {
        "type": "tool_end",
        "tool_name": "deep_research",
        "result": "Deep Research has started",
    }
    runs_db.finish_run(
        "run-1",
        worker_token = token,
        status = "completed",
        pending_events = [("chunk", {"_toolEvent": event})],
    )
    research_runs_db.create_run(
        run_id = "early-follower",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1" if matching else "other",
        recovered_generation_id = "run-1" if matching else None,
        config = {},
    )
    if retried:
        research_runs_db.request_cancel("early-follower", expected_attempt = 0)
        research_runs_db.claim_next("worker")
        research_runs_db.finish("early-follower", "worker", "cancelled")
        assert research_runs_db.retry("early-follower") == "planning"
    cancelled = []
    supervisor = SimpleNamespace(cancel = cancelled.append)
    request = SimpleNamespace(
        app = SimpleNamespace(state = SimpleNamespace(research_supervisor = supervisor))
    )
    cancel_chat_generation_run("run-1", request, "alice")
    should_cancel = matching and not retried
    assert research_runs_db.get_run("early-follower")["cancelRequested"] is should_cancel
    assert cancelled == (["early-follower"] if should_cancel else [])


@pytest.mark.parametrize("running", [True, False])
def test_stop_cancels_live_research_before_the_acknowledgement_finishes(chat_home, running):
    from types import SimpleNamespace
    from routes.chat_generation_runs import cancel_chat_generation_run
    from storage import research_runs_db

    _create(request = _request(research_handoff = {"inferenceRequest": {"model": "local"}}))
    if running:
        token = runs_db.get_worker_token("run-1")
        assert runs_db.mark_running("run-1", token)
        event = {
            "type": "tool_end",
            "tool_name": "deep_research",
            "result": "Deep Research has started",
        }
        runs_db.append_events("run-1", token, [("chunk", {"_toolEvent": event})])
    research_runs_db.create_run(
        run_id = "live",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = "assistant-1",
        config = {},
    )
    request = SimpleNamespace(app = SimpleNamespace(state = SimpleNamespace()))
    stopped = cancel_chat_generation_run("run-1", request, "alice")
    assert stopped["status"] == ("cancelling" if running else "cancelled")
    assert research_runs_db.get_run("live")["cancelRequested"] is True
