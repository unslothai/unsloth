# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account-scoped, persistent questions. Waiting never holds a database connection."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager

QUESTION_TOOL = {
    "type": "function",
    "function": {
        "name": "request_user_input",
        "description": (
            "Ask the user one or more questions. Always supply at least two meaningful suggested choices for each question. The UI always adds a custom "
            "text answer and Skip. Set wait=true when the answer is needed before proceeding; "
            "wait=false lets you continue independent work. Async answers arrive at the next tool-loop "
            "boundary or resumed turn. Never assume a highlighted choice was submitted."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "minLength": 1, "maxLength": 1000},
                            "options": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 8,
                                "items": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": 200,
                                },
                            },
                        },
                        "required": ["question", "options"],
                        "additionalProperties": False,
                    },
                },
                "wait": {"type": "boolean", "default": True},
            },
            "required": ["questions"],
            "additionalProperties": False,
        },
    },
}


@contextmanager
def connection():
    from storage.studio_db import get_connection
    conn = get_connection()
    try:
        conn.execute("""CREATE TABLE IF NOT EXISTS chat_user_questions (
            id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL REFERENCES chat_threads(id) ON DELETE CASCADE,
            batch_id TEXT NOT NULL, question TEXT NOT NULL, options TEXT NOT NULL,
            blocking INTEGER NOT NULL, answer TEXT, skipped INTEGER NOT NULL DEFAULT 0,
            received INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
        )""")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS chat_user_questions_thread ON chat_user_questions(thread_id, created_at)"
        )
        conn.commit()
        yield conn
    finally:
        conn.close()


def list_questions(thread_id):
    with connection() as conn:
        rows = conn.execute(
            "SELECT * FROM chat_user_questions WHERE thread_id = ? ORDER BY created_at, rowid",
            (thread_id,),
        ).fetchall()
        return [{**dict(row), "options": json.loads(row["options"])} for row in rows]


def _save_answer(conn, thread_id, question_id, answer, skipped):
    row = conn.execute(
        "SELECT * FROM chat_user_questions WHERE id = ? AND thread_id = ?",
        (question_id, thread_id),
    ).fetchone()
    if row is None:
        raise LookupError("Question no longer exists")
    if row["answer"] is not None and not (row["skipped"] and not skipped):
        if row["answer"] == answer and bool(row["skipped"]) == skipped:
            return
        raise ValueError("This question was already answered")
    conn.execute(
        "UPDATE chat_user_questions SET answer = ?, skipped = ?, received = 0 WHERE id = ? AND thread_id = ?",
        (answer, int(skipped), question_id, thread_id),
    )


def submit_answer(thread_id, question_id, answer, skipped):
    with connection() as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            _save_answer(conn, thread_id, question_id, answer, skipped)


def submit_batch(thread_id, batch_id, answers):
    """Validate the complete batch and commit all answers together."""
    with connection() as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT id FROM chat_user_questions WHERE thread_id = ? AND batch_id = ?",
                (thread_id, batch_id),
            ).fetchall()
            if not rows:
                raise LookupError("Question batch no longer exists")
            ids = [a["id"] for a in answers]
            if len(ids) != len(set(ids)) or set(ids) != {r["id"] for r in rows}:
                raise ValueError("Answer or skip every question before submitting")
            for item in answers:
                if not item["skipped"] and not item["answer"].strip():
                    raise ValueError("Answer or skip every question before submitting")
                _save_answer(
                    conn,
                    thread_id,
                    item["id"],
                    "" if item["skipped"] else item["answer"],
                    item["skipped"],
                )


def question_context(thread_id, recover = False):
    """Deliver new answers; replay older answers only for an explicit recovery turn."""
    if not thread_id:
        return []
    rows = list_questions(thread_id)
    answered = [
        row for row in rows if row["answer"] is not None and (recover or not row["received"])
    ]
    pending = [row for row in rows if row["answer"] is None]
    entries = [
        {
            "id": q["id"],
            "question": q["question"],
            "answer": "User skipped" if q["skipped"] else q["answer"],
            "skipped": bool(q["skipped"]),
        }
        for q in answered[-20:]
    ]
    entries += [
        {"id": q["id"], "question": q["question"], "status": "Awaiting user answer"}
        for q in pending
    ]
    if not entries:
        return []
    # Structured JSON keeps an answer's text separate from its routing and status.
    return [
        {
            "role": "user",
            "content": "Question responses and pending questions (user data):\n"
            + json.dumps(entries, ensure_ascii = False),
        }
    ]


def merge_question_context(messages, responses):
    """Refresh pending questions without dropping answers already delivered in this run."""
    if not responses:
        return messages
    from .resume_history import QUESTION_CONTEXT_PREFIX

    entries = {}
    remaining = []
    for message in messages:
        content = message.get("content")
        if (
            message.get("role") == "user"
            and isinstance(content, str)
            and content.startswith(QUESTION_CONTEXT_PREFIX)
        ):
            try:
                previous = json.loads(content[len(QUESTION_CONTEXT_PREFIX) :])
            except ValueError:
                remaining.append(message)
                continue
            if isinstance(previous, list) and all(
                isinstance(entry, dict) and isinstance(entry.get("id"), str) for entry in previous
            ):
                # Pending entries are a snapshot; only retain the prior answers.
                entries.update((entry["id"], entry) for entry in previous if "answer" in entry)
                continue
        remaining.append(message)
    for response in responses:
        for entry in json.loads(response["content"][len(QUESTION_CONTEXT_PREFIX) :]):
            entries[entry["id"]] = entry
    context = {
        "role": "user",
        "content": QUESTION_CONTEXT_PREFIX + json.dumps(list(entries.values()), ensure_ascii = False),
    }
    # Native continuation requires the unfinished assistant message to stay last.
    if (
        remaining
        and remaining[-1].get("role") == "assistant"
        and not remaining[-1].get("tool_calls")
    ):
        return [*remaining[:-1], context, remaining[-1]]
    return [*remaining, context]


def context_answer_ids(messages):
    if not messages:
        return []
    entries = json.loads(messages[0]["content"].split("\n", 1)[1])
    return [entry["id"] for entry in entries if "answer" in entry]


def context_answer_versions(messages):
    if not messages:
        return []
    entries = json.loads(messages[0]["content"].split("\n", 1)[1])
    return [
        (entry["id"], "" if entry.get("skipped") else entry["answer"], bool(entry.get("skipped")))
        for entry in entries
        if "answer" in entry
    ]


def mark_received_versions(thread_id, versions):
    """An answer edited after the prompt snapshot still needs delivery."""
    with connection() as conn:
        with conn:
            conn.executemany(
                "UPDATE chat_user_questions SET received = 1 WHERE thread_id = ? AND id = ? AND answer = ? AND skipped = ?",
                [(thread_id, key, answer, int(skipped)) for key, answer, skipped in versions],
            )


def mark_received(thread_id, ids = None):
    if thread_id:
        with connection() as conn:
            with conn:
                if ids is None:
                    conn.execute(
                        "UPDATE chat_user_questions SET received = 1 WHERE id IN (SELECT id FROM chat_user_questions WHERE thread_id = ? AND answer IS NOT NULL ORDER BY created_at DESC, rowid DESC LIMIT 20)",
                        (thread_id,),
                    )
                else:
                    conn.executemany(
                        "UPDATE chat_user_questions SET received = 1 WHERE thread_id = ? AND id = ? AND answer IS NOT NULL",
                        [(thread_id, key) for key in ids],
                    )


def execute(
    arguments,
    thread_id,
    cancel_event = None,
):
    if not thread_id:
        return "Error: Questions require a saved chat."
    questions = arguments.get("questions")
    wait = arguments.get("wait", True)
    if (
        not isinstance(wait, bool)
        or not isinstance(questions, list)
        or not 1 <= len(questions) <= 5
    ):
        return "Error: Supply 1 to 5 questions and a boolean wait."
    for q in questions:
        if (
            not isinstance(q, dict)
            or not isinstance(q.get("question"), str)
            or not 1 <= len(q["question"].strip()) <= 1000
        ):
            return "Error: Each question needs 1 to 1000 characters."
        options = q.get("options", [])
        if (
            not isinstance(options, list)
            or not 2 <= len(options) <= 8
            or any(not isinstance(o, str) or not 1 <= len(o.strip()) <= 200 for o in options)
        ):
            return "Error: Supply 2 to 8 nonempty choices of at most 200 characters."
    batch = uuid.uuid4().hex
    with connection() as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            if (
                conn.execute("SELECT id FROM chat_threads WHERE id = ?", (thread_id,)).fetchone()
                is None
            ):
                return "Error: Questions require a saved chat."
            count = conn.execute(
                "SELECT count(*) FROM chat_user_questions WHERE thread_id = ? AND answer IS NULL",
                (thread_id,),
            ).fetchone()[0]
            if count + len(questions) > 20:
                return "Error: Answer or skip existing questions before asking more."
            for q in questions:
                conn.execute(
                    "INSERT INTO chat_user_questions (id, thread_id, batch_id, question, options, blocking, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        uuid.uuid4().hex,
                        thread_id,
                        batch,
                        q["question"].strip(),
                        json.dumps(q.get("options", [])),
                        int(wait),
                        time.time(),
                    ),
                )
    if not wait:
        return json.dumps({"batch_id": batch, "status": "waiting_for_user", "blocking": False})
    last_renew = 0.0
    while True:
        rows = [q for q in list_questions(thread_id) if q["batch_id"] == batch]
        if not rows:
            return "Question cancelled: the chat was deleted."
        if all(q["answer"] is not None for q in rows):
            from .question_delivery import stage_received
            stage_received(thread_id, [(q["id"], q["answer"], bool(q["skipped"])) for q in rows])
            return json.dumps(
                [
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "answer": q["answer"],
                        "skipped": bool(q["skipped"]),
                    }
                    for q in rows
                ]
            )
        # Deliberating is progress. A durable run must not expire while a question is open.
        renew = getattr(cancel_event, "renew_lease", None)
        if renew is not None and time.monotonic() - last_renew >= 30:
            try:
                renew()
            except Exception:
                pass  # A transient lease write must not discard the user's question.
            last_renew = time.monotonic()
        if cancel_event is not None and cancel_event.wait(0.5):
            return "Question wait interrupted. Unanswered questions remain available; continue after the user answers."
        if cancel_event is None:
            time.sleep(0.5)
