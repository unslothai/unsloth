# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import random

import pytest

from core.inference import voice_log as vl


@pytest.fixture(autouse = True)
def _log_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VOICE_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(vl, "_DELETED", set())
    return tmp_path


def _judge(
    text,
    p,
    outcome = None,
    thread_id = "t1",
):
    row_id = vl.append("judge", {"text": text}, vl.judge_verdict(p), p, 12.0, thread_id = thread_id)
    if outcome:
        vl.set_outcome(row_id, outcome)
    return row_id


def test_append_writes_only_training_fields(tmp_path):
    row_id = vl.append(
        "judge", {"text": "what's the"}, "hold", 0.2, 9.5, thread_id = "abc", source = "api"
    )
    line = json.loads((tmp_path / "laya-log.jsonl").read_text().strip())
    assert line["id"] == row_id
    assert set(line) == {
        "id",
        "t",
        "model",
        "thread_id",
        "source",
        "account",
        "input",
        "verdict",
        "confidence",
        "latency_ms",
        "outcome",
    }
    assert line["source"] == "api" and line["outcome"] is None and line["thread_id"] == "abc"


def test_an_outcome_and_a_read_stay_with_the_rows_account():
    from utils.account_context import OWNER_ACCOUNT_ID

    mine = vl.append("judge", {"text": "hi"}, "hold", 0.2, 1.0, account = "alice")
    legacy = vl.append("judge", {"text": "yo"}, "hold", 0.2, 1.0)
    assert not vl.set_outcome(mine, "flushed", account = "bob")
    assert not vl.set_outcome("missing", "flushed", account = "alice")
    assert vl.set_outcome(mine, "flushed", account = "alice")
    assert vl.set_outcome(legacy, "flushed", account = OWNER_ACCOUNT_ID)
    assert [r["id"] for r in vl.read_rows("alice")] == [mine]
    assert [r["id"] for r in vl.read_rows(OWNER_ACCOUNT_ID)] == [legacy]
    assert vl.stats(account = "alice")["rows"] == 1
    assert len(vl.export_rows(only = "all", account = OWNER_ACCOUNT_ID)) == 1


def test_outcome_merges_on_read_and_latest_wins():
    row_id = _judge("tell me a joke", 0.9)
    vl.set_outcome(row_id, "sent")
    vl.set_outcome(row_id, "continued_quickly", {"gap_ms": 800})
    (row,) = vl.read_rows()
    assert row["outcome"] == "continued_quickly"
    assert row["outcome_detail"] == {"gap_ms": 800}
    assert vl.error_kind(row) == "finished_but_continued"


def test_agreement_rules():
    assert (
        vl.error_kind({"model": "judge", "verdict": "hold", "outcome": "flushed"})
        == "held_but_flushed"
    )
    assert vl.error_kind({"model": "judge", "verdict": "hold", "outcome": "continued"}) is None
    assert (
        vl.error_kind({"model": "interject", "verdict": "ignore", "outcome": "repeated"})
        == "ignored_but_repeated"
    )
    assert (
        vl.error_kind({"model": "interject", "verdict": "queue", "outcome": "reasked"})
        == "queued_but_reasked"
    )
    assert vl.error_kind({"model": "interject", "verdict": "restart", "outcome": "ok"}) is None
    assert vl.error_kind({"model": "filler", "verdict": "say", "outcome": "echoed"}) == "echoed"
    assert vl.error_kind({"model": "filler", "verdict": "say", "outcome": "too_late"}) == "too_late"
    assert vl.error_kind({"model": "filler", "verdict": "quiet", "outcome": "echoed"}) is None
    assert vl.error_kind({"model": "judge", "verdict": "hold", "outcome": None}) is None


def test_stats_counts_accuracy_errors_and_latency():
    _judge("one", 0.9, "sent")
    _judge("two", 0.9, "continued_quickly")
    _judge("three", 0.1, "flushed")
    _judge("four", 0.1, "continued")
    _judge("five", 0.5)  # no outcome yet: counted as a verdict, not in accuracy
    fid = vl.append("filler", {"text": "fix my code", "class": "fix"}, "say", 0.8, 3.0)
    vl.set_outcome(fid, "echoed")
    s = vl.stats()
    judge = s["models"]["judge"]
    assert judge["verdicts"] == 5 and judge["with_outcome"] == 4
    assert judge["accuracy"] == 0.5
    assert judge["errors"] == {"finished_but_continued": 1, "held_but_flushed": 1}
    assert judge["latency_p50_ms"] == 12.0 and judge["latency_p95_ms"] == 12.0
    assert s["models"]["filler"]["errors"] == {"echoed": 1, "too_late": 0}
    assert s["models"]["interject"]["accuracy"] is None
    assert s["rows"] == 6 and s["log_bytes"] > 0


def test_export_defaults_to_disagreements_in_training_shape():
    _judge("so what I wanted", 0.9, "continued_quickly")
    _judge("tell me a joke", 0.9, "sent")
    _judge("can you", 0.2, "flushed", thread_id = "t2")
    rows = vl.export_rows()
    assert [(r["text"], r["label"]) for r in rows] == [
        ("so what I wanted", "incomplete"),
        ("can you", "complete"),
    ]
    assert (
        rows[0]["model"] == "judge"
        and rows[0]["verdict"] == "finished"
        and rows[0]["outcome"] == "continued_quickly"
    )
    assert rows[0]["thread_id"] == "t1" and "t" in rows[0] and rows[0]["confidence"] == 0.9
    assert [r["text"] for r in vl.export_rows(thread_id = "t2")] == ["can you"]
    assert len(vl.export_rows(only = "all")) == 3
    assert vl.export_rows(model = "filler") == []


def test_export_mix_adds_one_agreeing_row_per_disagreement():
    _judge("a", 0.9, "continued_quickly")
    for text in ("b", "c", "d"):
        _judge(text, 0.9, "sent")
    rows = vl.export_rows(mix = True, rng = random.Random(1))
    assert len(rows) == 2
    assert sorted(r["label"] for r in rows) == ["complete", "incomplete"]


def test_export_since_and_interject_and_filler_labels():
    iid = vl.append(
        "interject", {"prompt": "write a poem", "utterance": "make it short"}, "ignore", 0.7, 5.0
    )
    vl.set_outcome(iid, "repeated")
    fid = vl.append("filler", {"text": "fix my code", "class": "fix"}, "say", 0.8, 3.0)
    vl.set_outcome(fid, "spoken")
    rows = vl.export_rows(only = "all")
    assert (
        rows[0]["text"] == "make it short"
        and rows[0]["label"] == "restart"
        and rows[0]["prompt"] == "write a poem"
    )
    assert rows[1]["label"] == "fix"
    assert vl.export_rows(only = "all", since = "2999-01-01") == []
    assert (
        "\n" in vl.to_jsonl(rows)
        and json.loads(vl.to_jsonl(rows).splitlines()[0])["model"] == "interject"
    )


def test_clear_and_thread_delete(tmp_path):
    a = _judge("a", 0.9, "sent", thread_id = "keep")
    _judge("b", 0.9, "sent", thread_id = "gone")
    assert vl.delete_thread_rows(["gone", None]) == 1
    rows = vl.read_rows()
    assert [r["id"] for r in rows] == [a] and rows[0]["outcome"] == "sent"
    assert len((tmp_path / "laya-outcomes.jsonl").read_text().splitlines()) == 1
    assert vl.delete_thread_rows(["nobody"]) == 0
    assert vl.clear() == 1
    assert vl.read_rows() == [] and not (tmp_path / "laya-log.jsonl").exists()
    assert vl.stats()["rows"] == 0


def test_a_chat_delete_drops_only_the_callers_rows():
    from utils.account_context import OWNER_ACCOUNT_ID

    alice = vl.append("judge", {"text": "alice"}, "sent", 0.9, 1.0, thread_id = "t1", account = "alice")
    bob = vl.append("judge", {"text": "bob"}, "sent", 0.9, 1.0, thread_id = "t1", account = "bob")
    legacy = vl.append("judge", {"text": "old"}, "sent", 0.9, 1.0, thread_id = "t1")
    assert vl.delete_thread_rows(["t1"], "bob") == 1
    assert {r["id"] for r in vl.read_rows()} == {alice, legacy}
    assert vl.delete_thread_rows(["t1"], OWNER_ACCOUNT_ID) == 1
    assert {r["id"] for r in vl.read_rows()} == {alice}


def test_a_decision_finishing_after_its_chat_was_deleted_is_not_logged():
    vl.delete_thread_rows(["chat-gone"], "alice")
    vl.append("judge", {"text": "secret"}, "sent", 0.9, 1.0, thread_id = "chat-gone", account = "alice")
    vl.append("judge", {"text": "bob's"}, "sent", 0.9, 1.0, thread_id = "chat-gone", account = "bob")
    assert [r["input"]["text"] for r in vl.read_rows()] == ["bob's"]


def test_an_outcome_for_a_deleted_chat_is_not_written():
    """An outcome that loses the race with its chat's delete leaves nothing behind."""
    row_id = _judge("secret words", 0.9, thread_id = "chat-1")
    vl.delete_thread_rows(["chat-1"])

    assert vl.set_outcome(row_id, "continued", {"text": "secret words"}) is False
    assert not vl.outcomes_path().exists() or "secret words" not in vl.outcomes_path().read_text()


def test_the_chat_delete_route_scopes_the_log_to_the_caller(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from auth.authentication import get_current_subject
    from routes import chat_history

    alice = vl.append("judge", {"text": "alice"}, "sent", 0.9, 1.0, thread_id = "t1", account = "alice")
    vl.append("judge", {"text": "bob"}, "sent", 0.9, 1.0, thread_id = "t1", account = "bob")
    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[get_current_subject] = lambda: "tester"
    monkeypatch.setattr(chat_history, "current_account_id", lambda: "bob")

    deleted = TestClient(app).request("DELETE", "/api/chat/threads", json = {"ids": ["t1"]})
    assert deleted.status_code == 200
    assert [r["id"] for r in vl.read_rows()] == [alice]


def test_loop_events_are_recorded_only_beside_the_debug_clips(tmp_path, monkeypatch):
    from core.inference import voice_log

    monkeypatch.delenv(voice_log.TRACE_DIR_ENV, raising = False)
    assert voice_log.trace_enabled() is False
    assert voice_log.append_trace("turn.end", {"p": 0.9}, 12.5) is False

    folder = tmp_path / "debug"
    monkeypatch.setenv(voice_log.TRACE_DIR_ENV, str(folder))
    assert voice_log.trace_enabled() is True
    assert voice_log.append_trace("turn.end", {"p": 0.9}, 12.5) is True
    assert voice_log.append_trace("stt", None, None) is True
    rows = [
        json.loads(line)
        for line in (folder / "voice-trace.jsonl").read_text(encoding = "utf-8").splitlines()
    ]
    assert [(r["event"], r["detail"], r["t"]) for r in rows] == [
        ("turn.end", {"p": 0.9}, 12.5),
        ("stt", {}, None),
    ]


def test_an_outcome_reported_after_the_last_export_is_in_the_next_one(monkeypatch):
    row_id = _judge("so I was thinking", 0.9)
    # The last export ran after the decision was logged but before its outcome came in.
    since = "2099-01-01T00:00:00.000+00:00"
    assert vl.export_rows(since = since) == []
    monkeypatch.setattr(vl.time, "time", lambda: 4102444800.0)  # 2100-01-01
    vl.set_outcome(row_id, "continued_quickly")
    assert [r["text"] for r in vl.export_rows(since = since)] == ["so I was thinking"]


def test_an_accounts_clear_keeps_other_accounts_rows():
    from utils.account_context import OWNER_ACCOUNT_ID

    alice = vl.append("judge", {"text": "my pin"}, "hold", 0.2, 1.0, account = "alice")
    vl.append("judge", {"text": "hello"}, "hold", 0.2, 1.0)
    vl.set_outcome(alice, "flushed")
    assert vl.clear(OWNER_ACCOUNT_ID) == 1
    assert [(r["id"], r["outcome"]) for r in vl.read_rows()] == [(alice, "flushed")]
    assert vl.clear("alice") == 1
    assert vl.read_rows() == [] and not vl.log_path().exists()
