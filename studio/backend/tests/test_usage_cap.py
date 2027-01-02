# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llama_cpp_tool_loop as gguf  # noqa: E402
import test_studio_tool_loop as connected  # noqa: E402

from auth import storage as auth_storage
from auth.authentication import authenticated_via_api_key, get_current_subject
from core.inference import external_provider, usage_cap
from core.inference.orchestrator import InferenceOrchestrator
from core.inference.usage_cap import CLOUD, LOCAL, ModelCall, Plan, TokenLimitReached
from routes import usage_cap as route
from storage import studio_db
from utils.account_context import (
    OWNER,
    AccountContext,
    as_api_caller,
    bind_account,
    current_account,
    reset_account,
    run_as,
)

SIGNED_IN = AccountContext("owner", "unsloth", "owner", credential_gen = "g1")
ALICE = AccountContext("acct_alice", "alice", "user", credential_gen = "g1")
HELLO = {"messages": [{"role": "user", "content": "hello"}]}


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    monkeypatch.setattr(usage_cap, "_off_until", {})
    monkeypatch.setattr(usage_cap, "_limited", set())
    monkeypatch.setattr(usage_cap, "_extra_in_flight", Counter())
    reply = usage_cap._reply.set(None)
    yield
    usage_cap._reply.reset(reply)


@pytest.fixture
def clock(monkeypatch):
    now = SimpleNamespace(at = datetime(2026, 6, 10, 12, tzinfo = timezone.utc).timestamp())
    monkeypatch.setattr(usage_cap, "time", SimpleNamespace(time = lambda: now.at))
    return now


def in_turn(action, *args):
    return usage_cap._ledger.submit(run_as, current_account(), action, *args).result()


def settled():
    return in_turn(usage_cap.standing)


def limit(tokens = 1000, **changes):
    return change_plan({"active": True, "total_cap": tokens, **changes})


def change_plan(*args):
    return in_turn(usage_cap.change_plan, *args)


def set_password(*args):
    return in_turn(usage_cap.set_password, *args)


def allow_extra_reply(*args):
    return in_turn(usage_cap.allow_extra_reply, *args)


def use(
    input,
    output,
    source = LOCAL,
    payload = HELLO,
):
    with ModelCall(source, payload) as call:
        call.read({"usage": {"prompt_tokens": input, "completion_tokens": output}})


def used(scope = "all"):
    return next(meter.used for meter in settled().meters if meter.scope == scope)


def utc(*parts):
    return datetime(*parts, tzinfo = timezone.utc)


@pytest.mark.parametrize(
    "period, zone, now, start, end",
    [
        ("daily", "UTC", utc(2026, 6, 10, 12), utc(2026, 6, 10), utc(2026, 6, 11)),
        (
            "daily",
            "Asia/Kathmandu",
            utc(2026, 6, 10, 19),
            utc(2026, 6, 10, 18, 15),
            utc(2026, 6, 11, 18, 15),
        ),
        ("daily", "America/New_York", utc(2026, 3, 8, 12), utc(2026, 3, 8, 5), utc(2026, 3, 9, 4)),
        (
            "daily",
            "America/New_York",
            utc(2026, 11, 1, 12),
            utc(2026, 11, 1, 4),
            utc(2026, 11, 2, 5),
        ),
        ("daily", "Africa/Cairo", utc(2026, 4, 24, 12), utc(2026, 4, 23, 22), utc(2026, 4, 24, 21)),
        (
            "daily",
            "Atlantic/Azores",
            utc(2026, 10, 25, 12),
            utc(2026, 10, 25),
            utc(2026, 10, 26, 1),
        ),
        (
            "weekly",
            "Europe/Berlin",
            utc(2026, 3, 29, 12),
            utc(2026, 3, 22, 23),
            utc(2026, 3, 29, 22),
        ),
        ("monthly", "UTC", utc(2026, 2, 28, 23), utc(2026, 2, 1), utc(2026, 3, 1)),
        (
            "monthly",
            "Asia/Tokyo",
            utc(2026, 12, 31, 16),
            utc(2026, 12, 31, 15),
            utc(2027, 1, 31, 15),
        ),
    ],
)
def test_a_period_runs_between_local_midnights(period, zone, now, start, end):
    window = Plan(period = period, zone = zone).window(now.timestamp())
    assert [edge.astimezone(timezone.utc) for edge in window] == [start, end]


@pytest.mark.parametrize("period, days", [("daily", 1), ("weekly", 5), ("monthly", 21)])
def test_use_counts_until_the_period_resets(clock, period, days):
    limit(100, period = period)
    use(80, 30)
    with pytest.raises(TokenLimitReached):
        use(1, 1)
    clock.at = datetime(2026, 6, 10, tzinfo = timezone.utc).timestamp() + days * 86400 - 1
    assert used() == 110
    clock.at += 1
    assert used() == 0
    use(5, 5)
    assert used() == 10


def test_a_call_counts_in_the_period_it_started_in(clock):
    limit(100)
    clock.at = utc(2026, 6, 10, 23, 59).timestamp()
    with ModelCall(LOCAL, HELLO) as call:
        clock.at = utc(2026, 6, 11, 0, 1).timestamp()
        call.read({"usage": {"prompt_tokens": 60, "completion_tokens": 60}})
    assert used() == 0


def test_one_cap_covers_this_machine_and_cloud_providers():
    limit(100)
    use(40, 20, LOCAL)
    use(30, 20, CLOUD)
    for source in (LOCAL, CLOUD):
        with pytest.raises(TokenLimitReached):
            use(1, 1, source)


def test_separate_caps_stop_only_their_own_models():
    change_plan({"active": True, "separate": True, "local_cap": 1000, "cloud_cap": 50})
    use(40, 20, CLOUD)
    with pytest.raises(TokenLimitReached, match = "for cloud models"):
        use(1, 1, CLOUD)
    use(40, 20, LOCAL)
    assert (used(LOCAL), used(CLOUD)) == (60, 60)


def test_a_separate_cap_can_be_left_open():
    change_plan({"active": True, "separate": True, "cloud_cap": 50})
    use(10**6, 10**6, LOCAL)
    use(40, 5, CLOUD)


def test_switching_what_counts_recounts_the_same_calls():
    chat = {
        "messages": [
            {"role": "user", "content": "a" * 400},
            {"role": "assistant", "content": "b" * 1168},
            {"role": "user", "content": "c" * 400},
        ]
    }
    limit(10_000)
    use(1000, 50, payload = chat)
    assert used() == 1050
    change_plan({"counting": "new"})
    assert 230 <= used() <= 270


def test_only_what_follows_the_last_reply_is_new():
    def share(*turns):
        payload = {"messages": [{"role": role, "content": "word " * 100} for role in turns]}
        return usage_cap._estimate_input(payload)[1]

    assert share("system", "user") == 1.0
    assert share("user", "assistant", "tool") == pytest.approx(1 / 3, abs = 0.01)
    assert share("user", "assistant") == 0.0


def test_a_summary_of_the_chat_adds_no_new_input():
    limit(10_000, counting = "new")

    async def summarise():
        async with ModelCall(CLOUD, HELLO) as call:
            call.read({"usage": {"prompt_tokens": 5000, "completion_tokens": 70}})

    asyncio.run(usage_cap.rereading_the_chat(summarise()))
    assert used() == 70


@pytest.mark.parametrize(
    "event, expected",
    [
        ({"usage": {"prompt_tokens": 10, "completion_tokens": 5}}, 15),
        ({"usage": {"input_tokens": 10, "output_tokens": 5}}, 15),
        ({"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}}, 40),
        ({"timings": {"prompt_n": 4, "cache_n": 6, "predicted_n": 5}}, 15),
    ],
)
def test_every_reported_shape_is_read(event, expected):
    limit()
    with ModelCall(LOCAL, HELLO) as call:
        call.read({"choices": [{"delta": {"content": "x" * 4000}}]})
        call.read(event)
    assert used() == expected


def test_running_totals_are_not_added_up():
    limit()
    with ModelCall(LOCAL, HELLO) as call:
        for written in (1, 2, 3):
            call.read({"usage": {"prompt_tokens": 10, "completion_tokens": written}})
    assert used() == 13


def test_local_preflight_reuses_only_an_uncontended_receipt(monkeypatch):
    limit(100)
    checks = []
    check = usage_cap._check

    def counted(*args):
        checks.append(args)
        return check(*args)

    monkeypatch.setattr(usage_cap, "_check", counted)
    use(10, 5)
    asyncio.run(usage_cap.require(LOCAL))
    assert not checks
    with ModelCall(LOCAL, HELLO) as a:
        use(10, 5)
        a.read({"usage": {"prompt_tokens": 69, "completion_tokens": 1}})
    with pytest.raises(TokenLimitReached):
        asyncio.run(usage_cap.require(LOCAL))
    limit(150)
    use(10, 5)
    limit(100)
    with pytest.raises(TokenLimitReached):
        asyncio.run(usage_cap.require(LOCAL))
    assert used() == 115


@pytest.mark.parametrize(
    "thought",
    [
        {"reasoning_content": "x" * 48000},
        {"reasoning": "x" * 48000},
        {"reasoning_details": [{"type": "reasoning.text", "text": "x" * 48000}]},
        {"content": [{"type": "thinking", "thinking": "x" * 48000}]},
    ],
)
def test_missing_usage_counts_thoughts_and_text(thought):
    limit(100000)
    with ModelCall(LOCAL, HELLO) as call:
        call.read({"choices": [{"delta": thought}]})
        call.read({"choices": [{"delta": {"content": "Done"}}], "usage": {"prompt_tokens": 1}})
    assert used() == 12002


@pytest.mark.parametrize(
    "usage, expected",
    [
        ({"total_tokens": 200}, 200),
        ({"total_tokens": 200, "completion_tokens": 50}, 200),
        (
            {
                "input_tokens": 2,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 10,
                "output_tokens": 8,
            },
            70,
        ),
    ],
)
def test_partial_usage_survives_an_unterminated_final_frame(usage, expected):
    limit()
    with ModelCall(CLOUD, HELLO) as call:
        call.read_bytes(b'data: {"usage":')
        call.read_bytes(json.dumps(usage).encode() + b"}")
    assert used() == expected


def test_final_total_corrects_prompt_progress():
    limit()
    with ModelCall(LOCAL, HELLO) as call:
        call.read({"prompt_progress": {"total": 500}})
        call.read({"usage": {"total_tokens": 300, "completion_tokens": 30}})
    assert used() == 300


def test_small_reply_consumes_the_extra():
    spend_the_limit()
    allow_extra_reply()
    with replying(), ModelCall(LOCAL, HELLO) as call:
        call.hear("ok")
    assert settled().extra == "used"


def test_switching_plans_and_late_receipts_share_one_running_count(clock):
    limit()
    with ModelCall(LOCAL, HELLO) as call:
        clock.at += 86400
        use(20, 10, CLOUD)
        call.read({"usage": {"prompt_tokens": 80, "completion_tokens": 20}})
    assert used() == 30
    change_plan({"period": "monthly", "separate": True, "local_cap": 100})
    assert (used(LOCAL), used(CLOUD)) == (100, 30)
    studio_db.close_wal_keeper()
    with pytest.raises(TokenLimitReached):
        use(1, 1)
    use(15, 5, CLOUD)
    assert (used(LOCAL), used(CLOUD)) == (100, 50)
    queries = []
    with usage_cap.connection() as conn:
        conn.set_trace_callback(queries.append)
        try:
            assert usage_cap._standing(conn, clock.at).meters[0].used == 100
        finally:
            conn.set_trace_callback(None)
    assert queries and not any("usage_cap_use" in sql for sql in queries)


@pytest.mark.parametrize(
    "in_pieces, replies", [(False, ["abcd", "abcdefgh"]), (True, ["abcd", "efgh"])]
)
def test_a_worker_that_reports_no_usage_is_charged_for_its_whole_text(in_pieces, replies):
    class Worker:
        def generate(
            self,
            messages,
            stats_holder = None,
        ):
            yield from replies

    generate = usage_cap.meters_worker_reply(Worker.generate, in_pieces = in_pieces)
    limit(1000)
    assert list(generate(Worker(), messages = [])) == replies
    assert used() == 1 + 2


def test_a_call_an_agent_made_on_its_own_is_charged_too():
    line = 'data: {"usage": {"prompt_tokens": 60, "completion_tokens": 40}}'
    limit(50, counting = "new")
    usage_cap.charge_finished(CLOUD, line)
    usage_cap.charge_finished(CLOUD, None)
    assert used() == 40
    change_plan({"counting": "all"})
    assert used() == 100


def test_a_reply_stopped_early_is_estimated():
    limit()

    def reply():
        with ModelCall(LOCAL, {"messages": [{"role": "user", "content": "q" * 400}]}) as call:
            call.read({"choices": [{"delta": {"reasoning_content": "t" * 40}}]})
            call.read({"choices": [{"delta": {"content": "漢" * 10}}]})
            yield

    stopped = reply()
    next(stopped)
    stopped.close()
    assert 120 <= used() <= 130


def test_stopping_while_the_prompt_is_read_still_costs_the_prompt():
    limit()

    def reply():
        with ModelCall(LOCAL, HELLO) as call:
            call.read({"prompt_progress": {"total": 900, "processed": 100}})
            yield

    stopped = reply()
    next(stopped)
    stopped.close()
    assert used() == 900


def test_a_call_that_fails_before_writing_costs_nothing():
    limit()
    with pytest.raises(ValueError), ModelCall(LOCAL, HELLO):
        raise ValueError
    with ModelCall(CLOUD, HELLO) as call:
        call.read_line('data: {"error": {"message": "overloaded"}}')
    assert used() == 0


def test_media_is_not_priced_by_its_base64():
    assert usage_cap._rough_tokens("data:image/png;base64," + "A" * 10**6) == 1000
    assert usage_cap._rough_tokens("A" * 10**6) == 1000
    assert usage_cap._rough_tokens("word " * 10_000) == 12_500
    assert usage_cap._rough_tokens("漢" * 5000) == 5000
    arguments = json.dumps({"text": "x" * 48_000}, separators = (",", ":"))
    assert usage_cap._rough_tokens({"function": {"arguments": arguments}}) >= 12_000


def test_calls_started_together_see_each_other():
    limit(500)
    payload = {"messages": [{"role": "user", "content": "q" * 400}]}
    start, finish = threading.Barrier(12), threading.Event()

    def one(_):
        start.wait()
        try:
            with ModelCall(LOCAL, payload):
                finish.wait(5)
                return True
        except TokenLimitReached:
            return False

    with ThreadPoolExecutor(12) as pool:
        calls = pool.map(one, range(12))
        time.sleep(0.5)
        finish.set()
        started = sum(calls)
    assert started == 5


def test_the_count_survives_a_restart():
    limit(100)
    use(60, 60)
    usage_cap._off_until.clear()
    studio_db.reset_schema_state_for_tests()
    with pytest.raises(TokenLimitReached):
        use(1, 1)


def test_chat_changes_never_move_the_count():
    limit(1000)
    use(60, 60)
    studio_db.upsert_chat_thread(
        {"id": "t1", "title": "Chat", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    message = {"id": "m1", "threadId": "t1", "parentId": None, "role": "user", "createdAt": 2}
    studio_db.upsert_chat_message({**message, "content": [{"type": "text", "text": "hi"}]})
    studio_db.upsert_chat_message({**message, "content": [{"type": "text", "text": "edited"}]})
    assert studio_db.fork_chat_thread("t1", "m1", "t2", 3, lambda: "m2")
    studio_db.delete_chat_threads(["t1"])
    studio_db.clear_chat_history()
    assert used() == 120


def test_accounts_have_their_own_limit_and_count():
    run_as(ALICE, limit, 100)
    run_as(ALICE, use, 90, 20)
    with pytest.raises(TokenLimitReached):
        run_as(ALICE, use, 1, 1)
    use(90, 20)
    assert not usage_cap.standing().plan.active
    limit(1000)
    assert used() == 0


def test_running_counts_follow_the_studio_home(monkeypatch, tmp_path):
    limit()
    use(30, 20)
    assert used() == 50
    with monkeypatch.context() as other:
        other.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "other"))
        assert not settled().plan.active
        limit()
        use(10, 5)
        assert used() == 15
    assert used() == 50


def test_api_keys_and_background_work_share_the_account_count():
    limit(100)
    run_as(as_api_caller(SIGNED_IN), use, 30, 30)
    run_as(OWNER, use, 30, 30)
    with pytest.raises(TokenLimitReached):
        run_as(SIGNED_IN, use, 1, 1)


def test_nothing_is_written_or_wrapped_without_a_limit():
    use(500, 500)
    with closing(studio_db.get_connection()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_cap_use").fetchone()[0] == 0

    class Client:
        @usage_cap.meters_chat_lines(CLOUD)
        def stream(self, messages):
            return messages

    lines = object()
    assert Client().stream(lines) is lines
    assert usage_cap.meters_worker_reply(lambda self: lines)(None) is lines
    with replying():
        assert usage_cap._reply.get() is None


def test_an_unreadable_limit_stops_nothing_unless_one_was_seen(monkeypatch):
    def unreadable(_conn):
        raise sqlite3.OperationalError("disk I/O error")

    limit(100)
    assert usage_cap.enabled()
    monkeypatch.setattr(usage_cap.db, "read", unreadable)
    assert usage_cap.enabled()
    usage_cap._limited.clear()
    use(5, 5)


def test_restoring_a_backup_keeps_the_limit_and_the_count():
    from core.backup import archive
    from storage import usage_cap_db
    assert set(usage_cap_db.TABLES) <= set(archive.LOCAL_TABLES)


def spend_the_limit(tokens = 100):
    limit(tokens)
    use(tokens, 10)


@contextmanager
def replying(account = SIGNED_IN, in_chat = True):
    bound = bind_account(account)
    reply = usage_cap._reply.set(None)
    try:
        usage_cap.begin_reply(in_chat)
        yield
    finally:
        usage_cap._reply.reset(reply)
        reset_account(bound)


def test_an_extra_reply_covers_all_its_steps_and_only_that_reply():
    spend_the_limit()
    allow_extra_reply()
    with replying():
        for _ in range(3):
            use(50, 50)
    with replying(), pytest.raises(TokenLimitReached):
        use(1, 1)
    assert settled().extra == "used"
    with pytest.raises(usage_cap.ExtraReplyUnavailable):
        allow_extra_reply()


def test_only_a_signed_in_chat_reply_takes_it():
    spend_the_limit()
    allow_extra_reply()
    background = AccountContext("owner", "unsloth", "owner")
    for account, in_chat in (
        (as_api_caller(SIGNED_IN), True),
        (background, True),
        (SIGNED_IN, False),
    ):
        with replying(account, in_chat), pytest.raises(TokenLimitReached):
            use(1, 1)
    assert settled().extra == "ready"


def test_a_reply_already_running_when_it_was_allowed_cannot_take_it():
    spend_the_limit()
    with replying():
        allow_extra_reply()
        with pytest.raises(TokenLimitReached):
            use(1, 1)
    assert settled().extra == "ready"


def test_it_is_given_back_if_the_reply_fails_before_writing():
    spend_the_limit()
    allow_extra_reply()
    with replying(), pytest.raises(RuntimeError), ModelCall(LOCAL, HELLO):
        raise RuntimeError("the server died")
    assert settled().extra == "ready"
    with replying():
        use(5, 5)
    assert settled().extra == "used"


def test_two_replies_cannot_share_it():
    spend_the_limit()
    allow_extra_reply()
    with replying(), ModelCall(LOCAL, HELLO):
        with replying(), pytest.raises(TokenLimitReached):
            use(1, 1)


def test_asking_twice_is_harmless_and_asking_early_is_refused():
    limit(100)
    with pytest.raises(usage_cap.ExtraReplyUnavailable):
        allow_extra_reply()
    use(100, 1)
    assert allow_extra_reply().extra == "ready"
    assert allow_extra_reply().extra == "ready"


def test_a_new_period_brings_a_new_one(clock):
    spend_the_limit()
    allow_extra_reply()
    with replying():
        use(5, 5)
    clock.at += 86400
    assert settled().extra == "available"
    use(100, 1)
    allow_extra_reply()
    with replying():
        use(5, 5)
    change_plan({"period": "weekly", "total_cap": 50})
    with pytest.raises(usage_cap.ExtraReplyUnavailable):
        allow_extra_reply()


@pytest.mark.parametrize(
    "change, needs_password",
    [
        ({"total_cap": 50}, False),
        ({"total_cap": 100}, False),
        ({"active": False}, True),
        ({"total_cap": 101}, True),
        ({"period": "weekly"}, True),
        ({"zone": "Asia/Tokyo"}, True),
        ({"counting": "new"}, True),
        ({"separate": True, "local_cap": 1, "cloud_cap": 1}, True),
    ],
)
def test_a_password_is_needed_to_loosen_the_limit(change, needs_password):
    limit(100)
    set_password("sesame")
    if needs_password:
        with pytest.raises(usage_cap.WrongPassword):
            change_plan(change)
        with pytest.raises(usage_cap.WrongPassword):
            change_plan(change, "guess")
        assert usage_cap.standing().plan == Plan(active = True, total_cap = 100)
    change_plan(change, "sesame" if needs_password else None)


def test_an_open_cap_can_be_set_but_not_removed_without_the_password():
    change_plan({"active": True, "separate": True, "cloud_cap": 50})
    set_password("sesame")
    change_plan({"local_cap": 10})
    with pytest.raises(usage_cap.WrongPassword):
        change_plan({"cloud_cap": None})


def test_a_password_that_is_given_has_to_be_right():
    limit(100)
    set_password("sesame")
    with pytest.raises(usage_cap.WrongPassword):
        change_plan({"total_cap": 50}, "guess")
    assert change_plan({"total_cap": 50}, "sesame").plan.total_cap == 50


def test_the_password_guards_itself_and_the_extra_reply():
    spend_the_limit()
    set_password("sesame")
    for attempt in (set_password, lambda _: allow_extra_reply()):
        with pytest.raises(usage_cap.WrongPassword):
            attempt(None)
    assert allow_extra_reply("sesame").extra == "ready"
    assert not set_password(None, "sesame").has_password


def test_the_password_is_stored_hashed():
    set_password("sesame-street")
    with closing(studio_db.get_connection()) as conn:
        row = dict(conn.execute("SELECT * FROM usage_cap").fetchone())
    assert row["lock_hash"] and "sesame-street" not in json.dumps(row)


@pytest.mark.parametrize("username", [None, "alice"])
def test_the_host_command_removes_a_forgotten_password(monkeypatch, username):
    from typer.testing import CliRunner

    from unsloth_cli.commands import studio as cli

    home = Path(studio_db.studio_db_path()).parent
    (home / "auth").mkdir(exist_ok = True)
    monkeypatch.setattr(cli, "STUDIO_HOME", home)
    monkeypatch.setattr(auth_storage, "DB_PATH", home / "auth" / "auth.db")
    monkeypatch.setattr(auth_storage, "_BOOTSTRAP_PW_PATH", home / "auth" / ".bootstrap_password")
    auth_storage.create_initial_user("unsloth", "owner-password", "s" * 32)
    account = OWNER
    if username:
        created = auth_storage.issue_account_setup_code(username = username)["account"]
        account = AccountContext(created["account_id"], username)
    run_as(account, limit, 100)
    run_as(account, use, 60, 60)
    run_as(account, set_password, "sesame")

    command = ["reset-token-limit-password", *(["--username", username] if username else [])]
    result = CliRunner().invoke(cli.studio_app, command)
    assert result.exit_code == 0, result.output
    after = run_as(account, settled)
    assert not after.has_password and after.plan.active and after.meters[0].used == 120
    assert "no token limit password" in CliRunner().invoke(cli.studio_app, command).output


@pytest.fixture
def api():
    app = FastAPI()
    app.include_router(route.router, prefix = "/limit")
    caller = SimpleNamespace(key = False)
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: caller.key
    with TestClient(app) as client:
        client.caller = caller
        yield client


def test_the_limit_can_be_set_and_read(api):
    assert api.get("/limit").json()["enabled"] is False
    saved = api.put(
        "/limit",
        json = {"enabled": True, "tokens": 500, "period": "weekly", "time_zone": "Asia/Tokyo"},
    ).json()
    assert (saved["period"], saved["time_zone"], saved["tokens"]) == ("weekly", "Asia/Tokyo", 500)
    assert saved["resets_at"] - saved["starts_at"] == 7 * 86_400_000
    use(100, 50)
    settled()
    [meter] = api.get("/limit").json()["meters"]
    assert meter == {"scope": "all", "used": 150, "limit": 500, "reached": False}
    assert api.put("/limit", json = {"tokens": 100}).json()["meters"][0]["reached"] is True


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": True},
        {"enabled": True, "tokens": 0},
        {"enabled": True, "tokens": 1.5},
        {"enabled": True, "tokens": "500"},
        {"enabled": True, "tokens": 5, "time_zone": "Mars/Olympus"},
        {"enabled": True, "separate": True, "tokens": 5},
        {"period": "yearly"},
        {"limit": 5},
    ],
)
def test_a_bad_change_is_refused(api, change):
    assert api.put("/limit", json = change).status_code == 422
    assert api.get("/limit").json()["enabled"] is False


def test_an_api_key_can_only_read(api):
    limit(100)
    api.caller.key = True
    assert api.get("/limit").status_code == 200
    for method, path in (("PUT", ""), ("PUT", "/password"), ("POST", "/extra-reply")):
        assert api.request(method, f"/limit{path}", json = {}).status_code == 403


def test_wrong_passwords_are_refused_then_slowed_down(api, monkeypatch):
    from routes import auth

    monkeypatch.setattr(auth, "_LOGIN_BUCKETS", {})
    monkeypatch.setattr(auth, "_LOGIN_IP_BUCKETS", {})
    api.put("/limit", json = {"enabled": True, "tokens": 100})
    assert api.put("/limit/password", json = {"new_password": "abc"}).status_code == 422
    assert api.put("/limit/password", json = {"new_password": "sesame"}).json()["has_password"]
    assert api.put("/limit", json = {"enabled": False}).status_code == 403
    tries = [
        api.put("/limit", json = {"enabled": False, "password": "guess"}).status_code
        for _ in range(30)
    ]
    assert tries[0] == 403 and tries[-1] == 429 and 401 not in tries
    assert auth._login_blocked(("testclient", "unsloth")) == 0


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_api_callers_get_a_429_in_their_own_format(path):
    from utils.api_errors import install_api_error_handlers

    app = FastAPI()
    install_api_error_handlers(app)

    @app.post(path)
    async def chat():
        await usage_cap.require(LOCAL)

    with TestClient(app) as client:
        limit(100, zone = "Asia/Tokyo")
        assert client.post(path).status_code == 200
        use(100, 23)
        settled()
        response = client.post(path)
    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    midnight = settled().resets_at.timestamp()
    assert abs(int(response.headers["retry-after"]) - (midnight - time.time())) < 5
    error = response.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert "123 of 100 tokens used today" in error["message"] and "(Asia/Tokyo)" in error["message"]
    assert (response.json().get("type") == "error") == (path == "/v1/messages")
    if path != "/v1/messages":
        assert error["code"] == "token_limit_reached"


def test_a_connection_to_this_machine_counts_as_local():
    assert usage_cap.source_of("http://localhost:11434/v1") == LOCAL
    assert usage_cap.source_of("http://127.0.0.1:8000") == LOCAL
    assert usage_cap.source_of("https://api.openai.com/v1") == CLOUD
    assert usage_cap.source_of("http://192.168.1.20:8000/v1") == CLOUD
    assert usage_cap.source_of("https://x.example", managed = True) == LOCAL


def sse(*events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def tool_step(n):
    call = {"name": "web_search", "arguments": json.dumps({"query": f"q{n}"})}
    calls = [{"index": 0, "id": f"c{n}", "type": "function", "function": call}]
    return sse(
        {"choices": [{"index": 0, "delta": {"content": f"Step {n}."}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}]},
        {
            "choices": [],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
        },
    )


@pytest.fixture
def server(monkeypatch):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        headers = {"content-type": "text/event-stream"}
        body = httpx.ByteStream(tool_step(len(requests)).encode())
        return httpx.Response(200, headers = headers, stream = body)

    return SimpleNamespace(requests = requests, transport = httpx.MockTransport(handle))


def gguf_loop(
    monkeypatch,
    server,
    *,
    as_text = False,
):
    backend = gguf._make_backend(monkeypatch, [], [])

    @contextmanager
    def stream(_client, url, payload, _cancel, **_kwargs):
        with httpx.Client(transport = server.transport) as client:
            with client.stream("POST", url, json = payload) as response:
                yield response

    monkeypatch.setattr(backend, "_stream_with_retry", stream)
    monkeypatch.delattr(backend, "_iter_text_cancellable")
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: 30)
    ran = gguf._record_tool_calls(monkeypatch, "result")
    events = gguf._run_tool_loop(
        backend,
        [{"role": "user", "content": "go"}],
        [gguf._web_search_tool()],
        max_tool_iterations = 99,
        token_limit_as_text = as_text,
    )
    if as_text:
        return events
    finish = [e["finish_reason"] for e in events if e["type"] == "metadata"]
    return ran, [e["text"] for e in events if e["type"] == "token_limit"], finish


def worker_loop(monkeypatch, server):
    worker = InferenceOrchestrator.__new__(InferenceOrchestrator)
    worker.models, worker.active_model_name = {"m": {}}, "m"
    worker._stop_ledger = SimpleNamespace(read_by_worker = lambda: True)
    monkeypatch.setattr(worker, "_ensure_subprocess_alive", lambda: True, raising = False)

    def generate(stats_holder = None, **_kwargs):
        server.requests.append(_kwargs)
        n = len(server.requests)
        call = {"name": "web_search", "arguments": {"query": f"q{n}"}}
        yield f"Step {n}.<tool_call>{json.dumps(call)}</tool_call>"
        stats_holder["stats"] = {"usage": {"prompt_tokens": 30, "completion_tokens": 10}}

    monkeypatch.setattr(worker, "_generate_dispatched", generate, raising = False)
    ran = gguf._record_tool_calls(monkeypatch, "result")
    stats = {}
    events = list(
        worker.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "go"}],
            tools = [gguf._web_search_tool()],
            max_tool_iterations = 99,
            stats_holder = stats,
        )
    )
    notices = [e["text"] for e in events if e["type"] == "token_limit"]
    return ran, notices, [stats["stats"]["finish_reason"]]


def connected_loop(monkeypatch, server):
    monkeypatch.setattr(
        external_provider, "_client", lambda: httpx.AsyncClient(transport = server.transport)
    )
    ran = []
    monkeypatch.setattr(
        connected.loop_mod,
        "execute_tool",
        lambda name, args, **_: ran.append((name, args)) or "result",
    )
    monkeypatch.setattr(connected.loop_mod, "build_rag_autoinject", lambda *_a, **_k: None)
    client = external_provider.ExternalProviderClient("custom", "https://models.example/v1", "key")

    class Transport:
        heals_text_tool_calls = False
        sanitizes_provider_frames = True

        def stream(self, *, messages, tools, tool_choice, cancel_event):
            return client.stream_chat_completion(
                messages, "m", tools = tools, tool_choice = tool_choice
            )

    out = connected._run(Transport(), max_calls = 99)
    chunks = [json.loads(line[5:]) for line in out if line.startswith("data: {")]
    notices = [c["choices"][0]["delta"]["content"] for c in chunks if c.get("token_limit")]
    choices = [choice for chunk in chunks for choice in chunk.get("choices") or ()]
    finish = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
    return ran, notices, finish[-1:]


@pytest.mark.parametrize("loop", [gguf_loop, worker_loop, connected_loop])
def test_a_tool_loop_stops_between_steps_and_keeps_its_work(monkeypatch, server, loop):
    limit(100)
    ran, notices, finish = loop(monkeypatch, server)
    assert len(server.requests) == 3
    assert [args["query"] for _name, args in ran] == ["q1", "q2", "q3"]
    assert (
        len(notices) == 1 and "token limit was reached. New calls can start again on" in notices[0]
    )
    assert finish == ["length"]
    assert used() == 120


@pytest.mark.parametrize("loop", [gguf_loop, worker_loop, connected_loop])
def test_a_tool_loop_refused_at_its_first_step_is_an_error(monkeypatch, server, loop):
    spend_the_limit()
    with pytest.raises(TokenLimitReached):
        loop(monkeypatch, server)
    assert server.requests == []


def test_text_only_readers_get_the_reason_as_text(monkeypatch, server):
    limit(100)
    reset, notice, finish = gguf_loop(monkeypatch, server, as_text = True)[-3:]
    assert reset == {"type": "status", "text": ""}
    assert notice["type"] == "content" and "token limit was reached" in notice["text"]
    assert finish["finish_reason"] == "length"


def test_a_scheduled_task_stopped_partway_keeps_its_steps_and_the_reason():
    from core.scheduled_tasks.scheduler import _ToolSteps
    from routes.inference import _token_limit_chunk

    call = {"tool_name": "python", "tool_call_id": "c1"}
    steps = _ToolSteps()

    async def lines():
        yield "data: " + json.dumps({"type": "tool_start", **call, "arguments": {"code": "1"}})
        yield "data: " + json.dumps({"type": "tool_end", **call, "result": "1"})
        yield _token_limit_chunk("id", 1, "model", "Stopped.")

    async def drain():
        return [line async for line in steps.relay(lines())]

    asyncio.run(drain())
    assert [part["result"] for part in steps.parts] == ["1"]
    assert steps.text == "Stopped."


@pytest.mark.parametrize("read_to_the_end", [True, False])
def test_a_followed_stream_settles_when_it_closes(server, read_to_the_end):
    limit(1000)

    async def relay():
        async with httpx.AsyncClient(transport = server.transport) as client:
            async with ModelCall(LOCAL, HELLO) as call:
                request = client.build_request(
                    "POST", "http://127.0.0.1/v1/completions", json = HELLO
                )
                response = call.follow(await client.send(request, stream = True))
            if read_to_the_end:
                assert "[DONE]" in (await response.aread()).decode()
            await response.aclose()

    asyncio.run(relay())
    assert used() == (40 if read_to_the_end else usage_cap._estimate_input(HELLO)[0])


def test_a_refused_request_is_not_charged():
    limit(1000)
    refused = httpx.MockTransport(lambda _request: httpx.Response(400, json = {"error": "too long"}))

    async def relay():
        async with httpx.AsyncClient(transport = refused) as client:
            async with ModelCall(LOCAL, HELLO) as call:
                call.read_response(await client.post("http://127.0.0.1", json = HELLO))
            async with ModelCall(LOCAL, HELLO) as call:
                request = client.build_request("POST", "http://127.0.0.1", json = HELLO)
                await call.follow(await client.send(request, stream = True)).aclose()

    asyncio.run(relay())
    assert used() == 0


def test_a_request_cancelled_while_it_waits_gives_its_estimate_back():
    limit(1000)

    async def cancelled():
        busy = threading.Event()
        usage_cap._ledger.submit(busy.wait, 5)
        call = asyncio.create_task(ModelCall(LOCAL, HELLO).__aenter__())
        await asyncio.sleep(0.05)
        call.cancel()
        busy.set()
        with pytest.raises(asyncio.CancelledError):
            await call

    asyncio.run(cancelled())
    settled()
    assert used() == 0


def test_research_does_not_wait_out_the_limit():
    from core.research_runs import _stop_at_token_limit

    body = {"error": {"message": "Token limit reached."}}
    ours = httpx.Response(429, headers = {"x-should-retry": "false"}, json = body)
    with pytest.raises(RuntimeError, match = "Token limit reached"):
        asyncio.run(_stop_at_token_limit(ours))
    asyncio.run(_stop_at_token_limit(httpx.Response(429, json = body)))


def test_recipe_models_are_metered_in_the_job_process(monkeypatch):
    from core.data_recipe import token_meter

    class Facade:
        def __init__(self, endpoint, api_key):
            self.model_provider = SimpleNamespace(endpoint = endpoint, api_key = api_key)

        def completion(self, messages):
            usage = SimpleNamespace(input_tokens = 60, output_tokens = 50, total_tokens = 110)
            return SimpleNamespace(message = SimpleNamespace(content = "row"), usage = usage)

        async def acompletion(self, messages):
            return self.completion(messages)

    module = SimpleNamespace(ModelFacade = Facade)
    monkeypatch.setitem(sys.modules, "data_designer.engine.models.facade", module)
    monkeypatch.setattr(token_meter, "_refusal", None)
    monkeypatch.setattr(token_meter, "_is_our_key", lambda key: key == "sk-unsloth-ours")
    limit(100)
    token_meter.install()
    question = [SimpleNamespace(to_dict = lambda: {"role": "user", "content": "hi"})]
    studio = Facade("http://127.0.0.1:8888/v1", "sk-unsloth-ours")
    studio.completion(question)
    assert used() == 0
    elsewhere = Facade("https://desk.example/v1", "sk-unsloth-theirs")
    with ThreadPoolExecutor(1) as pool:
        pool.submit(elsewhere.completion, question).result()
    assert used() == 110
    assert token_meter.refusal() is None
    for facade in (elsewhere, studio):
        with pytest.raises(TokenLimitReached):
            facade.completion(question)
        with pytest.raises(TokenLimitReached):
            asyncio.run(facade.acompletion(question))
    assert "110 of 100" in token_meter.refusal()


def test_recipe_hooks_are_idempotent_and_inert_when_off(monkeypatch):
    from core.data_recipe import token_meter

    class Facade:
        model_provider = SimpleNamespace(api_key = "", endpoint = "https://example.com")

        def completion(self, messages):
            return SimpleNamespace(
                message = SimpleNamespace(content = "ok"),
                usage = SimpleNamespace(input_tokens = 10, output_tokens = 5),
            )

        async def acompletion(self, messages):
            return self.completion(messages)

    monkeypatch.setitem(
        sys.modules, "data_designer.engine.models.facade", SimpleNamespace(ModelFacade = Facade)
    )
    monkeypatch.setattr(token_meter, "_is_our_key", lambda key: False)
    token_meter.install()
    token_meter.install()
    assert Facade().completion([object()]).message.content == "ok"
    limit()
    asyncio.run(Facade().acompletion([]))
    assert used() == 15


def test_a_recipe_tells_why_studio_refused_its_calls_under_separate_limits(monkeypatch):
    from core.data_recipe import token_meter

    monkeypatch.setattr(token_meter, "_refusal", None)
    monkeypatch.setattr(token_meter, "_is_our_key", lambda _key: True)
    facade = SimpleNamespace(model_provider = SimpleNamespace(api_key = "ours", endpoint = ""))
    limit(None, separate = True, local_cap = 100)
    with pytest.raises(OSError), token_meter._metered(facade, []):
        raise OSError("connection reset")
    assert token_meter.refusal() is None
    use(100, 0)
    with pytest.raises(OSError), token_meter._metered(facade, []):
        raise OSError("429")
    assert "for models on this computer" in token_meter.refusal()


def test_scans_wait_for_the_reset_instead_of_counting_as_read(monkeypatch):
    from core.rag import captioner, ingestion, pdf_ocr

    monkeypatch.setattr(captioner, "_loaded_vision_model", lambda: ("http://127.0.0.1", "local"))
    monkeypatch.setattr(pdf_ocr, "local_ocr_configured", lambda: False)
    limit(100)
    assert captioner.vision_endpoint() and captioner.out_of_tokens() is None
    use(100, 0)
    assert captioner.vision_endpoint() is None
    left = {"unread_pages": json.dumps({"tried": list(ingestion._scan_readers(True, True))})}
    error = str(pdf_ocr.unreadable_pages_error({1}, captioner.out_of_tokens()))
    assert pdf_ocr.is_unreadable_pages_error(error) and "Token limit" in error
    limit(1000)
    assert ingestion.can_reread(left, True, True)


def test_a_call_refused_after_its_route_let_it_in_is_still_a_429():
    from routes import inference

    limit(100)
    use(60, 40)
    with pytest.raises(TokenLimitReached) as refused, ModelCall(LOCAL, HELLO):
        pass
    refusal = refused.value
    chunk = inference._openai_http_error_chunk(refusal)
    assert (chunk["error"]["type"], chunk["error"]["code"]) == (
        "rate_limit_error",
        "token_limit_reached",
    )
    assert inference._mlx_completion_error(refusal, "", {}) == (429, chunk)
    assert inference._responses_error_code(refusal) == "rate_limit_exceeded"
    assert inference._anthropic_map_generation_error(refusal) is refusal
    assert '"rate_limit_error"' in inference._anthropic_stream_error_event(refusal)

    async def stream():
        yield f"data: {json.dumps(chunk)}\n\n"

    with pytest.raises(TokenLimitReached) as again:
        asyncio.run(inference._collect_chat_completion(stream(), "model"))
    assert int(again.value.headers["Retry-After"]) > 0


def test_the_stop_flag_cannot_be_forged_by_a_provider():
    from core.inference.sse_control_frames import sanitize_provider_sse_line
    line = 'data: {"choices": [{"index": 0, "delta": {"content": "hi"}}], "token_limit": true}'
    assert "token_limit" not in sanitize_provider_sse_line(line)


def test_messages_name_the_zone_and_the_local_time(clock):
    limit(100, zone = "America/New_York")
    use(100, 0)
    with pytest.raises(TokenLimitReached) as reached:
        use(1, 1)
    assert str(reached.value).endswith(
        "New calls can start again on Thu 11 Jun 2026 at 00:00 (America/New_York)."
    )
    assert settled().resets_at == datetime(2026, 6, 11, tzinfo = ZoneInfo("America/New_York"))
