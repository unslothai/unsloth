# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from starlette.responses import StreamingResponse

from core.inference import llama_keepwarm
from state import resumable_streams

OWNER = ("acct", "alice")


@pytest.fixture(autouse = True)
def _fresh_registry(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_STREAMS", {})


def _id(ch: str) -> str:
    return ch * 32


def _attach(
    sid,
    body,
    scope = None,
):
    return resumable_streams.wrap(sid, StreamingResponse(body), scope).body_iterator


async def _reply(
    parts,
    log,
    gate = None,
):
    try:
        for part in parts:
            if gate is not None:
                await gate.wait()
            yield part
            await asyncio.sleep(0)
        log.append("finished")
    except asyncio.CancelledError:
        log.append("cancelled")
        raise
    finally:
        log.append("closed")


async def _started(sid):
    stream = resumable_streams._STREAMS[sid]
    while not stream.data:
        await asyncio.sleep(0)
    return stream


def test_generation_outlives_its_connection_and_resumes_from_offset():
    async def run():
        log = []
        sid = _id("c")
        assert resumable_streams.reserve(sid, OWNER)
        live = _attach(sid, _reply(["data: a\n\n", "data: b\n\n", "data: [DONE]\n\n"], log))
        first = await live.__anext__()
        await live.aclose()  # the phone drops the connection
        await resumable_streams._STREAMS[sid].task
        rest = b"".join([c async for c in resumable_streams.resume(sid, OWNER, len(first))])
        return first + rest, resumable_streams.resume(sid, OWNER, len(first + rest)), log

    full, at_end, log = asyncio.run(run())
    assert full == b"data: a\n\ndata: b\n\ndata: [DONE]\n\n"
    assert at_end is resumable_streams.ENDED
    assert log == ["finished", "closed"]


def test_resume_is_scoped_to_its_owner_and_kept_bytes(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 8)

    async def run():
        sid = _id("d")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["0123456", "789ab"], []))
        await resumable_streams._STREAMS[sid].task
        kept = b"".join([c async for c in resumable_streams.resume(sid, OWNER, 8)])
        return kept, [
            resumable_streams.resume(sid, ("acct", "mallory"), 8),
            resumable_streams.resume(sid, OWNER, 10_000),
            resumable_streams.resume(sid, OWNER, 0),  # trimmed away
            resumable_streams.resume(_id("z"), OWNER, 0),
        ]

    kept, refused = asyncio.run(run())
    assert kept == b"89ab" and refused == [None] * 4


def test_a_frame_larger_than_the_cap_still_reaches_a_caught_up_reader(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 8)

    async def run():
        sid = _id("g")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["ab", "0123456789"], []))
        await resumable_streams._STREAMS[sid].task
        return b"".join([c async for c in resumable_streams.resume(sid, OWNER, 2)])

    assert asyncio.run(run()) == b"0123456789"


def test_stop_is_owner_scoped_and_reaches_the_generator_at_its_next_yield():
    async def run():
        log = []
        gate = asyncio.Event()
        sid = _id("h")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: a\n\n", "data: b\n\n"], log, gate))
        gate.set()
        stream = await _started(sid)
        gate.clear()
        assert not resumable_streams.cancel(sid, ("acct", "mallory"))
        assert not resumable_streams.stopped(sid)
        assert resumable_streams.cancel(sid, OWNER)
        assert resumable_streams.stopped(sid)
        gate.set()
        await stream.task
        return log, stream.done

    log, done = asyncio.run(run())
    assert log == ["cancelled", "closed"] and done


def test_logout_stops_only_that_owners_replies():
    async def run():
        gate = asyncio.Event()
        for ch, owner in (("e", OWNER), ("f", ("acct", "bob"))):
            assert resumable_streams.reserve(_id(ch), owner)
            _attach(_id(ch), _reply(["data: a\n\n"], [], gate))
        return resumable_streams.cancel_owner(OWNER), [
            resumable_streams.stopped(_id(ch)) for ch in "ef"
        ]

    assert asyncio.run(run()) == (1, [True, False])


def test_a_stop_during_the_generators_teardown_lets_it_finish():
    async def run():
        released = []
        tearing_down = asyncio.Event()

        async def body():
            try:
                yield "data: a\n\n"
            finally:
                # Ended by a cancel_id stop; its teardown awaits (draining the worker thread).
                tearing_down.set()
                await asyncio.sleep(0.05)
                released.append("generator")

        sid = _id("t")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, body())
        await tearing_down.wait()
        resumable_streams.cancel(sid, OWNER)  # the DELETE sent with it
        await resumable_streams._STREAMS[sid].task
        return released

    assert asyncio.run(run()) == ["generator"]


def test_a_stop_before_the_stream_starts_still_releases_everything():
    async def run():
        cleaned = []

        async def cleanup():
            cleaned.append(True)

        sid = _id("i")
        assert resumable_streams.reserve(sid, OWNER)
        assert resumable_streams.cancel(sid, OWNER)
        before = (llama_keepwarm._pending, llama_keepwarm._inflight)
        response = StreamingResponse(_reply(["data: a\n\n"], []))
        response._unstarted_cleanup = cleanup
        resumable_streams.wrap(sid, response)
        assert response._unstarted_cleanup is None  # the producer owns it now
        stream = resumable_streams._STREAMS[sid]
        await stream.task
        after = (llama_keepwarm._pending, llama_keepwarm._inflight)
        return stream.done, stream.data, cleaned, before == after

    assert asyncio.run(run()) == (True, b"", [True], True)


def test_the_generation_is_counted_once_and_outlives_its_request():
    async def run():
        seen = []

        async def body():
            seen.append(llama_keepwarm.current_request_counted())
            yield "data: a\n\n"

        before = llama_keepwarm._inflight
        llama_keepwarm._note_pending()
        llama_keepwarm._note_start()
        scope = {llama_keepwarm._TRACKED_SCOPE_KEY: True, "path": "/v1/chat/completions"}
        llama_keepwarm.set_current_response_scope(scope)
        sid = _id("x")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, body(), scope)
        during = llama_keepwarm._inflight - before
        await resumable_streams._STREAMS[sid].task
        return during, llama_keepwarm._inflight - before, scope, seen

    during, after, scope, seen = asyncio.run(run())
    assert during == 1 and after == 0 and seen == [True]
    assert scope.get(llama_keepwarm._COUNT_TRANSFERRED_SCOPE_KEY)


def test_a_remote_provider_stream_stays_out_of_local_activity():
    async def run():
        sid = _id("o")
        assert resumable_streams.reserve(sid, OWNER)
        gate = asyncio.Event()
        pending = llama_keepwarm._pending
        scope = {llama_keepwarm._UNTRACKED_SCOPE_KEY: True}
        _attach(sid, _reply(["data: a\n\n"], [], gate), scope)
        held = llama_keepwarm._pending - pending
        gate.set()
        await resumable_streams._STREAMS[sid].task
        return held

    assert asyncio.run(run()) == 0


def test_live_and_kept_streams_are_capped(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_LIVE", 2)
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT", 3)
    assert not resumable_streams.reserve("short", OWNER)
    assert resumable_streams.reserve(_id("p"), OWNER)
    assert not resumable_streams.reserve(_id("p"), OWNER)
    assert resumable_streams.reserve(_id("q"), OWNER)
    assert not resumable_streams.reserve(_id("r"), OWNER)
    resumable_streams.release(_id("p"))
    resumable_streams.release(_id("q"))
    assert resumable_streams.reserve(_id("r"), OWNER)
    assert resumable_streams.reserve(_id("s"), OWNER)
    assert set(resumable_streams._STREAMS) == {_id("q"), _id("r"), _id("s")}


def test_resuming_at_capacity_keeps_the_oldest_finished_reply(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT", 2)

    async def run():
        sid = _id("a")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: first\n\n"], []))
        await resumable_streams._STREAMS[sid].task
        assert resumable_streams.reserve(_id("b"), OWNER)
        assert resumable_streams.resume(_id("z"), OWNER, 0) is None
        reader = resumable_streams.resume(sid, OWNER, 6)
        assert reader is not None
        assert b"".join([chunk async for chunk in reader]) == b"first\n\n"

    asyncio.run(run())


def test_refused_reservations_do_not_evict_finished_replies(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT", 2)
    monkeypatch.setattr(resumable_streams, "_MAX_LIVE", 1)
    sid = _id("a")
    assert resumable_streams.reserve(sid, OWNER)
    resumable_streams.release(sid)
    assert resumable_streams.reserve(_id("b"), OWNER)
    assert not resumable_streams.reserve(_id("c"), OWNER)
    assert resumable_streams.resume(sid, OWNER, 0) is resumable_streams.ENDED


def test_finished_replies_expire(monkeypatch):
    sid = _id("w")
    assert resumable_streams.reserve(sid, OWNER)
    resumable_streams.release(sid)
    monkeypatch.setattr(resumable_streams, "_KEEP_AFTER_DONE_S", -1.0)
    resumable_streams._sweep()
    assert sid not in resumable_streams._STREAMS


def test_the_resume_route_answers_204_at_the_end_and_404_once_gone(monkeypatch):
    from fastapi import HTTPException

    import routes.inference as inference

    monkeypatch.setattr(inference, "current_account_id", lambda: OWNER[0])

    async def run():
        sid = _id("b")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: x\n\n"], []))
        stream = resumable_streams._STREAMS[sid]
        await stream.task
        ended = await inference.resume_chat_completions(sid, stream.end, OWNER[1])
        try:
            await inference.resume_chat_completions(_id("z"), 0, OWNER[1])
        except HTTPException as exc:
            return ended.status_code, exc.status_code

    assert asyncio.run(run()) == (204, 404)


def test_a_resumable_streams_stop_reads_as_a_disconnect_to_its_generation():
    from routes.inference import _DisconnectPolicyRequest

    class Request:
        async def is_disconnected(self):
            return True

    async def run():
        sid = _id("y")
        assert resumable_streams.reserve(sid, OWNER)
        request = _DisconnectPolicyRequest(
            Request(), cancel_on_disconnect = False, stopped = lambda: resumable_streams.stopped(sid)
        )
        dropped = await request.is_disconnected()
        resumable_streams.cancel(sid, OWNER)
        return dropped, await request.is_disconnected()

    assert asyncio.run(run()) == (False, True)


@pytest.mark.parametrize("comes_back", [False, True])
def test_an_approval_nobody_can_answer_ends_soon_after_the_page_closed(monkeypatch, comes_back):
    from state import tool_approvals

    monkeypatch.setattr(tool_approvals, "_PARK_TIMEOUT_S", 0.8)
    decided = []

    async def waits_for_approval():
        approval_id = tool_approvals.new_approval_id()
        slot = tool_approvals.begin_tool_decision("sess", approval_id)
        yield approval_id
        decided.append(
            await asyncio.to_thread(tool_approvals.wait_tool_decision, slot, approval_id)
        )
        decided.append(tool_approvals.decision_reason(slot))

    async def run():
        sid = _id("q")
        assert resumable_streams.reserve(sid, OWNER)
        page = _attach(sid, waits_for_approval())
        approval_id = (await page.__anext__()).decode()
        # An open page may take its time.
        reading = asyncio.ensure_future(page.__anext__())
        await asyncio.sleep(1.6)
        assert decided == []
        reading.cancel()
        await asyncio.gather(reading, return_exceptions = True)
        stream = resumable_streams._STREAMS[sid]
        if comes_back:
            again = asyncio.ensure_future(
                resumable_streams.resume(sid, OWNER, stream.end).__anext__()
            )
            await asyncio.sleep(1.6)
            assert tool_approvals.resolve_tool_decision(approval_id, "allow", session_id = "sess")
            await asyncio.gather(again, return_exceptions = True)
        await asyncio.wait_for(stream.task, 5)

    asyncio.run(run())
    assert decided == (["allow", "answered"] if comes_back else ["deny", "expired"])


def test_time_away_before_the_question_does_not_count(monkeypatch):
    from state import tool_approvals

    monkeypatch.setattr(tool_approvals, "_PARK_TIMEOUT_S", 0.8)

    async def run():
        sid = _id("v")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams._STREAMS[sid].left_at -= 60
        approval_id = tool_approvals.new_approval_id()
        slot = tool_approvals.begin_tool_decision("sess", approval_id)
        waiting = asyncio.ensure_future(
            asyncio.to_thread(tool_approvals.wait_tool_decision, slot, approval_id)
        )
        await asyncio.sleep(0.7)
        answered = tool_approvals.resolve_tool_decision(approval_id, "allow", session_id = "sess")
        return answered, await waiting

    answered, decision = asyncio.run(run())
    assert answered and decision == "allow"


def test_a_closed_connection_is_noticed_while_the_reply_says_nothing():
    from routes.inference import _SameTaskStreamingResponse

    async def run():
        sid = _id("w")
        assert resumable_streams.reserve(sid, OWNER)
        go_on, closed, sent = asyncio.Event(), asyncio.Event(), []

        async def body():
            yield "one"
            await go_on.wait()
            yield "two"

        async def receive():
            await closed.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        response = resumable_streams.wrap(
            sid,
            _SameTaskStreamingResponse(
                body(), media_type = "text/event-stream", headers = {"X-A": "b"}
            ),
        )
        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        served = asyncio.ensure_future(response(scope, receive, send))
        await asyncio.sleep(0.1)
        stream = resumable_streams._STREAMS[sid]
        assert stream.readers == 1
        closed.set()
        await asyncio.wait_for(served, 5)
        assert stream.readers == 0 and not stream.done
        go_on.set()
        await asyncio.wait_for(stream.task, 5)
        return sent, bytes(stream.data)

    sent, kept = asyncio.run(run())
    headers = dict(sent[0]["headers"])
    assert headers[b"x-a"] == b"b" and headers[b"content-type"].startswith(b"text/event-stream")
    assert kept == b"onetwo"
