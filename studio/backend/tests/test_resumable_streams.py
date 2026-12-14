# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from starlette.responses import StreamingResponse

from state import resumable_streams

OWNER = ("acct", "alice")


@pytest.fixture(autouse = True)
def _fresh_registry(monkeypatch):
    # Ids repeat across tests and finished streams are kept for minutes, so each test starts empty.
    monkeypatch.setattr(resumable_streams, "_STREAMS", {})
    monkeypatch.setattr(resumable_streams, "_STOPPED_EARLY", {})
    # These generators have no disconnect watcher, so a Stop ends them through the backstop.
    monkeypatch.setattr(resumable_streams, "_STOP_GRACE_S", 0.0)


def _id(ch: str) -> str:
    return ch * 32


def _attach(sid, body):
    return resumable_streams.wrap(sid, StreamingResponse(body)).body_iterator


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
    finally:
        log.append("closed")


def test_generation_outlives_its_connection_and_resumes_from_offset():
    async def run():
        log = []
        sid = _id("c")
        assert resumable_streams.reserve(sid, OWNER)
        live = _attach(sid, _reply(["data: a\n\n", "data: b\n\n", "data: [DONE]\n\n"], log))
        first = await live.__anext__()
        await live.aclose()  # the phone drops the connection
        await resumable_streams._STREAMS[sid].task
        rest = resumable_streams.resume(sid, OWNER, len(first))
        return first, b"".join([c async for c in rest]), log

    first, rest, log = asyncio.run(run())
    assert first + rest == b"data: a\n\ndata: b\n\ndata: [DONE]\n\n"
    # Finished with nothing left reads as gone, so a tab stops retrying.
    assert resumable_streams.resume(_id("c"), OWNER, len(first + rest)) is resumable_streams.ENDED
    assert log == ["finished", "closed"]


def test_the_resume_route_tells_a_reply_read_to_its_end_from_one_it_no_longer_has(monkeypatch):
    from fastapi import HTTPException

    import routes.inference as inference

    monkeypatch.setattr(inference, "current_account_id", lambda: OWNER[0])

    async def run():
        sid = _id("b")
        assert resumable_streams.reserve(sid, OWNER)
        stream = resumable_streams._STREAMS[sid]
        _attach(sid, _reply(["data: x\n\n"], []))
        await stream.task
        ended = await inference.resume_chat_completions(sid, stream.end, OWNER[1])
        try:
            await inference.resume_chat_completions(_id("z"), 0, OWNER[1])
        except HTTPException as exc:
            return ended.status_code, exc.status_code

    # 204: read to its end. 404: expired or evicted, so a tool round's earlier finish_reason
    # cannot pass for the end of the turn.
    assert asyncio.run(run()) == (204, 404)


def test_resume_is_scoped_to_its_owner_and_known_bytes():
    async def run():
        sid = _id("d")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: x\n\n"], []))
        await resumable_streams._STREAMS[sid].task
        return (
            resumable_streams.resume(sid, ("acct", "mallory"), 0),
            resumable_streams.resume(sid, OWNER, 10_000),
            resumable_streams.resume(_id("z"), OWNER, 0),
        )

    assert asyncio.run(run()) == (None, None, None)


def test_logout_cancels_and_closes_the_generation():
    async def run():
        log = []
        gate = asyncio.Event()
        sid = _id("e")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: a\n\n"], log, gate))
        await asyncio.sleep(0)
        assert resumable_streams.cancel_owner(("acct", "bob")) == 0
        assert resumable_streams.cancel_owner(OWNER) == 1
        try:
            await resumable_streams._STREAMS[sid].task
        except asyncio.CancelledError:
            pass
        return log, resumable_streams._STREAMS[sid].done

    log, done = asyncio.run(run())
    assert log == ["closed"]
    assert done


def test_only_live_streams_count_against_the_cap(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_STREAMS", {})
    monkeypatch.setattr(resumable_streams, "_MAX_LIVE", 2)
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT", 3)
    assert resumable_streams.reserve(_id("p"), OWNER)
    assert not resumable_streams.reserve(_id("p"), OWNER)
    assert resumable_streams.reserve(_id("q"), OWNER)
    assert not resumable_streams.reserve(_id("r"), OWNER)
    resumable_streams.release(_id("p"))
    resumable_streams.release(_id("q"))
    assert resumable_streams.reserve(_id("r"), OWNER)
    assert resumable_streams.reserve(_id("s"), OWNER)
    # Past _MAX_KEPT the oldest finished reply goes first.
    assert set(resumable_streams._STREAMS) == {_id("q"), _id("r"), _id("s")}


def test_only_well_formed_ids_are_accepted():
    assert resumable_streams.valid_id(_id("g"))
    assert not resumable_streams.valid_id("short")
    assert not resumable_streams.valid_id("../" + "a" * 30)
    assert not resumable_streams.valid_id(None)


def test_explicit_cancel_is_owner_scoped_and_stops_the_generation():
    async def run():
        log = []
        gate = asyncio.Event()
        sid = _id("h")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: a\n\n"], log, gate))
        await asyncio.sleep(0)
        assert not resumable_streams.cancel(sid, ("acct", "mallory"))
        assert resumable_streams.cancel(sid, OWNER)
        try:
            await resumable_streams._STREAMS[sid].task
        except asyncio.CancelledError:
            pass
        return log

    assert asyncio.run(run()) == ["closed"]


def test_a_stop_before_the_stream_starts_still_releases_everything():
    from core.inference import llama_keepwarm

    async def run():
        cleaned = []

        async def cleanup():
            cleaned.append(True)

        sid = _id("i")
        assert resumable_streams.reserve(sid, OWNER)
        assert resumable_streams.cancel(sid, OWNER)
        pending = llama_keepwarm._pending
        response = StreamingResponse(_reply(["data: a\n\n"], []))
        response._unstarted_cleanup = cleanup
        resumable_streams.wrap(sid, response)
        await resumable_streams._STREAMS[sid].task
        stream = resumable_streams._STREAMS[sid]
        return stream.done, stream.data, cleaned, llama_keepwarm._pending - pending

    done, data, cleaned, pending = asyncio.run(run())
    assert done and data == b"" and cleaned == [True] and pending == 0


def test_a_remote_provider_stream_stays_out_of_local_activity():
    from core.inference import llama_keepwarm
    async def run():
        sid = _id("o")
        assert resumable_streams.reserve(sid, OWNER)
        gate = asyncio.Event()
        pending = llama_keepwarm._pending
        scope = {llama_keepwarm._UNTRACKED_SCOPE_KEY: True}
        resumable_streams.wrap(sid, StreamingResponse(_reply(["data: a\n\n"], [], gate)), scope)
        held = llama_keepwarm._pending - pending
        gate.set()
        await resumable_streams._STREAMS[sid].task
        return held

    assert asyncio.run(run()) == 0


def test_a_tab_that_lost_the_first_response_follows_the_reservation():
    async def run():
        sid = _id("j")
        assert resumable_streams.reserve(sid, OWNER)
        early = resumable_streams.resume(sid, OWNER, 0)
        waiting = asyncio.ensure_future(early.__anext__())
        await asyncio.sleep(0)
        _attach(sid, _reply(["data: a\n\n", "data: [DONE]\n\n"], []))
        first = await waiting
        rest = b"".join([c async for c in early])
        # A reservation whose request produced no stream ends its follower instead of hanging it.
        other = _id("k")
        assert resumable_streams.reserve(other, OWNER)
        orphan = resumable_streams.resume(other, OWNER, 0)
        resumable_streams.release(other)
        return first + rest, [c async for c in orphan]

    body, orphan = asyncio.run(run())
    assert body == b"data: a\n\ndata: [DONE]\n\n"
    assert orphan == []


def test_the_producer_owns_pre_start_cleanup_and_the_activity_hold():
    from core.inference import llama_keepwarm

    async def run():
        cleaned = []

        async def cleanup():
            cleaned.append(True)

        async def body():
            yield "data: a\n\n"

        sid = _id("m")
        assert resumable_streams.reserve(sid, OWNER)
        response = StreamingResponse(body())
        response._unstarted_cleanup = cleanup
        pending = llama_keepwarm._pending + llama_keepwarm._inflight
        resumable_streams.wrap(sid, response)
        held = llama_keepwarm._pending + llama_keepwarm._inflight - pending
        # The HTTP follower can no longer run it if its first send fails.
        assert response._unstarted_cleanup is None
        await resumable_streams._STREAMS[sid].task
        produced = list(cleaned)

        sid2 = _id("n")
        assert resumable_streams.reserve(sid2, OWNER)
        empty = StreamingResponse(_reply([], []))
        empty._unstarted_cleanup = cleanup
        resumable_streams.wrap(sid2, empty)
        await resumable_streams._STREAMS[sid2].task
        return held, llama_keepwarm._pending + llama_keepwarm._inflight - pending, produced, cleaned

    held, after, produced, cleaned = asyncio.run(run())
    assert held == 1 and after == 0
    assert produced == []
    assert cleaned == [True]


def test_finished_replies_expire_without_another_turn(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_KEEP_AFTER_DONE_S", 0.05)

    async def run():
        sid = _id("t")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, _reply(["data: a\n\n"], []))
        await resumable_streams._STREAMS[sid].task
        await asyncio.sleep(1.2)
        return sid in resumable_streams._STREAMS, resumable_streams.resume(sid, OWNER, 0)

    kept, resumed = asyncio.run(run())
    assert not kept and resumed is None


def test_a_stop_that_beats_its_post_keeps_that_post_cancellable(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_STOPPED_EARLY", {})
    sid = _id("u")
    assert not resumable_streams.cancel(sid, OWNER)
    assert not resumable_streams.reserve(sid, OWNER)
    assert resumable_streams.reserve(_id("v"), OWNER)
    resumable_streams.release(_id("v"))


def test_a_stop_before_the_first_scheduling_step_still_finishes():
    from core.inference import llama_keepwarm

    async def run():
        sid = _id("w")
        assert resumable_streams.reserve(sid, OWNER)
        before = (llama_keepwarm._pending, llama_keepwarm._inflight)
        resumable_streams.wrap(sid, StreamingResponse(_reply(["data: a\n\n"], [])))
        running = llama_keepwarm._inflight - before[1]
        resumable_streams.cancel(sid, OWNER)  # no await between wrap and cancel
        await resumable_streams._STREAMS[sid].task
        after = (llama_keepwarm._pending, llama_keepwarm._inflight)
        return running, resumable_streams._STREAMS[sid].done, before, after

    running, done, before, after = asyncio.run(run())
    # Counted as active (not just pending) while it runs, and fully released after a pre-start Stop.
    assert running == 1 and done and before == after


def test_an_attached_generation_is_counted_once_and_stays_counted_for_its_tools():
    from core.inference import llama_keepwarm

    async def run():
        seen = []

        async def body():
            seen.append(llama_keepwarm.current_request_counted())
            yield "data: a\n\n"

        before = llama_keepwarm._inflight
        # The middleware has counted this request.
        llama_keepwarm._note_pending()
        llama_keepwarm._note_start()
        scope = {llama_keepwarm._TRACKED_SCOPE_KEY: True, "path": "/v1/chat/completions"}
        sid = _id("x")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(body()), scope)
        during = llama_keepwarm._inflight - before
        await resumable_streams._STREAMS[sid].task
        return during, llama_keepwarm._inflight - before, scope, seen

    during, after, scope, seen = asyncio.run(run())
    from core.inference import llama_keepwarm

    assert during == 1
    # The request no longer counts it, so the middleware's end does not decrement again, but it is
    # not untracked: a fully delivered reply still claims the model slot.
    assert after == 0 and scope.get(llama_keepwarm._COUNT_TRANSFERRED_SCOPE_KEY)
    assert not scope.get(llama_keepwarm._UNTRACKED_SCOPE_KEY)
    assert seen == [True]


def test_a_transferred_request_leaves_the_slot_claim_to_its_producer(monkeypatch):
    from core.inference import llama_keepwarm

    claims = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))

    async def app(scope, receive, send):
        llama_keepwarm.transfer_request_count(scope)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok", "more_body": False})

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        pass

    before = (llama_keepwarm._pending, llama_keepwarm._inflight)
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
    asyncio.run(llama_keepwarm.LlamaKeepWarmMiddleware(app)(scope, _receive, _send))
    # A follower draining after the producer claimed must not claim again over a preview since.
    assert claims == []
    assert (llama_keepwarm._pending, llama_keepwarm._inflight) == before


def test_a_repeated_stop_does_not_interrupt_the_generators_teardown():
    async def run():
        log = []

        async def body():
            try:
                yield "data: a\n\n"
                await asyncio.Event().wait()
            finally:
                # Teardown that awaits, like the SF stream closing its watcher before releasing trackers.
                await asyncio.sleep(0.05)
                log.append("released")

        sid = _id("r")
        assert resumable_streams.reserve(sid, OWNER)
        _attach(sid, body())
        stream = resumable_streams._STREAMS[sid]
        while not stream.data:
            await asyncio.sleep(0)
        assert resumable_streams.cancel(sid, OWNER)
        await asyncio.sleep(0.01)
        resumable_streams.cancel(sid, OWNER)  # a retried DELETE, or logout after Stop
        await asyncio.gather(stream.task, return_exceptions = True)
        return log

    assert asyncio.run(run()) == ["released"]


def test_a_reply_finished_without_its_post_still_claims_the_model_slot(monkeypatch):
    from core.inference import llama_keepwarm

    claims = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))

    async def run():
        sid = _id("o")
        assert resumable_streams.reserve(sid, OWNER)
        # The POST's connection is gone: nobody reads the follower, so its middleware never claims.
        resumable_streams.wrap(sid, StreamingResponse(_reply(["data: a\n\n"], [])))
        await resumable_streams._STREAMS[sid].task
        stopped = _id("p")
        assert resumable_streams.reserve(stopped, OWNER)
        resumable_streams.wrap(stopped, StreamingResponse(_reply(["data: a\n\n"], [])))
        resumable_streams.cancel(stopped, OWNER)
        await resumable_streams._STREAMS[stopped].task

    asyncio.run(run())
    # Only the completed reply claims; a stopped one does not.
    assert claims == [1]


def test_a_stopped_reply_does_not_let_its_attached_post_claim_the_slot(monkeypatch):
    from core.inference import llama_keepwarm

    claims = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))

    async def app(scope, receive, send):
        sid = _id("q")
        assert resumable_streams.reserve(sid, OWNER)
        response = resumable_streams.wrap(
            sid, StreamingResponse(_reply(["data: a\n\n"] * 3, [], asyncio.Event())), scope
        )
        stream = resumable_streams._STREAMS[sid]
        await asyncio.sleep(0)
        resumable_streams.cancel(sid, OWNER)
        await response(scope, receive, send)
        assert stream.done

    async def _receive():
        await asyncio.Event().wait()

    async def _send(message):
        pass

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
    asyncio.run(llama_keepwarm.LlamaKeepWarmMiddleware(app)(scope, _receive, _send))
    assert claims == []


def test_a_dropped_post_keeps_its_generation_admitted_until_the_reply_ends(monkeypatch):
    from core.inference import llama_keepwarm

    monkeypatch.setattr(llama_keepwarm, "_admitted_inference", 0)
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: None)
    gate = asyncio.Event()
    seen = {}

    async def app(scope, receive, send):
        llama_keepwarm.note_admitted_inference(scope)  # the model check admitted this turn
        sid = _id("a")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(_reply(["data: a\n\n"], [], gate)), scope)
        seen["stream"] = resumable_streams._STREAMS[sid]
        # The phone drops the POST before reading anything.

    async def _receive():
        await asyncio.Event().wait()

    async def _send(message):
        pass

    async def run():
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
        await llama_keepwarm.LlamaKeepWarmMiddleware(app)(scope, _receive, _send)
        # A public preview of the same checkpoint must still see a Studio turn generating.
        during = llama_keepwarm.other_admitted_inference_count()
        gate.set()
        await seen["stream"].task
        return during, llama_keepwarm.other_admitted_inference_count()

    assert asyncio.run(run()) == (1, 0)


def test_a_failed_reply_marks_the_request_scope_the_middleware_reads(monkeypatch):
    from core.inference import llama_keepwarm

    claims = []
    monkeypatch.setattr(llama_keepwarm, "_claim_non_preview_slot", lambda: claims.append(1))

    async def run():
        async def body():
            llama_keepwarm.mark_current_response_failed()
            yield "data: error\n\n"

        scope = {llama_keepwarm._TRACKED_SCOPE_KEY: True, "path": "/v1/chat/completions"}
        llama_keepwarm._note_pending()
        llama_keepwarm._note_start()
        sid = _id("f")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(body()), scope)
        await resumable_streams._STREAMS[sid].task
        return scope

    scope = asyncio.run(run())
    # Else the 200 SSE end claims the slot and clears preview ownership after a failed turn.
    assert scope.get(llama_keepwarm._RESPONSE_FAILED_SCOPE_KEY)
    assert claims == []


def test_replay_memory_is_bounded_per_stream_and_across_kept_replies(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 64)
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT_BYTES", 100)

    async def run():
        sid = _id("m")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(_reply(["x" * 10] * 20, [])))
        stream = resumable_streams._STREAMS[sid]
        await stream.task
        kept = len(stream.data)
        # Too far behind what is kept: an explicit error, never a clean end that could read as done.
        lost = b"".join([chunk async for chunk in resumable_streams.resume(sid, OWNER, 0)])
        tail = resumable_streams.resume(sid, OWNER, stream.end - 10)
        rest = b"".join([chunk async for chunk in tail])

        later = _id("n")
        assert resumable_streams.reserve(later, OWNER)
        resumable_streams.wrap(later, StreamingResponse(_reply(["y" * 60], [])))
        await resumable_streams._STREAMS[later].task
        # Together over the kept budget: the next sweep drops the older reply first.
        assert resumable_streams.reserve(_id("s"), OWNER)
        return kept, stream.end, lost, rest, sid in resumable_streams._STREAMS, later

    kept, end, lost, rest, older_kept, later = asyncio.run(run())
    assert kept <= 64 and end == 200
    assert lost == resumable_streams._EVICTED_FRAME and b'"error"' in lost and rest == b"x" * 10
    assert not older_kept and later in resumable_streams._STREAMS


def test_a_frame_larger_than_the_replay_cap_still_reaches_its_reader(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 64)

    async def run():
        sid = _id("i")
        assert resumable_streams.reserve(sid, OWNER)
        # A small frame then one bigger than the cap, like an inline generated image.
        body = _attach(sid, _reply(["a" * 10, "b" * 200], []))
        return b"".join([chunk async for chunk in body])

    assert asyncio.run(run()) == b"a" * 10 + b"b" * 200


def test_a_stop_during_the_generators_teardown_lets_it_finish(monkeypatch):
    # A cancel_id stop ended the generation; the DELETE sent with it must not cut its teardown
    # (draining the worker thread, closing the generator) short.
    monkeypatch.setattr(resumable_streams, "_STOP_GRACE_S", 5.0)

    async def run():
        released = []
        tearing_down = asyncio.Event()

        async def body():
            try:
                yield "data: a\n\n"
            finally:
                # Ended by a cancel_id stop; its teardown awaits (closing the generation thread).
                tearing_down.set()
                await asyncio.sleep(0.05)
                released.append("generator")

        async def cleanup():
            released.append("cleanup")

        sid = _id("t")
        assert resumable_streams.reserve(sid, OWNER)
        response = StreamingResponse(body())
        response._unstarted_cleanup = cleanup
        resumable_streams.wrap(sid, response)
        await tearing_down.wait()
        resumable_streams.cancel(sid, OWNER)  # the DELETE arriving right after
        task = resumable_streams._STREAMS[sid].task
        await asyncio.gather(task, return_exceptions = True)
        return released, task.cancelled()

    assert asyncio.run(run()) == (["generator"], False)


def test_a_stop_while_generating_ends_the_generator_at_its_next_yield(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_STOP_GRACE_S", 60.0)

    async def run():
        log = []
        more = asyncio.Event()

        async def body():
            try:
                yield "data: a\n\n"
                await more.wait()
                yield "data: b\n\n"
                log.append("kept going")
            except asyncio.CancelledError:
                log.append("cancel handler")
                raise

        sid = _id("x")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(body()))
        stream = resumable_streams._STREAMS[sid]
        while not stream.data:
            await asyncio.sleep(0)
        assert not resumable_streams.stopped(sid)
        assert resumable_streams.cancel(sid, OWNER)
        assert resumable_streams.stopped(sid)
        more.set()
        await asyncio.gather(stream.task, return_exceptions = True)
        return log, stream.task.cancelled(), stream.done

    assert asyncio.run(run()) == (["cancel handler"], False, True)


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
        plain = _DisconnectPolicyRequest(Request(), cancel_on_disconnect = False)
        return dropped, await request.is_disconnected(), await plain.is_disconnected()

    # A dropped connection alone never stops it; Stop does, the way a disconnect stops other streams.
    assert asyncio.run(run()) == (False, True, False)


def test_back_to_back_oversized_frames_all_reach_an_attached_reader(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 64)

    async def run():
        async def body():
            # No await between frames, like a provider flushing two buffered images.
            yield "a" * 200
            yield "b" * 200

        sid = _id("j")
        assert resumable_streams.reserve(sid, OWNER)
        return b"".join([chunk async for chunk in _attach(sid, body())])

    assert asyncio.run(run()) == b"a" * 200 + b"b" * 200


def test_finishing_enforces_the_kept_bytes_budget_without_more_traffic(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_KEPT_BYTES", 100)

    async def run():
        ids = [_id("k"), _id("l")]
        for sid in ids:
            assert resumable_streams.reserve(sid, OWNER)
        tasks = []
        for sid in ids:
            resumable_streams.wrap(sid, StreamingResponse(_reply(["z" * 80], [])))
            tasks.append(resumable_streams._STREAMS[sid].task)
            await tasks[-1]
        return [sid in resumable_streams._STREAMS for sid in ids]

    # No reserve or resume after either finished: the second's own finish evicted the older reply.
    assert asyncio.run(run()) == [False, True]


def test_a_stop_at_a_yield_reaches_the_generators_cancellation_handler():
    async def run():
        log = []

        async def body():
            try:
                yield "data: a\n\n"
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # Where a local stream finishes its API monitor row.
                log.append("cancel handler")
                raise

        sid = _id("u")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(body()))
        stream = resumable_streams._STREAMS[sid]
        while not stream.data:
            await asyncio.sleep(0)
        # The producer is in its post-append yield and the generator is suspended at its yield.
        resumable_streams.cancel(sid, OWNER)
        await asyncio.wait([stream.task])
        return log

    assert asyncio.run(run()) == ["cancel handler"]


def test_a_stopped_producer_does_not_keep_its_generators_locals_alive():
    import gc
    import weakref

    class Request:
        pass

    async def run():
        async def body():
            request = Request()
            ref.append(weakref.ref(request))
            yield "data: a\n\n"
            await asyncio.Event().wait()

        ref = []
        sid = _id("v")
        assert resumable_streams.reserve(sid, OWNER)
        resumable_streams.wrap(sid, StreamingResponse(body()))
        stream = resumable_streams._STREAMS[sid]
        while not stream.data:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        resumable_streams.cancel(sid, OWNER)
        # wait() does not read the outcome, as nothing in Studio does for a kept stream.
        await asyncio.wait([stream.task])
        await asyncio.sleep(0)
        gc.collect()
        return ref[0], sid in resumable_streams._STREAMS

    ref, kept = asyncio.run(run())
    assert kept and ref() is None


def test_a_live_reader_left_behind_gets_an_error_not_a_clean_end(monkeypatch):
    monkeypatch.setattr(resumable_streams, "_MAX_BUFFER", 64)

    async def run():
        sid = _id("w")
        assert resumable_streams.reserve(sid, OWNER)
        follower = _attach(sid, _reply(["x" * 40] * 6, []))
        first = await follower.__anext__()
        # The producer runs on while this reader stalls, past what the buffer keeps.
        await resumable_streams._STREAMS[sid].task
        rest = b"".join([chunk async for chunk in follower])
        return first, rest

    first, rest = asyncio.run(run())
    assert first == b"x" * 40 and rest == resumable_streams._EVICTED_FRAME


def test_a_producer_that_raises_ends_its_stream_with_an_error_not_a_clean_end():
    async def run():
        async def body():
            yield 'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
            raise RuntimeError("tool loop broke")

        sid = _id("x")
        assert resumable_streams.reserve(sid, OWNER)
        return b"".join([chunk async for chunk in _attach(sid, body())])

    out = asyncio.run(run())
    assert out.endswith(resumable_streams._FAILED_FRAME)
