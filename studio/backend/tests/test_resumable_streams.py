# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

from starlette.responses import StreamingResponse

from state import resumable_streams

OWNER = ("acct", "alice")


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
    assert log == ["finished", "closed"]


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


def test_reserve_refuses_a_taken_id_and_release_frees_it():
    sid = _id("f")
    assert resumable_streams.reserve(sid, OWNER)
    assert not resumable_streams.reserve(sid, OWNER)
    resumable_streams.release(sid)
    assert resumable_streams.reserve(sid, OWNER)
    resumable_streams.release(sid)


def test_only_well_formed_ids_are_accepted():
    assert resumable_streams.valid_id(_id("g"))
    assert not resumable_streams.valid_id("short")
    assert not resumable_streams.valid_id("../" + "a" * 30)
    assert not resumable_streams.valid_id(None)
