# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A leader that leaves before the call lets its followers coalesce again; a member stopped just before the call is
not rendered; the idle path stays a direct dispatch."""

from __future__ import annotations

import asyncio

import pytest

from core.inference import diffusion_batch_trace as trace
from core.inference import image_request_batching as batching


@pytest.fixture(autouse = True)
def _fresh():
    trace.reset()
    batching._OPEN.clear()
    yield
    batching._OPEN.clear()


def _recorder(calls):
    async def run_batch(
        prompts,
        seeds,
        owners = None,
    ):
        calls.append(list(prompts))
        return {"images": list(prompts), "seeds": list(seeds), "seed": seeds[0]}

    return run_batch


async def _settle(ticks = 10):
    for _ in range(ticks):
        await asyncio.sleep(0.01)


def test_a_leader_cancelled_while_waiting_lets_its_followers_render_as_one_call():
    rendering = {"on": True}
    calls: list = []
    run_batch = _recorder(calls)

    async def run():
        def start(prompt, owner):
            return asyncio.ensure_future(
                batching.generate(
                    "k",
                    prompt,
                    1,
                    None,
                    busy = lambda: rendering["on"],
                    run_batch = run_batch,
                    owner = owner,
                )
            )

        leader = start("lead", "alice")
        await _settle()
        followers = [start(p, o) for p, o in (("a", "bob"), ("b", "carol"), ("c", "dave"))]
        await _settle()
        leader.cancel()
        await _settle()
        rendering["on"] = False
        with pytest.raises(asyncio.CancelledError):
            await leader
        return await asyncio.gather(*followers)

    results = asyncio.run(run())
    assert calls == [["a", "b", "c"]]
    assert [r["images"] for r in results] == [["a"], ["b"], ["c"]]
    assert all(r["coalesced_batch_size"] == 3 for r in results)
    assert trace.snapshot()["fallbacks"].get("render failed, retried alone", 0) == 0


def test_a_follower_stopped_just_before_the_call_is_not_rendered(monkeypatch):
    # Followers would only notice a stop on their next tick: make that tick never come before the call.
    monkeypatch.setattr(batching, "POLL_S", 30.0)
    rendering = {"on": True}
    stopped = {"b": False}
    calls: list = []
    run_batch = _recorder(calls)

    async def run():
        go = asyncio.Event()

        async def wait():
            await go.wait()

        def check_for(prompt):
            def check():
                if stopped.get(prompt):
                    raise RuntimeError("stopped")

            return check

        def start(prompt):
            return asyncio.ensure_future(
                batching.generate(
                    "k",
                    prompt,
                    1,
                    None,
                    busy = lambda: rendering["on"],
                    run_batch = run_batch,
                    check = check_for(prompt),
                    wait = wait,
                    owner = prompt,
                )
            )

        tasks = [start("lead")]
        await _settle()
        tasks += [start("a"), start("b")]
        await _settle()
        stopped["b"] = True
        rendering["on"] = False
        go.set()
        return await asyncio.gather(*tasks, return_exceptions = True)

    lead, a, b = asyncio.run(run())
    assert calls == [["lead", "a"]]
    assert lead["images"] == ["lead"] and a["images"] == ["a"]
    assert isinstance(b, RuntimeError) and str(b) == "stopped"


def test_a_lone_request_on_a_free_slot_returns_without_awaiting(monkeypatch):
    async def never(*_a, **_k):
        raise AssertionError("the idle path waited")

    monkeypatch.setattr(asyncio, "sleep", never)

    async def run():
        coro = batching.generate(
            "k",
            "a fox",
            1,
            None,
            busy = lambda: False,
            run_batch = never,
            wait = never,
            check = lambda: None,
        )
        # One step, no suspension: the free slot dispatches at once.
        with pytest.raises(StopIteration) as done:
            coro.send(None)
        return done.value.value

    assert asyncio.run(run()) is None
    snap = trace.snapshot()
    assert snap["fallbacks"] == {"slot free": 1}
    assert "led" not in snap["counts"] and not batching._OPEN


def test_a_shared_leader_error_still_reaches_its_own_account_followers():
    rendering = {"on": True}
    fail = {"on": False}
    calls: list = []
    run_batch = _recorder(calls)

    def shared(exc):
        return isinstance(exc, RuntimeError) and str(exc) == "cancelled"

    def leader_busy():
        if fail["on"]:
            raise RuntimeError("cancelled")
        return rendering["on"]

    async def run():
        def start(prompt, owner, busy):
            return asyncio.ensure_future(
                batching.generate(
                    "k",
                    prompt,
                    1,
                    None,
                    busy = busy,
                    run_batch = run_batch,
                    owner = owner,
                    shared_outcome = shared,
                )
            )

        follower_busy = lambda: rendering["on"]
        tasks = [start("lead", "alice", leader_busy)]
        await _settle()
        tasks += [
            start("mine", "alice", follower_busy),
            start("x", "bob", follower_busy),
            start("y", "carol", follower_busy),
        ]
        await _settle()
        fail["on"] = True
        await _settle()
        rendering["on"] = False
        return await asyncio.gather(*tasks, return_exceptions = True)

    lead, mine, x, y = asyncio.run(run())
    assert isinstance(lead, RuntimeError) and str(lead) == "cancelled"
    assert isinstance(mine, RuntimeError) and str(mine) == "cancelled"
    # Another account never sees the leader's error.
    for other in (x, y):
        assert not isinstance(other, BaseException)
    assert all("lead" not in call and "mine" not in call for call in calls)


def test_a_blank_follower_does_not_lead_the_rejoin_after_the_leader_leaves():
    rendering = {"on": True}
    calls: list = []
    run_batch = _recorder(calls)

    async def run():
        def start(prompt, owner):
            return asyncio.ensure_future(
                batching.generate(
                    "k",
                    prompt,
                    1,
                    None,
                    busy = lambda: rendering["on"],
                    run_batch = run_batch,
                    owner = owner,
                )
            )

        leader = start("lead", "alice")
        await _settle()
        followers = [start(p, o) for p, o in (("   ", "bob"), ("a", "carol"), ("b", "dave"))]
        await _settle()
        leader.cancel()
        await _settle()
        rendering["on"] = False
        with pytest.raises(asyncio.CancelledError):
            await leader
        return await asyncio.gather(*followers)

    blank, a, b = asyncio.run(run())
    assert blank is None
    assert calls == [["a", "b"]]
    assert a["images"] == ["a"] and b["images"] == ["b"]
