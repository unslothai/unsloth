# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A hold keeps everyone else out of the model gates while the holder's own nested requests pass."""

import asyncio
import threading

from core.inference import llama_keepwarm, swap_hold
from core.inference.swap_hold import SwapLock, hold


def _outside(fn):
    """``fn`` in a thread, whose context holds nothing."""
    out = []
    thread = threading.Thread(target = lambda: out.append(fn()))
    thread.start()
    thread.join()
    return out[0]


def test_the_holder_passes_and_others_do_not():
    lock = SwapLock()

    async def run():
        async with hold([lock], threading.Event(), 1):
            with lock, lock:
                assert not lock.locked()
            assert await asyncio.to_thread(lock.acquire, False)
            lock.release()
            assert _outside(lock.locked)
            assert not _outside(lambda: lock.acquire(blocking = False))
        assert not lock.locked()

    asyncio.run(run())


def test_it_takes_every_lock_or_none():
    first, second = SwapLock(), SwapLock()

    async def run():
        second.acquire()
        async with hold([first, second], threading.Event(), 0.1) as held:
            assert held is None and not first.locked()
        stop = threading.Event()
        stop.set()
        async with hold([first, second], stop, 60) as held:
            assert held is None
        assert not first.locked()
        second.release()

    asyncio.run(run())


def test_work_that_outlives_the_hold_waits_like_anyone_else():
    lock = SwapLock()

    async def run():
        entered, go = asyncio.Event(), asyncio.Event()

        async def outlives():
            lock.acquire()
            entered.set()
            await go.wait()
            # Taken under the hold, so not the lock another request has by now.
            lock.release()
            return lock.locked(), lock.acquire(blocking = False)

        async with hold([lock], threading.Event(), 1):
            task = asyncio.ensure_future(outlives())
            await entered.wait()
        assert lock.acquire(blocking = False)
        go.set()
        assert await task == (True, False)
        lock.release()

    asyncio.run(run())


def test_a_lock_given_up_early_is_everyones_again():
    chat, media = SwapLock(), SwapLock()

    async def run():
        async with hold([chat, media], threading.Event(), 1) as held:
            held.let_go([chat])
            assert not _outside(chat.locked) and _outside(media.locked)
            assert _outside(lambda: chat.acquire(blocking = False))
            assert chat.locked() and not swap_hold.covers(chat) and swap_hold.active()
        assert chat.locked() and not media.locked()
        chat.release()

    asyncio.run(run())


def test_a_nested_switch_does_not_wait_for_a_request_that_waits_for_the_hold():
    from routes import inference
    async def run():
        waiting = asyncio.Event()

        async def other_switch():
            async with inference._auto_switch_lock():
                waiting.set()
                await inference._acquire_swap_gate()
                inference._auto_switch_process_lock.release()

        other = asyncio.ensure_future(other_switch())
        gates = (inference._auto_switch_process_lock, llama_keepwarm._load_lock)
        async with hold(gates, threading.Event(), 1):
            await waiting.wait()

            async def nested():
                async with inference._auto_switch_lock():
                    await inference._acquire_swap_gate()
                    try:
                        async with llama_keepwarm.model_load_gate():
                            return not other.done()
                    finally:
                        inference._auto_switch_process_lock.release()

            assert await asyncio.wait_for(nested(), 5)
        await asyncio.wait_for(other, 5)

    asyncio.run(run())
