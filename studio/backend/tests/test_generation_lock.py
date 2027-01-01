# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
from core.inference.generation_ticket import (
    GenerationTicket,
    generation_lock,
    generation_ticket,
)


def _enter(
    lock,
    ticket = None,
    entered = None,
):
    def run():
        with generation_lock(lock):
            if entered is not None:
                entered.append(True)

    if ticket is None:
        return run()
    with generation_ticket(ticket):
        return run()


def test_a_stopped_ticket_leaves_the_wait_and_the_holder_keeps_the_lock():
    lock = threading.Lock()
    ticket = GenerationTicket()
    entered = []
    with ThreadPoolExecutor(max_workers = 1) as pool, lock:
        waiting = pool.submit(_enter, lock, ticket, entered)
        time.sleep(0.25)
        assert not waiting.done()
        ticket.stop()
        started = time.monotonic()
        with pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
            waiting.result(timeout = 3)
        assert time.monotonic() - started < 1
        assert lock.locked()
    assert not entered and not lock.locked()


def test_stop_arriving_at_the_handoff_does_not_run_the_body():
    lock = threading.Lock()
    ticket = GenerationTicket()
    ticket.stop()
    entered = []
    with pytest.raises(RuntimeError, match = DIFFUSION_CANCELLED_MSG):
        _enter(lock, ticket, entered)
    assert not entered and not lock.locked()


def test_callers_without_a_ticket_or_with_the_switch_off_wait_for_the_holder(monkeypatch):
    lock = threading.Lock()
    stopped = GenerationTicket()
    stopped.stop()
    for ticket, switch in ((None, "1"), (stopped, "0")):
        monkeypatch.setenv("UNSLOTH_IMAGE_INTERRUPTIBLE_LOCK", switch)
        entered = []
        with ThreadPoolExecutor(max_workers = 1) as pool:
            lock.acquire()
            waiting = pool.submit(_enter, lock, ticket, entered)
            time.sleep(0.3)
            assert not waiting.done()
            lock.release()
            waiting.result(timeout = 3)
        assert entered == [True] and not lock.locked()


def test_the_lock_is_released_when_the_body_raises():
    lock = threading.Lock()
    with generation_ticket(GenerationTicket()):
        with pytest.raises(ValueError):
            with generation_lock(lock):
                raise ValueError("boom")
    assert not lock.locked()
