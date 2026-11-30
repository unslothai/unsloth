# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A finished image's persist waits for the next queued render's first denoise step (wait_render_host)."""

from __future__ import annotations

import threading
import time

import pytest

from core.inference.diffusion import DiffusionBackend

pytestmark = pytest.mark.timeout(60)


def _hold_slot(backend, cancel, entered, release):
    with backend._generation_slot(cancel):
        entered.set()
        release.wait(10)


def _timed_wait(backend, timeout, out):
    t0 = time.monotonic()
    out["returned"] = backend.wait_render_host(timeout)
    out["wall"] = time.monotonic() - t0


def test_no_render_in_the_slot_returns_at_once():
    backend = DiffusionBackend()
    t0 = time.monotonic()
    assert backend.wait_render_host(2.0) < 0.05
    assert time.monotonic() - t0 < 0.05


def test_zero_timeout_never_waits():
    backend = DiffusionBackend()
    cancel, entered, release = threading.Event(), threading.Event(), threading.Event()
    holder = threading.Thread(
        target = _hold_slot, args = (backend, cancel, entered, release), daemon = True
    )
    holder.start()
    assert entered.wait(10)
    try:
        assert backend.wait_render_host(0) == 0.0
    finally:
        release.set()
        holder.join(10)


def test_waits_until_the_admitted_render_issues_its_first_step():
    backend = DiffusionBackend()
    cancel, entered, release = threading.Event(), threading.Event(), threading.Event()
    holder = threading.Thread(
        target = _hold_slot, args = (backend, cancel, entered, release), daemon = True
    )
    holder.start()
    assert entered.wait(10)
    out: dict = {}
    waiter = threading.Thread(target = _timed_wait, args = (backend, 5.0, out), daemon = True)
    waiter.start()
    time.sleep(0.3)
    assert waiter.is_alive(), "the persist went ahead while the next render had not stepped"
    backend._set_prelaunch(cancel, False)  # what the render's first step callback does
    waiter.join(5)
    try:
        assert not waiter.is_alive()
        assert 0.25 <= out["wall"] < 1.5
        # Stepped: a later persist does not wait while the render keeps the slot.
        assert backend.wait_render_host(2.0) < 0.05
    finally:
        release.set()
        holder.join(10)


def test_the_wait_is_bounded_when_the_render_never_steps():
    backend = DiffusionBackend()
    cancel, entered, release = threading.Event(), threading.Event(), threading.Event()
    holder = threading.Thread(
        target = _hold_slot, args = (backend, cancel, entered, release), daemon = True
    )
    holder.start()
    assert entered.wait(10)
    try:
        t0 = time.monotonic()
        waited = backend.wait_render_host(0.3)
        assert 0.28 <= waited < 1.0
        assert time.monotonic() - t0 < 1.0
    finally:
        release.set()
        holder.join(10)


def test_leaving_the_slot_without_a_step_ends_the_wait():
    backend = DiffusionBackend()
    cancel, entered, release = threading.Event(), threading.Event(), threading.Event()
    holder = threading.Thread(
        target = _hold_slot, args = (backend, cancel, entered, release), daemon = True
    )
    holder.start()
    assert entered.wait(10)
    out: dict = {}
    waiter = threading.Thread(target = _timed_wait, args = (backend, 5.0, out), daemon = True)
    waiter.start()
    time.sleep(0.2)
    release.set()  # a failed or cancelled render exits before any step
    holder.join(10)
    waiter.join(5)
    assert not waiter.is_alive()
    assert out["wall"] < 1.5
    assert not backend._prelaunch


def test_the_hand_off_to_a_queued_render_counts_as_not_stepped():
    """Slot free for an instant while the next render's turn waits at the head: the persist still waits."""
    backend = DiffusionBackend()
    turn = backend.reserve_slot_turn()
    backend._unclaimed_turns.discard(turn)  # claimed: a generation is about to take it
    try:
        assert backend.wait_render_host(0.2) >= 0.18
    finally:
        backend.release_slot_turn(turn)
    assert backend.wait_render_host(2.0) < 0.05


def test_an_unclaimed_reserved_turn_does_not_hold_a_persist():
    backend = DiffusionBackend()
    turn = (
        backend.reserve_slot_turn()
    )  # a coalescing leader's reservation: no render is about to start
    try:
        assert backend.wait_render_host(2.0) < 0.05
    finally:
        backend.release_slot_turn(turn)


def test_fifo_order_is_unchanged_by_the_prelaunch_bookkeeping():
    backend = DiffusionBackend()
    order: list = []
    gate = threading.Event()
    first_in = threading.Event()

    def run(i):
        with backend._generation_slot(threading.Event()):
            if i == 0:
                first_in.set()
                gate.wait(10)
            order.append(i)

    threads = [threading.Thread(target = run, args = (0,), daemon = True)]
    threads[0].start()
    assert first_in.wait(10)
    for i in range(1, 4):
        th = threading.Thread(target = run, args = (i,), daemon = True)
        th.start()
        threads.append(th)
        time.sleep(0.15)  # arrival order
    gate.set()
    for th in threads:
        th.join(10)
    assert order == [0, 1, 2, 3]
    assert not backend._prelaunch


def test_a_backend_built_without_init_never_waits():
    """Test doubles made with __new__ carry none of the bookkeeping: the hooks are no-ops, nothing raises."""
    backend = DiffusionBackend.__new__(DiffusionBackend)
    backend._set_prelaunch(threading.Event(), True)
    assert backend.wait_render_host(2.0) == 0.0
