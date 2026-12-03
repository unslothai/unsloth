# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stall timeout applies only once stepping; a long load at step 0 must not end the live stream."""

import asyncio
import sys
import types

import pytest

if "structlog" not in sys.modules:

    class _DummyLogger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules["structlog"] = types.SimpleNamespace(
        BoundLogger = _DummyLogger,
        get_logger = lambda *args, **kwargs: _DummyLogger(),
    )

import routes.training as rt


class _Progress:
    def __init__(
        self,
        step = 0,
        total_steps = 1000,
    ):
        self.step = step
        self.total_steps = total_steps
        self.loss = None
        self.learning_rate = None
        self.epoch = None
        self.grad_norm = None
        self.num_tokens = None
        self.eval_loss = None
        self.elapsed_seconds = None
        self.eta_seconds = None


class _Backend:
    def __init__(
        self,
        *,
        active_polls,
        step_history = None,
        live_step = 0,
    ):
        self.current_job_id = "job-prep"
        self.step_history = list(step_history or [])
        self.loss_history = [1.0 for _ in self.step_history]
        self.lr_history = [1e-4 for _ in self.step_history]
        self.eval_enabled = False
        self._active_calls = 0
        self._active_polls = active_polls
        self.trainer = types.SimpleNamespace(training_progress = _Progress(step = live_step))

    def is_training_active(self):
        self._active_calls += 1
        return self._active_calls <= self._active_polls


class _FakeRequest:
    headers = {}

    async def is_disconnected(self):
        return False


class _ReconnectRequest:
    headers = {"last-event-id": "10"}

    async def is_disconnected(self):
        return False


def _raw(response):
    async def _drain():
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        return "".join(c.decode() if isinstance(c, bytes) else c for c in chunks)

    return asyncio.run(asyncio.wait_for(_drain(), 15))


@pytest.fixture
def _fast_short_timeout(monkeypatch):
    """Make the poll loop instant and the stall timeout tiny."""

    async def _no_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(rt.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(rt, "_PROGRESS_STALL_TIMEOUT_POLLS", 3)


def test_prep_phase_does_not_time_out_before_first_step(monkeypatch, _fast_short_timeout):
    # Pre-step, a long step 0 is preparation, not a stall.
    backend = _Backend(active_polls = 20, step_history = [], live_step = 0)
    monkeypatch.setattr(rt, "get_training_backend", lambda: backend)

    raw = _raw(asyncio.run(rt.stream_training_progress(_FakeRequest(), current_subject = "tester")))

    assert (
        backend._active_calls > rt._PROGRESS_STALL_TIMEOUT_POLLS + 1
    ), "the loop must have run past the stall threshold for this test to be meaningful"
    assert "event: heartbeat" in raw, "prep heartbeats should still flow"
    assert "event: error" not in raw, "a still-preparing run must not be timed out as a stall"


def test_drafter_phase_with_completed_fine_tune_steps_stays_live(monkeypatch, _fast_short_timeout):
    backend = _Backend(active_polls = 20, step_history = [1000], live_step = 1000)

    async def advance_batch(_seconds):
        progress = backend.trainer.training_progress
        progress.status_message = (
            f"Training drafter (MTP head): generating answers ({backend._active_calls}/20 prompts)"
        )

    monkeypatch.setattr(rt.asyncio, "sleep", advance_batch)
    monkeypatch.setattr(rt, "get_training_backend", lambda: backend)

    raw = _raw(asyncio.run(rt.stream_training_progress(_FakeRequest(), current_subject = "tester")))

    assert "event: heartbeat" in raw and "event: complete" in raw
    assert "event: error" not in raw


def test_stall_after_first_step_still_times_out(monkeypatch, _fast_short_timeout):
    backend = _Backend(active_polls = 100, step_history = [1, 2], live_step = 5)
    monkeypatch.setattr(rt, "get_training_backend", lambda: backend)

    raw = _raw(asyncio.run(rt.stream_training_progress(_FakeRequest(), current_subject = "tester")))

    assert "event: error" in raw, "a real post-step stall should still time out"


def test_reconnect_to_stepped_run_still_times_out(monkeypatch, _fast_short_timeout):
    # A reconnect after steps must seed seen_live_step from the resume point.
    backend = _Backend(active_polls = 100, step_history = [10], live_step = 10)
    monkeypatch.setattr(rt, "get_training_backend", lambda: backend)

    raw = _raw(
        asyncio.run(rt.stream_training_progress(_ReconnectRequest(), current_subject = "tester"))
    )

    assert (
        "event: error" in raw
    ), "a reconnect to an already-stepped run that then stalls must still time out"
