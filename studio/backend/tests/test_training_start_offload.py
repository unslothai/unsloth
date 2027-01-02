# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""start_training runs off the event loop, since its before_spawn unload can block for seconds."""

import asyncio
import contextlib
import threading

import pytest

import routes.training as tr
from models import TrainingStartRequest


class _FakeBackend:
    def __init__(self, result = True):
        self._result = result
        self.start_thread = None
        self.hook = None
        self.current_job_id = None

    def is_training_active(self):
        return False

    def start_training(
        self,
        job_id,
        *,
        before_spawn = None,
        **kwargs,
    ):
        # before_spawn runs synchronously here, so this is the hook's thread.
        self.start_thread = threading.current_thread()
        self.hook = before_spawn
        self.current_job_id = job_id
        return self._result


def _request() -> TrainingStartRequest:
    return TrainingStartRequest(
        model_name = "unsloth/tiny-model",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        hf_dataset = "org/data",
        load_in_4bit = False,
        # Skip the YAML trust_remote_code lookup (needs the model catalog on disk).
        trust_remote_code = True,
    )


def test_start_route_offloads_blocking_start(monkeypatch):
    fake = _FakeBackend()
    monkeypatch.setattr(tr, "get_training_backend", lambda: fake)
    monkeypatch.setattr(tr, "_diffusion_training_active", lambda: False)
    monkeypatch.setattr(tr, "_diffusion_gpu_admission", contextlib.nullcontext)
    monkeypatch.setattr(
        tr,
        "_reject_untrainable_model_request",
        lambda request, *_args: tr._ModelPreflightResult(
            model_name = request.model_name,
            model_local_path = None,
            cached_model_pin = None,
        ),
    )
    monkeypatch.setattr(tr, "_preflight_hf_dataset_request", lambda *_args: None)
    monkeypatch.setattr("utils.hardware.ensure_hardware_detected", lambda: None)

    async def _run():
        return threading.current_thread(), await tr.start_training(
            request = _request(), current_subject = "test-user", via_api_key = False
        )

    loop_thread, resp = asyncio.run(_run())

    assert resp.status == "queued", resp
    assert fake.hook is not None
    assert fake.start_thread is not None
    assert fake.start_thread is not loop_thread


def test_a_benchmark_that_began_after_the_start_was_reserved_refuses_it(monkeypatch):
    from fastapi import HTTPException

    from core.inference import gpu_arbiter

    freed = []
    recorded = []
    monkeypatch.setattr(tr, "_reject_start_request", lambda *args: recorded.append(args[2]))

    class _Backend(_FakeBackend):
        def start_training(
            self,
            job_id,
            *,
            before_spawn = None,
            **kwargs,
        ):
            monkeypatch.setattr(gpu_arbiter, "_benchmark_running", True)
            before_spawn()
            return True

    monkeypatch.setattr(tr, "get_training_backend", lambda: _Backend())
    monkeypatch.setattr(tr, "_diffusion_training_active", lambda: False)
    monkeypatch.setattr(tr, "_diffusion_gpu_admission", contextlib.nullcontext)
    monkeypatch.setattr(tr, "_refuse_a_foreign_export", lambda: freed.append(1))
    monkeypatch.setattr(
        tr,
        "_reject_untrainable_model_request",
        lambda request, *_args: tr._ModelPreflightResult(
            model_name = request.model_name,
            model_local_path = None,
            cached_model_pin = None,
        ),
    )
    monkeypatch.setattr(tr, "_preflight_hf_dataset_request", lambda *_args: None)
    monkeypatch.setattr("utils.hardware.ensure_hardware_detected", lambda: None)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(
            tr.start_training(request = _request(), current_subject = "test-user", via_api_key = False)
        )
    assert refused.value.status_code == 409
    assert refused.value.detail == gpu_arbiter.BenchmarkRunningError.MESSAGE
    assert freed == []
    # What the page reads back when the answer itself was lost: the first reason recorded.
    assert recorded[0] == gpu_arbiter.BenchmarkRunningError.MESSAGE
    # The core trainer re-raises it instead of starting anyway.
    assert gpu_arbiter.BenchmarkRunningError.blocks_training is True


def test_backend_start_guard_blocks_overlapping_starts():
    # Offloaded routes can overlap start_training; the reservation lets exactly one proceed.
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    first_entered = threading.Event()
    release_first = threading.Event()
    results = {}

    def _slow_impl(
        job_id,
        *,
        before_spawn = None,
        **kwargs,
    ):
        first_entered.set()
        release_first.wait(timeout = 5.0)
        return True

    backend._start_training_with_lifecycle_reserved = _slow_impl

    def _first():
        results["first"] = backend.start_training("job-a")

    t = threading.Thread(target = _first, daemon = True)
    t.start()
    assert first_entered.wait(timeout = 5.0)
    results["second"] = backend.start_training("job-b")
    release_first.set()
    t.join(timeout = 5.0)

    assert results["first"] is True
    assert results["second"] is False
    assert backend._spawn_in_progress is False
    assert backend._new_job_spawn_id is None


def test_is_training_active_true_during_start_reservation():
    # Reserved-but-not-spawned must read active, or other pipelines race for freed VRAM.
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    assert backend.is_training_active() is False

    entered = threading.Event()
    release = threading.Event()
    captured = {}

    def _slow_impl(
        job_id,
        *,
        before_spawn = None,
        **kwargs,
    ):
        entered.set()
        release.wait(timeout = 5.0)
        return True

    backend._start_training_with_lifecycle_reserved = _slow_impl

    t = threading.Thread(target = lambda: backend.start_training("job-a"), daemon = True)
    t.start()
    assert entered.wait(timeout = 5.0)
    captured["in_window"] = backend.is_training_active()
    release.set()
    t.join(timeout = 5.0)

    assert captured["in_window"] is True
    assert backend.is_training_active() is False


def test_diffusion_admission_rejection_is_logged_once_even_after_disconnect(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from core.training.training import TrainingBackend

    async def run(detach):
        backend = TrainingBackend()
        request = _request()
        request.start_request_id = "admission-race"
        monkeypatch.setattr(tr, "get_training_backend", lambda: backend)
        monkeypatch.setattr(tr, "_diffusion_training_active", lambda: False)
        monkeypatch.setattr(tr, "_prepare_training_request", AsyncMock())
        monkeypatch.setattr(
            tr,
            "_admit_training_request",
            AsyncMock(
                return_value = SimpleNamespace(training_kwargs = {}, hf_token = None, resume_run = None)
            ),
        )
        entering = asyncio.Event()
        rejected = asyncio.Event()
        unblock = threading.Event()
        loop = asyncio.get_running_loop()
        logs = []
        reason = "Diffusion acquired the GPU during admission"

        def admission():
            loop.call_soon_threadsafe(entering.set)
            assert unblock.wait(5)
            raise tr._DiffusionStartInFlight(reason)

        real_resolve = backend.resolve_start_request

        def resolve(*args, **kwargs):
            try:
                return real_resolve(*args, **kwargs)
            finally:
                loop.call_soon_threadsafe(rejected.set)

        monkeypatch.setattr(backend, "resolve_start_request", resolve)
        monkeypatch.setattr(tr, "_diffusion_gpu_admission", admission)
        monkeypatch.setattr(tr, "log_job_error", lambda *fields: logs.append(fields))

        def start():
            return tr.start_training(request, current_subject = "test", via_api_key = False)

        task = asyncio.create_task(start())
        try:
            await asyncio.wait_for(entering.wait(), 5)
            if detach:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            unblock.set()
        if not detach:
            response = await task
            assert (response.status, response.message, response.error) == (
                "error",
                reason,
                "Diffusion training already active",
            )
        await asyncio.wait_for(rejected.wait(), 5)
        replay = await start()
        assert replay.status == "error" and replay.message == reason
        assert logs == [("training start", reason, replay.job_id)]

    asyncio.run(run(detach = False))
    asyncio.run(run(detach = True))


def test_new_pending_start_conflict_is_logged_but_replay_is_quiet(monkeypatch):
    from unittest.mock import AsyncMock
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    backend.reserve_start_request("first-request", "first-job")
    request = _request()
    request.start_request_id = "competing-request"
    monkeypatch.setattr(tr, "get_training_backend", lambda: backend)
    monkeypatch.setattr(tr, "_prepare_training_request", AsyncMock())
    logs = []
    monkeypatch.setattr(tr, "log_job_error", lambda *fields: logs.append(fields))
    responses = [asyncio.run(tr.start_training(request, "test", False)) for _ in range(2)]
    first, replay = responses
    assert replay == first and first.status == "error"
    assert logs == [("training start", first.message, first.job_id)]


def test_gpu_selection_rejection_is_logged_once_for_direct_callers(monkeypatch):
    from unittest.mock import AsyncMock
    from fastapi import HTTPException
    from core.training.training import TrainingBackend

    reason = "Invalid gpu_ids [0, 0]: duplicate GPU IDs are not allowed."
    monkeypatch.setattr(tr, "get_training_backend", lambda: TrainingBackend())
    monkeypatch.setattr(tr, "_prepare_training_request", AsyncMock())
    monkeypatch.setattr(tr, "_admit_training_request", AsyncMock(side_effect = ValueError(reason)))
    logs = []
    monkeypatch.setattr(tr, "log_job_error", lambda *fields: logs.append(fields))

    with pytest.raises(HTTPException) as caught:
        asyncio.run(tr.start_training(_request(), "test", False))
    assert (caught.value.status_code, caught.value.detail) == (400, reason)
    assert logs == [("training start", reason)]
    assert caught.value._unsloth_error_logged is True


def test_failed_start_is_logged_once_with_its_own_job_id_even_after_disconnect(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from core.training.training import TrainingBackend

    async def run(detach):
        backend = TrainingBackend()
        backend.current_job_id = "previous-job"
        monkeypatch.setattr(tr, "get_training_backend", lambda: backend)
        monkeypatch.setattr(tr, "_diffusion_training_active", lambda: False)
        monkeypatch.setattr(tr, "_diffusion_gpu_admission", contextlib.nullcontext)
        monkeypatch.setattr(tr, "_prepare_training_request", AsyncMock())
        monkeypatch.setattr(
            tr,
            "_admit_training_request",
            AsyncMock(
                return_value = SimpleNamespace(training_kwargs = {}, hf_token = None, resume_run = None)
            ),
        )
        entering = asyncio.Event()
        logged = asyncio.Event()
        unblock = threading.Event()
        loop = asyncio.get_running_loop()
        logs = []
        attempted = []
        reason = "Checkpoint disappeared during startup"

        def failing_start(job_id, **kwargs):
            attempted.append(job_id)
            loop.call_soon_threadsafe(entering.set)
            assert unblock.wait(5)
            backend.trainer.training_progress.error = reason
            return False

        def log(*fields):
            logs.append(fields)
            loop.call_soon_threadsafe(logged.set)

        monkeypatch.setattr(backend, "start_training", failing_start)
        monkeypatch.setattr(tr, "log_job_error", log)

        task = asyncio.create_task(
            tr.start_training(_request(), current_subject = "test", via_api_key = False)
        )
        try:
            await asyncio.wait_for(entering.wait(), 5)
            if detach:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        finally:
            unblock.set()
        if not detach:
            response = await task
            assert (response.status, response.message) == ("error", reason)
        await asyncio.wait_for(logged.wait(), 5)
        assert logs == [("training start", reason, attempted[0])]

    asyncio.run(run(False))
    asyncio.run(run(True))
