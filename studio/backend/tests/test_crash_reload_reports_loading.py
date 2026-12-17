# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""While a crashed llama-server reloads, status says the model is loading and requests wait for it."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

import routes.inference as inference_route
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

MODEL = "unsloth/Qwen3-0.6B-GGUF"


class _Proc:
    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode

    def terminate(self):
        pass

    def kill(self):
        pass

    def wait(self, timeout = None):
        return self.returncode


def _crashed_backend(monkeypatch, *, mtp = False):
    b = LlamaCppBackend()
    b._process = _Proc(-9)
    b._healthy = True
    b._stdout_lines = []
    b._last_load_intent = GgufLoadIntent(model_identifier = MODEL, n_ctx = 4096)
    if mtp:
        b._speculative_type = "draft-mtp"
        b._mtp_runtime_fallback_active = True
    reloading, release = threading.Event(), threading.Event()

    def load_model(intent):
        reloading.set()
        release.wait(10)
        b._last_load_intent = intent
        b._process = _Proc(None)
        b._healthy = True
        return True

    monkeypatch.setattr(b, "load_model", load_model)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: b)
    return b, reloading, release


@pytest.fixture(autouse = True)
def _quiet_status(monkeypatch):
    monkeypatch.setattr(inference_route, "_probe_llama_cpp_status", lambda backend: (False, {}))
    monkeypatch.setattr(inference_route, "_peek_inference_backend", lambda: None)


def _waiter():
    done = threading.Event()
    threading.Thread(
        target = lambda: (asyncio.run(inference_route._await_crash_reload()), done.set()),
        daemon = True,
    ).start()
    return done


def _assert_reload_is_loading_and_awaited(b, reloading, release):
    assert reloading.wait(5)
    status = asyncio.run(inference_route.get_status("tester"))
    assert status.active_model is None
    assert status.loading == [MODEL]
    waited = _waiter()
    assert not waited.wait(0.3), "a request must wait for the reload, not fail with no model"
    release.set()
    assert waited.wait(5)
    assert b.is_loaded
    assert asyncio.run(inference_route.get_status("tester")).loading == []


def test_a_respawn_after_a_crash_reports_loading_and_requests_wait(monkeypatch):
    b, reloading, release = _crashed_backend(monkeypatch)
    respawn = threading.Thread(target = b._respawn_if_dead, daemon = True)
    respawn.start()
    _assert_reload_is_loading_and_awaited(b, reloading, release)
    respawn.join(5)


def test_an_mtp_crash_reload_reports_loading_and_requests_wait(monkeypatch):
    b, reloading, release = _crashed_backend(monkeypatch, mtp = True)
    assert b._maybe_recover_from_mtp_crash(RuntimeError("server exited"))
    _assert_reload_is_loading_and_awaited(b, reloading, release)


def test_no_reload_means_no_wait_and_nothing_loading(monkeypatch):
    b, _, _ = _crashed_backend(monkeypatch)
    assert _waiter().wait(2)
    assert asyncio.run(inference_route.get_status("tester")).loading == []


def test_recovery_status_checks_visibility_of_the_reloading_model(monkeypatch):
    b, reloading, release = _crashed_backend(monkeypatch)
    monkeypatch.setattr(inference_route.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(
        inference_route.account_access, "resident_hidden", lambda kind, ref = None: ref == MODEL
    )
    thread = threading.Thread(target = b._respawn_if_dead)
    thread.start()
    try:
        assert reloading.wait(3)
        assert asyncio.run(inference_route.get_status("tester")).loading == []
    finally:
        release.set()
        thread.join(3)


def test_stop_interrupts_only_its_waiter_without_tying_up_the_executor(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    b, reloading, release = _crashed_backend(monkeypatch)
    thread = threading.Thread(target = b._respawn_if_dead)
    thread.start()

    async def exercise():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers = 1))
        stop = threading.Event()
        request = SimpleNamespace(state = SimpleNamespace(generation_cancel_event = stop))
        other = asyncio.create_task(inference_route._await_crash_reload())
        try:
            await asyncio.sleep(0.05)
            await asyncio.wait_for(asyncio.to_thread(lambda: None), 1)
            waiting = asyncio.create_task(inference_route._await_crash_reload(request))
            await asyncio.sleep(0.05)
            stop.set()
            with pytest.raises(inference_route.HTTPException) as exc:
                await asyncio.wait_for(waiting, 1)
            assert exc.value.status_code == 409
            assert not other.done()
        finally:
            release.set()
            await asyncio.wait_for(other, 2)

    assert reloading.wait(3)
    asyncio.run(exercise())
    thread.join(3)
    assert b.is_loaded


def test_token_count_checks_the_recovered_resident_before_using_it(monkeypatch):
    resident = None

    async def recover(request):
        nonlocal resident
        resident = MODEL

    monkeypatch.setattr(inference_route, "_await_crash_reload", recover)
    monkeypatch.setattr(inference_route, "_loaded_slot_ident", lambda: resident)
    monkeypatch.setattr(inference_route.account_access, "managed_account", lambda: True)
    monkeypatch.setattr(
        inference_route.account_access, "resident_hidden", lambda kind, ref = None: ref == MODEL
    )
    payload = inference_route.ChatCountTokensRequest(messages = [{"role": "user", "content": "Hi"}])
    with pytest.raises(inference_route.HTTPException) as exc:
        asyncio.run(inference_route.chat_count_tokens(payload, current_subject = "tester"))
    assert resident == MODEL
    assert exc.value.status_code == 404


def test_disconnect_releases_only_the_waiter_that_cancels_on_disconnect(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    backend = SimpleNamespace(crash_reload_model = MODEL)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    client = SimpleNamespace(is_disconnected = AsyncMock(return_value = True))

    async def exercise():
        ordinary = inference_route._DisconnectPolicyRequest(client, cancel_on_disconnect = True)
        resumable = inference_route._DisconnectPolicyRequest(client, cancel_on_disconnect = False)
        other = asyncio.create_task(inference_route._await_crash_reload(resumable))
        await asyncio.sleep(0)
        try:
            with pytest.raises(inference_route.HTTPException) as exc:
                await asyncio.wait_for(inference_route._await_crash_reload(ordinary), 1)
            assert exc.value.status_code == 499
            assert not other.done()
            assert backend.crash_reload_model == MODEL
        finally:
            backend.crash_reload_model = None
            await asyncio.wait_for(other, 1)

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["refused", "raises"])
def test_a_respawn_that_gives_up_ends_the_recovery(monkeypatch, failure):
    b, _, _ = _crashed_backend(monkeypatch)
    monkeypatch.setattr(b, "_died_of_gpu_oom", lambda proc: True)
    monkeypatch.setattr(b, "_gpu_oom_respawn_allowed", lambda intent: False)
    monkeypatch.setattr(b, "_gpu_oom_fallback", lambda intent: None)
    if failure == "raises":
        monkeypatch.setattr(b, "_gpu_oom_respawn_allowed", lambda intent: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            b._respawn_if_dead()
    else:
        assert b._respawn_if_dead() is False
    assert b.crash_reload_model is None
    assert asyncio.run(inference_route.get_status("tester")).loading == []


def test_a_keyed_cancel_stops_its_waiter_during_a_long_reload(monkeypatch):
    from types import SimpleNamespace

    backend = SimpleNamespace(crash_reload_model = MODEL)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_PENDING_CANCEL_TTL_S", 0.2)

    async def exercise():
        waiting = asyncio.create_task(inference_route._await_crash_reload(None, "stop-me-1234"))
        other = asyncio.create_task(inference_route._await_crash_reload(None, "keep-me-1234"))
        await asyncio.sleep(0.05)
        try:
            assert inference_route._cancel_by_cancel_id_or_stash("stop-me-1234") == 0
            await asyncio.sleep(0.5)
            inference_route._prune_pending(time.monotonic())
            with pytest.raises(inference_route.HTTPException) as exc:
                await asyncio.wait_for(waiting, 1)
            assert exc.value.status_code == 409
            assert not other.done()
        finally:
            backend.crash_reload_model = None
            await asyncio.wait_for(other, 1)

    asyncio.run(exercise())


def test_an_audio_run_cancel_stops_its_waiter_during_a_reload(monkeypatch):
    from types import SimpleNamespace

    backend = SimpleNamespace(crash_reload_model = MODEL)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    stop = threading.Event()

    async def run_in_audio_context():
        inference_route._AUDIO_RUN_CANCEL.set(stop)
        await inference_route._await_crash_reload()

    async def exercise():
        waiting = asyncio.create_task(run_in_audio_context())
        other = asyncio.create_task(inference_route._await_crash_reload())
        await asyncio.sleep(0.05)
        try:
            stop.set()
            with pytest.raises(inference_route.HTTPException) as exc:
                await asyncio.wait_for(waiting, 1)
            assert exc.value.status_code == 409
            assert not other.done()
        finally:
            backend.crash_reload_model = None
            await asyncio.wait_for(other, 1)

    asyncio.run(exercise())


def test_an_expired_keyed_cancel_does_not_stop_a_later_waiter(monkeypatch):
    from types import SimpleNamespace

    backend = SimpleNamespace(crash_reload_model = MODEL)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    inference_route._PENDING_CANCELS[inference_route._account_cancel_key("old-stop-1234")] = (
        time.monotonic() - inference_route._PENDING_CANCEL_TTL_S - 1
    )

    async def exercise():
        waiting = asyncio.create_task(inference_route._await_crash_reload(None, "old-stop-1234"))
        await asyncio.sleep(0.3)
        assert not waiting.done()
        backend.crash_reload_model = None
        await asyncio.wait_for(waiting, 1)

    asyncio.run(exercise())
