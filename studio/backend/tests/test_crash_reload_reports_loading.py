# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""While a crashed llama-server reloads, status says the model is loading and requests wait for it."""

from __future__ import annotations

import asyncio
import threading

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
