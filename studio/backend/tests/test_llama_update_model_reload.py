# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

import core.inference.chat_media_swap as cms
import utils.llama_cpp_update as update
from core.inference.chat_media_swap import ChatSnapshot
from utils.prebuilt import update_flow as flow

MODEL = "unsloth/Qwen4-35B-A3B-GGUF"


def _snap():
    return ChatSnapshot(
        identity = ("m", None, "m"),
        launch = {"kwargs": {}, "cpu_fallback": False},
        model = MODEL,
        extra = {"user_loaded": True},
    )


@pytest.fixture
def server_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    update.set_reload_loop(loop)
    yield loop
    update.set_reload_loop(None)
    update._set_pending_reload(None)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout = 5)
    loop.close()


def _chat(monkeypatch, fail = False):
    calls = []

    class Chat:
        def __init__(self, subject):
            self.subject = subject

        async def reload(self, snap, kv):
            if fail:
                raise RuntimeError("boom")
            from utils.account_context import current_account_id
            calls.append((snap.model, kv, current_account_id(), threading.current_thread().name))

    monkeypatch.setattr(cms, "StudioChat", Chat)
    return calls


def test_nothing_queued_skips_the_phase(server_loop):
    update._set_pending_reload(None)
    assert update._run_reload_phase(lambda f: None) == {"skipped": True, "skip_reason": "no_model"}


def test_reload_runs_on_the_server_loop_as_the_owner(server_loop, monkeypatch):
    calls = _chat(monkeypatch)
    update._set_pending_reload(_snap())
    result = update._run_reload_phase(lambda f: None)
    assert result["reload_required"] is True
    assert result["message"] == f"Reloaded {MODEL} on the new build."
    assert calls == [(MODEL, None, "owner", calls[0][3])]
    assert calls[0][3] != threading.current_thread().name
    assert update._pending_reload is None


def test_a_failed_reload_is_not_a_failed_update(server_loop, monkeypatch):
    _chat(monkeypatch, fail = True)
    update._set_pending_reload(_snap())
    result = update._run_reload_phase(lambda f: None)
    assert "Could not restore" in result["message"] and "boom" in result["message"]
    assert "reloaded" not in result["message"].lower()
    assert result["reload_required"] is True


def test_no_server_loop_falls_back_to_the_manual_message(monkeypatch):
    _chat(monkeypatch)
    update.set_reload_loop(None)
    update._set_pending_reload(_snap())
    assert "Could not restore" in update._run_reload_phase(lambda f: None)["message"]


def test_chain_reloads_last_and_reports_it(server_loop, monkeypatch):
    _chat(monkeypatch)

    def llama(_):
        update._set_pending_reload(_snap())
        return {"to_tag": "b1", "reload_required": True, "message": "Updated llama.cpp to b1."}

    phases = [
        {"name": "llama", "weight": 0.7, "run": llama},
        {
            "name": "whisper",
            "weight": 0.3,
            "run": lambda _: {"to_tag": "w1", "message": "Updated whisper.cpp to w1."},
            "affects_job_reload": False,
        },
        {"name": "reload", "weight": 0.1, "run": update._run_reload_phase},
    ]
    job: dict = {}
    flow.run_chained_update(phases, job = job, job_lock = threading.Lock())
    assert job["state"] == "success" and job["reload_required"] is True
    assert job["message"] == (
        f"Updated llama.cpp to b1. Updated whisper.cpp to w1. Reloaded {MODEL} on the new build."
    )
    assert job["phases"]["reload"]["state"] == "success"


def test_chain_without_a_loaded_model_leaves_the_message_alone(server_loop):
    phases = [
        {
            "name": "llama",
            "run": lambda _: {"to_tag": "b1", "reload_required": False, "message": "Updated."},
        },
        {"name": "reload", "run": update._run_reload_phase},
    ]
    job: dict = {}
    flow.run_chained_update(phases, job = job, job_lock = threading.Lock())
    assert job["message"] == "Updated."
    assert job["phases"]["reload"]["state"] == "skipped"


def test_failed_chain_still_restores_the_model(server_loop, monkeypatch):
    _chat(monkeypatch)

    def llama(_):
        update._set_pending_reload(_snap())
        return {"to_tag": "b1", "reload_required": True, "message": "Updated llama.cpp to b1."}

    def whisper(_):
        raise RuntimeError("net down")

    phases = [{"name": "llama", "run": llama}, {"name": "whisper", "run": whisper}]
    update._job.clear()
    update._job.update(state = "running", message = "")
    seen = []

    def restore():
        seen.append(update._job["state"])
        return update._restore_model_after_failed_job()

    flow.run_chained_update(phases, job = update._job, job_lock = update._job_lock, on_failure = restore)
    assert seen == ["running"]
    assert update._job["state"] == "error" and update._pending_reload is None
    assert update._job["message"].endswith(f"Reloaded {MODEL}.")


def test_snapshot_skips_what_cannot_be_restored(monkeypatch):
    import core.inference.gpu_arbiter as arbiter
    import core.inference.llama_keepwarm as keepwarm
    import core.inference.model_slots as slots

    # Both are process-wide and other suites in the worker can leave them set; the first snapshot
    # must see the restorable state, so pin it rather than inherit it.
    monkeypatch.setattr(slots, "slots", [])
    monkeypatch.setattr(arbiter, "owner_account", lambda owner = None: None)
    monkeypatch.setattr(keepwarm, "loaded_identity", lambda: ("p", "Q4", "adv"))
    monkeypatch.setattr(
        keepwarm, "launch_to_replay", lambda b = None: {"kwargs": {}, "cpu_fallback": False}
    )
    backend = SimpleNamespace(
        is_loaded = True,
        model_identifier = "x",
        _effective_context_length = 5,
        _loaded_by_user_action = True,
    )
    snap = update._capture_reload_snapshot(backend)
    assert snap is not None and snap.identity == ("p", "Q4", "adv") and snap.extra["user_loaded"]

    monkeypatch.setattr(arbiter, "owner_account", lambda owner = None: "owner")
    assert update._capture_reload_snapshot(backend) is not None
    monkeypatch.setattr(arbiter, "owner_account", lambda owner = None: "acct-2")
    assert update._capture_reload_snapshot(backend) is None
    monkeypatch.setattr(arbiter, "owner_account", lambda owner = None: None)

    monkeypatch.setattr(slots, "slots", [object()])
    assert update._capture_reload_snapshot(backend) is None
    monkeypatch.setattr(slots, "slots", [])
    backend.is_loaded = False
    assert update._capture_reload_snapshot(backend) is None
