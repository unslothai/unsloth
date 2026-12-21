# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /api/inference/cancel/{cancel_id} reports whether Studio still holds a cancelled request."""

from __future__ import annotations

import collections
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from routes import inference
from state import active_generations


@pytest.fixture(autouse = True)
def registry(monkeypatch):
    monkeypatch.setattr(inference, "_CANCEL_REGISTRY", {})
    monkeypatch.setattr(inference, "_PENDING_CANCELS", {})
    monkeypatch.setattr(inference, "_RECENT_EXITS", collections.OrderedDict())
    active_generations.reset_for_tests()
    yield
    active_generations.reset_for_tests()


@pytest.fixture
def client():
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(inference.studio_router, prefix = "/api/inference")
    with TestClient(app) as c:
        yield c


def _state(client, cancel_id):
    response = client.get(f"/api/inference/cancel/{cancel_id}")
    assert response.status_code == 200
    return response.json()


def test_unknown_id_is_stopped(client):
    assert _state(client, "never-seen") == {
        "cancel_id": "never-seen",
        "state": "stopped",
        "requests": 0,
    }


def test_cancel_is_reported_until_the_request_unregisters(client):
    event = threading.Event()
    with inference._TrackedCancel(event, "run-1", model = "m", kind = "completions"):
        assert _state(client, "run-1")["state"] == "running"
        assert client.post("/api/inference/cancel", json = {"cancel_id": "run-1"}).json() == {
            "cancelled": 1
        }
        assert event.is_set()
        assert _state(client, "run-1") == {
            "cancel_id": "run-1",
            "state": "cancelling",
            "requests": 1,
        }
    assert _state(client, "run-1")["state"] == "stopped"


def test_cancel_before_registration_is_pending_then_applied(client):
    assert client.post("/api/inference/cancel", json = {"cancel_id": "early"}).json() == {
        "cancelled": 0
    }
    assert _state(client, "early")["state"] == "cancel_pending"
    event = threading.Event()
    with inference._TrackedCancel(event, "early", model = "m", kind = "completions"):
        assert event.is_set()
        assert _state(client, "early")["state"] == "cancelling"
    assert _state(client, "early")["state"] == "stopped"


def test_expired_pending_cancel_is_stopped(client, monkeypatch):
    client.post("/api/inference/cancel", json = {"cancel_id": "late"})
    monkeypatch.setattr(inference, "_PENDING_CANCEL_TTL_S", -1.0)
    assert _state(client, "late")["state"] == "stopped"


def test_status_does_not_cancel_or_stash(client):
    event = threading.Event()
    with inference._TrackedCancel(event, "probe", model = "m", kind = "completions"):
        _state(client, "probe")
        assert not event.is_set()
    _state(client, "fresh")
    assert inference._PENDING_CANCELS == {}


class _Backend:
    is_loaded = True
    _auth_headers = {"Authorization": "Bearer llama-key"}

    def __init__(self, port):
        self._port = port


def _cancel_and_leave(client, cancel_id):
    event = threading.Event()
    with inference._TrackedCancel(event, cancel_id, model = "m", kind = "completions"):
        client.post("/api/inference/cancel", json = {"cancel_id": cancel_id})


def test_cancelled_request_waits_for_llama_server_to_free_the_slot(client, monkeypatch):
    busy = [1]

    async def fake_busy(_backend):
        return busy[0]

    monkeypatch.setattr(inference, "_llama_busy_slots", fake_busy)
    _cancel_and_leave(client, "draining")
    assert _state(client, "draining")["state"] == "cancelling"
    busy[0] = 0
    assert _state(client, "draining")["state"] == "stopped"
    busy[0] = 1
    assert _state(client, "draining")["state"] == "stopped"


def test_busy_slots_of_other_live_requests_do_not_block_stopped(client, monkeypatch):
    async def fake_busy(_backend):
        return 1

    monkeypatch.setattr(inference, "_llama_busy_slots", fake_busy)
    _cancel_and_leave(client, "mine")
    with inference._TrackedCancel(threading.Event(), "other", model = "m", kind = "completions"):
        assert _state(client, "mine")["state"] == "stopped"


def test_unreadable_slots_and_expired_settling_report_stopped(client, monkeypatch):
    async def no_slots(_backend):
        return None

    monkeypatch.setattr(inference, "_llama_busy_slots", no_slots)
    _cancel_and_leave(client, "unreadable")
    assert _state(client, "unreadable")["state"] == "stopped"

    async def always_busy(_backend):
        return 4

    monkeypatch.setattr(inference, "_llama_busy_slots", always_busy)
    _cancel_and_leave(client, "expired")
    monkeypatch.setattr(inference, "_RECENT_EXIT_TTL_S", -1.0)
    assert _state(client, "expired")["state"] == "stopped"


def test_llama_busy_slots_reads_the_loopback_server():
    import asyncio
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps(
                [{"id": 0, "is_processing": True}, {"id": 1, "is_processing": False}]
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    try:
        backend = _Backend(server.server_address[1])
        assert asyncio.run(inference._llama_busy_slots(backend)) == 1
        assert seen == {"path": "/slots", "auth": "Bearer llama-key"}
        backend.is_loaded = False
        assert asyncio.run(inference._llama_busy_slots(backend)) is None
    finally:
        server.shutdown()
        server.server_close()
    assert asyncio.run(inference._llama_busy_slots(_Backend(server.server_address[1]))) is None


def test_cancel_after_the_request_finished_is_stopped(client, monkeypatch):
    async def must_not_read(_backend):
        raise AssertionError("a finished request needs no slot check")

    monkeypatch.setattr(inference, "_llama_busy_slots", must_not_read)
    with inference._TrackedCancel(threading.Event(), "done", model = "m", kind = "completions"):
        pass
    assert client.post("/api/inference/cancel", json = {"cancel_id": "done"}).json() == {
        "cancelled": 0
    }
    assert _state(client, "done")["state"] == "stopped"


def test_recent_exits_prune_oldest_first(monkeypatch):
    for key in ("old", "mid", "new"):
        with inference._TrackedCancel(threading.Event(), key, model = "m", kind = "completions"):
            pass
    now = inference._RECENT_EXITS["new"][0]
    monkeypatch.setattr(
        inference, "_RECENT_EXIT_TTL_S", now - inference._RECENT_EXITS["old"][0] - 1e-9
    )
    inference._prune_pending(now)
    assert "old" not in inference._RECENT_EXITS
    assert list(inference._RECENT_EXITS)[-1] == "new"


def test_busy_slot_check_is_scoped_to_the_routed_llama_server(client, monkeypatch):
    from core.inference import model_slots

    extra = model_slots.ExtraSlot(llama = object(), orchestrator = None, account = "")
    probed = []

    async def fake_busy(backend):
        probed.append(backend)
        return 1

    monkeypatch.setattr(inference, "_llama_busy_slots", fake_busy)
    token = inference.routed_slot.set(extra)
    try:
        _cancel_and_leave(client, "on-extra")
    finally:
        inference.routed_slot.reset(token)
    # An unrelated live request on the primary server must not confirm the extra server is idle.
    with inference._TrackedCancel(threading.Event(), "primary", model = "m", kind = "completions"):
        assert _state(client, "on-extra")["state"] == "cancelling"
    assert probed[0] is extra.llama


def test_second_exit_keeps_the_routed_slot(client, monkeypatch):
    from core.inference import model_slots

    extra = model_slots.ExtraSlot(llama = object(), orchestrator = None, account = "")
    token = inference.routed_slot.set(extra)
    try:
        tracker = inference._TrackedCancel(
            threading.Event(), "twice", model = "m", kind = "completions"
        )
        tracker.__enter__()
    finally:
        inference.routed_slot.reset(token)
    tracker.event.set()
    tracker.__exit__(None, None, None)
    tracker.__exit__(None, None, None)
    assert inference._RECENT_EXITS["twice"][1] is extra


def test_every_cancel_registry_unregistration_records_an_exit():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(inference.__file__).read_text(encoding = "utf-8"))
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = ast.unparse(node)
        if "_CANCEL_REGISTRY.pop(" in body and node.name != "_cancel_id_state":
            sites.append(node.name)
            # A late cancel for a request that already left would read cancel_pending for the stash TTL.
            assert "_RECENT_EXITS[" in body, node.name
    assert len(sites) >= 2, sites
