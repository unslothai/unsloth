# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /api/inference/cancel/{cancel_id} reports whether Studio still holds a cancelled request."""

from __future__ import annotations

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
