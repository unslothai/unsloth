# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""PBKDF2 must stay off the event loop without letting a burst pass the per-account limit."""

import asyncio
import threading
import time

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import routes.auth as auth_routes
from models.auth import AuthLoginRequest


def _request(ip: str) -> Request:
    return Request({"type": "http", "client": (ip, 40000), "headers": []})


@pytest.fixture
def slow_owner_hash(monkeypatch):
    def patch(wait):
        def slow_verify(*_args, **_kwargs):
            wait()
            return False

        monkeypatch.setattr(auth_routes.hashing, "verify_password", slow_verify)
        monkeypatch.setattr(auth_routes.policy, "installation_is_multi_user", lambda: False)
        monkeypatch.setattr(
            auth_routes.storage,
            "get_user_and_secret",
            lambda _name: ("salt", "hash", "jwt-secret", False),
        )

    return patch


def _attempt(ip: str):
    payload = AuthLoginRequest(
        username = auth_routes.storage.DEFAULT_ADMIN_USERNAME, password = "wrong-password"
    )
    return auth_routes.login(payload, _request(ip))


def test_a_password_check_does_not_freeze_the_event_loop(slow_owner_hash):
    # The check ends when the loop has ticked, so a slow machine cannot change the answer.
    ticked = threading.Event()
    seen_during_check = []
    slow_owner_hash(lambda: seen_during_check.append(ticked.wait(10)))

    async def scenario():
        async def ticker():
            for _ in range(20):
                await asyncio.sleep(0.01)
            ticked.set()

        tick_task = asyncio.create_task(ticker())
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as raised:
            await _attempt("203.0.113.71")
        tick_task.cancel()
        return raised.value.status_code

    assert asyncio.run(scenario()) == 401
    assert seen_during_check == [True]


def test_a_concurrent_burst_is_still_held_to_the_account_limit(slow_owner_hash):
    slow_owner_hash(lambda: time.sleep(0.05))

    async def scenario():
        results = await asyncio.gather(
            *(_attempt("203.0.113.72") for _ in range(40)), return_exceptions = True
        )
        return sorted(r.status_code for r in results)

    codes = asyncio.run(scenario())
    assert codes.count(401) == auth_routes._LOGIN_MAX_FAILS, codes
    assert codes.count(429) == 40 - auth_routes._LOGIN_MAX_FAILS, codes
