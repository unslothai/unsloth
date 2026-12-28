# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio

import pytest
from fastapi import HTTPException

import routes.auth as auth_routes
from models.auth import ChangePasswordRequest

from ._loop_probe import LoopProbe


def test_a_change_password_check_does_not_freeze_the_event_loop(monkeypatch):
    probe = LoopProbe()

    def slow_verify(*_args, **_kwargs):
        probe.block()
        return False

    monkeypatch.setattr(auth_routes.hashing, "verify_password", slow_verify)
    monkeypatch.setattr(
        auth_routes.storage,
        "get_user_and_secret",
        lambda _name: ("salt", "hash", "jwt-secret", False),
    )
    payload = ChangePasswordRequest(
        current_password = "wrong-password", new_password = "another-password"
    )

    async def scenario():
        tick_task = asyncio.create_task(probe.tick())
        await asyncio.sleep(0)
        with pytest.raises(HTTPException) as raised:
            await auth_routes.change_password(payload, None, "alice", False)
        tick_task.cancel()
        return raised.value.status_code, raised.value.detail

    status, detail = asyncio.run(scenario())
    assert (status, detail) == (401, "Current password is incorrect")
    assert probe.loop_stayed_free
