# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import uuid

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import delivery, engine
from core.claw import service as claw_service
from core.claw.models import ModelKeeper

from .test_claw_service import Script, _until, model_ready

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture()
async def service(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(claw_service, "_service", None)
    monkeypatch.setattr(engine, "run_turn", Script())
    monkeypatch.setattr(ModelKeeper, "model_state", model_ready)
    service = claw_service.get_service(None)
    yield service
    await service.stop()


async def test_the_window_runs_it_until_stop_and_studio_starts_it_again(service, monkeypatch):
    pruned = asyncio.Event()
    monkeypatch.setattr(delivery, "prune_sent_files", pruned.set)
    status = await service.start(owner_subject = "unsloth")
    assert status["controller"] == "studio" and status["enabled"] is True
    assert not any(task.get_name() == "claw-watchdog" for task in service._tasks)
    assert claw_config.load_config()["enabled"] is True
    assert service.telegram is None
    await asyncio.wait_for(pruned.wait(), 5)
    await service.stop(reason = "stopped (Studio is shutting down)")
    assert claw_config.load_config()["enabled"] is True
    await claw_service.autostart(None, delay_s = 0)
    assert service.running and service.controller == "studio"
    stopped = await service.stop(disable = True)
    assert stopped["running"] is False and stopped["enabled"] is False
    await claw_service.autostart(None, delay_s = 0)
    assert not service.running


async def test_a_terminal_claw_ends_with_its_terminal_not_the_window(service, monkeypatch):
    monkeypatch.setattr(claw_service, "WATCHDOG_S", 0.5)
    lease = str(uuid.uuid4())
    viewer = service.events.subscribe()
    await service.start(owner_subject = "unsloth", lease_id = lease)
    assert service.controller == "cli"
    assert claw_config.load_config()["enabled"] is False
    follower = service.events.subscribe(lease)
    with pytest.raises(claw_service.ClawConflict):
        await service.start(owner_subject = "unsloth")
    await asyncio.sleep(0.2)
    service.events.unsubscribe(follower)
    assert await _until(lambda: not service.running, 15)
    service.events.unsubscribe(viewer)


async def test_a_quick_restart_waits_for_the_closing_unsloth(service, monkeypatch):
    from filelock import FileLock

    await service.start(owner_subject = "unsloth")
    await service.stop()
    held = FileLock(str(claw_config.claw_home() / ".claw.lock"))
    held.acquire(timeout = 0)
    asyncio.get_running_loop().call_later(0.05, held.release)
    monkeypatch.setattr(claw_service, "_AUTOSTART_RETRY_S", (0.3,))
    await claw_service.autostart(None, delay_s = 0)
    assert service.running and service.last_error is None
