# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Who runs the claw: the Claw window (one switch in claw.json, Studio starts an enabled claw),
or `unsloth claw` for as long as its terminal follows it."""

from __future__ import annotations

import asyncio
import uuid

import pytest
import pytest_asyncio

from core.claw import config as claw_config
from core.claw import engine
from core.claw import service as claw_service
from core.claw.models import ModelKeeper

from .test_claw_service import Script


@pytest_asyncio.fixture()
async def service(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    monkeypatch.setattr(claw_service, "_service", None)
    monkeypatch.setattr(engine, "run_turn", Script())

    async def ready(self):
        return {"ready": True, "loading": False, "model": "m", "context": 8192, "vision": False}

    monkeypatch.setattr(ModelKeeper, "model_state", ready)
    service = claw_service.get_service(None)
    yield service
    await service.stop()


@pytest.mark.asyncio
async def test_the_window_runs_it_until_stop_and_studio_starts_it_again(service):
    status = await service.start(owner_subject = "unsloth")
    assert status["controller"] == "studio" and status["enabled"] is True
    assert not any(task.get_name() == "claw-watchdog" for task in service._tasks)
    assert claw_config.load_config()["enabled"] is True
    # Studio restarts: the switch brings it back.
    await service.stop(reason = "stopped (Studio is shutting down)")
    assert claw_config.load_config()["enabled"] is True
    await claw_service.autostart(None, delay_s = 0)
    assert service.running and service.controller == "studio"
    # Stop in the window turns the switch off; the next Studio start leaves it off.
    stopped = await service.stop(disable = True)
    assert stopped["running"] is False and stopped["enabled"] is False
    await claw_service.autostart(None, delay_s = 0)
    assert not service.running


@pytest.mark.asyncio
async def test_a_viewer_does_not_keep_a_cli_claw_alive(service, monkeypatch):
    monkeypatch.setattr(claw_service, "WATCHDOG_S", 0.5)
    lease = str(uuid.uuid4())
    viewer = service.events.subscribe()  # a Studio tab
    await service.start(owner_subject = "unsloth", lease_id = lease)
    assert service.controller == "cli"
    assert claw_config.load_config()["enabled"] is False  # a terminal's claw is not remembered
    follower = service.events.subscribe(lease)
    await asyncio.sleep(0.2)
    service.events.unsubscribe(follower)
    for _ in range(150):
        if not service.running:
            break
        await asyncio.sleep(0.1)
    assert not service.running
    service.events.unsubscribe(viewer)


@pytest.mark.asyncio
async def test_unsloth_claw_follows_a_claw_the_window_started(service):
    await service.start(owner_subject = "unsloth")
    lease = str(uuid.uuid4())
    attached = await service.start(owner_subject = "unsloth", lease_id = lease)
    assert attached["attached"] is True and attached["controller"] == "studio"
    with pytest.raises(claw_service.ClawConflict):
        await service.stop(lease)  # the follower cannot stop it
    assert service.running


@pytest.mark.asyncio
async def test_the_window_cannot_take_over_a_terminal_claw(service):
    lease = str(uuid.uuid4())
    follower = service.events.subscribe(lease)
    await service.start(owner_subject = "unsloth", lease_id = lease)
    with pytest.raises(claw_service.ClawConflict):
        await service.start(owner_subject = "unsloth")
    # Stop from the window stops it, and keeps it off at Studio's start.
    await service.stop(disable = True)
    assert not service.running and claw_config.load_config()["enabled"] is False
    service.events.unsubscribe(follower)


@pytest.mark.asyncio
async def test_a_failed_autostart_keeps_its_error_and_studio_goes_on(service, monkeypatch):
    config = claw_config.load_config(apply_env = False)
    config["enabled"] = True
    claw_config.save_config(config)

    def broken(self):
        raise OSError("disk full")

    monkeypatch.setattr(claw_service.ClawService, "_prepare", broken)
    await claw_service.autostart(None, delay_s = 0)
    assert not service.running and "disk full" in (service.last_error or "")
