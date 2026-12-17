# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's model when it starts: a configured model nothing serves starts loading at once, a
model Studio serves is left alone, and the window's status says which of ready, loading, idle
(loads when needed) or none (choose one) it is."""

from __future__ import annotations

import asyncio
import time
import uuid

import pytest

from core.claw import config as claw_config
from core.claw import engine
from core.claw import service as claw_service
from core.claw.models import ModelKeeper

from ._fake_telegram_api import OWNER_ID
from .test_claw_service import TOKEN, Script, fake  # noqa: F401

CONFIGURED = "org/model-GGUF:Q4_K_M"


class Studio:
    """What Studio serves: nothing, a model loading, or a model ready."""

    def __init__(self, model = None, load_s: float = 0.4, fails: str = "") -> None:
        self.model = model
        self.loading = False
        self.load_s = load_s
        self.fails = fails
        self.loads: list[str] = []

    async def state(self, keeper):
        return {
            "ready": bool(self.model) and not self.loading,
            "loading": self.loading,
            "model": self.model,
            "context": 32768,
            "vision": False,
        }

    async def load(self, keeper, model):
        self.loads.append(model)
        self.loading = True
        await asyncio.sleep(self.load_s)
        self.loading = False
        if self.fails:
            return False, self.fails
        self.model = model
        return True, ""


async def _start(monkeypatch, tmp_path, fake, studio: Studio, model = None):
    import core.inference.llama_keepwarm as keepwarm

    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "projects"))
    config = claw_config.load_config()
    config["model"] = model
    config["telegram"].update(
        {"api_base": fake.base, "owner_user_id": OWNER_ID, "owner_chat_id": OWNER_ID}
    )
    claw_config.save_config(config)
    claw_config.save_token(TOKEN)
    monkeypatch.setattr(engine, "run_turn", Script())
    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(ModelKeeper, "load_model", lambda keeper, m: studio.load(keeper, m))
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)
    service = claw_service.ClawService(None)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    return service


async def _until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if await predicate() if asyncio.iscoroutinefunction(predicate) else predicate():
            return True
        await asyncio.sleep(0.05)
    return False


async def _model(service) -> dict:
    return (await service.full_status())["model"]


@pytest.mark.asyncio
async def test_a_configured_model_starts_loading_when_the_claw_starts(fake, tmp_path, monkeypatch):
    studio = Studio(load_s = 0.6)
    service = await _start(monkeypatch, tmp_path, fake, studio, CONFIGURED)
    try:
        first = await _model(service)
        assert first["state"] == "loading" and first["name"] == CONFIGURED
        assert await _until(lambda: studio.model == CONFIGURED)
        ready = await _model(service)
        assert ready["state"] == "ready" and ready["name"] == CONFIGURED
        assert studio.loads == [CONFIGURED]  # once, not again for the first message
        assert [n for n in service.status()["notices"] if n.get("kind") == "model"] == []
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_a_model_studio_already_serves_is_left_alone(fake, tmp_path, monkeypatch):
    """The owner loaded another model in Studio: the claw answers with it, as its turns do, and
    loads nothing over it."""
    studio = Studio(model = "owner/chosen-GGUF")
    service = await _start(monkeypatch, tmp_path, fake, studio, CONFIGURED)
    try:
        await asyncio.sleep(0.5)
        assert studio.loads == []
        view = await _model(service)
        assert view["state"] == "ready" and view["name"] == "owner/chosen-GGUF"
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_none_only_when_nothing_is_configured_or_served(fake, tmp_path, monkeypatch):
    """Nothing configured and nothing served is "none" (the owner has to choose); a configured
    model that is not loaded, as after Studio's idle unload, is "idle" (it loads when needed)."""
    studio = Studio()
    service = await _start(monkeypatch, tmp_path, fake, studio)
    try:
        await asyncio.sleep(0.3)
        assert studio.loads == []
        assert (await _model(service))["state"] == "none"
        service.config["model"] = CONFIGURED
        idle = await _model(service)
        assert idle["state"] == "idle" and idle["name"] == CONFIGURED
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_a_failed_start_load_is_said_once_in_the_window(fake, tmp_path, monkeypatch):
    studio = Studio(fails = "Not enough GPU memory")
    service = await _start(monkeypatch, tmp_path, fake, studio, CONFIGURED)
    try:

        def notices() -> list[str]:
            return [n["text"] for n in service.status()["notices"] if n.get("kind") == "model"]

        assert await _until(lambda: notices() != [])
        await asyncio.sleep(0.5)
        assert notices() == [
            "Couldn't load model: Not enough GPU memory. Claw tries again when a message "
            "arrives, or choose another model in Settings › Model."
        ]
        assert studio.loads == [CONFIGURED]
        assert (await _model(service))["state"] == "idle"
        # Telegram is not told at start; a message that still finds no model gets the usual
        # notice there.
        assert [m for m in fake.sent if m["method"] == "sendMessage"] == []
    finally:
        await service.stop()
