# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's model when it starts."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from core.claw import config as claw_config
from core.claw import engine
from core.claw import service as claw_service
from core.claw.models import ModelKeeper

from ._fake_telegram_api import OWNER_ID
from .test_claw_service import TOKEN, Script, _until, fake  # noqa: F401

CONFIGURED = "org/model-GGUF:Q4_K_M"


class Studio:
    def __init__(
        self,
        model = None,
        load_s: float = 0.4,
        fails: str = "",
    ) -> None:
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

    def turn_model(
        self,
        keeper,
        job_model = None,
    ):
        configured = keeper.claw.config.get("model")
        return configured if configured and configured == self.model else None

    async def load(self, keeper, model):
        self.loads.append(model)
        self.loading = True
        await asyncio.sleep(self.load_s)
        self.loading = False
        if self.fails:
            return False, self.fails
        self.model = model
        return True, ""


async def _start(
    monkeypatch,
    tmp_path,
    fake,
    studio: Studio,
    model = None,
):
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
    monkeypatch.setattr(
        ModelKeeper,
        "turn_model",
        lambda keeper, job_model = None: studio.turn_model(keeper, job_model),
    )
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)
    service = claw_service.ClawService(None)
    await service.start(lease_id = str(uuid.uuid4()), owner_subject = "unsloth")
    return service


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
        assert ready["loaded_instead"] is False
        assert studio.loads == [CONFIGURED]
        assert [n for n in service.status()["notices"] if n.get("kind") == "model"] == []
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_a_model_studio_already_serves_is_left_alone(fake, tmp_path, monkeypatch):
    studio = Studio(model = "owner/chosen-GGUF")
    service = await _start(monkeypatch, tmp_path, fake, studio, CONFIGURED)
    try:
        await asyncio.sleep(0.5)
        assert studio.loads == []
        view = await _model(service)
        assert view["state"] == "ready" and view["name"] == "owner/chosen-GGUF"
        assert view["loaded_instead"] is True
    finally:
        await service.stop()


@pytest.mark.asyncio
async def test_none_only_when_nothing_is_configured_or_served(fake, tmp_path, monkeypatch):
    studio = Studio()
    service = await _start(monkeypatch, tmp_path, fake, studio)
    try:
        await asyncio.sleep(0.3)
        assert studio.loads == []
        nothing = await _model(service)
        assert nothing["state"] == "none" and nothing["loaded_instead"] is False
        service.config["model"] = CONFIGURED
        idle = await _model(service)
        assert idle["state"] == "idle" and idle["name"] == CONFIGURED
    finally:
        await service.stop()
