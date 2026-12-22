# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio

import pytest

import core.inference.llama_keepwarm as keepwarm
from core.claw import config as claw_config
from core.claw.models import ModelKeeper

from .test_claw_service import _start, _until, claw, fake  # noqa: F401

pytestmark = pytest.mark.asyncio

CONFIGURED = "org/model-GGUF:Q4_K_M"


class Studio:
    def __init__(self) -> None:
        self.model = None
        self.loading = False
        self.loads: list[str] = []

    async def state(self, _keeper):
        return {
            "ready": bool(self.model) and not self.loading,
            "loading": self.loading,
            "model": self.model,
            "context": 32768,
            "vision": False,
        }

    async def load(self, _keeper, model):
        self.loads.append(model)
        self.loading = True
        await asyncio.sleep(0.6)
        self.loading = False
        self.model = model
        return True, ""


async def _model(service) -> tuple:
    view = (await service.full_status())["model"]
    return view["state"], view["name"], view["loaded_instead"]


async def test_the_configured_model_loads_only_when_studio_serves_none(claw, monkeypatch):  # noqa: F811
    service, _script, _fake = claw
    studio = Studio()

    def turn_model(keeper, job_model = None):
        configured = keeper.claw.config.get("model")
        return configured if configured and configured == studio.model else None

    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(ModelKeeper, "load_model", lambda keeper, m: studio.load(keeper, m))
    monkeypatch.setattr(ModelKeeper, "turn_model", turn_model)
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)

    async def restart(configured, served = None):
        await service.stop()
        config = claw_config.load_config()
        config["model"], studio.model = configured, served
        claw_config.save_config(config)
        await _start(service)

    await restart(None)
    await asyncio.sleep(0.3)
    state, _name, loaded_instead = await _model(service)
    assert state == "none" and loaded_instead is False
    service.config["model"] = CONFIGURED
    assert (await _model(service))[:2] == ("idle", CONFIGURED)

    await restart(CONFIGURED, served = "owner/chosen-GGUF")
    await asyncio.sleep(0.5)
    assert await _model(service) == ("ready", "owner/chosen-GGUF", True)
    assert studio.loads == []

    await restart(CONFIGURED)
    assert (await _model(service))[:2] == ("loading", CONFIGURED)
    assert await _until(lambda: studio.model == CONFIGURED)
    assert await _model(service) == ("ready", CONFIGURED, False)
    assert studio.loads == [CONFIGURED]
    assert [n for n in service.status()["notices"] if n.get("kind") == "model"] == []

    async def pick(model):
        config = claw_config.load_config()
        config["model"] = model
        claw_config.save_config(config)
        await service.apply_settings({"model": model})

    await pick("owner/bigger-GGUF")
    assert await _model(service) == ("loading", "owner/bigger-GGUF", False)
    assert await _until(lambda: studio.model == "owner/bigger-GGUF")
    assert await _until(lambda: service.models.picked is None)
    assert await _model(service) == ("ready", "owner/bigger-GGUF", False)

    async def too_big(_keeper, _model):
        return False, "Not enough memory."

    monkeypatch.setattr(ModelKeeper, "load_model", too_big)
    await pick("owner/huge-GGUF")
    assert await _until(lambda: service.models.picked is None)
    assert service.config["model"] == claw_config.load_config()["model"] == "owner/bigger-GGUF"
    [notice] = [n for n in service.status()["notices"] if n.get("kind") == "model"]
    assert "huge" in notice["text"] and "Still using bigger" in notice["text"]
