# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from fastapi import HTTPException

import core.inference.llama_keepwarm as keepwarm
import routes.inference as inference
from core.claw import config as claw_config
from core.claw import models
from core.claw.models import ModelKeeper
from state import active_generations

from .test_claw_service import _say, _settled, _start, _until, claw, fake  # noqa: F401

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
    monkeypatch.setattr(ModelKeeper, "load_model", lambda keeper, m, *_args: studio.load(keeper, m))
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

    await service.studio.notice("Couldn't load it before the restart.", kind = "model")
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

    async def too_big(_keeper, _model, *_args):
        return False, "Not enough memory."

    monkeypatch.setattr(ModelKeeper, "load_model", too_big)
    await pick("owner/huge-GGUF")
    assert await _until(lambda: service.models.picked is None)
    assert service.config["model"] == claw_config.load_config()["model"] == "owner/bigger-GGUF"
    [notice] = [n for n in service.status()["notices"] if n.get("kind") == "model"]
    assert "huge" in notice["text"] and "Still using bigger" in notice["text"]


@pytest.mark.parametrize("loads_at_start", [True, False])
async def test_a_message_loads_the_model_again_after_the_load_at_start(
    claw,  # noqa: F811
    monkeypatch,
    loads_at_start,
):
    service, script, telegram = claw
    studio = Studio()

    async def load(keeper, model, *_args):
        if not loads_at_start and not studio.loads:
            studio.loads.append(model)
            return False, "The repo was not found."
        return await studio.load(keeper, model)

    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(ModelKeeper, "load_model", load)
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)

    await service.stop()
    config = claw_config.load_config()
    config["model"] = CONFIGURED
    claw_config.save_config(config)
    await _start(service)
    assert await _until(lambda: service.models.loading_task.done())
    assert studio.loads == [CONFIGURED]

    studio.model = None
    await _say(telegram, "hi")
    assert await _until(lambda: script.calls and not service.lane.turn_active)
    assert studio.loads == [CONFIGURED, CONFIGURED]
    await _settled("done")


async def test_a_pick_waits_for_running_replies_instead_of_being_dropped(claw, monkeypatch):  # noqa: F811
    service, script, telegram = claw
    studio = Studio()
    studio.model = "owner/current-GGUF"
    first, second = "owner/first-GGUF", "owner/second-GGUF"

    async def gated(request, *_args, **_kwargs):
        inference._raise_or_cancel_active_generations(force = False, action = "Loading a model")
        await studio.load(None, request.model_path)

    monkeypatch.setattr(inference, "load_model_gated", gated)
    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(
        ModelKeeper,
        "turn_model",
        lambda keeper, job_model = None: (
            studio.model if keeper.claw.config.get("model") == studio.model else None
        ),
    )
    monkeypatch.setattr(models, "PICK_POLL_S", 0.05)

    async def pick(model):
        config = claw_config.load_config()
        config["model"] = model
        claw_config.save_config(config)
        await service.apply_settings({"model": model})

    def saved():
        return service.config["model"], claw_config.load_config()["model"]

    def notices():
        return [n["text"] for n in service.status()["notices"] if n.get("kind") == "model"]

    reply = threading.Event()
    with active_generations.ActiveGeneration(reply, thread_id = "chat"):
        await pick(first)
        assert await _until(lambda: any("first loads when" in text for text in notices()))
        assert saved() == (first, first) and await _model(service) == ("loading", first, False)

        await pick(second)
        assert await _until(lambda: any("second loads when" in text for text in notices()))
        assert len(notices()) == 1 and saved() == (second, second)

        state = await service.models.ensure_model(threading.Event(), notify = False, wait_s = 0)
        assert state["model"] == "owner/current-GGUF" and service.models.picked == second

        [waiting] = await _say(telegram, "hi")
        assert "second loads when" in waiting and script.calls == []

        await pick("owner/current-GGUF")
        assert await _until(lambda: script.calls and not service.lane.turn_active)
        assert await _until(lambda: notices() == [])
        assert studio.loads == []

        await pick(second)
        assert await _until(lambda: notices())
        assert not reply.is_set()
    assert await _until(lambda: studio.model == second and service.models.picked is None)
    assert studio.loads == [second] and saved() == (second, second) and notices() == []


CURRENT, FIRST, SECOND = "owner/current-GGUF", "owner/first-GGUF", "owner/second-GGUF"


@pytest.mark.parametrize(
    ("picks", "cancellable", "served", "loads"),
    [
        ((FIRST, CURRENT), True, CURRENT, [FIRST]),
        ((FIRST, CURRENT), False, CURRENT, [FIRST, CURRENT]),
        ((FIRST, SECOND), True, SECOND, [FIRST, SECOND]),
        ((FIRST, SECOND, CURRENT), True, CURRENT, [FIRST, SECOND]),
        ((FIRST, CURRENT, FIRST), True, FIRST, [FIRST, FIRST]),
        ((FIRST, None), True, FIRST, [FIRST]),
        ((FIRST, "connection"), True, FIRST, [FIRST]),
    ],
)
async def test_the_last_pick_wins_over_a_load_still_running(
    claw,  # noqa: F811
    monkeypatch,
    picks,
    cancellable,
    served,
    loads,
):
    service, _script, _telegram = claw
    studio = Studio()
    studio.model = CURRENT
    downloaded = asyncio.Event()

    async def gated(
        request,
        *_args,
        impl_kwargs = None,
        **_kwargs,
    ):
        cancel = (impl_kwargs or {}).get("load_cancel_event")
        studio.loads.append(request.model_path)
        studio.loading = True
        try:
            while not downloaded.is_set():
                if cancellable and cancel is not None and cancel.is_set():
                    raise HTTPException(status_code = 409, detail = "Model load cancelled")
                await asyncio.sleep(0.02)
            studio.model = None
            await asyncio.sleep(0.05)
            studio.model = request.model_path
        finally:
            studio.loading = False

    def turn_model(keeper, job_model = None):
        time.sleep(0.1)
        return studio.model if keeper.claw.config.get("model") == studio.model else None

    monkeypatch.setattr(inference, "load_model_gated", gated)
    monkeypatch.setattr(models, "is_connection", lambda model: model == "connection")
    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(ModelKeeper, "turn_model", turn_model)

    for model in picks:
        config = claw_config.load_config()
        config["model"] = model
        claw_config.save_config(config)
        await service.apply_settings({"model": model})
        if model in (FIRST, SECOND):
            assert await _until(lambda: studio.loads[-1:] == [model])
    await asyncio.sleep(0.2)
    downloaded.set()
    assert await _until(lambda: service.models.pick_task.done())

    assert (studio.model, studio.loads) == (served, loads)
    assert service.config["model"] == claw_config.load_config()["model"] == picks[-1]
    assert service.models.picked is None
    assert [n for n in service.status()["notices"] if n.get("kind") == "model"] == []


async def test_a_pick_made_while_the_last_one_settles_is_kept(claw, monkeypatch):  # noqa: F811
    service, _script, _telegram = claw
    studio = Studio()
    studio.model = CURRENT
    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state(keeper))
    monkeypatch.setattr(
        ModelKeeper,
        "turn_model",
        lambda keeper, job_model = None: (
            studio.model if keeper.claw.config.get("model") == studio.model else None
        ),
    )

    async def pick(model):
        config = claw_config.load_config()
        config["model"] = model
        claw_config.save_config(config)
        await service.apply_settings({"model": model})

    async def load(_keeper, model, *_args):
        studio.loads.append(model)
        if model == "owner/huge-GGUF":
            return False, "Not enough memory."
        studio.model = model
        return True, ""

    monkeypatch.setattr(ModelKeeper, "load_model", load)
    clear, state = service.studio.clear, ModelKeeper.model_state

    async def clear_then_pick(kind):
        await clear(kind)
        if studio.loads == [FIRST]:
            await pick(SECOND)

    monkeypatch.setattr(service.studio, "clear", clear_then_pick)
    await pick(FIRST)
    assert await _until(lambda: service.models.pick_task.done())
    assert studio.loads == [FIRST, SECOND]
    assert studio.model == service.config["model"] == SECOND

    async def pick_then_state(keeper):
        if studio.loads[-1] == "owner/huge-GGUF" and keeper.claw.config["model"] != FIRST:
            await pick(FIRST)
        return await state(keeper)

    monkeypatch.setattr(ModelKeeper, "model_state", pick_then_state)
    await pick("owner/huge-GGUF")
    assert await _until(lambda: service.models.pick_task.done())
    assert studio.loads == [FIRST, SECOND, "owner/huge-GGUF", FIRST]
    assert studio.model == service.config["model"] == claw_config.load_config()["model"] == FIRST
