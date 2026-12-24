# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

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

CURRENT, FIRST, SECOND = "owner/current-GGUF", "owner/first-GGUF", "owner/second-GGUF"
HUGE, CLOUD = "owner/huge-GGUF", "external::conn-1::big-model"


class Studio:
    def __init__(self, service) -> None:
        self.service = service
        self.model = None
        self.loading = False
        self.loads: list[str] = []

    async def state(self, _keeper = None):
        ready = bool(self.model) and not self.loading
        state = {"ready": ready, "loading": self.loading, "model": self.model}
        return {**state, "context": 32768, "vision": False}

    async def load(self, _keeper, model, *_args):
        self.loads.append(model)
        if model == HUGE:
            return False, "Not enough memory."
        self.loading = True
        await asyncio.sleep(0.6)
        self.loading = False
        self.model = model
        return True, ""

    def turn_model(
        self,
        _keeper = None,
        _job_model = None,
    ):
        return self.model if self.service.config.get("model") == self.model else None

    async def pick(self, model):
        _save(model)
        await self.service.apply_settings({"model": model})

    async def restart(
        self,
        configured,
        served = None,
    ):
        await self.service.stop()
        _save(configured)
        self.model = served
        await _start(self.service)

    async def shown(self) -> tuple:
        view = (await self.service.full_status())["model"]
        return view["state"], view["name"], view["loaded_instead"]

    def saved(self) -> str | None:
        assert self.service.config["model"] == claw_config.load_config()["model"]
        return self.service.config["model"]

    def notices(self) -> list[str]:
        return [n["text"] for n in self.service.status()["notices"] if n.get("kind") == "model"]


def _save(model) -> None:
    config = claw_config.load_config()
    config["model"] = model
    claw_config.save_config(config)


@pytest.fixture()
def studio(claw, monkeypatch):  # noqa: F811
    studio = Studio(claw[0])
    monkeypatch.setattr(ModelKeeper, "model_state", lambda keeper: studio.state())
    monkeypatch.setattr(ModelKeeper, "turn_model", lambda *args: studio.turn_model(*args))
    monkeypatch.setattr(keepwarm, "get_last_unloaded_model", lambda: None)
    return studio


async def test_the_configured_model_loads_only_when_studio_serves_none(studio, monkeypatch):
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))
    await studio.restart(None)
    await asyncio.sleep(0.3)
    state, _name, loaded_instead = await studio.shown()
    assert state == "none" and loaded_instead is False

    await studio.restart(FIRST, served = CURRENT)
    await asyncio.sleep(0.5)
    assert await studio.shown() == ("ready", CURRENT, True)
    assert studio.loads == []

    await studio.service.studio.notice("Couldn't load it before the restart.", kind = "model")
    await studio.restart(FIRST)
    assert (await studio.shown())[:2] == ("loading", FIRST)
    assert await _until(lambda: studio.model == FIRST)
    assert await studio.shown() == ("ready", FIRST, False)
    assert studio.loads == [FIRST] and studio.notices() == []

    for served, before, name in ((FIRST, FIRST, "first"), (None, CLOUD, "big-model")):
        studio.model, studio.service.config["model"] = served, before
        await studio.pick(HUGE)
        assert await _until(lambda: studio.service.models.picked is None)
        assert studio.saved() == before
        notice = studio.notices()[-1]
        assert "huge" in notice and f"Still using {name}" in notice


@pytest.mark.parametrize("loads_at_start", [True, False])
async def test_a_message_loads_the_model_again_after_the_load_at_start(
    claw,  # noqa: F811
    studio,
    monkeypatch,
    loads_at_start,
):
    service, script, telegram = claw

    async def load(keeper, model, *_args):
        if not loads_at_start and not studio.loads:
            studio.loads.append(model)
            return False, "The repo was not found."
        return await studio.load(keeper, model)

    monkeypatch.setattr(ModelKeeper, "load_model", load)
    await studio.restart(FIRST)
    assert await _until(lambda: service.models.loading_task.done())
    assert studio.loads == [FIRST]

    studio.model = None
    await _say(telegram, "hi")
    assert await _until(lambda: script.calls and not service.lane.turn_active)
    assert studio.loads == [FIRST, FIRST]
    await _settled("done")


async def test_a_pick_waits_for_running_replies(claw, studio, monkeypatch):  # noqa: F811
    service, script, telegram = claw
    studio.model = CURRENT

    async def gated(request, *_args, **_kwargs):
        inference._raise_or_cancel_active_generations(force = False, action = "Loading a model")
        await studio.load(None, request.model_path)

    monkeypatch.setattr(inference, "load_model_gated", gated)
    monkeypatch.setattr(models, "PICK_POLL_S", 0.05)
    reply = threading.Event()
    with active_generations.ActiveGeneration(reply, thread_id = "chat"):
        for model, name in ((FIRST, "first"), (SECOND, "second")):
            await studio.pick(model)
            assert await _until(lambda: f"{name} loads when" in "".join(studio.notices()))
            assert len(studio.notices()) == 1 and studio.saved() == model
            assert await studio.shown() == ("loading", model, False)

        state = await service.models.ensure_model(threading.Event(), notify = False, wait_s = 0)
        assert state["model"] == CURRENT and service.models.picked == SECOND
        [waiting] = await _say(telegram, "hi")
        assert "second loads when" in waiting and script.calls == []

        await studio.pick(CURRENT)
        assert await _until(lambda: script.calls and not service.lane.turn_active)
        assert await _until(lambda: studio.notices() == [])
        assert studio.loads == []

        await studio.pick(SECOND)
        assert await _until(studio.notices)
        assert not reply.is_set()
    assert await _until(lambda: studio.model == SECOND and service.models.picked is None)
    assert studio.loads == [SECOND] and studio.saved() == SECOND and studio.notices() == []


@pytest.mark.parametrize(
    ("picks", "cancellable", "served", "loads"),
    [
        ((FIRST, CURRENT), True, CURRENT, [FIRST]),
        ((FIRST, CURRENT), False, CURRENT, [FIRST, CURRENT]),
        ((FIRST, SECOND), True, SECOND, [FIRST, SECOND]),
        ((FIRST, CURRENT, FIRST), True, FIRST, [FIRST, FIRST]),
        ((FIRST, None), True, FIRST, [FIRST]),
        ((FIRST, "connection"), True, FIRST, [FIRST]),
    ],
)
async def test_the_last_pick_wins_over_a_load_still_running(
    studio, monkeypatch, picks, cancellable, served, loads
):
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

    def slow_turn_model(*_args):
        time.sleep(0.1)
        return studio.turn_model()

    monkeypatch.setattr(inference, "load_model_gated", gated)
    monkeypatch.setattr(models, "is_connection", lambda model: model == "connection")
    monkeypatch.setattr(ModelKeeper, "turn_model", slow_turn_model)
    for model in picks:
        await studio.pick(model)
        if model in (FIRST, SECOND):
            assert await _until(lambda: studio.loads[-1:] == [model])
    await asyncio.sleep(0.2)
    downloaded.set()
    assert await _until(lambda: studio.service.models.pick_task.done())

    assert (studio.model, studio.loads) == (served, loads)
    assert studio.saved() == picks[-1] and studio.notices() == []
    assert studio.service.models.picked is None


@pytest.mark.parametrize("loaded", [True, False])
async def test_a_turn_runs_on_the_chosen_model_only_once_it_is_loaded(monkeypatch, loaded):
    from core.scheduled_tasks import scheduler

    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda model: loaded)
    keeper = ModelKeeper(SimpleNamespace(config = {"model": "unsloth/a"}))
    assert keeper.turn_model() == ("unsloth/a" if loaded else None)
