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
        self.said: list[str] = []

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
        await self.service.apply_settings({"model": model})

    def command(self, model) -> asyncio.Task:
        async def reply(text):
            self.said.append(text)

        return asyncio.create_task(self.service.models.switch(model, reply))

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
    monkeypatch.setattr(models, "find_connection", lambda _name: None)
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
@pytest.mark.parametrize("commands", [(), (0,), (1, 2), (0, 1, 2)])
async def test_the_last_pick_wins_over_a_load_still_running(
    studio, monkeypatch, picks, cancellable, served, loads, commands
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
    monkeypatch.setattr(models, "connection_problem", lambda _model: None)
    monkeypatch.setattr(models, "model_name", str)
    switches = []
    for index, model in enumerate(picks):
        if index in commands and model:
            told = len(studio.said)
            switches.append(studio.command(model))
            starts = (f"Loading {model}", f"Using {model}")
            assert await _until(lambda: any(t.startswith(starts) for t in studio.said[told:]))
        else:
            await studio.pick(model)
        if model in (FIRST, SECOND):
            assert await _until(lambda: studio.loads[-1:] == [model])
    await asyncio.sleep(0.2)
    downloaded.set()
    assert await _until(lambda: studio.service.models.pick_task.done())
    await asyncio.gather(*switches)

    assert (studio.model, studio.loads) == (served, loads)
    assert studio.saved() == picks[-1] and studio.notices() == []
    assert studio.service.models.picked is None
    if len(picks) - 1 in commands and picks[-1]:
        # The reply to an earlier command may come after it.
        assert f"Using {picks[-1]} now." in studio.said[-2:]


@pytest.mark.parametrize("by_command", [False, True])
async def test_a_choice_made_during_the_check_of_another_wins(studio, monkeypatch, by_command):
    studio.model = CURRENT
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))

    def slow_turn_model(*_args):
        time.sleep(0.2)
        return studio.turn_model()

    monkeypatch.setattr(ModelKeeper, "turn_model", slow_turn_model)
    first = studio.command(FIRST) if by_command else asyncio.create_task(studio.pick(FIRST))
    assert await _until(lambda: studio.service.config["model"] == FIRST)
    second = asyncio.create_task(studio.pick(SECOND)) if by_command else studio.command(SECOND)
    await asyncio.gather(first, second)
    assert await _until(lambda: studio.model == SECOND)
    assert await _until(lambda: studio.service.models.pick_task.done())
    # A load of the first may have begun: it is stopped.
    assert studio.loads[-1] == SECOND and studio.saved() == SECOND
    said = f"Not switching to {FIRST}: you picked {SECOND} since."
    assert studio.said[-1] == (said if by_command else f"Using {SECOND} now.")


@pytest.mark.parametrize("by_command", [False, True])
@pytest.mark.parametrize("later", [SECOND, CURRENT, CLOUD])
async def test_a_command_slow_to_find_its_model_never_undoes_a_later_choice(
    studio, monkeypatch, by_command, later
):
    studio.model = CURRENT
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))
    monkeypatch.setattr(models, "connection_problem", lambda _model: None)
    monkeypatch.setattr(models, "model_name", str)
    found = threading.Event()

    def find(name):
        assert name != FIRST or found.wait(5)

    monkeypatch.setattr(models, "find_connection", find)
    slow = studio.command(FIRST)
    await asyncio.sleep(0.1)
    if by_command:
        # A later one that names no model is no choice, and does not count.
        await studio.command(later)
        await studio.command("no-such-model")
    else:
        await studio.pick(later)
    found.set()
    await slow
    assert await _until(lambda: studio.service.models.picked is None)
    assert studio.saved() == later and FIRST not in studio.loads
    assert studio.said[-1] == f"Not switching to {FIRST}: you picked {later} since."


async def test_a_command_still_counts_after_a_later_one_that_names_no_model(studio, monkeypatch):
    studio.model = CURRENT
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))
    found = threading.Event()
    monkeypatch.setattr(
        models, "find_connection", lambda name: None if name != FIRST else found.wait(5) and None
    )
    slow = studio.command(FIRST)
    await asyncio.sleep(0.1)
    await studio.command("no-such-model")
    found.set()
    await slow
    assert studio.model == FIRST and studio.saved() == FIRST


@pytest.mark.parametrize("rival", ["command", "failed load", "heartbeat"])
async def test_nothing_writes_an_older_model_over_the_one_being_saved(studio, monkeypatch, rival):
    from routes import claw as claw_routes

    service, update, written = studio.service, claw_config.update_config, threading.Event()
    studio.model = CURRENT
    await studio.pick(CURRENT)
    failing = asyncio.Event()

    async def load(keeper, model, *_args):
        if model == HUGE:
            await failing.wait()
        return await studio.load(keeper, model)

    def slow_update(change):
        saved = update(change)
        if saved["model"] == SECOND and not written.is_set():
            written.set()
            time.sleep(0.5)
        return saved

    def slow_turn_model(*_args):
        if service.config["model"] == FIRST:
            time.sleep(0.2)
        return studio.turn_model()

    async def body():
        return {"model": SECOND}

    monkeypatch.setattr(ModelKeeper, "load_model", load)
    monkeypatch.setattr(ModelKeeper, "turn_model", slow_turn_model)
    monkeypatch.setattr(claw_config, "update_config", slow_update)
    monkeypatch.setattr(claw_routes, "_service", lambda _request: service)
    older = []
    if rival == "command":
        older.append(studio.command(FIRST))
        assert await _until(lambda: service.config["model"] == FIRST)
    elif rival == "failed load":
        older.append(studio.command(HUGE))
        assert await _until(lambda: service.models.pick_load)
    save = asyncio.create_task(claw_routes.claw_patch_settings(SimpleNamespace(json = body), "u"))
    assert await _until(written.is_set)
    if rival == "failed load":
        failing.set()
    elif rival == "heartbeat":
        await service.run_command("studio", "/heartbeat on")
        assert claw_config.load_config()["heartbeat"]["enabled"]
    assert (await save)["model"] == SECOND
    failing.set()
    await asyncio.gather(*older)
    assert await _until(lambda: studio.model == SECOND and service.models.picked is None)
    assert studio.saved() == SECOND


async def test_a_reply_held_back_by_telegram_does_not_hold_back_the_next_choice(
    studio, monkeypatch
):
    studio.model = CURRENT
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))
    release, reached = asyncio.Event(), asyncio.Event()

    async def held(_text):
        reached.set()
        await release.wait()

    slow = asyncio.create_task(studio.service.models.switch(FIRST, held))
    await reached.wait()
    await studio.pick(SECOND)
    assert await _until(lambda: studio.model == SECOND)
    release.set()
    await slow
    assert studio.saved() == SECOND and studio.model == SECOND


@pytest.mark.parametrize("by_command", [False, True])
async def test_a_first_model_that_fails_to_load_is_not_kept(studio, monkeypatch, by_command):
    monkeypatch.setattr(ModelKeeper, "load_model", lambda *args: studio.load(*args))
    await studio.restart(None)
    if by_command:
        await studio.command(HUGE)
        assert "Not enough memory" in studio.said[-1] and "Still using" not in studio.said[-1]
    else:
        await studio.pick(HUGE)
    assert await _until(lambda: studio.service.models.picked is None)
    assert await _until(lambda: claw_config.load_config()["model"] is None)
    assert studio.saved() is None and studio.loads == [HUGE]


async def test_a_model_command_waits_for_a_chat_and_tells_how_it_ended(studio, monkeypatch):
    studio.model = CURRENT
    await studio.pick(CURRENT)

    async def gated(request, *_args, **_kwargs):
        inference._raise_or_cancel_active_generations(force = False, action = "Loading a model")
        ok, detail = await studio.load(None, request.model_path)
        if not ok:
            raise HTTPException(status_code = 500, detail = detail)

    monkeypatch.setattr(inference, "load_model_gated", gated)
    monkeypatch.setattr(models, "PICK_POLL_S", 0.05)
    with active_generations.ActiveGeneration(threading.Event(), thread_id = "chat"):
        switch = studio.command(FIRST)
        assert await _until(lambda: studio.said)
        assert "first loads when the running chats" in studio.said[0]
        assert studio.loads == [] and studio.saved() == FIRST
    await switch
    assert studio.model == FIRST and studio.said[1:] == [f"Using {FIRST} now."]

    await studio.command(HUGE)
    assert "Not enough memory" in studio.said[-1] and "Still using first" in studio.said[-1]
    assert await _until(lambda: claw_config.load_config()["model"] == FIRST)
    assert studio.saved() == FIRST and studio.notices() == []


@pytest.mark.parametrize("loaded", [True, False])
async def test_a_turn_runs_on_the_chosen_model_only_once_it_is_loaded(monkeypatch, loaded):
    from core.scheduled_tasks import scheduler

    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda model: loaded)
    keeper = ModelKeeper(SimpleNamespace(config = {"model": "unsloth/a"}))
    assert keeper.turn_model() == ("unsloth/a" if loaded else None)


@pytest.mark.parametrize("gguf", [True, False])
@pytest.mark.parametrize("then", [None, CLOUD])
async def test_a_pick_that_does_not_load_leaves_the_earlier_model_loaded(
    studio, monkeypatch, gguf, then
):
    identity, launch = (CURRENT, "Q4"), {"kwargs": {"ctx": 4096}}
    backend = SimpleNamespace(active_model_name = None if gguf else CURRENT)
    replayed, stashed = [], []
    started, go_on = asyncio.Event(), asyncio.Event()

    def serve(model):
        studio.model = model
        backend.active_model_name = None if gguf else model

    async def load(_keeper, model, *_):
        studio.loads.append(model)
        if model == CURRENT:
            serve(CURRENT)
            return True, ""
        # It makes room before it turns out that it does not fit.
        serve(None)
        started.set()
        await go_on.wait()
        return False, "Not enough memory."

    async def reload(_keeper, model):
        replayed.append((model, stashed[-1]))
        serve(CURRENT)
        return True, ""

    await studio.restart(CURRENT, CURRENT)
    monkeypatch.setattr(ModelKeeper, "load_model", load)
    monkeypatch.setattr(ModelKeeper, "reload_model", reload)
    monkeypatch.setattr(ModelKeeper, "model_state", lambda _keeper, _model = None: studio.state())
    monkeypatch.setattr(
        keepwarm, "loaded_identity", lambda: identity if studio.model and gguf else None
    )
    monkeypatch.setattr(keepwarm, "launch_to_replay", lambda: launch)
    monkeypatch.setattr(keepwarm, "stash_for_reload", lambda *kept: stashed.append(kept))
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    await studio.pick(FIRST)
    await asyncio.wait_for(started.wait(), 10)
    if then:
        await studio.pick(then)
    go_on.set()
    assert await _until(lambda: studio.service.models.pick_task.done())
    assert studio.model == CURRENT and studio.saved() == (then or CURRENT)
    assert replayed == ([(None, (identity, launch))] if gguf else [])
    assert studio.loads == ([FIRST] if gguf else [FIRST, CURRENT])
