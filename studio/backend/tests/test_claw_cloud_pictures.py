# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import uuid

import pytest
from PIL import Image

from core.claw.engine import TurnFailed
from core.claw.lane import _REFUSES_PICTURES
from core.claw.models import ModelKeeper, connection_vision
from storage import providers_db

from .test_claw_connections import _cancel, _turn, provider  # noqa: F401
from .test_claw_service import _sent, _texts, claw, fake, fresh_provider_clients  # noqa: F401

PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


@pytest.mark.parametrize(
    "kind, model, inputs, expected",
    [
        ("openrouter", "m", ["text", "image"], True),
        ("openrouter", "m", ["text"], False),
        ("custom", "m", None, None),
        ("mistral", "m", ["text", "image"], False),
        ("zai", "glm-5.2", ["image"], False),
        (None, "m", ["image"], False),
    ],
)
def test_a_connection_sees_what_its_catalog_says(monkeypatch, kind, model, inputs, expected):
    monkeypatch.setattr("routes.providers.cached_catalog_model_inputs", lambda *_: inputs)
    connection = uuid.uuid4().hex
    if kind:
        providers_db.create_provider(connection, kind, "Cloud", "https://example.test/v1")
    assert connection_vision(f"external::{connection}::{model}") is expected


@pytest.mark.asyncio
async def test_a_picture_reaches_the_provider_and_a_refusal_is_recognised(provider):  # noqa: F811
    look = [{"role": "user", "content": [{"type": "text", "text": "look"}, PICTURE]}]
    provider.answer = lambda body: {"content": "ok"}
    assert (await _turn(_cancel(), [], tools = False, messages = look)).content == "ok"
    assert PICTURE in provider.requests[-1]["messages"][-1]["content"]
    provider.mode = "text_only"
    with pytest.raises(TurnFailed) as refused:
        await _turn(_cancel(), [], tools = False, messages = look)
    assert refused.value.code == "failed" and _REFUSES_PICTURES.search(refused.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vision, refusal, sent",
    [
        (True, None, [True]),
        (False, None, [False]),
        (None, "image input is not supported", [True, False]),
        (None, "Bad request", [True, True, False]),
    ],
)
async def test_a_refused_picture_is_dropped_not_the_reply(
    claw,  # noqa: F811
    tmp_path,
    monkeypatch,
    vision,
    refusal,
    sent,
):
    service, script, telegram = claw

    async def state(keeper):
        return {"ready": True, "loading": False, "model": "m", "context": None, "vision": vision}

    def has_picture(messages):
        return isinstance(messages[-1]["content"], list)

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    service.config["model"] = f"external::{uuid.uuid4().hex}::m"
    script.reply = lambda messages, *_: (
        TurnFailed("failed", refusal) if refusal and has_picture(messages) else "answered"
    )
    Image.new("RGB", (8, 8)).save(tmp_path / "photo.png")
    telegram.inject_document(str(tmp_path / "photo.png"))
    await _sent(telegram, 0, predicate = lambda out: "answered" in _texts(out)[-1])
    assert [has_picture(call["messages"]) for call in script.calls] == sent
    told = ["cannot see pictures" in str(call["messages"][-1]["content"]) for call in script.calls]
    assert told == [not picture for picture in sent]
    assert ("view_image" in script.calls[0]["tools"]["enabled_tools"]) is (vision is True)
