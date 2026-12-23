# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import threading
import uuid

import pytest
from fastapi import FastAPI
from PIL import Image

from core.claw import engine
from core.claw.engine import TurnFailed
from core.claw.lane import _REFUSES_PICTURES
from core.claw.models import ModelKeeper, connection_vision
from storage import providers_db

from .test_claw_service import _sent, _texts, claw, fake, fresh_provider_clients  # noqa: F401
from .test_external_provider_sampling_over_the_wire import _Handler, _Server

PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


@pytest.mark.parametrize(
    "kind, inputs, expected",
    [
        ("openrouter", ["text", "image"], True),
        ("openrouter", ["text"], False),
        ("custom", None, None),
        ("mistral", ["text", "image"], False),
        ("github_copilot", None, False),
    ],
)
def test_a_connection_sees_what_its_catalog_says(monkeypatch, kind, inputs, expected):
    monkeypatch.setattr("routes.providers.cached_catalog_model_inputs", lambda *_: inputs)
    provider = uuid.uuid4().hex
    providers_db.create_provider(provider, kind, "Cloud", "https://example.test/v1")
    assert connection_vision(f"external::{provider}::m") is expected


def test_the_registry_outranks_the_catalog_and_a_removed_connection_sees_nothing(monkeypatch):
    monkeypatch.setattr("routes.providers.cached_catalog_model_inputs", lambda *_: ["image"])
    provider = uuid.uuid4().hex
    providers_db.create_provider(provider, "zai", "Cloud", "https://example.test/v1")
    assert connection_vision(f"external::{provider}::glm-5.2") is False
    assert connection_vision(f"external::{uuid.uuid4().hex}::m") is False


class _TextOnly(_Handler):
    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if b"image_url" not in body:
            raise AssertionError("the picture never left")
        data = json.dumps({"error": {"message": "image input is not supported"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


async def _look(server) -> engine.TurnResult:
    provider = uuid.uuid4().hex
    providers_db.create_provider(provider, "custom", "Cloud", server.base_url)
    return await engine.run_turn(
        FastAPI(),
        run_id = uuid.uuid4().hex,
        owner_subject = "unsloth",
        messages = [{"role": "user", "content": [{"type": "text", "text": "look"}, PICTURE]}],
        tool_fields = {"enable_tools": False},
        model = f"external::{provider}::m",
        timezone = "UTC",
        cancel_event = threading.Event(),
        timeout_s = 60,
    )


@pytest.mark.asyncio
async def test_a_picture_reaches_the_provider_and_a_refusal_is_recognised():
    with _Server() as server:
        assert (await _look(server)).content == "ok"
        assert PICTURE in server.bodies[-1]["messages"][-1]["content"]
    with _Server(handler = _TextOnly) as server:
        with pytest.raises(TurnFailed) as refused:
            await _look(server)
    assert refused.value.code == "failed" and _REFUSES_PICTURES.search(refused.value.message)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vision, refusal, sent",
    [
        (True, None, [True]),
        (False, None, [False]),
        (None, None, [True]),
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
    service, script, fake = claw  # noqa: F811

    async def state(keeper):
        return {"ready": True, "loading": False, "model": "m", "context": None, "vision": vision}

    monkeypatch.setattr(ModelKeeper, "model_state", state)
    service.config["model"] = f"external::{uuid.uuid4().hex}::m"

    def has_picture(messages):
        return isinstance(messages[-1]["content"], list)

    script.reply = lambda messages, *_: (
        TurnFailed("failed", refusal) if refusal and has_picture(messages) else "answered"
    )
    Image.new("RGB", (8, 8)).save(tmp_path / "photo.png")
    seq = len(fake.sent)
    fake.inject_document(str(tmp_path / "photo.png"))
    await _sent(fake, seq, predicate = lambda out: "answered" in _texts(out)[-1])
    assert [has_picture(call["messages"]) for call in script.calls] == sent
    assert ("view_image" in script.calls[0]["tools"]["enabled_tools"]) is (vision is True)
