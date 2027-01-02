# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from core.inference import external_provider, hosted_images
from core.inference.external_provider import ExternalProviderClient

OPENAI = "https://api.openai.com/v1"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"


def _png(color = "red"):
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format = "PNG")
    return buf.getvalue()


def _b64(data):
    return base64.b64encode(data).decode()


@pytest.fixture
def wire(monkeypatch):
    wire = SimpleNamespace(sent = [], reply = None)

    def handler(request):
        wire.sent.append(request)
        return httpx.Response(200, json = wire.reply)

    client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(external_provider, "_client", lambda: client)
    return wire


def _run(
    provider,
    base_url,
    model,
    size,
    choices,
    images = (),
    n = 1,
):
    spec = hosted_images.find(provider, base_url, model)
    client = ExternalProviderClient(provider_type = provider, base_url = base_url, api_key = "k")
    checked = hosted_images.checked_choices(spec, choices)
    return asyncio.run(client.create_hosted_images(spec, "a fox", n, size, checked, list(images)))


def test_gpt_image_requests_name_the_dated_model(wire):
    model = "gpt-image-2.6-flare-2026-09-08"
    wire.reply = {"data": [{"b64_json": _b64(_png())}] * 2}
    assert len(_run("openai", OPENAI, model, (1024, 1024), {"quality": "high"}, n = 2)) == 2
    assert str(wire.sent[0].url) == f"{OPENAI}/images/generations"
    assert json.loads(wire.sent[0].content) == {
        "model": model,
        "prompt": "a fox",
        "n": 2,
        "quality": "high",
        "size": "1024x1024",
    }
    _run("openai", OPENAI, model, None, None, [_png(), _png("blue")])
    sent = wire.sent[1].content
    assert str(wire.sent[1].url) == f"{OPENAI}/images/edits"
    assert sent.count(b'name="image[]"') == 2
    assert b"response_format" not in sent and b'name="size"' not in sent


def test_an_edit_keeps_the_shape_of_the_picture():
    wide = io.BytesIO()
    Image.new("RGB", (1200, 800)).save(wide, format = "PNG")
    images = [wide.getvalue(), _png()]
    openai = hosted_images.find("openai", OPENAI, "gpt-image-2.6-flare")
    assert hosted_images.edit_size(openai, images) == (1200, 800)
    gemini = hosted_images.find("gemini", GEMINI, "gemini-nano-banana-3")
    assert hosted_images.edit_size(gemini, images) is None


def test_a_custom_server_still_gets_response_format(wire):
    wire.reply = {"data": [{"b64_json": "eA=="}]}
    client = ExternalProviderClient(provider_type = "custom", base_url = "http://h/v1", api_key = "")
    for model, expected in (("my-sdxl", True), ("openai/gpt-image-2.6-flare", False)):
        asyncio.run(client.create_images("x", model, 1, "512x512"))
        assert ("response_format" in json.loads(wire.sent[-1].content)) is expected


@pytest.mark.parametrize("size", [(256, 256), (3840, 3840), (2048, 256)])
def test_gpt_size_always_satisfies_the_documented_bounds(size):
    w, h = map(int, hosted_images.gpt_size(*size).split("x"))
    assert w % 16 == h % 16 == 0 and max(w, h) <= 3840
    assert 655_360 <= w * h <= 8_294_400 and max(w, h) <= 3 * min(w, h)


def test_gemini_draws_one_picture_per_call_in_the_nearest_shape(wire):
    parts = [
        {"inlineData": {"data": "ZHJhZnQ="}, "thought": True},
        {"text": "Here you go"},
        {"inlineData": {"mimeType": "image/png", "data": _b64(_png())}},
    ]
    wire.reply = {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}
    model = "gemini-nano-banana-3"
    out = _run("gemini", GEMINI, model, (1344, 768), {"resolution": "2K"}, [_png()], n = 3)
    assert out == [_b64(_png())] * 3 and len(wire.sent) == 3
    request = wire.sent[0]
    assert str(request.url) == f"{GEMINI}/models/{model}:generateContent"
    assert request.headers["x-goog-api-key"] == "k"
    body = json.loads(request.content)
    assert body["generationConfig"]["imageConfig"] == {"aspectRatio": "16:9", "imageSize": "2K"}
    sent = body["contents"][0]["parts"]
    assert sent[0]["inlineData"]["mimeType"] == "image/png" and sent[-1] == {"text": "a fox"}


def test_one_refused_picture_does_not_lose_the_paid_ones(monkeypatch):
    drawn = {"candidates": [{"content": {"parts": [{"inlineData": {"data": "eA=="}}]}}]}

    def run(*replies):
        left = list(replies)
        client = httpx.AsyncClient(transport = httpx.MockTransport(lambda _request: left.pop(0)))
        monkeypatch.setattr(external_provider, "_client", lambda: client)
        return _run("gemini", GEMINI, "gemini-nano-banana-3", (64, 64), None, n = len(replies))

    refused = httpx.Response(429, json = {})
    assert run(httpx.Response(200, json = drawn), refused) == ["eA=="]
    with pytest.raises(httpx.HTTPStatusError):
        run(refused, refused)


@pytest.mark.parametrize(
    "payload,match",
    [
        ({"promptFeedback": {"blockReason": "SAFETY"}}, "safety filter"),
        ({"candidates": [{"content": {"parts": [{"text": "I can't"}]}}]}, "I can't"),
        ({}, "did not return a picture"),
    ],
)
def test_gemini_without_a_picture_says_why(payload, match):
    with pytest.raises(hosted_images.HostedImageError, match = match):
        hosted_images.gemini_image(payload)


def test_only_the_providers_own_api_and_offered_settings_are_used():
    for provider, own in (("openai", OPENAI), ("gemini", GEMINI)):
        assert hosted_images.provider_models(provider, own)
        assert not hosted_images.provider_models(provider, "https://proxy.example/v1")
    assert hosted_images.find("openai", OPENAI, "gpt-6") is None
    spec = hosted_images.find("openai", OPENAI, "gpt-image-2.5-flare-2026-09-08")
    with pytest.raises(ValueError, match = "quality auto, low"):
        hosted_images.checked_choices(spec, {"quality": "best"})


def test_the_request_takes_every_input_a_connected_model_offers():
    from models.inference import DiffusionGenerateRequest
    for provider, own in (("openai", OPENAI), ("gemini", GEMINI)):
        for model in hosted_images.provider_models(provider, own):
            extras = ["x"] * (model.max_inputs - 1)
            DiffusionGenerateRequest(
                prompt = "p", provider_id = "p1", init_image = "x", reference_images = extras
            )


@pytest.fixture
def chat(monkeypatch, tmp_path):
    from core.inference import chat_media_swap, generate_image_tool, image_gallery, media_chat_tools
    from models.inference import DiffusionGenerateResponse, GalleryImage
    from routes import inference as routes

    gallery, workdir = tmp_path / "images", tmp_path / "chat"
    gallery.mkdir()
    workdir.mkdir()
    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: gallery)
    calls = []

    async def fake(
        body,
        request,
        _on_ordered = None,
    ):
        calls.append((body, request))
        meta = dict(prompt = body.prompt, width = 32, height = 32, steps = 1, guidance = 1, seed = 0)
        record = image_gallery.save(Image.new("RGB", (32, 32), "blue"), {**meta, "created_at": 1.0})
        return DiffusionGenerateResponse(images = [GalleryImage(**record)])

    monkeypatch.setattr(routes, "_external_image_generation", fake)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    monkeypatch.setattr(media_chat_tools, "_server_loop", loop)
    token = chat_media_swap.request_image_model.set("external::p1::gpt-image-2.6-flare")
    run = lambda args: generate_image_tool.run_generate_image(args, workdir = str(workdir))  # noqa: E731
    yield run, calls, workdir
    chat_media_swap.request_image_model.reset(token)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()


def test_chat_draws_and_then_edits_with_a_connected_model(chat):
    run, calls, workdir = chat
    text = run({"prompt": "a fox", "width": 1000, "height": 99999})
    body, request = calls[0]
    assert request is None and (body.provider_id, body.model) == ("p1", "gpt-image-2.6-flare")
    assert (body.width, body.height) == (992, 2048) and body.workflow is None
    name = json.loads(text.split("__IMAGES__:")[1])[0]
    run({"prompt": "make it red", "edit_image": name})
    edit = calls[1][0]
    assert edit.workflow == "edit" and edit.source_image_id
    assert base64.b64decode(edit.init_image) == (workdir / name).read_bytes()
    run({"prompt": "a fox", "width": 0, "height": 1536})
    assert (calls[2][0].width, calls[2][0].height) == (1024, 1536)


def test_chat_edits_a_picture_the_user_attached(chat):
    from core.inference import chat_media_swap, generate_image_tool

    run, calls, _workdir = chat
    first, second = (f"data:image/png;base64,{_b64(_png(color))}" for color in ("red", "blue"))
    token = chat_media_swap.attached_pictures.set((first, second))
    try:
        assert "edit_image" not in str(generate_image_tool.connected_image_schema("m"))
        assert "attached-1" in str(generate_image_tool.edit_picture_schema())
        # The connection may be the owner's, so the schema must not say "own account".
        assert "own account" not in str(generate_image_tool.connected_image_schema("m"))
        run({"prompt": "make it night", "edit_image": "attached-2"})
        assert calls[0][0].init_image == second and calls[0][0].workflow == "edit"
        assert "no picture named" in run({"prompt": "x", "edit_image": "attached-3"})
        edit = lambda args: generate_image_tool.run_edit_picture(args, workdir = str(_workdir))  # noqa: E731
        edit({"prompt": "make it night"})
        edit({"prompt": "make it night", "picture": "attached-1"})
        assert [call[0].init_image for call in calls[1:]] == [second, first]
        name = json.loads(edit({"prompt": "add snow"}).split("__IMAGES__:")[1])[0]
        made = chat_media_swap.last_made_picture.set(name)
        edit({"prompt": "brighter"})
        chat_media_swap.last_made_picture.reset(made)
        assert base64.b64decode(calls[-1][0].init_image) == (_workdir / name).read_bytes()
    finally:
        chat_media_swap.attached_pictures.reset(token)


def test_a_size_written_as_zero_is_left_out(chat):
    run, calls, _workdir = chat
    run({"prompt": "a fox", "width": 0, "height": 1536})
    run({"prompt": "a fox", "width": 0, "height": 0})
    assert (calls[0][0].width, calls[0][0].height) == (1024, 1536)
    assert "width" not in calls[1][0].model_fields_set


def test_changed_and_new_pictures_share_the_order_limit(chat):
    from core.inference import chat_media_swap, generate_image_tool

    run, calls, workdir = chat
    photo = chat_media_swap.attached_pictures.set((f"data:image/png;base64,{_b64(_png())}",))
    orders = chat_media_swap.connected_orders.set([])
    try:
        for turn in range(12):
            if turn % 2:
                said = run({"prompt": "x"})
            else:
                said = generate_image_tool.run_edit_picture(
                    {"picture": "attached-1", "prompt": "x"}, workdir = str(workdir)
                )
    finally:
        chat_media_swap.connected_orders.reset(orders)
        chat_media_swap.attached_pictures.reset(photo)
    assert len(calls) == generate_image_tool._MAX_CONNECTED_PER_REPLY
    assert [body.workflow for body, _ in calls] == ["edit", None] * 5
    assert "10 arrived" in said


def test_chat_edits_a_photo_larger_than_the_engines_take(chat):
    from core.inference import chat_media_swap

    run, calls, _workdir = chat
    exif, photo = Image.Exif(), io.BytesIO()
    exif[0x0112] = 6
    Image.new("RGB", (6000, 3000), "red").save(photo, format = "JPEG", exif = exif)
    token = chat_media_swap.attached_pictures.set(
        (f"data:image/jpeg;base64,{_b64(photo.getvalue())}",)
    )
    try:
        run({"prompt": "make it night", "edit_image": "attached-1"})
    finally:
        chat_media_swap.attached_pictures.reset(token)
    sent = Image.open(io.BytesIO(base64.b64decode(calls[0][0].init_image)))
    assert sent.size == (2048, 4096) and not sent.getexif().get(0x0112)


def test_one_reply_orders_a_bounded_number_of_paid_pictures(chat, monkeypatch):
    from core.inference import chat_media_swap, generate_image_tool, image_gallery, temporary_media
    from routes import inference as routes

    run, calls, _workdir = chat
    draw = routes._external_image_generation

    async def refuse_the_third(body, request, _on_ordered):
        done = await draw(body, request)
        if len(calls) == 3:
            raise routes.HTTPException(status_code = 502, detail = "refused")
        return done

    monkeypatch.setattr(routes, "_external_image_generation", refuse_the_third)
    monkeypatch.setattr(temporary_media, "_saved", lambda _: False)
    temporary = temporary_media.temporary_chat.set("unsaved")
    token = chat_media_swap.connected_orders.set([])
    try:
        said = [run({"prompt": "a fox"}) for _ in range(12)]
    finally:
        chat_media_swap.connected_orders.reset(token)
        temporary_media.temporary_chat.reset(temporary)
    assert len(calls) == generate_image_tool._MAX_CONNECTED_PER_REPLY == 10
    assert not image_gallery.list_images()
    assert "in the Images gallery" not in said[-1]
    assert said[9].startswith("Generated") and not said[-1].startswith("Error")
    assert "ordered 10 pictures from gpt-image-2.6-flare" in said[-1] and "9 arrived" in said[-1]
    assert "in their next message" in said[-1]


def test_tool_calls_at_the_same_time_share_the_order_limit(chat):
    from contextvars import copy_context

    from core.inference import chat_media_swap

    class SlowlyRead(list):
        def __len__(self):
            count = super().__len__()
            time.sleep(0.02)
            return count

    run, calls, _workdir = chat
    orders, said = SlowlyRead(), []
    token = chat_media_swap.connected_orders.set(orders)
    try:
        threads = [
            threading.Thread(
                target = copy_context().run, args = (lambda: said.append(run({"prompt": "a fox"})),)
            )
            for _ in range(14)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
    finally:
        chat_media_swap.connected_orders.reset(token)
    assert len(said) == 14 and len(calls) == 10
    assert list(orders) == [True] * 10


def test_a_model_on_this_computer_has_no_order_limit(monkeypatch, tmp_path):
    from core.inference import chat_media_swap, generate_image_tool, media_chat_tools

    monkeypatch.setattr(media_chat_tools, "server_loop", lambda: object())
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda _task: None)
    monkeypatch.setattr(chat_media_swap, "swap_enabled", lambda: False)
    token = chat_media_swap.connected_orders.set([True] * 10)
    try:
        said = generate_image_tool.run_generate_image({"prompt": "a fox"}, workdir = str(tmp_path))
    finally:
        chat_media_swap.connected_orders.reset(token)
    assert said == generate_image_tool.ERR_NOT_LOADED


@pytest.mark.parametrize(
    "model, kind",
    [
        ("unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf", None),
        ("unsloth/flux-3-image-klein-GGUF:flux-3-image-klein-Q6_K.gguf", "edit"),
        ("unsloth/FLUX.2-klein-4B-GGUF:flux-2-klein-4b-Q4_K_M.gguf", "reference"),
        ("somebody/a-model", "edit"),
    ],
)
def test_the_model_of_the_users_own_computer_is_asked_only_for_what_it_can(
    chat, monkeypatch, model, kind
):
    from core.inference import chat_media_swap, generate_image_tool, media_chat_tools
    from storage import providers_db

    run, calls, _workdir = chat
    lookups = []

    def provider(name):
        lookups.append(name)
        return {"provider_type": "unsloth_studio"}

    monkeypatch.setattr(providers_db, "get_provider", provider)
    selected = chat_media_swap.request_image_model.set(f"external::p::{model}")
    try:
        edits = kind is not None
        schema = media_chat_tools.offered_media_chat_tools({"generate_image"})
        assert ("edit_image" in str(schema)) is edits
        lookups.clear()
        token = chat_media_swap.attached_pictures.set((f"data:image/png;base64,{_b64(_png())}",))
        try:
            said = run({"prompt": "make it night", "edit_image": "attached-1"})
        finally:
            chat_media_swap.attached_pictures.reset(token)
    finally:
        chat_media_swap.request_image_model.reset(selected)
    assert lookups == ["p"]
    assert (said == generate_image_tool.CANNOT_EDIT) is not edits
    assert [call[0].workflow for call in calls] == ([kind] if edits else [])
    assert not edits or ("width" in calls[0][0].model_fields_set) is (kind == "reference")


def test_the_users_own_computer_has_no_order_limit(chat, monkeypatch):
    from core.inference import chat_media_swap, generate_image_tool
    from storage import providers_db

    run, calls, workdir = chat
    monkeypatch.setattr(
        providers_db, "get_provider", lambda _id: {"provider_type": "unsloth_studio"}
    )
    token = chat_media_swap.connected_orders.set([])
    try:
        assert all(run({"prompt": "a fox"}).startswith("Generated") for _ in range(12))
    finally:
        chat_media_swap.connected_orders.reset(token)

    async def slow(_body, _request, _on_ordered):
        await asyncio.sleep(30)

    monkeypatch.setattr("routes.inference._external_image_generation", slow)
    late = generate_image_tool.run_generate_image(
        {"prompt": "a fox"}, workdir = str(workdir), timeout = 1
    )
    assert len(calls) == 12 and late == generate_image_tool.ERR_TIMEOUT


def test_a_stop_before_the_order_buys_nothing(chat):
    from core.inference import generate_image_tool

    _run_tool, calls, workdir = chat
    stop = threading.Event()
    stop.set()
    text = generate_image_tool.run_generate_image(
        {"prompt": "a fox"}, workdir = str(workdir), cancel_event = stop
    )
    assert text == generate_image_tool.ERR_STOPPED and calls == []


def test_a_paid_picture_outlives_the_tool_timeout(chat, monkeypatch):
    from core.inference import generate_image_tool, image_gallery
    from routes import inference as routes

    _run_tool, _calls, workdir = chat
    draw, arrived = routes._external_image_generation, threading.Event()

    async def slow(body, request, _on_ordered):
        await asyncio.sleep(1.5)
        done = await draw(body, request)
        arrived.set()
        return done

    monkeypatch.setattr(routes, "_external_image_generation", slow)
    text = generate_image_tool.run_generate_image(
        {"prompt": "a fox"}, workdir = str(workdir), timeout = 1
    )
    assert "Do not order it again" in text and not text.startswith("Error")
    assert arrived.wait(5)
    assert len(list(image_gallery.gallery_dir().glob("*.png"))) == 1


@pytest.mark.parametrize("temporary", [False, True])
@pytest.mark.parametrize("charged", [True, False])
def test_a_stopped_chat_says_what_becomes_of_a_paid_picture(chat, monkeypatch, charged, temporary):
    from core.inference import generate_image_tool, temporary_media
    from routes import inference as routes

    _run_tool, _calls, workdir = chat
    stop = threading.Event()

    async def ordered(body, request, on_ordered):
        if charged:
            on_ordered()
        stop.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(routes, "_external_image_generation", ordered)
    token = temporary_media.temporary_chat.set("chat-1" if temporary else None)
    try:
        text = generate_image_tool.run_generate_image(
            {"prompt": "a fox"}, workdir = str(workdir), cancel_event = stop
        )
    finally:
        temporary_media.temporary_chat.reset(token)
    if not charged:
        assert text == generate_image_tool.ERR_STOPPED
    else:
        assert text.startswith("Stopped. The picture was already ordered")
        assert ("after the chat is saved" in text) is temporary


@pytest.mark.parametrize("owner,code", [(True, None), (False, 403)])
def test_a_connected_generator_works_for_the_owner_beside_other_accounts(monkeypatch, owner, code):
    from fastapi import HTTPException

    from auth import policy
    from core.inference.chat_media_swap import attached_pictures
    from models.inference import ChatCompletionRequest
    from routes import inference as routes

    class Passed(Exception):
        pass

    async def passed(_payload):
        raise Passed

    async def connected():
        return False

    monkeypatch.setattr(routes, "_set_project_skill_scope", passed)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(routes, "is_owner_context", lambda: owner)
    picture = f"data:image/png;base64,{_b64(_png())}"
    content = [
        {"type": "text", "text": "draw"},
        {"type": "image_url", "image_url": {"url": picture}},
    ]
    payload = ChatCompletionRequest(
        model = "m",
        messages = [{"role": "user", "content": content}],
        image_generator = "external::p1::gpt-image-2.6-flare",
    )
    assert routes._attached_pictures(payload) == (picture,)
    request = SimpleNamespace(scope = {"type": "http"}, headers = {}, is_disconnected = connected)
    run = routes.produce_openai_chat_completions(payload, request, "x", cancel_on_disconnect = False)
    with pytest.raises(Passed if owner else HTTPException) as raised:
        asyncio.run(run)
    assert getattr(raised.value, "status_code", None) == code
    assert attached_pictures.get() == ()


def test_the_picture_to_change_is_the_newest_of_the_chat():
    from models.inference import ChatCompletionRequest
    from routes import inference as routes

    photo = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(_png())}"}}
    said = "Generated a 64x64 image (seed 7) and saved it as image-1a2b3c4d.png. Prompt used: a fox"
    talk = [
        {"role": "user", "content": [{"type": "text", "text": "make it night"}, photo]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "edit_picture", "arguments": '{"prompt": "night"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": said},
        {"role": "user", "content": "brighter"},
    ]
    newest = lambda messages: routes._last_made_picture(  # noqa: E731
        ChatCompletionRequest(model = "m", messages = messages)
    )
    assert newest(talk) == "image-1a2b3c4d.png"
    changed = said.replace("Generated", "Changed the picture into")
    assert newest([*talk[:2], {**talk[2], "content": changed}]) == "image-1a2b3c4d.png"
    assert newest(talk[:1]) is None
    assert newest([*talk, talk[0]]) is None


@pytest.mark.parametrize("name", ["../secret.png", ".hidden", "/etc/hosts"])
def test_chat_edits_only_its_own_pictures(chat, name):
    run, calls, workdir = chat
    (workdir.parent / "secret.png").write_bytes(_png())
    (workdir / ".hidden").write_bytes(_png())
    assert "no picture named" in run({"prompt": "x", "edit_image": name})
    assert calls == []


@pytest.fixture
def page(monkeypatch, tmp_path):
    from core.inference import image_gallery
    from routes import inference as routes

    monkeypatch.setattr(image_gallery, "gallery_dir", lambda: tmp_path)
    monkeypatch.setattr(routes, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-secret-key")
    monkeypatch.setattr(routes, "_request_has_api_key", lambda _request: False)
    urls = {"openai": OPENAI, "gemini": GEMINI}
    monkeypatch.setattr(
        routes.providers_db,
        "get_provider",
        lambda pid: {
            "provider_type": pid,
            "display_name": pid,
            "base_url": urls[pid],
            "is_enabled": True,
        },
    )

    def connect(handler):
        client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
        monkeypatch.setattr(external_provider, "_client", lambda: client)

    async def draw(
        provider,
        n = 1,
        request = SimpleNamespace(scope = {}, headers = {}),
        **fields,
    ):
        from models.inference import DiffusionGenerateRequest

        model = {"openai": "gpt-image-2.6-flare", "gemini": "gemini-nano-banana-3"}[provider]
        body = DiffusionGenerateRequest(
            prompt = "a fox", provider_id = provider, model = model, batch_size = n, **fields
        )
        return (await routes._external_image_generation(body, request)).images

    return SimpleNamespace(connect = connect, draw = draw, folder = tmp_path, routes = routes)


def _gemini_reply(data):
    parts = [{"inlineData": {"data": data}}]
    return httpx.Response(200, json = {"candidates": [{"content": {"parts": parts}}]})


@pytest.mark.parametrize("item", [{"b64_json": "eA=="}, {"url": "https://h/a.png"}])
def test_one_unusable_picture_does_not_lose_the_paid_ones(page, item):
    good = {"b64_json": _b64(_png())}
    page.connect(lambda _request: httpx.Response(200, json = {"data": [good, item, good]}))
    assert len(asyncio.run(page.draw("openai", 3))) == 2
    page.connect(lambda _request: httpx.Response(200, json = {"data": [item]}))
    with pytest.raises(page.routes.HTTPException, match = "usable image"):
        asyncio.run(page.draw("openai"))


def _slow_provider(
    page,
    provider,
    fail = False,
):
    orders, answer = [], asyncio.Event()

    async def handler(request):
        orders.append(request)
        await answer.wait()
        if fail:
            return httpx.Response(500, json = {"error": {"message": "out of paint"}})
        if provider == "gemini":
            return _gemini_reply(_b64(_png()))
        return httpx.Response(200, json = {"data": [{"b64_json": _b64(_png())}] * 3})

    page.connect(handler)
    return orders, answer


async def _until(check):
    for _ in range(500):
        if check():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


def _page_run(run):
    return SimpleNamespace(scope = {}, headers = {"x-unsloth-run-sequence": run})


@pytest.mark.parametrize("provider, orders_sent", [("gemini", 3), ("openai", 1)])
def test_stop_after_the_order_still_saves_the_pictures(page, provider, orders_sent):
    routes = page.routes

    async def run():
        orders, answer = _slow_provider(page, provider)
        drawing = asyncio.create_task(page.draw(provider, 3, _page_run("a")))
        await _until(lambda: len(orders) == orders_sent)
        assert routes._external_image_progress("a") == {
            "active": True,
            "target": "connection",
            "run": "a",
            "arriving": 0,
        }
        assert routes._stop_external_image_runs("a") == {"cancelled": True, "ordered": 3}
        assert routes._stop_external_image_runs("a") == {"cancelled": True, "ordered": 3}
        assert routes._external_image_progress("a") == {"arriving": 3}
        answer.set()
        made = await asyncio.wait_for(drawing, 5)
        await _until(lambda: not routes._external_image_runs)
        assert routes._external_image_progress("a") == {"arriving": 0}
        return made, orders

    made, orders = asyncio.run(run())
    assert len(made) == 3 and len(orders) == orders_sent
    assert len(list(page.folder.glob("*.png"))) == 3


def test_stop_before_the_order_orders_nothing(page, monkeypatch):
    routes, begun, go = page.routes, threading.Event(), threading.Event()

    def slow(*_args, **_kwargs):
        begun.set()
        go.wait(5)
        return [_png()]

    monkeypatch.setattr(routes, "_external_edit_uploads", slow)

    async def run():
        orders, _answer = _slow_provider(page, "gemini")
        edit = {"workflow": "edit", "init_image": _b64(_png())}
        drawing = asyncio.create_task(page.draw("gemini", **edit))
        await asyncio.to_thread(begun.wait, 5)
        assert routes._stop_external_image_runs() == {"cancelled": True, "ordered": 0}
        go.set()
        with pytest.raises(routes.HTTPException, match = "cancelled"):
            await asyncio.wait_for(drawing, 5)
        return orders

    assert asyncio.run(run()) == []
    assert not list(page.folder.glob("*.png"))


def test_stop_ends_the_work_of_a_server_on_the_own_network(page, monkeypatch):
    row = {"provider_type": "custom", "display_name": "sd-server", "is_enabled": True}
    monkeypatch.setattr(
        page.routes.providers_db,
        "get_provider",
        lambda _id: {**row, "base_url": "http://192.168.1.5:7860/v1"},
    )

    async def run():
        orders, _answer = _slow_provider(page, "openai")
        drawing = asyncio.create_task(page.draw("openai"))
        await _until(lambda: orders)
        assert page.routes._stop_external_image_runs() == {"cancelled": True, "ordered": 0}
        with pytest.raises(page.routes.HTTPException, match = "cancelled"):
            await asyncio.wait_for(drawing, 5)

    asyncio.run(run())


def test_an_order_that_fails_after_stop_says_so(page):
    async def run():
        orders, answer = _slow_provider(page, "gemini", fail = True)
        drawing = asyncio.create_task(page.draw("gemini"))
        await _until(lambda: orders)
        assert page.routes._stop_external_image_runs()["ordered"] == 1
        answer.set()
        with pytest.raises(page.routes.HTTPException, match = "out of paint"):
            await asyncio.wait_for(drawing, 5)

    asyncio.run(run())


@pytest.mark.parametrize("temporary", [False, True])
def test_a_chat_stopped_after_the_order_still_saves_the_picture(page, monkeypatch, temporary):
    from core.inference import image_gallery, temporary_media

    monkeypatch.setattr(temporary_media, "_saved", lambda _chat: False)
    page.routes._external_image_saves.clear()

    async def run():
        orders, answer = _slow_provider(page, "gemini")
        temporary_media.temporary_chat.set("chat-1" if temporary else None)
        drawing = asyncio.create_task(page.draw("gemini", request = None))
        await _until(lambda: orders)
        drawing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drawing
        assert page.routes._external_image_progress() == {"arriving": 1}
        answer.set()
        await asyncio.gather(*page.routes._external_image_saves)
        await _until(lambda: not page.routes._external_image_runs)
        return orders

    assert len(asyncio.run(run())) == 1
    assert len(list(page.folder.glob("*.png"))) == 1
    assert len(image_gallery.list_images()) == (0 if temporary else 1)


def test_a_chat_stopped_while_the_picture_is_saved_keeps_it(page, monkeypatch):
    decode, begun = page.routes._decode_external_images, threading.Event()

    def slow(encoded):
        begun.set()
        threading.Event().wait(0.3)
        return decode(encoded)

    monkeypatch.setattr(page.routes, "_decode_external_images", slow)
    page.connect(lambda _request: _gemini_reply(_b64(_png())))

    async def run():
        drawing = asyncio.create_task(page.draw("gemini", request = None))
        await asyncio.to_thread(begun.wait, 5)
        drawing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drawing
        await asyncio.gather(*page.routes._external_image_saves)

    asyncio.run(run())
    assert len(list(page.folder.glob("*.png"))) == 1


def test_stop_on_the_images_page_spares_a_chat_picture(page):
    async def run():
        ordered = asyncio.Event()

        async def handler(_request):
            ordered.set()
            await asyncio.sleep(0.2)
            return _gemini_reply(_b64(_png()))

        page.connect(handler)
        drawing = asyncio.create_task(page.draw("gemini", request = None))
        await asyncio.wait_for(ordered.wait(), 5)
        assert page.routes._external_image_progress() == {"arriving": 0}
        assert page.routes._stop_external_image_runs()["cancelled"] is False
        return await drawing

    assert len(asyncio.run(run())) == 1


def test_a_photo_goes_out_as_an_upright_srgb_jpeg_without_its_details(page):
    from PIL import ImageCms

    photo, exif = Image.new("RGB", (64, 32), (200, 40, 40)), Image.Exif()
    exif[0x010F], exif[0x0112] = "SECRETCAMERA", 6
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    photo.save(buf, format = "JPEG", exif = exif, comment = b"SECRETPLACE", icc_profile = profile)
    source, sent = _b64(buf.getvalue()), []

    def handler(request):
        sent.append(request.content)
        if b"contents" in request.content:
            return _gemini_reply(_b64(_png()))
        return httpx.Response(200, json = {"data": [{"b64_json": _b64(_png())}]})

    page.connect(handler)
    for provider in ("gemini", "openai"):
        asyncio.run(page.draw(provider, workflow = "edit", init_image = source))
    part = json.loads(sent[0])["contents"][0]["parts"][0]["inlineData"]
    uploaded = base64.b64decode(part["data"])
    assert part["mimeType"] == "image/jpeg" and Image.open(io.BytesIO(uploaded)).size == (32, 64)
    assert b'filename="image-1.jpeg"' in sent[1] and b"Content-Type: image/jpeg" in sent[1]
    assert b"SECRET" not in uploaded and b"SECRET" not in sent[1]


def test_wide_gamut_colors_are_converted_before_the_upload(monkeypatch):
    from core.inference import image_color
    from routes import inference as routes

    seen = []
    convert = lambda image, **_kwargs: seen.append(image.size) or image  # noqa: E731
    monkeypatch.setattr(image_color, "condition_srgb", convert)
    routes._external_edit_uploads([_b64(_png())])
    assert seen == [(32, 32)]


@pytest.mark.parametrize(
    "reply,said",
    [
        (
            httpx.Response(401, json = {"error": {"message": "Incorrect key: sk-sec***key"}}),
            "refused",
        ),
        (httpx.Response(400, json = {"error": {"message": "bad sk-secret-key"}}), "(your API key)"),
        (httpx.ReadError("gone"), "may still charge"),
        (httpx.ReadTimeout("slow"), "may still charge"),
        (httpx.ConnectError("refused"), "Could not reach"),
    ],
)
def test_a_failed_order_is_sent_once_and_never_shows_the_key(page, reply, said):
    orders = []

    def handler(request):
        orders.append(request)
        if isinstance(reply, Exception):
            raise reply
        return reply

    page.connect(handler)
    with pytest.raises(page.routes.HTTPException) as raised:
        asyncio.run(page.draw("openai"))
    assert said in raised.value.detail and "sk-sec" not in raised.value.detail
    assert len(orders) == 1


def test_stop_ends_only_the_run_of_the_page_that_asked(page):
    from utils.account_context import AccountContext, bind_account, reset_account

    def tab(sequence = None):
        headers = {"x-unsloth-run-sequence": sequence} if sequence else {}
        return SimpleNamespace(scope = {}, headers = headers)

    async def stop(request):
        reply = await page.routes.cancel_diffusion_generation("connection", "u", request)
        return reply["ordered"]

    async def run():
        orders, answer = _slow_provider(page, "gemini")
        drawn = [
            asyncio.create_task(page.draw("gemini", request = request))
            for request in (tab("mine"), tab("other"), tab())
        ]
        await _until(lambda: len(orders) == 3)
        progress = page.routes._external_image_progress
        assert await stop(tab("gone")) == 0
        assert await stop(tab("mine")) == 1
        assert progress("other") == {
            "active": True,
            "target": "connection",
            "run": "other",
            "arriving": 1,
        }
        assert progress("mine")["run"] not in (None, "mine")
        bound = bind_account(AccountContext("someone-else", "someone"))
        assert progress() == {"arriving": 0} and await stop(tab()) == 0
        reset_account(bound)
        # An older page and API users send no id: every run of the account ends, as before.
        assert await stop(tab()) == 3
        assert progress() == {"arriving": 3}
        answer.set()
        return await asyncio.wait_for(asyncio.gather(*drawn), 5), orders

    made, orders = asyncio.run(run())
    assert [len(images) for images in made] == [1, 1, 1] and len(orders) == 3
