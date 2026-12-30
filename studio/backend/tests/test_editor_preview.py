# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import struct
import time
import zipfile

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from routes import editor_preview
from utils.forwarded_headers import wrap_direct_server

BASE = "/api/editor-preview"


@pytest.fixture
def app():
    api = FastAPI()
    api.include_router(editor_preview.router, prefix = BASE)

    async def ui_user(request: Request):
        editor_preview.require_local(request)
        return request.headers.get("x-test-user", "alice")

    api.dependency_overrides[editor_preview.preview_user] = ui_user
    return api


@pytest.fixture
def client(app):
    with TestClient(app, base_url = "http://127.0.0.1:3101", client = ("127.0.0.1", 5000)) as http:
        yield http


def pair(client, editor):
    response = client.post(BASE + "/sessions/" + editor)
    assert response.status_code == 201
    session = response.json()
    endpoint, token = session["pairing"].split()
    return (
        session["id"],
        endpoint,
        {
            "Authorization": "Bearer " + token,
            "X-Unsloth-Preview-Instance": "a" * 32,
        },
    )


@pytest.mark.parametrize("editor", ["blender", "godot", "unity", "unreal", "roblox"])
def test_pairing_is_editor_scoped_and_archive_has_source(client, editor):
    response = client.get(BASE + "/adapters/" + editor)
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert "README.md" in archive.namelist()
        assert len(archive.namelist()) > 1
    session_id, endpoint, headers = pair(client, editor)
    assert client.get(endpoint + "/input").status_code == 401
    assert client.get(endpoint + "/input", headers = headers).json()["active"] is False
    another = {**headers, "X-Unsloth-Preview-Instance": "b" * 32}
    assert client.get(endpoint + "/input", headers = another).status_code == 409
    assert (
        client.delete(BASE + "/sessions/" + session_id, headers = {"x-test-user": "bob"}).status_code
        == 404
    )
    assert client.delete(BASE + "/sessions/" + session_id).status_code == 204
    assert client.get(endpoint + "/input", headers = headers).status_code == 401


def test_frame_exchange_sends_input_once_and_keeps_the_newest_frame(app, client):
    session_id, endpoint, headers = pair(client, "roblox")
    assert client.get(endpoint + "/input", headers = headers).status_code == 200
    state = app.state.editor_previews[session_id]
    state.viewer = True
    path = BASE + "/sessions/" + session_id + "/input"

    image = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(image, "PNG")
    assert (
        client.post(endpoint + "/exchange", headers = headers, content = b"invalid").status_code == 415
    )
    assert (
        client.post(endpoint + "/exchange", headers = headers, content = image.getvalue()).status_code
        == 200
    )
    assert client.post(path, json = {"orbit_x": 0.2}).status_code == 204
    assert client.post(path, json = {"orbit_x": 0.15, "zoom": -0.1}).status_code == 204
    result = client.post(endpoint + "/exchange", headers = headers, content = image.getvalue())
    assert result.json()["orbit_x"] == pytest.approx(0.35)
    assert result.json()["zoom"] == pytest.approx(-0.1)
    assert state.frame == image.getvalue()
    assert client.get(endpoint + "/input", headers = headers).json()["orbit_x"] == 0


@pytest.mark.parametrize("editor", ["unity", "unreal"])
def test_viewport_navigation_reaches_the_paired_editor(app, client, editor):
    session_id, endpoint, headers = pair(client, editor)
    assert client.get(endpoint + "/input", headers = headers).status_code == 200
    state = app.state.editor_previews[session_id]
    state.viewer = True

    image = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(image, "PNG")
    assert (
        client.post(endpoint + "/frame", headers = headers, content = image.getvalue()).status_code
        == 204
    )

    gesture = {"orbit_x": 0.1, "orbit_y": -0.2, "pan_x": 0.15, "pan_y": -0.1, "zoom": -0.12}
    assert client.post(BASE + "/sessions/" + session_id + "/input", json = gesture).status_code == 204
    assert client.get(endpoint + "/input", headers = headers).json() == {"active": True, **gesture}
    assert client.get(endpoint + "/input", headers = headers).json() == {
        "active": True,
        **dict.fromkeys(gesture, 0),
    }


def test_denies_a_nonlocal_browser(app):
    with TestClient(app, base_url = "http://127.0.0.1:3101", client = ("192.0.2.1", 5000)) as client:
        assert client.post(BASE + "/sessions/blender").status_code == 403


@pytest.mark.parametrize("editor", ["blender", "godot", "unreal", "unity"])
def test_hosted_preview_shares_frames_with_signed_in_owner_only(app, monkeypatch, editor):
    async def ui_user(request: Request):
        return request.headers.get("x-test-user", "alice")

    app.dependency_overrides[editor_preview.get_current_subject] = ui_user
    app.dependency_overrides[editor_preview.authenticated_via_api_key] = lambda: False
    app.dependency_overrides[editor_preview.request_admitted_without_credential] = lambda: False
    tunnel = "https://demo.trycloudflare.com"
    app.state.cloudflare_url = tunnel
    monkeypatch.setattr(editor_preview, "remote_connector_active", lambda: True)
    served = wrap_direct_server(app, app.state)
    local = TestClient(served, base_url = "http://127.0.0.1:3101", client = ("127.0.0.1", 5000))
    remote = TestClient(
        served,
        base_url = tunnel,
        client = ("127.0.0.1", 5000),
        headers = {"cf-connecting-ip": "198.51.100.7", "x-forwarded-proto": "https"},
    )
    path = BASE + "/host/sessions"
    assert local.post(path + "/" + editor).status_code == 403
    monkeypatch.setenv("UNSLOTH_STUDIO_HOSTED_EDITOR_PREVIEW", "1")
    assert remote.post(path + "/" + editor).status_code == 403
    assert remote.post(BASE + "/sessions/" + editor).status_code == 403
    hosted = local.post(path + "/" + editor)
    assert hosted.status_code == 201
    session = hosted.json()
    endpoint, token = session["pairing"].split()
    adapter = endpoint.split(BASE, 1)[1]
    headers = {"Authorization": "Bearer " + token, "X-Unsloth-Preview-Instance": "a" * 32}
    assert remote.get(BASE + adapter + "/input", headers = headers).status_code == 403
    assert local.get(endpoint + "/input", headers = headers).json()["active"] is False
    assert remote.get(path + "?thread_id=chat-a").json() == []
    headers["X-Unsloth-Preview-Binding"] = editor_preview.thread_scope("chat-a") + "." + ("1" * 32)
    assert local.get(endpoint + "/input", headers = headers).json()["active"] is False
    assert remote.get(path).json() == []
    assert remote.get(path + "?thread_id=chat-a").json() == [
        {"id": session["id"], "editor": editor}
    ]
    # A long editor save stops adapter polling but leaves the same scene bound.
    app.state.editor_previews[session["id"]].updated_at = (
        time.monotonic() - editor_preview.HOST_VIEWER_SECONDS - 1
    )
    assert remote.get(path + "?thread_id=chat-a").json() == [
        {"id": session["id"], "editor": editor}
    ]
    assert remote.get(path + "?thread_id=chat-b").json() == []
    assert remote.get(path + "?thread_id=chat-a", headers = {"x-test-user": "bob"}).json() == []
    viewer = path + "/" + session["id"]
    frame = viewer + "/frame?thread_id=chat-a"
    camera = viewer + "/input?thread_id=chat-a"
    ticket_path = viewer + "/ticket?thread_id=chat-a"
    assert remote.get(frame, headers = {"x-test-user": "bob"}).status_code == 404
    assert remote.get(viewer + "/frame").status_code == 404
    assert remote.get(frame).status_code == 204
    assert local.get(endpoint + "/input", headers = headers).json()["active"] is True

    image = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(image, "PNG")
    assert (
        local.post(endpoint + "/frame", headers = headers, content = image.getvalue()).status_code
        == 204
    )
    response = remote.get(frame)
    assert response.headers["Content-Type"] == "image/jpeg"
    with Image.open(io.BytesIO(response.content)) as encoded:
        assert encoded.size == (4, 4)
    assert remote.get(frame + "&after=" + response.headers["X-Unsloth-Frame"]).status_code == 204
    assert remote.post(camera, json = {"orbit_x": 0.14}).status_code == 204
    assert local.get(endpoint + "/input", headers = headers).json()["orbit_x"] == 0.14

    if editor == "blender":
        capability = local.get(endpoint + "/input", headers = headers)
        assert capability.headers["X-Unsloth-Frame-Format"] == "rgba-exchange"
        raw = {
            **headers,
            "Content-Type": editor_preview.RAW_BLENDER_TYPE,
        }
        pixels = bytes((0, 0, 255, 255)) * 32 + bytes((255, 0, 0, 255)) * 32
        payload = struct.pack(">HH", 8, 8) + pixels
        assert (
            remote.post(BASE + adapter + "/exchange", headers = raw, content = payload).status_code
            == 403
        )
        assert (
            local.post(endpoint + "/exchange", headers = raw, content = payload[:-1]).status_code == 415
        )
        assert remote.post(camera, json = {"zoom": 0.12}).status_code == 204
        exchange = local.post(
            endpoint + "/exchange",
            headers = {**raw, "X-Unsloth-Frame-Sequence": "2"},
            content = payload,
        )
        assert exchange.status_code == 200
        assert exchange.json()["zoom"] == 0.12
        response = remote.get(frame)
        with Image.open(io.BytesIO(response.content)) as encoded:
            assert encoded.size == (8, 8)
            top = encoded.getpixel((3, 0))
            bottom = encoded.getpixel((3, 7))
            assert top[0] > top[2] and bottom[2] > bottom[0]
        # Parallel uploads may finish out of capture order.
        assert (
            local.post(
                endpoint + "/exchange",
                headers = {**raw, "X-Unsloth-Frame-Sequence": "1"},
                content = struct.pack(">HH", 8, 8) + bytes((0, 255, 0, 255)) * 64,
            ).status_code
            == 200
        )
        assert (
            remote.get(frame + "&after=" + response.headers["X-Unsloth-Frame"]).status_code == 204
        )

    ticket = remote.post(ticket_path)
    assert ticket.status_code == 200
    protocols = [editor_preview.SOCKET_PROTOCOL, ticket.json()["ticket"]]
    socket_url = "wss://demo.trycloudflare.com" + viewer + "/socket?thread_id=chat-a"
    with (
        pytest.raises(WebSocketDisconnect),
        remote.websocket_connect(
            socket_url, headers = {"origin": "https://elsewhere.invalid"}, subprotocols = protocols
        ),
    ):
        pytest.fail("Accepted a cross-origin viewport connection")
    with remote.websocket_connect(
        socket_url, headers = {"origin": tunnel}, subprotocols = protocols
    ) as socket:
        assert socket.accepted_subprotocol == editor_preview.SOCKET_PROTOCOL
        assert socket.receive_bytes() == response.content
        if editor == "blender":
            # One idle wait must leave the viewer connected for its next input.
            time.sleep(0.65)
        socket.send_json({"pan_y": 0.13})
        for _ in range(10):
            if local.get(endpoint + "/input", headers = headers).json()["pan_y"] == 0.13:
                break
        else:
            pytest.fail("The camera gesture did not reach the local adapter")

        old_ticket = remote.post(ticket_path).json()["ticket"]
        other_thread = {
            **headers,
            "X-Unsloth-Preview-Binding": editor_preview.thread_scope("chat-b") + "." + ("2" * 32),
        }
        local.get(endpoint + "/input", headers = other_thread).raise_for_status()
        with pytest.raises(WebSocketDisconnect):
            socket.receive_bytes()
        assert remote.get(path + "?thread_id=chat-a").json() == []
        assert remote.get(path + "?thread_id=chat-b").json() == [
            {"id": session["id"], "editor": editor}
        ]
        assert remote.get(frame).status_code == 404
        assert remote.get(viewer + "/frame?thread_id=chat-b").status_code == 204
        assert remote.post(camera, json = {"zoom": 0.12}).status_code == 404
        assert (
            local.post(endpoint + "/frame", headers = headers, content = image.getvalue()).status_code
            == 412
        )
        assert (
            local.post(
                endpoint + "/frame",
                headers = {k: v for k, v in headers.items() if not k.endswith("Binding")},
                content = image.getvalue(),
            ).status_code
            == 412
        )

    with (
        pytest.raises(WebSocketDisconnect),
        remote.websocket_connect(
            socket_url.replace("chat-a", "chat-b"),
            headers = {"origin": tunnel},
            subprotocols = [editor_preview.SOCKET_PROTOCOL, old_ticket],
        ),
    ):
        pytest.fail("Accepted a ticket issued for the old chat")
    with (
        pytest.raises(WebSocketDisconnect),
        remote.websocket_connect(socket_url, headers = {"origin": tunnel}, subprotocols = protocols),
    ):
        pytest.fail("Accepted an already used viewport ticket")


@pytest.mark.parametrize("editor,action", [("blender", "frame"), ("roblox", "exchange")])
def test_detailed_png_reaches_paired_editor_through_body_middleware(app, editor, action):
    import main

    middleware = next(
        entry for entry in main.app.user_middleware if entry.cls is main.MaxBodyMiddleware
    )
    app.add_middleware(middleware.cls, *middleware.args, **middleware.kwargs)
    with TestClient(app, base_url = "http://127.0.0.1:3101", client = ("127.0.0.1", 5000)) as http:
        session_id, endpoint, headers = pair(http, editor)
        upload = endpoint + "/" + action
        assert http.get(endpoint + "/input", headers = headers).status_code == 200
        state = app.state.editor_previews[session_id]
        state.viewer = True
        png = io.BytesIO()
        Image.new("RGB", (1280, 720), (18, 80, 126)).save(png, "PNG", compress_level = 0)
        payload = png.getvalue()
        assert 1024 * 1024 < len(payload) <= editor_preview.MAX_FRAME
        headers["Content-Type"] = "image/png"
        reply = http.post(upload, headers = headers, content = payload)
        assert reply.status_code == (204 if action == "frame" else 200)
        assert state.frame == payload
        for invalid in (
            {"Authorization": "Bearer invalid"},
            {"X-Unsloth-Preview-Instance": "b" * 32},
        ):
            assert (
                http.post(upload, headers = {**headers, **invalid}, content = payload).status_code
                == 401
            )
        oversized = bytes(editor_preview.MAX_FRAME + 1)
        assert http.post(upload, headers = headers, content = oversized).status_code == 413


def test_local_blender_negotiates_and_encodes_raw_frames(app, client):
    session_id, endpoint, headers = pair(client, "blender")
    reply = client.get(endpoint + "/input", headers = headers)
    assert reply.headers["X-Unsloth-Frame-Format"] == "rgba-exchange"
    state = app.state.editor_previews[session_id]
    state.viewer = True
    rgba = bytes((0, 0, 255, 255)) * 32 + bytes((255, 0, 0, 255)) * 32
    reply = client.post(
        endpoint + "/exchange",
        headers = {**headers, "Content-Type": editor_preview.RAW_BLENDER_TYPE},
        content = struct.pack(">HH", 8, 8) + rgba,
    )
    assert reply.status_code == 200
    with Image.open(io.BytesIO(state.frame)) as encoded:
        assert encoded.format == "JPEG"
        assert encoded.size == (8, 8)
        top, bottom = encoded.getpixel((4, 0)), encoded.getpixel((4, 7))
        assert top[0] > top[2] and bottom[2] > bottom[0]
