# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""3D editor viewport sessions with opt-in sharing through Studio's managed tunnel."""

from __future__ import annotations

import asyncio
import io
import os
import re
import secrets
import struct
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ConfigDict, FiniteFloat, ValidationError
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketDisconnect

from auth.authentication import (
    authenticated_via_api_key,
    get_current_subject,
    request_admitted_without_credential,
)
from auth.policy import require_owner
from integrations.editor_preview.thread_scope import thread_scope
from utils.client_ip import is_direct_local_request
from utils.host_policy import remote_connector_active
from utils.lan_access_settings import request_is_loopback
from utils.lazy_model import BaseModel

router = APIRouter()
Editor = Literal["blender", "godot", "unity", "unreal", "roblox"]
ASSETS = Path(__file__).resolve().parents[1] / "integrations" / "editor_preview"
MAX_FRAME = 4 * 1024 * 1024
MAX_SESSIONS = 8
IDLE_SECONDS = 120
STALE_SECONDS = 2
HOST_VIEWER_SECONDS = 5
SOCKET_PROTOCOL = "studio-editor-preview"
SOCKET_TICKET_SECONDS = 15
SOCKET_SECONDS = 300
RAW_BLENDER_TYPE = "application/x-unsloth-rgba"
BLENDER_FRAME_SIZE = (1536, 1024)
FRAME_UPLOAD_PATH = re.compile(
    r"/api/editor-preview/adapter/(blender|godot|unity|unreal|roblox)/([\w-]+)/(frame|exchange)"
)
NO_FRAME = bytes(4)
SESSION_HEADERS = {"Cache-Control": "no-store"}


def require_local(request: Request):
    if not request_is_loopback(request) or remote_connector_active():
        raise HTTPException(
            403, "Editor preview requires a local Studio connection with Remote Access off."
        )


def hosted_previews_enabled() -> bool:
    return os.environ.get("UNSLOTH_STUDIO_HOSTED_EDITOR_PREVIEW") == "1"


def direct_editor_request(request: HTTPConnection) -> bool:
    return is_direct_local_request(request) and request_is_loopback(request)


def hosted_connection(request: HTTPConnection) -> bool:
    return hosted_previews_enabled() and (
        direct_editor_request(request)
        or (
            remote_connector_active()
            and request.url.scheme in ("https", "wss")
            and request.scope.get("unsloth_managed_tunnel") is True
        )
    )


async def hosted_preview_user(
    request: Request,
    subject: str = Depends(get_current_subject),
    _owner: None = Depends(require_owner),
    via_key: bool = Depends(authenticated_via_api_key),
    anonymous: bool = Depends(request_admitted_without_credential),
) -> str:
    if via_key or anonymous or not hosted_connection(request):
        raise HTTPException(403, "Hosted editor previews are unavailable.")
    return subject


async def preview_user(
    request: Request,
    subject: str = Depends(get_current_subject),
    via_key: bool = Depends(authenticated_via_api_key),
    anonymous: bool = Depends(request_admitted_without_credential),
) -> str:
    require_local(request)
    if via_key or anonymous:
        raise HTTPException(403, "Sign in to Studio to open an editor preview.")
    return subject


class Gesture(BaseModel):
    model_config = ConfigDict(extra = "forbid")
    orbit_x: FiniteFloat = 0.0
    orbit_y: FiniteFloat = 0.0
    pan_x: FiniteFloat = 0.0
    pan_y: FiniteFloat = 0.0
    zoom: FiniteFloat = 0.0

    def merge(self, other: "Gesture") -> "Gesture":
        previous = self.model_dump()
        return Gesture(
            **{
                axis: max(-1.0, min(1.0, previous[axis] + max(-0.25, min(0.25, delta))))
                for axis, delta in other.model_dump().items()
            }
        )


@dataclass
class Preview:
    owner: str
    editor: Editor
    token: str = field(default_factory = lambda: secrets.token_urlsafe(32))
    instance: str | None = None
    binding: str = ""
    binding_current: bool = False
    binding_at: float = 0
    viewer: bool = False
    hosted: bool = False
    last_view_at: float | None = None
    socket_viewers: int = 0
    socket_tickets: dict[str, float] = field(default_factory = dict)
    frame_number: int = 0
    next_frame_number: int = 0
    adapter_frame_sequence: int = 0
    closed: bool = False
    generation: int = 0
    updated_at: float = field(default_factory = time.monotonic)
    frame_at: float = 0
    frame: bytes | None = None
    gesture: Gesture = field(default_factory = Gesture)
    changed: asyncio.Event = field(default_factory = asyncio.Event)

    def has_viewer(self) -> bool:
        return (
            self.socket_viewers > 0
            or (
                self.last_view_at is not None
                and time.monotonic() - self.last_view_at < HOST_VIEWER_SECONDS
            )
            if self.hosted
            else self.viewer
        )

    def clear(self):
        self.generation += 1
        self.updated_at = time.monotonic()
        self.frame_at = 0
        self.frame = None
        self.adapter_frame_sequence = 0
        self.gesture = Gesture()

    def close(self):
        self.closed = True
        self.clear()
        self.changed.set()

    def matches_thread(self, scope: str) -> bool:
        if self.editor in ("blender", "godot", "unreal", "unity"):
            return bool(self.binding_current and scope and self.binding.partition(".")[0] == scope)
        return not scope

    def reset_binding(self, *, current: bool):
        self.binding_current = current
        self.binding_at = time.monotonic() if current else 0
        self.last_view_at = None
        self.socket_tickets.clear()
        self.clear()
        self.changed.set()


def sessions(request: HTTPConnection) -> dict[str, Preview]:
    values = getattr(request.app.state, "editor_previews", None)
    if values is None:
        values = request.app.state.editor_previews = {}
    now = time.monotonic()
    for key, session in list(values.items()):
        if not session.has_viewer() and now - session.updated_at > IDLE_SECONDS:
            values.pop(key).close()
    return values


def owned(
    request: Request,
    session_id: str,
    user: str,
    *,
    hosted: bool = False,
) -> Preview:
    preview = sessions(request).get(session_id)
    if (
        preview is None
        or preview.owner != user
        or preview.hosted != hosted
        or (
            hosted
            and not preview.matches_thread(thread_scope(request.query_params.get("thread_id")))
        )
    ):
        raise HTTPException(404, "Preview session ended.")
    return preview


def adapter_token_matches(request: HTTPConnection, preview: Preview) -> bool:
    return secrets.compare_digest(
        request.headers.get("authorization", "").encode(), b"Bearer " + preview.token.encode()
    )


def adapter_upload_allowed(
    request: HTTPConnection, editor: str, session_id: str, action: str
) -> bool:
    if not direct_editor_request(request):
        return False
    content_type = request.headers.get("content-type")
    if action == "exchange" and editor == "blender":
        if content_type != RAW_BLENDER_TYPE:
            return False
    elif action == "exchange" and editor != "roblox":
        return False
    elif content_type not in ("image/png", "image/jpeg"):
        return False
    preview = sessions(request).get(session_id)
    return (
        preview is not None
        and not preview.closed
        and preview.editor == editor
        and (hosted_previews_enabled() if preview.hosted else not remote_connector_active())
        and preview.instance is not None
        and request.headers.get("x-unsloth-preview-instance") == preview.instance
        and adapter_token_matches(request, preview)
    )


def paired(request: Request, editor: Editor, session_id: str) -> Preview:
    preview = sessions(request).get(session_id)
    if preview is not None and preview.hosted:
        if not hosted_previews_enabled() or not direct_editor_request(request):
            raise HTTPException(403, "Pair the adapter on the Studio host.")
    else:
        require_local(request)
    if preview is None or preview.editor != editor or not adapter_token_matches(request, preview):
        raise HTTPException(401, "Start a new preview and pair the editor again.")
    instance = request.headers.get("x-unsloth-preview-instance", "")
    if not re.fullmatch(r"[a-f0-9]{32}", instance):
        raise HTTPException(400, "The adapter must identify its editor instance.")
    if preview.instance is None and request.method == "GET":
        preview.instance = instance
    if preview.instance != instance:
        raise HTTPException(409, "This preview is paired with another editor instance.")
    if preview.hosted:
        if editor in ("blender", "godot", "unreal", "unity"):
            binding = request.headers.get("x-unsloth-preview-binding", "")
            if binding and not re.fullmatch(r"[a-f0-9]{64}\.[a-f0-9]{32}", binding):
                raise HTTPException(400, "Invalid editor viewport binding.")
            if request.method == "GET":
                if binding != preview.binding:
                    preview.binding = binding
                    preview.reset_binding(current = bool(binding))
                    scope = binding.partition(".")[0]
                    for other in sessions(request).values():
                        if (
                            other is not preview
                            and other.hosted
                            and other.editor == editor
                            and other.owner == preview.owner
                            and other.matches_thread(scope)
                        ):
                            other.reset_binding(current = False)
            elif not binding or binding != preview.binding or not preview.binding_current:
                raise HTTPException(412, "The editor viewport changed.")
        preview.updated_at = time.monotonic()
    return preview


def create_session(
    request: Request,
    editor: Editor,
    user: str,
    *,
    hosted: bool = False,
):
    values = sessions(request)
    if len(values) >= MAX_SESSIONS:
        raise HTTPException(429, "Close another editor preview and try again.")
    session_id = secrets.token_urlsafe(16)
    preview = values[session_id] = Preview(owner = user, editor = editor, hosted = hosted)
    host, port = request.scope["server"]
    loopback = "[::1]" if ":" in host else "127.0.0.1"
    endpoint = f"http://{loopback}:{port}/api/editor-preview/adapter/{editor}/{session_id}"
    return JSONResponse(
        {"id": session_id, "pairing": f"{endpoint} {preview.token}"}, 201, headers = SESSION_HEADERS
    )


@router.post("/sessions/{editor}", status_code = 201)
async def create(
    request: Request,
    editor: Editor,
    user: str = Depends(preview_user),
):
    return create_session(request, editor, user)


@router.post("/host/sessions/{editor}", status_code = 201)
async def create_hosted(
    request: Request,
    editor: Editor,
    user: str = Depends(hosted_preview_user),
):
    if not direct_editor_request(request):
        raise HTTPException(403, "Start the editor session on the Studio host.")
    return create_session(request, editor, user, hosted = True)


@router.get("/host/sessions")
async def list_hosted(
    request: Request,
    thread_id: str | None = None,
    user: str = Depends(hosted_preview_user),
):
    now = time.monotonic()
    scope = thread_scope(thread_id)
    ready = [
        {"id": session_id, "editor": preview.editor}
        for session_id, preview in sorted(
            sessions(request).items(), key = lambda item: item[1].binding_at, reverse = True
        )
        if preview.hosted
        and preview.owner == user
        and preview.instance
        and preview.matches_thread(scope)
        # A scoped scene stays attached while the editor is busy and cannot poll.
        and now - preview.updated_at
        < (IDLE_SECONDS if preview.binding_current else HOST_VIEWER_SECONDS)
    ]
    return JSONResponse(ready, headers = SESSION_HEADERS)


@router.get("/host/sessions/{session_id}/frame")
async def hosted_frame(
    request: Request,
    session_id: str,
    after: int = 0,
    user: str = Depends(hosted_preview_user),
):
    preview = owned(request, session_id, user, hosted = True)
    preview.last_view_at = time.monotonic()
    if (
        preview.frame is None
        or preview.frame_number == after
        or (preview.last_view_at - preview.frame_at > STALE_SECONDS)
    ):
        return Response(status_code = 204, headers = SESSION_HEADERS)
    return Response(
        preview.frame,
        media_type = "image/png" if preview.frame.startswith(b"\x89PNG") else "image/jpeg",
        headers = {**SESSION_HEADERS, "X-Unsloth-Frame": str(preview.frame_number)},
    )


@router.post("/host/sessions/{session_id}/input", status_code = 204)
async def hosted_input(
    request: Request,
    session_id: str,
    data: Gesture,
    user: str = Depends(hosted_preview_user),
):
    queue_input(owned(request, session_id, user, hosted = True), data)


@router.post("/host/sessions/{session_id}/ticket")
async def hosted_ticket(
    request: Request,
    session_id: str,
    user: str = Depends(hosted_preview_user),
):
    preview = owned(request, session_id, user, hosted = True)
    now = time.monotonic()
    for key, expires in list(preview.socket_tickets.items()):
        if expires <= now:
            del preview.socket_tickets[key]
    if len(preview.socket_tickets) >= 8:
        raise HTTPException(429, "Too many viewport connections.")
    ticket = secrets.token_urlsafe(24)
    preview.socket_tickets[ticket] = now + SOCKET_TICKET_SECONDS
    return JSONResponse({"ticket": ticket}, headers = SESSION_HEADERS)


async def read_socket_input(socket: WebSocket, preview: Preview, generation: int):
    try:
        while True:
            message = await socket.receive()
            if message["type"] == "websocket.disconnect" or preview.generation != generation:
                return
            text = message.get("text")
            if text is None or len(text) > 512:
                return
            try:
                data = Gesture.model_validate_json(text)
            except ValidationError:
                return
            queue_input(preview, data)
    finally:
        preview.changed.set()


@router.websocket("/host/sessions/{session_id}/socket")
async def hosted_socket(socket: WebSocket, session_id: str):
    scheme = "https" if socket.url.scheme == "wss" else "http"
    protocols = socket.scope.get("subprotocols", [])
    if (
        not hosted_connection(socket)
        or socket.headers.get("origin") != f"{scheme}://{socket.url.netloc}"
        or len(protocols) != 2
        or protocols[0] != SOCKET_PROTOCOL
    ):
        await socket.close(code = 1008)
        return
    preview = sessions(socket).get(session_id)
    now = time.monotonic()
    if (
        not preview
        or not preview.hosted
        or not preview.matches_thread(thread_scope(socket.query_params.get("thread_id")))
        or preview.socket_tickets.pop(protocols[1], 0) <= now
    ):
        await socket.close(code = 1008)
        return
    generation = preview.generation
    await socket.accept(subprotocol = SOCKET_PROTOCOL)
    preview.socket_viewers += 1
    reader = asyncio.create_task(read_socket_input(socket, preview, generation))
    sent = 0
    try:
        while (
            not preview.closed
            and preview.generation == generation
            and not reader.done()
            and time.monotonic() - now < SOCKET_SECONDS
        ):
            preview.changed.clear()
            if (
                preview.frame
                and preview.frame_number != sent
                and time.monotonic() - preview.frame_at <= STALE_SECONDS
            ):
                sent = preview.frame_number
                await asyncio.wait_for(socket.send_bytes(preview.frame), timeout = 2)
                continue
            try:
                await asyncio.wait_for(preview.changed.wait(), timeout = 0.5)
            except asyncio.TimeoutError:
                pass
    except (asyncio.TimeoutError, WebSocketDisconnect, OSError):
        pass
    finally:
        preview.socket_viewers -= 1
        reader.cancel()
        await asyncio.gather(reader, return_exceptions = True)
        try:
            await socket.close()
        except (RuntimeError, WebSocketDisconnect, OSError):
            pass


@router.delete("/sessions/{session_id}", status_code = 204)
async def close(
    request: Request,
    session_id: str,
    user: str = Depends(preview_user),
):
    owned(request, session_id, user).close()
    sessions(request).pop(session_id, None)


@router.get("/adapters/{editor}")
async def download(editor: Editor, user: str = Depends(preview_user)):
    source = ASSETS / editor
    files = [
        entry
        for entry in sorted(source.rglob("*"))
        if entry.is_file() and "__pycache__" not in entry.parts
    ]
    if not files:
        raise HTTPException(503, "This Studio build is missing the editor adapter.")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in files:
            archive.write(entry, entry.relative_to(source))
    return Response(
        output.getvalue(),
        media_type = "application/zip",
        headers = {"Content-Disposition": f'attachment; filename="unsloth-preview-{editor}.zip"'},
    )


@router.get("/sessions/{session_id}/frames")
async def stream_frames(
    request: Request,
    session_id: str,
    user: str = Depends(preview_user),
):
    preview = owned(request, session_id, user)
    if preview.viewer:
        raise HTTPException(409, "This preview already has a viewer.")

    async def stream():
        previous = None
        try:
            while not preview.closed and not remote_connector_active():
                preview.changed.clear()
                frame = preview.frame
                if frame is not None and frame is not previous:
                    previous = frame
                    yield struct.pack(">I", len(frame)) + frame
                    continue
                try:
                    await asyncio.wait_for(preview.changed.wait(), timeout = 0.75)
                except asyncio.TimeoutError:
                    yield NO_FRAME
        finally:
            preview.viewer = False
            preview.clear()

    preview.viewer = True
    return StreamingResponse(
        stream(),
        media_type = "application/octet-stream",
        headers = {
            "Cache-Control": "no-store, no-transform",
            "Content-Encoding": "identity",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/sessions/{session_id}/input", status_code = 204)
async def send_input(
    request: Request,
    session_id: str,
    data: Gesture,
    user: str = Depends(preview_user),
):
    queue_input(owned(request, session_id, user), data)


def queue_input(preview: Preview, data: Gesture):
    if preview.has_viewer() and time.monotonic() - preview.frame_at <= STALE_SECONDS:
        preview.gesture = preview.gesture.merge(data)


@router.get("/adapter/{editor}/{session_id}/input")
async def get_input(request: Request, editor: Editor, session_id: str):
    preview = paired(request, editor, session_id)
    response = take_input(preview)
    if editor == "blender" and direct_editor_request(request):
        response.headers["X-Unsloth-Frame-Format"] = "rgba-exchange"
    return response


def take_input(preview: Preview) -> JSONResponse:
    data, preview.gesture = preview.gesture, Gesture()
    active = preview.has_viewer() and (
        not preview.hosted
        or preview.editor not in ("blender", "godot", "unreal", "unity")
        or preview.binding_current
    )
    if not active or time.monotonic() - preview.frame_at > STALE_SECONDS:
        data = Gesture()
    return JSONResponse({"active": active, **data.model_dump()}, headers = SESSION_HEADERS)


@router.post("/adapter/{editor}/{session_id}/frame", status_code = 204)
async def upload_frame(request: Request, editor: Editor, session_id: str):
    await store_frame(request, paired(request, editor, session_id))


@router.post("/adapter/roblox/{session_id}/exchange")
async def exchange(request: Request, session_id: str):
    # Roblox Studio sends its newest frame and receives input in the same request.
    preview = paired(request, "roblox", session_id)
    await store_frame(request, preview)
    return take_input(preview)


@router.post("/adapter/blender/{session_id}/exchange")
async def blender_exchange(request: Request, session_id: str):
    # Raw pixels travel over the authenticated loopback adapter connection.
    preview = paired(request, "blender", session_id)
    if not direct_editor_request(request):
        raise HTTPException(403, "Send raw frames directly from the Studio host.")
    if request.headers.get("content-type") != RAW_BLENDER_TYPE:
        raise HTTPException(415, "Send a raw Blender viewport frame.")
    await store_frame(request, preview, raw_blender = True)
    return take_input(preview)


async def store_frame(
    request: Request,
    preview: Preview,
    *,
    raw_blender: bool = False,
):
    if not preview.has_viewer():
        return
    sequence_header = request.headers.get("x-unsloth-frame-sequence") if raw_blender else None
    sequence = None
    if sequence_header is not None:
        if not re.fullmatch(r"[1-9][0-9]{0,15}", sequence_header):
            raise HTTPException(400, "Invalid viewport frame sequence.")
        sequence = int(sequence_header)
        if sequence <= preview.adapter_frame_sequence:
            return
    generation = preview.generation
    preview.next_frame_number += 1
    frame_number = preview.next_frame_number
    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_FRAME:
            raise HTTPException(413, "Viewport frame is too large.")
        if chunk:
            chunks.append(chunk)
    frame = b"".join(chunks)
    encoded = (
        await asyncio.to_thread(
            prepare_frame, frame, hosted = preview.hosted, raw_blender = raw_blender
        )
        if raw_blender
        or (preview.hosted and (not frame.startswith(b"\xff\xd8") or size > 256 * 1024))
        else prepare_frame(frame, hosted = preview.hosted)
    )
    newest = (
        sequence > preview.adapter_frame_sequence
        if sequence is not None
        else frame_number > preview.frame_number
    )
    if newest and preview.has_viewer() and not preview.closed and preview.generation == generation:
        if sequence is not None:
            preview.adapter_frame_sequence = sequence
            frame_number = max(frame_number, preview.frame_number + 1)
            preview.next_frame_number = max(preview.next_frame_number, frame_number)
        preview.frame = encoded
        preview.frame_at = time.monotonic()
        preview.frame_number = frame_number
        preview.changed.set()


def jpeg_frame(image) -> bytes:
    output = io.BytesIO()
    if image.mode not in ("RGB", "RGBX"):
        image = image.convert("RGB")
    image.save(output, "JPEG", quality = 79)
    return output.getvalue()


def prepare_frame(
    frame: bytes,
    *,
    hosted: bool,
    raw_blender: bool = False,
) -> bytes:
    from PIL import Image
    try:
        if raw_blender:
            if len(frame) < 4:
                raise ValueError("Missing viewport dimensions")
            width, height = struct.unpack_from(">HH", frame)
            max_width, max_height = BLENDER_FRAME_SIZE
            if (
                not (1 <= width <= max_width and 1 <= height <= max_height)
                or len(frame) != 4 + width * height * 4
            ):
                raise ValueError("Invalid raw viewport size")
            # Treat alpha as padding so the JPEG encoder can use the buffer directly.
            with Image.frombuffer(
                "RGBX", (width, height), memoryview(frame)[4:], "raw", "RGBX", 0, -1
            ) as image:
                return jpeg_frame(image)
        with Image.open(io.BytesIO(frame), formats = ("JPEG", "PNG")) as image:
            if not (1 <= image.width <= 4096 and 1 <= image.height <= 4096):
                raise ValueError("Invalid viewport dimensions")
            if hosted and image.format == "PNG":
                # Native adapters can keep sending PNG on loopback. Relay a smaller frame over WAN.
                return jpeg_frame(image)
    except (OSError, ValueError, Image.DecompressionBombError):
        if raw_blender:
            raise HTTPException(415, "Send a valid RGBA viewport frame.") from None
        raise HTTPException(415, "Send an encoded JPEG or PNG viewport frame.") from None
    return frame
