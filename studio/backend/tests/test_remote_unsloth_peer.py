# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A live stand-in for a remote Unsloth instance, shared by both Remote Unsloth suites."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any, Optional

from starlette.requests import Request

from core.inference import remote_unsloth

HANDSHAKE = remote_unsloth.build_handshake(studio_version = "test", tools = True)


def ui_request(
    path: str,
    ui_events: bool = True,
    extra: Optional[dict] = None,
) -> Request:
    async def receive() -> dict:
        return {"type": "http.disconnect"}

    headers = [(b"content-type", b"application/json")]
    if ui_events:
        headers.append((b"x-unsloth-events", b"1"))
    headers += [(k.lower().encode(), v.encode()) for k, v in (extra or {}).items()]
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": headers,
            "query_string": b"",
        },
        receive,
    )


async def read_sse(response, frames: list[dict], raw: list[str]) -> None:
    # Comment lines stay in `raw`: tests check that a heartbeat survived the relay.
    async for part in response.body_iterator:
        text = part.decode() if isinstance(part, bytes) else part
        raw.append(text)
        for line in text.split("\n"):
            data = line[len("data:") :].strip() if line.startswith("data:") else ""
            if data and data != "[DONE]":
                frames.append(json.loads(data))


class Peer(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    handshake: Optional[dict] = HANDSHAKE

    def log_message(self, *args, **kwargs) -> None:
        return

    def send_body(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_sse(
        self,
        frames: list[Any],
        prefix: str = "",
        ensure_ascii: bool = True,
    ) -> None:
        sse = "".join(f"data: {json.dumps(f, ensure_ascii = ensure_ascii)}\n\n" for f in frames)
        self.send_body(200, f"{prefix}{sse}data: [DONE]\n\n".encode(), "text/event-stream")

    def not_found(self) -> None:
        self.send_body(404, b'{"detail":"Not Found"}', "application/json")

    def record_post(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        body["_headers"] = {k.lower(): v for k, v in self.headers.items()}
        body["_path"] = self.path
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        return body

    def do_GET(self) -> None:  # noqa: N802
        if self.path == remote_unsloth.CAPABILITIES_PATH and self.handshake is not None:
            self.send_body(200, json.dumps(self.handshake).encode(), "application/json")
        else:
            self.not_found()

    def do_POST(self) -> None:  # noqa: N802
        self.record_post()
