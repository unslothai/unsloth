# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared stand-in for a remote Unsloth instance.

Both Remote Unsloth suites need a live peer that answers the capabilities handshake,
records every body posted to it, and streams SSE back; both then read that stream the
same way. Only what each peer puts in the chat frames differs, so that is all the suites
keep for themselves.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler
from typing import Any, Optional

from starlette.requests import Request

from core.inference import remote_unsloth

# tools=True: the peer the suites treat as normal. Pass build_handshake(tools=False) for a
# host started with --disable-tools, or None for one too old to have the route at all.
HANDSHAKE = remote_unsloth.build_handshake(studio_version = "test", tools = True)


def ui_request(
    path: str,
    ui_events: bool = True,
    extra: Optional[dict] = None,
) -> Request:
    """A chat request as the routes see it, opted in to Unsloth's UI control frames or not."""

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
    """Drain a StreamingResponse, appending its parsed data frames and the raw text as received.

    Comment lines and [DONE] stay in `raw` and out of `frames`: a test asserting on `raw` is
    usually checking that a comment survived the relay, which parsing away would hide.
    """
    async for part in response.body_iterator:
        text = part.decode() if isinstance(part, bytes) else part
        raw.append(text)
        for line in text.split("\n"):
            data = line[len("data:") :].strip() if line.startswith("data:") else ""
            if data and data != "[DONE]":
                frames.append(json.loads(data))


class Peer(BaseHTTPRequestHandler):
    """Base peer: answers the handshake, records posts, and leaves the chat frames to subclasses.

    Subclasses override handle_post (and optionally handle_get) for their own paths.
    """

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
        """Read and keep the posted body, tagged with the headers and path the peer saw."""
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
