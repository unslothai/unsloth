# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import time
from typing import Any

import httpx

from utils.valid_unicode import valid_unicode

# A dead idle connection fails within a round trip. Later than this the server may be working on the request.
_STALE_CONNECTION_S = 1.0


def transport_error_text(exc: Exception) -> str:
    return str(exc) or f"the connection was closed ({type(exc).__name__})"


class SteadyAsyncClient(httpx.AsyncClient):
    def build_request(self, *args: Any, **kwargs: Any) -> httpx.Request:
        try:
            return super().build_request(*args, **kwargs)
        except UnicodeEncodeError:
            if kwargs.get("json") is None:
                raise
            return super().build_request(*args, **{**kwargs, "json": valid_unicode(kwargs["json"])})

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        # Images, speech and uploads could be made and billed twice; a streamed chat reply is only text.
        repeatable = kwargs.get("stream") or request.method in ("GET", "HEAD")
        while True:
            fresh = sent = answered = False
            sent_at = None

            async def trace(event: str, info: dict) -> None:
                nonlocal fresh, sent, answered, sent_at
                if event.startswith("connection.connect_"):
                    fresh = True
                elif event.endswith("send_request_headers.started"):
                    sent = True
                elif event.endswith("send_request_body.complete"):
                    sent_at = time.monotonic()
                elif event.endswith("receive_response_headers.complete"):
                    answered = True

            request.extensions = {**request.extensions, "trace": trace}
            try:
                return await super().send(request, **kwargs)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
                # Terminates: each retry uses up a pooled connection, and a fresh one is never retried.
                stale = sent and not fresh and not answered and not self.is_closed
                worked = sent_at is not None and time.monotonic() - sent_at > _STALE_CONNECTION_S
                if not (repeatable and stale) or worked:
                    raise
