# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The HTTP client for chat providers: survives a dropped idle connection and always sends valid UTF-8."""

from __future__ import annotations

import time
from typing import Any

import httpx

from utils.valid_unicode import valid_unicode

# A dead idle connection fails at once. Later than this the server may have been working on the request.
_STALE_CONNECTION_S = 5.0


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
        """Sends again when a server closed the kept connection between two requests, as after a slow tool."""
        while True:
            fresh = sent = answered = False

            async def trace(event: str, info: dict) -> None:
                nonlocal fresh, sent, answered
                if event.startswith("connection.connect_"):
                    fresh = True
                elif event.endswith("send_request_headers.started"):
                    sent = True
                elif event.endswith("receive_response_headers.complete"):
                    answered = True

            request.extensions = {**request.extensions, "trace": trace}
            started = time.monotonic()
            try:
                return await super().send(request, **kwargs)
            except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError):
                # Ends: each failure drops one pooled connection, and a fresh one is never retried.
                reused = sent and not fresh and not self.is_closed
                if not reused or answered or time.monotonic() - started > _STALE_CONNECTION_S:
                    raise
