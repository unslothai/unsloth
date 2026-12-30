# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from functools import lru_cache
from typing import Union

# uvicorn drops an idle connection after 5 s. A script that pauses that long sends its next request into the close.
KEEP_ALIVE_S = 75


@lru_cache(maxsize = 1)
def _shutdown_quiet_h11_protocol() -> Union[type, None]:
    try:
        import h11
        from uvicorn.protocols.http.h11_impl import H11Protocol
    except Exception:
        return None

    # Cannot reply; avoids spurious 400s on //127.0.0.1:
    terminal_states = (h11.MUST_CLOSE, h11.CLOSED, h11.ERROR)

    class _ShutdownQuietH11Protocol(H11Protocol):  # type: ignore[misc, valid-type]
        def data_received(self, data: bytes) -> None:
            conn = getattr(self, "conn", None)
            if conn is not None and conn.our_state in terminal_states:
                return
            super().data_received(data)

        def shutdown(self) -> None:
            super().shutdown()
            # asyncio waits 30 s for a TLS client to answer the close; a sleeping script never does.
            if self.scheme == "https" and self.transport.is_closing():
                self.loop.call_later(1, self.transport.abort)

    return _ShutdownQuietH11Protocol


def uvicorn_http_protocol() -> Union[str, type]:
    """Never silently disable httptools."""
    try:
        from uvicorn.protocols.http.auto import AutoHTTPProtocol
        from uvicorn.protocols.http.h11_impl import H11Protocol
    except Exception:
        return "auto"

    if AutoHTTPProtocol is not H11Protocol:
        return "auto"

    protocol_class = _shutdown_quiet_h11_protocol()
    if protocol_class is None:
        return "auto"
    return protocol_class
