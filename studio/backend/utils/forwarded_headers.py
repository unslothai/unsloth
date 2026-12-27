# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rewrite only for our tunnel and Colab (loopback peers can spoof), unless UNSLOTH_STUDIO_TRUST_FORWARDED is set."""

from __future__ import annotations

from typing import Any

from utils.client_ip import (
    _is_loopback_ip,
    _normalize_addr,
    _rightmost_header_value,
    request_from_managed_tunnel,
    trust_forwarded_headers,
)


def uvicorn_forwarded_kwargs(*, is_colab: bool) -> dict[str, Any]:
    if trust_forwarded_headers() and not is_colab:
        return {"proxy_headers": True}
    return {"proxy_headers": False}


class ManagedTunnelProxyHeaders:
    def __init__(
        self,
        app,
        app_state,
        is_colab = False,
    ):
        self.app = app
        self.app_state = app_state
        self.is_colab = is_colab

    async def __call__(self, scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            client = scope.get("client")
            peer = client[0] if client else None
            if _is_loopback_ip(peer) and request_from_managed_tunnel(scope, self.app_state):
                scope = _rewrite_client_and_scheme(scope, b"cf-connecting-ip")
                scope["unsloth_managed_tunnel"] = True
            elif self.is_colab:
                # Colab's proxy appends the peer it saw; earlier entries are caller-supplied.
                scope = _rewrite_client_and_scheme(scope, b"x-forwarded-for")
        await self.app(scope, receive, send)


def _rewrite_client_and_scheme(scope, client_header):
    protos = []
    addrs = []
    for name, value in scope.get("headers") or ():
        if name == b"x-forwarded-proto":
            protos.append(value.decode("latin-1"))
        elif name == client_header:
            addrs.append(value.decode("latin-1"))
    scope = dict(scope)
    raw_proto = _rightmost_header_value(",".join(protos)) if protos else None
    proto = raw_proto.lower() if raw_proto else None
    if proto in ("http", "https", "ws", "wss"):
        if scope["type"] == "websocket":
            scope["scheme"] = proto.replace("http", "ws")
        else:
            scope["scheme"] = proto.replace("ws", "http")
    raw_visitor = _rightmost_header_value(",".join(addrs)) if addrs else None
    visitor = _normalize_addr(raw_visitor) if raw_visitor else None
    if visitor:
        scope["client"] = (visitor, 0)
    return scope


def wrap_direct_server(
    app,
    app_state,
    is_colab = False,
):
    return ManagedTunnelProxyHeaders(app, app_state, is_colab)
