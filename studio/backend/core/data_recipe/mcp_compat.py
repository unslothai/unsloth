# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from contextlib import asynccontextmanager

_DATA_DESIGNER_MCP_IO = "data_designer.engine.mcp.io"
_CHECK_KEY = "Check this provider's API key."


@asynccontextmanager
async def _streamablehttp_client(url, headers = None):
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from core.inference.mcp_client import note_refusal

    async with create_mcp_http_client(headers = headers) as client:
        client.event_hooks["response"].append(note_refusal)
        async with streamable_http_client(url, http_client = client) as streams:
            yield streams


@asynccontextmanager
async def _sse_client(url, headers = None):
    from mcp.client.sse import sse_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from core.inference.mcp_client import McpAccessRefused, note_refusal, watch_refusals

    def hooked_client(**client_kwargs):
        client = create_mcp_http_client(**client_kwargs)
        client.event_hooks["response"].append(note_refusal)
        return client

    refused = watch_refusals()
    try:
        async with sse_client(url, headers, httpx_client_factory = hooked_client) as streams:
            yield streams
    except Exception as exc:
        if refused:
            raise McpAccessRefused(refused[0], _CHECK_KEY) from exc
        raise


def _negotiating_session(session_cls):
    try:
        from mcp.client._probe import negotiate_auto
    except ImportError:
        return session_cls

    class _NegotiatingClientSession(session_cls):
        # data-designer only calls initialize(), which a modern-only server rejects.
        async def initialize(self):
            if getattr(self, "_negotiating", False):
                return await super().initialize()
            from core.inference.mcp_client import McpAccessRefused, watch_refusals

            refused = watch_refusals()
            self._negotiating = True
            try:
                await negotiate_auto(self)
            except Exception as exc:
                if refused:
                    raise McpAccessRefused(refused[0], _CHECK_KEY) from exc
                raise
            finally:
                self._negotiating = False
            return self.initialize_result

    return _NegotiatingClientSession


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        module.ClientSession = _negotiating_session(module.ClientSession)
        module.sse_client = _sse_client


class _DataDesignerMcpFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname,
        path,
        target = None,
    ):
        if fullname != _DATA_DESIGNER_MCP_IO:
            return None
        import mcp.client.streamable_http as streamable_http

        alias = getattr(streamable_http, "streamablehttp_client", _streamablehttp_client)
        mcp2 = alias is _streamablehttp_client
        streamable_http.streamablehttp_client = alias
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if mcp2 and spec is not None and spec.loader is not None:
            spec.loader = _PatchingLoader(spec.loader)
        return spec


# data-designer targets mcp 1; a hook avoids importing mcp at startup.
def install_streamablehttp_alias() -> None:
    if not any(isinstance(f, _DataDesignerMcpFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _DataDesignerMcpFinder())
