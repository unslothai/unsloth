# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Whether requests that arrive through an API key may use Studio's tools and MCP servers.

Tools are on by default, as before; MCP is off, so an API caller gets MCP tools only once the owner opts in.
The chat UI is never affected. Each choice is read once and kept, since it is checked on every request."""

from __future__ import annotations

import threading
from typing import Any

API_ENABLE_TOOLS_KEY = "api_enable_tools"
API_ENABLE_MCP_KEY = "api_enable_mcp"
DEFAULT_API_ENABLE_TOOLS = True
DEFAULT_API_ENABLE_MCP = False

_DEFAULTS = {"tools": DEFAULT_API_ENABLE_TOOLS, "mcp": DEFAULT_API_ENABLE_MCP}
_KEYS = {"tools": API_ENABLE_TOOLS_KEY, "mcp": API_ENABLE_MCP_KEY}
_cache: dict[str, bool | None] = {"tools": None, "mcp": None}
_lock = threading.Lock()


def _coerce_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _read(kind: str) -> bool:
    with _lock:
        cached = _cache[kind]
    if cached is not None:
        return cached
    try:
        from storage.studio_db import get_app_setting

        stored = _coerce_bool(get_app_setting(_KEYS[kind], None))
    except Exception:
        # Unreadable: use the default now, and read again next time.
        return _DEFAULTS[kind]
    value = _DEFAULTS[kind] if stored is None else stored
    with _lock:
        _cache[kind] = value
    return value


def api_tools_enabled() -> bool:
    return _read("tools")


def api_mcp_enabled() -> bool:
    return _read("mcp")


def set_api_tools(*, tools: bool | None = None, mcp: bool | None = None) -> None:
    updates = {"tools": tools, "mcp": mcp}
    for value in updates.values():
        if value is not None and not isinstance(value, bool):
            raise ValueError("API tool settings must be true or false.")
    chosen = {k: v for k, v in updates.items() if v is not None}
    if not chosen:
        return
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({_KEYS[k]: v for k, v in chosen.items()})
    with _lock:
        _cache.update(chosen)


def api_tools_status() -> dict[str, bool]:
    return {
        "enable_tools": api_tools_enabled(),
        "enable_mcp": api_mcp_enabled(),
        "default_enable_tools": DEFAULT_API_ENABLE_TOOLS,
        "default_enable_mcp": DEFAULT_API_ENABLE_MCP,
    }
