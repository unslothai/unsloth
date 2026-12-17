# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MCP servers already set up in other apps on this computer, read from their own config files."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from core.inference.mcp_client import parse_stdio_command
from core.inference.mcp_config_import import ParsedMcpEntry, parse_mcp_config

_MAX_BYTES = 4 * 1024 * 1024


def _app_data(name: str) -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / name
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / name
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / name


def _codex_servers(config: dict) -> dict:
    """Codex's [mcp_servers.<name>] tables in the mcpServers shape the importer reads."""
    servers = {}
    tables = config.get("mcp_servers")
    for name, table in (tables if isinstance(tables, dict) else {}).items():
        if not isinstance(table, dict):
            continue
        spec = {key: table[key] for key in ("command", "args", "env", "url") if key in table}
        if table.get("enabled") is False:
            spec["disabled"] = True
        headers = dict(table.get("http_headers") or {})
        for header, variable in (table.get("env_http_headers") or {}).items():
            headers[header] = "${" + str(variable) + "}"
        if table.get("bearer_token_env_var"):
            headers["Authorization"] = "Bearer ${" + str(table["bearer_token_env_var"]) + "}"
        if headers:
            spec["headers"] = headers
        servers[name] = spec
    return {"mcpServers": servers}


def _sources() -> dict[str, tuple[str, Path]]:
    home = Path.home()
    return {
        "claude-code": ("Claude Code", home / ".claude.json"),
        "claude-desktop": ("Claude", _app_data("Claude") / "claude_desktop_config.json"),
        "cursor": ("Cursor", home / ".cursor" / "mcp.json"),
        "codex": ("Codex", home / ".codex" / "config.toml"),
    }


def load(source: str) -> Optional[dict]:
    """One app's servers as an mcpServers config, or None when the app has no readable config."""
    found = _sources().get(source)
    if found is None:
        return None
    path = found[1]
    try:
        if not path.is_file() or path.stat().st_size > _MAX_BYTES:
            return None
        text = path.read_text(encoding = "utf-8")
        if path.suffix == ".toml":
            import tomllib  # novermin
            return _codex_servers(tomllib.loads(text))
        config = json.loads(text)
    except (OSError, ValueError, ImportError):  # tomllib is 3.11+
        return None
    if not isinstance(config, dict) or not isinstance(config.get("mcpServers"), dict):
        return None
    return {"mcpServers": config["mcpServers"]}


def _target(entry: ParsedMcpEntry) -> str:
    """Enough to recognise the server, never its arguments, path, query or credentials."""
    if entry.is_stdio:
        try:
            return Path(parse_stdio_command(entry.url)[0]).name
        except (ValueError, IndexError):
            return ""
    return urlsplit(entry.url).hostname or ""


def discover(env) -> list[tuple[str, str, ParsedMcpEntry]]:
    """(source id, app name, entry) for every importable server found."""
    found = []
    for source, (app, _) in _sources().items():
        config = load(source)
        if config is None:
            continue
        entries, _ = parse_mcp_config(config, env)
        found.extend((source, app, entry) for entry in entries)
    return found


def summary(source: str, app: str, entry: ParsedMcpEntry) -> dict:
    return {
        "source": source,
        "app": app,
        "name": entry.display_name,
        "kind": "command" if entry.is_stdio else "remote",
        "target": _target(entry),
        "auth": "token" if entry.headers and not entry.is_stdio else "oauth",
    }
