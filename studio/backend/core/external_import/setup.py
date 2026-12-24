# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tools & setup another app keeps beside its chats: global instructions (CLAUDE.md, AGENTS.md, GEMINI.md)
and MCP servers. Instructions join Unsloth's memory; servers are added turned off, for the user to check."""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from core import agents_md
from core.external_import import sources

try:
    import tomllib  # novermin
except ImportError:  # Python < 3.11: Codex servers need tomli, else they are skipped.
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None
_MAX_CONFIG_BYTES = 4 << 20
_REMOTE_FIELDS = ("url", "httpUrl", "serverUrl", "headers")
_NAME = "[A-Za-z_][A-Za-z0-9_]*"
_REFERENCE = re.compile(rf"\$\{{(?:env:)?{_NAME}(?::-[^}}]*)?\}}")
_GEMINI_REFERENCE = re.compile(rf"\$(?:({_NAME})|\{{{_NAME}(?::-[^}}]*)?\}})")
_CURSOR_REFERENCE = re.compile(
    rf"\$\{{(?:env:{_NAME}|userHome|pathSeparator|workspaceFolder(?:Basename)?)\}}"
)
_OPENCODE_REFERENCE = re.compile(rf"(?<!\$)\{{env:({_NAME})\}}")


@dataclass
class McpServer:
    name: str
    address: str
    headers: dict[str, str] = field(default_factory = dict)
    allowed_tools: Optional[list[str]] = None
    disabled_tools: list[str] = field(default_factory = list)
    problem: Optional[str] = None
    written: Optional[McpServer] = None

    @property
    def local(self) -> bool:
        from core.inference.mcp_client import is_stdio
        return is_stdio(self.address)


def _read_json(path: Path) -> dict:
    try:
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            return {}
        # -sig, here and below: Windows PowerShell and older Notepad start UTF-8 files with a BOM.
        data = json.loads(path.read_text(encoding = "utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _strings(value) -> dict[str, str]:
    return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}


def _replace(value, reference: Optional[re.Pattern], fill: Callable[[re.Match], str]):
    if isinstance(value, str):
        return reference.sub(fill, value) if reference else value
    if isinstance(value, list):
        return [_replace(item, reference, fill) for item in value]
    if isinstance(value, dict):
        return {key: _replace(item, reference, fill) for key, item in value.items()}
    return value


def _spelled(match: re.Match) -> str:
    return match[0] if match[0].startswith("${") else f"${{{match[1]}}}"


def _filled(match: re.Match) -> str:
    from core.inference.mcp_config_import import _expand
    return _expand(_spelled(match), os.environ)


def _argument(match: re.Match) -> str:
    from core.inference.mcp_config_import import _EDITOR_VARIABLES
    try:
        return _filled(match)
    except ValueError:
        # An unset ${NAME} stays: the command itself may read it, as bash -c and mcp-remote do.
        if "env:" in match[0] or match[0][2:-1] in _EDITOR_VARIABLES:
            raise
        return match[0]


def _tool_names(spec: dict, key: str, alias: str) -> Optional[list[str]]:
    names = spec.get(key, spec.get(alias))
    if names is not None and (
        not isinstance(names, list) or not all(isinstance(n, str) and n for n in names)
    ):
        raise ValueError("invalid tool filter.")
    if any(set("*?[") & set(n) for n in names or []):
        raise ValueError("tool name patterns cannot be imported.")
    return names


def _server(name: str, spec: dict, reference: Optional[re.Pattern]) -> Optional[McpServer]:
    from core.inference.mcp_config_import import _expand

    resolved = dict(spec)
    try:
        for key in _REMOTE_FIELDS if reference else ("headers",):
            if key in spec:
                resolved[key] = _expand(_replace(spec[key], reference, _spelled), os.environ)
        for keys, fill in ((("env", "environment"), _filled), (("command", "args"), _argument)):
            for key in keys:
                if key in spec:
                    resolved[key] = _replace(spec[key], reference, fill)
        allowed = _tool_names(resolved, "enabled_tools", "includeTools")
        disabled = _tool_names(resolved, "disabled_tools", "excludeTools") or []
    except ValueError as exc:
        if server := _address(name, spec):
            server.problem = str(exc)
        return server
    if server := _address(name, resolved):
        server.allowed_tools, server.disabled_tools = allowed, disabled
        server.written = _address(name, spec) or McpServer(name, _url(spec))
    return server


def _url(spec: dict):
    return spec.get("url") or spec.get("httpUrl") or spec.get("serverUrl")


def _address(name: str, spec: dict) -> Optional[McpServer]:
    from core.inference.mcp_client import join_stdio_command
    from core.inference.mcp_config_import import stdio_argv

    url = _url(spec)
    if isinstance(url, str) and url.strip().lower().startswith(("http://", "https://")):
        return McpServer(name, url.strip(), _strings(spec.get("headers")))
    command = spec.get("command")
    env = _strings(spec.get("env") or spec.get("environment"))
    if isinstance(command, list):
        argv = [str(c) for c in command]
    elif isinstance(command, str) and command.strip():
        argv = stdio_argv(
            command.strip(),
            [a for a in spec.get("args") or [] if isinstance(a, (str, int, float))],
            env,
        )
    else:
        return None
    return McpServer(name, join_stdio_command(argv), env)


def _from_map(servers, reference: Optional[re.Pattern] = _REFERENCE) -> list[McpServer]:
    found = []
    for name, spec in servers.items() if isinstance(servers, dict) else []:
        if isinstance(spec, dict) and (server := _server(str(name), spec, reference)):
            found.append(server)
    return found


def _claude_servers() -> list[McpServer]:
    home = sources()["claude"].home()
    # ~/.claude.json sits beside ~/.claude; with CLAUDE_CONFIG_DIR it lives inside that folder.
    config = (
        home / ".claude.json" if (home / ".claude.json").is_file() else home.parent / ".claude.json"
    )
    return _from_map(_read_json(config).get("mcpServers"))


def _codex_servers() -> list[McpServer]:
    from core.inference import mcp_local_configs

    if tomllib is None:
        return []
    try:
        config = tomllib.loads(
            (sources()["codex"].home() / "config.toml").read_text(encoding = "utf-8-sig")
        )
    except (OSError, ValueError):
        return []
    servers = mcp_local_configs._codex_servers(config, [])["mcpServers"]
    # Codex passes everything but its own token settings through as written.
    found = _from_map({k: v for k, v in servers.items() if not v.get("disabled")}, None)
    for server in found:
        table = config["mcp_servers"][server.name]
        server.written = _address(server.name, {**table, "headers": table.get("http_headers")})
        variables = table.get("env_vars")
        for variable in variables if server.local and isinstance(variables, list) else []:
            if isinstance(variable, dict):
                variable = variable.get("name") if variable.get("source") != "remote" else None
            # Codex forwards the ones that are set, and its own env table wins.
            if isinstance(variable, str) and variable in os.environ:
                server.headers.setdefault(variable, os.environ[variable])
    return found


def _opencode_config() -> Path:
    config = (os.environ.get("XDG_CONFIG_HOME") or "").strip()
    return (Path(config) if config else Path.home() / ".config") / "opencode"


def _opencode_servers() -> list[McpServer]:
    found = []
    for name, spec in (_read_json(_opencode_config() / "opencode.json").get("mcp") or {}).items():
        if not isinstance(spec, dict) or spec.get("enabled") is False:
            continue
        if spec.get("type") == "remote":
            spec = {"url": spec.get("url"), "headers": spec.get("headers")}
        if server := _server(str(name), spec, _OPENCODE_REFERENCE):
            found.append(server)
    return found


def _json_servers(
    source: str,
    *relative: str,
    reference: re.Pattern = _CURSOR_REFERENCE,
) -> Callable[[], list[McpServer]]:
    def read() -> list[McpServer]:
        servers = _read_json(sources()[source].home().joinpath(*relative)).get("mcpServers")
        if isinstance(servers, dict):
            servers = {
                k: v
                for k, v in servers.items()
                if not (isinstance(v, dict) and v.get("active") is False)
            }
        return _from_map(servers, reference)

    return read


def _hermes_tools(spec: dict) -> dict:
    tools = spec.get("tools")
    if not isinstance(tools, dict):
        return spec
    include, exclude = (
        [names] if isinstance(names, str) else names
        for names in (tools.get("include"), tools.get("exclude"))
    )
    # Hermes ignores exclude when include is set.
    return {
        **spec,
        "includeTools": include,
        "excludeTools": exclude if include is None else None,
    }


def _hermes_servers() -> list[McpServer]:
    import yaml

    path = sources()["hermes"].home() / "config.yaml"
    try:
        if path.stat().st_size > _MAX_CONFIG_BYTES:
            return []
        config = yaml.safe_load(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return []
    servers = config.get("mcp_servers") if isinstance(config, dict) else None
    return _from_map(
        {
            k: _hermes_tools(v)
            for k, v in servers.items()
            if isinstance(v, dict) and v.get("enabled", True) is not False and not v.get("disabled")
        }
        if isinstance(servers, dict)
        else None
    )


MCP_READERS: dict[str, Callable[[], list[McpServer]]] = {
    "claude": _claude_servers,
    "codex": _codex_servers,
    "cursor": _json_servers("cursor", "mcp.json"),
    "gemini": _json_servers("gemini", "settings.json", reference = _GEMINI_REFERENCE),
    "lmstudio": _json_servers("lmstudio", "mcp.json"),
    "jan": _json_servers("jan", "mcp_config.json"),
    "opencode": _opencode_servers,
    "hermes": _hermes_servers,
}

INSTRUCTION_FILES: dict[str, Callable[[], Path]] = {
    "claude": lambda: sources()["claude"].home() / "CLAUDE.md",
    "codex": lambda: sources()["codex"].home() / "AGENTS.md",
    "gemini": lambda: sources()["gemini"].home() / "GEMINI.md",
    "opencode": lambda: _opencode_config() / "AGENTS.md",
    "strata": lambda: sources()["strata"].home() / "data" / "agent" / "home" / "AGENTS.md",
}


def _label(path: Path) -> str:
    home = str(Path.home())
    text = str(path)
    return "~" + text[len(home) :] if text == home or text.startswith(home + os.sep) else text


def _instructions(key: str) -> tuple[Optional[Path], str]:
    locate = INSTRUCTION_FILES.get(key)
    path = locate() if locate else None
    if path is None or not path.is_file():
        return None, ""
    try:
        text = (
            path.read_bytes()[: agents_md.max_agents_md_bytes()]
            .decode("utf-8-sig", errors = "ignore")
            .replace("\r\n", "\n")  # as write_memory stores it, so the dedupe check matches
            .strip()
        )
    except OSError:
        return None, ""
    return (path, text) if text else (None, "")


def _added(server: McpServer, known: set[str]) -> bool:
    return any(
        s is not None and _identity(s.address, s.headers) in known for s in (server, server.written)
    )


def _identity(address: str, headers) -> str:
    if isinstance(headers, str):
        try:
            headers = json.loads(headers)
        except ValueError:
            headers = {}
    return f"{address}\0{json.dumps(headers or {}, sort_keys = True)}"


def _known_addresses() -> set[str]:
    from core.inference.mcp_config_import import split_saved_command
    from storage import mcp_servers_db
    return {
        _identity(url, row.get("headers_json"))
        for row in mcp_servers_db.list_servers()
        for url in (str(row.get("url") or ""), split_saved_command(str(row.get("url") or "")))
        if url is not None
    }


def _mcp_reader(key: str) -> Optional[Callable[[], list[McpServer]]]:
    from core.inference.mcp_client import stdio_mcp_enabled
    return MCP_READERS.get(key) if stdio_mcp_enabled() else None


def has_setup(key: str) -> bool:
    reader = _mcp_reader(key)
    return _instructions(key)[0] is not None or bool(reader and reader())


def preview(key: str) -> dict:
    path, text = _instructions(key)
    memory = agents_md.read_memory()
    reader = _mcp_reader(key)
    servers = reader() if reader else []
    known = _known_addresses() if servers else set()
    return {
        "instructions": {
            "path": _label(path),
            "chars": len(text),
            "imported": text in memory,
        }
        if path
        else None,
        "mcpServers": [
            {
                "name": s.name,
                # As the app wrote it, so a token filled into the URL stays off the screen.
                "address": shown if not s.local else shown.split(" ", 1)[0],
                "local": s.local,
                "added": _added(s, known),
            }
            for s in servers
            for shown in [(s.written or s).address]
        ],
    }


def import_setup(
    key: str, *, instructions: bool, mcp_servers: list[str]
) -> tuple[bool, int, list[str]]:
    from storage import mcp_servers_db

    warnings: list[str] = []
    added_instructions = False
    if instructions:
        path, text = _instructions(key)
        memory = agents_md.read_memory().strip()
        if path and text and text not in memory:
            label = sources()[key].label
            merged = f"{memory}\n\n## From {label} ({_label(path)})\n\n{text}" if memory else text
            try:
                agents_md.write_memory(merged)
                added_instructions = True
            except ValueError as exc:
                warnings.append(f"Instructions were not added: {exc}")
    added = 0
    wanted = set(mcp_servers)
    reader = _mcp_reader(key)
    known = _known_addresses()
    for server in reader() if reader and wanted else []:
        if server.name not in wanted or _added(server, known):
            continue
        if server.problem:
            warnings.append(f"MCP server {server.name}: {server.problem}")
            continue
        try:
            # Off until the user checks it: a local server runs a command on this machine.
            mcp_servers_db.create_server(
                id = uuid.uuid4().hex[:16],
                display_name = server.name,
                url = server.address,
                headers_json = json.dumps(server.headers) if server.headers else None,
                is_enabled = False,
                allowed_tools_json = json.dumps(server.allowed_tools)
                if server.allowed_tools is not None
                else None,
                disabled_tools_json = json.dumps(sorted(set(server.disabled_tools)))
                if server.disabled_tools
                else None,
            )
        except Exception as exc:
            warnings.append(f"MCP server {server.name}: {getattr(exc, 'detail', None) or exc}")
            continue
        known.add(_identity(server.address, server.headers))
        added += 1
    return added_instructions, added, warnings
