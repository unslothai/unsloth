# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MCP servers already set up in other apps on this computer, read from their own config files."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlsplit

from core.inference.mcp_client import parse_stdio_command
from core.inference.mcp_config_import import ParsedMcpEntry, parse_mcp_config

_REVISION_KEY = secrets.token_bytes(32)
_MAX_BYTES = 4 * 1024 * 1024
# Codex strips these launch credentials from its subprocesses.
_CODEX_NON_INHERITABLE = frozenset(
    {
        "CODEX_EXEC_SERVER_NOISE_AUTH_TOKEN",
        "NODE_REPL_AUTH_TOKEN",
        "CODEX_GUARDIAN_DECISIONS_API_KEY",
        "OPENAI_FEDERATION_RULE_ID",
        "OPENAI_IDENTITY_TOKEN_FILE",
        "OPENAI_WORKLOAD_IDENTITY_CONTEXT",
    }
)


def _app_data(name: str) -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / name
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / name
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / name


def _claude_desktop_config() -> Path:
    folders = [_app_data("Claude")]
    if sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        # The claude.ai download, then the Microsoft Store build.
        packages = ("Claude_pzs8sxrjxfjjc", "AnthropicPBC.Claude_fnn82j28hfe8t")
        moved = [local / "Claude-Data" / package for package in packages]
        folders[:0] = [
            local / "Packages" / package / "LocalCache" / "Roaming" / "Claude"
            for package in packages
        ]
        # Once Claude has moved to Claude-Data it ignores the older files left behind.
        folders = [folder for folder in moved if os.path.isdir(folder)] or folders
    paths = [folder / "claude_desktop_config.json" for folder in folders]
    return next((path for path in paths if os.path.isfile(path)), paths[-1])


def _codex_servers(config: dict, warnings: list[str]) -> dict:
    """Codex's [mcp_servers.<name>] tables in the mcpServers shape the importer reads."""
    servers = {}
    tables = config.get("mcp_servers", {})
    if not isinstance(tables, dict):
        warnings.append("Codex · mcp_servers must be a table.")
        return {"mcpServers": {}}
    for name, table in tables.items():
        if not isinstance(table, dict) or not isinstance(table.get("enabled", True), bool):
            warnings.append(f"Codex · {name} has invalid server settings.")
            continue
        spec = {
            key: table[key]
            for key in ("command", "args", "env", "url", "oauth", "enabled_tools", "disabled_tools")
            if key in table
        }
        if table.get("enabled") is False:
            spec["disabled"] = True
        if "env_vars" in table:
            variables = table["env_vars"]
            if isinstance(variables, list):
                variables = [
                    var.get("name")
                    if isinstance(var, dict) and var.get("source", "local") == "local"
                    else var
                    for var in variables
                ]
            if not isinstance(variables, list) or not all(isinstance(v, str) for v in variables):
                warnings.append(f"Codex · {name} has unsupported env_vars settings.")
                continue
            spec["env_vars"] = [v for v in variables if v.upper() not in _CODEX_NON_INHERITABLE]
        if not all(
            isinstance(table.get(k, {}), dict)
            and all(isinstance(v, str) for v in table.get(k, {}).values())
            for k in ("http_headers", "env_http_headers")
        ) or not isinstance(table.get("bearer_token_env_var", ""), str):
            warnings.append(f"Codex · {name} has invalid HTTP header settings.")
            continue
        headers = dict(table.get("http_headers") or {})
        for header, variable in (table.get("env_http_headers") or {}).items():
            headers[header] = "${" + str(variable) + "}"
        if table.get("bearer_token_env_var"):
            headers["Authorization"] = "Bearer ${" + str(table["bearer_token_env_var"]) + "}"
        if headers:
            spec["headers"] = headers
        oauth = {key: table[key] for key in ("scopes", "oauth_resource") if key in table}
        # Codex sends a configured token instead of signing in, so its OAuth settings go unused.
        if oauth and not any(map(is_credential_header, headers)):
            registration = spec.get("oauth", {})
            if not isinstance(registration, dict) or any(
                registration.get(key, value) != value for key, value in oauth.items()
            ):
                warnings.append(f"Codex · {name} has conflicting OAuth settings.")
                continue
            spec["oauth"] = {**registration, **oauth}
        servers[name] = spec
    return {"mcpServers": servers}


def _sources() -> dict[str, tuple[str, Path]]:
    home = Path.home()
    codex = Path(os.environ.get("CODEX_HOME") or home / ".codex").expanduser()
    claude = os.environ.get("CLAUDE_CONFIG_DIR")
    claude_config = Path(claude).expanduser() / ".claude.json" if claude else home / ".claude.json"
    return {
        "claude-code": ("Claude Code", claude_config),
        "claude-desktop": ("Claude", _claude_desktop_config()),
        "cursor": ("Cursor", home / ".cursor" / "mcp.json"),
        "codex": ("Codex", codex / "config.toml"),
    }


def _read(source: str, warnings: list[str]):
    app, path = _sources()[source]
    try:
        if not path.is_file():
            return
        if path.stat().st_size > _MAX_BYTES:
            warnings.append(f"{app} configuration exceeds 4 MiB.")
            return
        return path.read_text(encoding = "utf-8-sig")
    except (OSError, UnicodeError):
        warnings.append(f"Could not read the {app} MCP configuration.")


def read_sources(warnings: list[str]) -> dict[str, str]:
    return {key: text for key in _sources() if (text := _read(key, warnings)) is not None}


def _configs(source: str, warnings: list[str], text: str):
    app, path = _sources()[source]
    try:
        if path.suffix == ".toml":
            if sys.version_info >= (3, 11):
                import tomllib  # novermin
            else:
                import tomli as tomllib
            config = _codex_servers(tomllib.loads(text), warnings)
        else:
            try:
                config = json.loads(text)
            except json.JSONDecodeError:
                if source != "cursor":
                    raise
                import json5
                config = json5.loads(text)
        if not isinstance(config, dict):
            raise ValueError
        if "mcpServers" in config and not isinstance(config["mcpServers"], dict):
            warnings.append(f"{app} · mcpServers must be an object.")
        if isinstance(config.get("mcpServers"), dict):
            yield source, app, {"mcpServers": config["mcpServers"]}
        if source == "claude-code" and isinstance(config.get("projects"), dict):
            for project, settings in config["projects"].items():
                if not isinstance(settings, dict) or not isinstance(
                    settings.get("mcpServers"), dict
                ):
                    continue
                key = hashlib.sha256(project.encode(errors = "replace")).hexdigest()[:16]
                label = project.replace(chr(92), "/").rstrip("/").split("/")[-1]
                yield (
                    f"{source}:{key}",
                    app,
                    {
                        "mcpServers": settings["mcpServers"],
                        "project": f"{label} · {key[:6]}",
                    },
                )
    except (OSError, ValueError, ImportError, RecursionError):
        warnings.append(f"Could not read the {app} MCP configuration.")


def load(source: str) -> Optional[dict]:
    base = source.partition(":")[0]
    if base in _sources() and (text := _read(base, [])) is not None:
        for key, _, config in _configs(base, [], text):
            if key == source:
                return config
    return None


def parse_local(servers: dict, env):
    prepared = {}
    for name, spec in servers.items():
        if isinstance(spec, dict):
            spec = dict(spec)
            for field in ("oauth", "auth"):
                registration = spec.get(field)
                if isinstance(registration, dict):
                    spec[field] = {
                        k: bool(v) if k in ("clientSecret", "client_secret", "CLIENT_SECRET") else v
                        for k, v in registration.items()
                    }
        prepared[name] = spec
    entries, errors = parse_mcp_config({"mcpServers": prepared}, env)
    valid = []
    for entry in entries:
        if not entry.is_stdio:
            try:
                address = urlsplit(entry.url)
                if (
                    address.scheme not in ("http", "https")
                    or not address.hostname
                    or address.port == 0
                    or any(ch.isspace() for ch in entry.url)
                ):
                    raise ValueError
            except ValueError:
                errors.append(f"{entry.display_name}: invalid HTTP address.")
                continue
            if entry.headers:
                entry.headers = {k.strip(): v for k, v in entry.headers.items() if k.strip()}
        valid.append(entry)
    return valid, errors


def same_endpoint(url: str, canonical: str) -> bool:
    try:
        actual, expected = urlsplit(url), urlsplit(canonical)
        return (
            actual.scheme == expected.scheme
            and actual.hostname == expected.hostname
            and actual.username is None
            and actual.port in (None, 443 if expected.scheme == "https" else 80)
            and actual.path.removesuffix("/") == expected.path.removesuffix("/")
            and actual.query == expected.query
            and actual.fragment == expected.fragment
        )
    except ValueError:
        return False


_CREDENTIAL_HEADER = re.compile(
    r"authorization|token|secret|cookie|password|credential|key(?![a-z])|(?<![a-z])auth(?![a-z])",
    re.IGNORECASE,
)


def is_credential_header(name: str) -> bool:
    return bool(_CREDENTIAL_HEADER.search(name))


def url_has_credential(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.username is not None or any(
        is_credential_header(name) for name, _ in parse_qsl(parts.query)
    )


def uses_oauth(entry: ParsedMcpEntry) -> bool:
    if entry.is_stdio:
        return False
    return entry.use_oauth or not any(map(is_credential_header, entry.headers or {}))


def connector(entry: ParsedMcpEntry):
    from core.inference.mcp_connectors import CONNECTORS
    return next(
        (
            item
            for item in CONNECTORS
            if same_endpoint(entry.url, item.url) and (item.auth == "oauth") == uses_oauth(entry)
        ),
        None,
    )


def is_token_app(url: str) -> bool:
    from core.inference.mcp_connectors import CONNECTORS
    return any(item.auth == "token" and same_endpoint(url, item.url) for item in CONNECTORS)


def revision(source: str, entry: ParsedMcpEntry) -> str:
    # Keyed HMAC so the digest cannot be used to guess secrets.
    data = json.dumps([source, vars(entry)], sort_keys = True).encode()
    return hmac.digest(_REVISION_KEY, data, "sha256").hex()


def replacement_revision(revision: str, row: dict) -> str:
    data = json.dumps([revision, row["id"], row["updated_at"]]).encode()
    return hmac.digest(_REVISION_KEY, data, "sha256").hex()


def _target(entry: ParsedMcpEntry) -> str:
    """Enough to recognise the server, never its arguments, path, query or credentials."""
    if entry.is_stdio:
        try:
            return Path(parse_stdio_command(entry.url)[0]).name
        except (ValueError, IndexError):
            return ""
    return urlsplit(entry.url).hostname or ""


def discover(env, warnings: list[str], sources: dict[str, str]):
    from core.inference.mcp_connectors import catalog
    needs_registration = {item["id"] for item in catalog() if item["needs_client"]}
    for base, text in sources.items():
        for source, app, config in _configs(base, warnings, text):
            for name, spec in config["mcpServers"].items():
                try:
                    entries, errors = parse_local({name: spec}, env)
                    if errors or entries[0].missing:
                        warnings.append(
                            f"{app} · {name} could not be imported. Check variables and supported options."
                        )
                        continue
                    entry = entries[0]
                    target = _target(entry)
                except (ValueError, TypeError, RecursionError, IndexError):
                    warnings.append(f"{app} · {name} has invalid settings.")
                    continue
                info = {
                    "source": source,
                    "app": app,
                    "name": entry.display_name,
                    "kind": "command" if entry.is_stdio else "remote",
                    "target": target,
                    "revision": revision(source, entry),
                    "auth": "oauth" if entry.is_stdio or uses_oauth(entry) else "token",
                }
                if not entry.is_stdio:
                    provider = connector(entry)
                    if provider and (entry.scopes or entry.oauth_resource):
                        warnings.append(
                            f"{app} · {name} uses {provider.name}’s built-in OAuth settings. "
                            "Custom scopes and resources will not be imported."
                        )
                    needs_client = provider and provider.id in needs_registration
                    info.update(
                        disabled = not entry.is_enabled,
                        provider_name = provider.name if provider else None,
                        project = config.get("project"),
                        connector_id = provider.id if provider else None,
                        client_id = entry.client_id,
                        needs_client = bool(needs_client or entry.client_id),
                        needs_secret = bool(
                            entry.requires_secret or (needs_client and provider.id != "dropbox")
                        ),
                    )
                yield info, entry
