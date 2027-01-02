# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Parses mcpServers JSON into (entries, errors) so one bad entry cannot sink the import."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from typing import Mapping, Optional
from urllib.parse import urlsplit

from core.inference.mcp_client import (
    STDIO_FOLDER_VARIABLE,
    _path_key,
    is_stdio,
    join_stdio_command,
    parse_stdio_command,
)

_SCALAR = (str, int, float, bool)
_UNSUPPORTED_STDIO_FIELDS = ("envFile",)
_HTTP_REMOTE_TYPES = ("http", "streamableHttp", "streamable-http")
_INPUT_REFERENCE = re.compile(r"\$\{input:[^}]*\}")
_ENV_REFERENCE = re.compile(r"\$\{(?:env:)?([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


_EDITOR_VARIABLES = frozenset(
    {"workspaceFolder", "workspaceFolderBasename", "userHome", "pathSeparator"}
)


def _on_another_computer(path: str) -> bool:
    """Even checking that such a path exists contacts the host it names."""
    from utils.datasets.remote_images import is_network_share

    # macOS and autofs mount any host under /net.
    return is_network_share(path) or bool(re.match(r"/+(net|Network)/", os.path.normpath(path)))


def stdio_argv(
    command: str,
    args: list,
    env: Optional[dict] = None,
) -> list[str]:
    if not args and len(command.split()) > 1:
        env = env or {}
        path = env.get(_path_key(env))
        if any(map(_on_another_computer, (command, *(path or "").split(os.pathsep)))):
            return [command]
        try:
            if not os.path.exists(command) and not shutil.which(command, path = path):
                return parse_stdio_command(command)
        except ValueError:
            pass
    return [command, *(str(a) for a in args)]


def split_saved_command(url: str) -> Optional[str]:
    try:
        argv = parse_stdio_command(url) if is_stdio(url) else []
    except ValueError:
        return None
    if len(argv) == 1 and len(split := stdio_argv(argv[0], [])) > 1:
        return join_stdio_command(split)
    return None


class _Unresolved(ValueError):
    pass


def _expand(
    value: object,
    env: Mapping[str, str],
    keep: frozenset = frozenset(),
) -> object:
    """Fill environment references from ``env``; anything else in ${...} cannot be imported."""
    if isinstance(value, str):
        kept = []

        def fill(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            if not match.group(0).startswith("${env:"):
                if name in _EDITOR_VARIABLES:
                    raise _Unresolved("only environment variable references can be imported.")
                if name in keep and default is None:
                    kept.append(name)
                    return match.group(0)
            if name in env:
                return env[name]
            if default is None:
                raise _Unresolved(f"${{{name}}} is not set where Unsloth Studio runs.")
            return default

        value = _ENV_REFERENCE.sub(fill, value)
        if value.count("${") > len(kept):
            raise _Unresolved("only environment variable references can be imported.")
        return value
    if isinstance(value, list):
        return [_expand(item, env, keep) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item, env, keep) for key, item in value.items()}
    return value


def _expand_spec(spec: dict, env: Mapping[str, str]) -> dict:
    own_env = spec.get("env")
    if not spec.get("command") or not isinstance(own_env, dict):
        return _expand(spec, env)

    def same_as_studio(name: str, value: object) -> bool:
        reference = _ENV_REFERENCE.fullmatch(str(value))
        return name in env and (value == env[name] or bool(reference and reference[1] == name))

    # The server reads these from its own env, as mcp-remote and bash -c do.
    own = frozenset(k for k, v in own_env.items() if not same_as_studio(k, v))
    return {
        **_expand({k: v for k, v in spec.items() if k not in ("args", "env")}, env),
        "args": _expand(spec.get("args", []), env, own),
        "env": {k: _expand(v, env, own - {k, *env}) for k, v in own_env.items()},
    }


@dataclass
class ParsedMcpEntry:
    display_name: str
    url: str
    headers: Optional[dict[str, str]]
    is_stdio: bool
    is_enabled: bool = True
    # The config itself says off; is_enabled is also False while a value is missing.
    turned_off: bool = False
    use_oauth: bool = False
    client_id: Optional[str] = None
    requires_secret: bool = False
    client_secret: Optional[str] = None
    scopes: Optional[list[str]] = None
    oauth_resource: Optional[str] = None
    allowed_tools: Optional[list[str]] = None
    disabled_tools: Optional[list[str]] = None
    missing: Optional[list[str]] = None
    from_env: bool = False
    sign_in_unchecked: bool = False


def _coerce_str_dict(value: dict) -> dict[str, str]:
    return {str(k): str(v).lower() if isinstance(v, bool) else str(v) for k, v in value.items()}


def _take_inputs(spec: dict) -> tuple[dict, list[str]]:
    missing: list[str] = []
    spec = dict(spec)
    for field in ("env", "headers"):
        values = spec.get(field)
        if isinstance(values, dict):
            asked = [
                k for k, v in values.items() if isinstance(v, str) and _INPUT_REFERENCE.search(v)
            ]
            missing.extend(str(key) for key in asked)
            spec[field] = {
                key: _INPUT_REFERENCE.sub("", value).lstrip() if key in asked else value
                for key, value in values.items()
            }
    return spec, missing


def _common_spelling(spec: dict) -> dict:
    spec = dict(spec)
    if not spec.get("url"):
        for alias in ("httpUrl", "serverUrl"):
            if spec.get(alias):
                spec["url"] = spec[alias]
                break
    command = spec.get("command")
    if isinstance(command, list) and command and all(isinstance(part, str) for part in command):
        spec["command"], spec["args"] = command[0], command[1:]
    if spec.get("env") is None and isinstance(spec.get("environment"), dict):
        spec["env"] = spec["environment"]
    if spec.get("type") in ("local", "remote"):
        spec.pop("type")
    if spec.get("enabled") is False and spec.get("disabled") is None:
        spec["disabled"] = True
    return spec


def _has_variable_reference(value: object) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, list):
        return any(_has_variable_reference(item) for item in value)
    if isinstance(value, dict):
        return any(_has_variable_reference(item) for item in value.values())
    return False


def _has_null_value(value: object) -> bool:
    return isinstance(value, dict) and any(item is None for item in value.values())


def _enabled_from_spec(label: str, spec: dict) -> tuple[Optional[bool], Optional[str]]:
    disabled = spec.get("disabled")
    if disabled is None:
        return True, None
    if not isinstance(disabled, bool):
        return None, f"{label}: 'disabled' must be true or false."
    return not disabled, None


def _parse_entry(
    name: str,
    spec: object,
    env: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[ParsedMcpEntry], Optional[str]]:
    label = str(name).strip()
    if not label:
        return None, "Server entry has an empty name."
    if not isinstance(spec, dict):
        return None, f"{label}: entry must be an object."
    spec, missing = _take_inputs(_common_spelling(spec))
    env_names = spec.pop("env_vars", [])
    if not isinstance(env_names, list) or not all(
        isinstance(n, str) and n and n == n.strip() and "\x00" not in n and "=" not in n
        for n in env_names
    ):
        return None, f"{label}: 'env_vars' must be a list of environment variable names."
    if env_names and (env is None or not spec.get("command")):
        return None, f"{label}: 'env_vars' requires a local stdio import."
    if os.name == "nt":
        env_names = [n.upper() for n in env_names]
    inherited = {n: env[n] for n in env_names if n in env} if env is not None else {}
    has_reference = _has_variable_reference(spec)
    from_env = has_reference or bool(inherited)
    if has_reference:
        if env is None:
            return None, f"{label}: VS Code variable references are not supported by import."
        try:
            spec = _expand_spec(spec, env)
        except _Unresolved as exc:
            return None, f"{label}: {exc}"

    is_enabled, error = _enabled_from_spec(label, spec)
    if error:
        return None, error
    filters = {
        "turned_off": not is_enabled,
        "from_env": from_env,
        **({"missing": missing} if missing else {}),
    }
    is_enabled = is_enabled and not missing

    for key in ("enabled_tools", "disabled_tools"):
        names = spec.get(key)
        if names is not None:
            if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
                return None, f"{label}: invalid tool filter."
            filters["allowed_tools" if key == "enabled_tools" else key] = names

    has_command = bool(spec.get("command"))
    has_url = bool(spec.get("url"))
    if has_command and has_url:
        return None, f"{label}: entry has both 'command' and 'url'; use one."
    if not has_command and not has_url:
        return None, f"{label}: entry needs a 'command' (stdio) or 'url' (remote)."

    if has_command:
        command = spec["command"]
        if not isinstance(command, str):
            return None, f"{label}: 'command' must be a string."
        entry_type = spec.get("type")
        if entry_type is not None and entry_type != "stdio":
            return None, f"{label}: stdio entry has unsupported type {entry_type!r}."
        sandbox_enabled = spec.get("sandboxEnabled")
        if sandbox_enabled is not None and not isinstance(sandbox_enabled, bool):
            return None, f"{label}: 'sandboxEnabled' must be true or false."
        if sandbox_enabled:
            return None, f"{label}: sandboxed stdio servers cannot be preserved by import."
        unsupported = [field for field in _UNSUPPORTED_STDIO_FIELDS if spec.get(field) is not None]
        if unsupported:
            return None, f"{label}: import cannot preserve {', '.join(unsupported)}."
        if spec.get("oauth") is not None:
            return None, f"{label}: 'oauth' is only supported for remote servers."
        args = spec["args"] if "args" in spec else []
        if not isinstance(args, list) or not all(isinstance(a, _SCALAR) for a in args):
            return None, f"{label}: 'args' must be a list of strings."
        env = spec.get("env")
        if env is not None and not isinstance(env, dict):
            return None, f"{label}: 'env' must be an object."
        if _has_null_value(env):
            return None, f"{label}: null environment values are not supported by import."
        explicit = _coerce_str_dict(env) if env else {}
        if os.name == "nt" and inherited:
            for key in explicit:
                inherited.pop(key.upper(), None)
        headers = {**inherited, **explicit} or None
        if (folder := spec.get("cwd")) is not None:
            if not isinstance(folder, str) or not os.path.isabs(os.path.expanduser(folder)):
                return None, f"{label}: 'cwd' must be a full folder path."
            headers = {**(headers or {}), STDIO_FOLDER_VARIABLE: folder}
        url = join_stdio_command(stdio_argv(command, args, headers))
        return ParsedMcpEntry(label, url, headers, True, is_enabled = is_enabled, **filters), None

    url = spec["url"]
    if not isinstance(url, str):
        return None, f"{label}: 'url' must be a string."
    url = url.strip()
    entry_type = spec.get("type")
    if entry_type is not None and entry_type not in (*_HTTP_REMOTE_TYPES, "sse"):
        return None, f"{label}: remote entry has unsupported type {entry_type!r}."
    url_infers_sse = url.rstrip("/").endswith("/sse")
    if entry_type in _HTTP_REMOTE_TYPES and url_infers_sse:
        return None, f"{label}: explicit HTTP transport cannot be preserved for this URL."
    oauth_raw = spec.get("oauth")
    if oauth_raw is not None and not isinstance(oauth_raw, dict):
        return None, f"{label}: 'oauth' must be an object."
    auth = spec.get("auth")
    registration = oauth_raw or (auth if isinstance(auth, dict) else {})
    client = next(
        (
            registration.get(k)
            for k in ("clientId", "client_id", "CLIENT_ID")
            if registration.get(k)
        ),
        None,
    )
    if client and not isinstance(client, str):
        return None, f"{label}: invalid OAuth client ID."
    scopes = registration.get("scopes")
    if scopes is not None and (
        not isinstance(scopes, list)
        or not all(isinstance(scope, str) and scope for scope in scopes)
    ):
        return None, f"{label}: invalid OAuth scopes."
    resource = registration.get("oauth_resource")
    if resource is not None and not is_oauth_resource(resource):
        return None, f"{label}: invalid OAuth resource."
    headers_raw = spec.get("headers")
    if headers_raw is not None and not isinstance(headers_raw, dict):
        return None, f"{label}: 'headers' must be an object."
    if _has_null_value(headers_raw):
        return None, f"{label}: null header values are not supported by import."
    headers = _coerce_str_dict(headers_raw) if headers_raw else None
    secret = next(
        (
            registration[k]
            for k in ("clientSecret", "client_secret", "CLIENT_SECRET")
            if registration.get(k)
        ),
        None,
    )
    return ParsedMcpEntry(
        label,
        url,
        headers,
        False,
        is_enabled = is_enabled,
        use_oauth = oauth_raw is not None or bool(client),
        client_id = client,
        scopes = scopes,
        oauth_resource = resource,
        requires_secret = secret is not None,
        client_secret = secret,
        **filters,
    ), None


def is_oauth_resource(resource: object) -> bool:
    if not isinstance(resource, str):
        return False
    try:
        uri = urlsplit(resource)
        return bool(
            uri.scheme
            and (uri.hostname or uri.path)
            and uri.username is None
            and "#" not in resource
            and (uri.scheme not in ("http", "https") or uri.hostname)
            and uri.port != 0
            and not any(ch.isspace() or ord(ch) < 32 for ch in resource)
        )
    except ValueError:
        return False


def _looks_like_a_server(value: object) -> bool:
    return isinstance(value, dict) and any(
        value.get(key) for key in ("command", "url", "httpUrl", "serverUrl")
    )


def _server_map(config: dict) -> tuple[str, object]:
    for key in ("mcpServers", "servers", "context_servers"):
        if key in config:
            return key, config[key]
    nested = config.get("mcp")
    if isinstance(nested, dict):
        for key in ("servers", "mcpServers"):
            if isinstance(nested.get(key), dict):
                return key, nested[key]
        if nested:
            return "mcp", nested
    if config and all(_looks_like_a_server(value) for value in config.values()):
        return "servers", config
    return "mcpServers", None


def parse_mcp_config(
    config: object, env: Optional[Mapping[str, str]] = None
) -> tuple[list[ParsedMcpEntry], list[str]]:
    """Pass env only for callers allowed to read this machine's environment."""
    if not isinstance(config, dict):
        return [], ["Config must be a JSON object."]
    servers_key, servers = _server_map(config)
    if servers is None:
        return [], ["Config has no 'mcpServers' (or 'servers') object."]
    if not isinstance(servers, dict):
        return [], [f"'{servers_key}' must be an object mapping name -> server."]

    entries: list[ParsedMcpEntry] = []
    errors: list[str] = []
    for name, spec in servers.items():
        entry, error = _parse_entry(name, spec, env)
        if error:
            errors.append(error)
        elif entry:
            entries.append(entry)
    return entries, errors
