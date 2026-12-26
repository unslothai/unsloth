# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ipaddress
import os
import socket

# Exact loopback aliases; other 127.x are deliberately unsupported launch hosts.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# If run_server is reused in one process, only take back a value we set ourselves.
_auto_enabled = False
_loopback_bind = False
_local_bind = False
_remote_connector_active = False
_lan_connector_active = False


# Same rule as is_external_host in unsloth_cli/_tool_policy.py, which the backend's venv may not have.
def is_external_host(host: str) -> bool:
    return host.lower() not in _LOOPBACK_HOSTS


def _normalized_ip(address: str):
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return None
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    return parsed


def _literal_ip_address(host: str):
    if not isinstance(host, str) or not host:
        return None
    literal = _normalized_ip(host)
    if literal is not None:
        return literal
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _resolved_host_ip_addresses(host: str):
    if not isinstance(host, str) or not host:
        return ()
    try:
        addresses = socket.getaddrinfo(host, 0, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError:
        return ()
    resolved = []
    for _family, _kind, _protocol, _name, sockaddr in addresses:
        try:
            parsed = ipaddress.ip_address(sockaddr[0])
        except (IndexError, ValueError):
            continue
        if parsed not in resolved:
            resolved.append(parsed)
    return tuple(resolved)


def _resolved_ip_addresses(host: str):
    literal = _literal_ip_address(host)
    if literal is not None:
        return (literal,)
    resolved = []
    for parsed in _resolved_host_ip_addresses(host):
        if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
            parsed = parsed.ipv4_mapped
        if parsed not in resolved:
            resolved.append(parsed)
    return tuple(resolved)


def wildcard_ip_versions(host: str) -> tuple[int, ...]:
    versions = {
        address.version for address in _resolved_ip_addresses(host) if address.is_unspecified
    }
    return tuple(version for version in (4, 6) if version in versions)


def resolved_bind_address_count(host: str) -> int:
    if _literal_ip_address(host) is not None:
        return 1
    if not isinstance(host, str) or not host:
        return 0
    try:
        addresses = socket.getaddrinfo(host, 0, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError:
        return 0
    endpoints = {
        (family, tuple(sockaddr))
        for family, _kind, _protocol, _name, sockaddr in addresses
        if sockaddr
    }
    return len(endpoints)


def is_wildcard_host(host: str) -> bool:
    return bool(wildcard_ip_versions(host))


def normalize_wildcard_bind_host(host: str) -> str:
    if isinstance(host, str):
        try:
            parsed_literal = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if (
                isinstance(parsed_literal, ipaddress.IPv6Address)
                and parsed_literal.ipv4_mapped is not None
            ):
                return str(parsed_literal.ipv4_mapped)
    literal = _literal_ip_address(host)
    if literal is not None:
        if not literal.is_unspecified:
            return host
        return "::" if literal.version == 6 else "0.0.0.0"

    raw_addresses = _resolved_host_ip_addresses(host)
    addresses = []
    has_mapped_address = False
    for address in raw_addresses:
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
            address = address.ipv4_mapped
            has_mapped_address = True
        if address not in addresses:
            addresses.append(address)
    if has_mapped_address:
        if len(addresses) == 1:
            return str(addresses[0])
        raise ValueError(
            f"--host {host!r} resolves to ambiguous IPv4-mapped addresses; "
            "use an explicit bind address."
        )
    wildcard_versions = {address.version for address in addresses if address.is_unspecified}
    if not wildcard_versions:
        return host
    specific_versions = {address.version for address in addresses if not address.is_unspecified}
    if len(wildcard_versions) == 2 and not specific_versions:
        return host
    if specific_versions - wildcard_versions or (len(wildcard_versions) == 2 and specific_versions):
        raise ValueError(
            f"--host {host!r} mixes wildcard and specific address families; "
            "use an explicit bind address."
        )
    return "::" if 6 in wildcard_versions else "0.0.0.0"


def wildcard_loopback_host(host: str) -> "str | None":
    versions = wildcard_ip_versions(host)
    if 4 in versions:
        return "127.0.0.1"
    return "::1" if 6 in versions else None


def _bracket_ipv6(host: str) -> str:
    if ":" not in host or (host.startswith("[") and host.endswith("]")):
        return host
    return f"[{host}]"


def published_url_host(host: str) -> str:
    return _bracket_ipv6(host.replace("%", "%25"))


def dial_host(host: str) -> str:
    """The IPv6 zone id stays literal: httpx hands RFC 6874 escaping to the resolver unchanged."""
    return _bracket_ipv6(host)


# A non-wildcard --host binds one interface, so a 127.0.0.1 self-call cannot connect.
LOOPBACK_FALLBACK_HOST = "127.0.0.1"


def is_loopback_host(host: str) -> bool:
    literal = _normalized_ip(host.split("%", 1)[0])
    return literal.is_loopback if literal is not None else host.lower() == "localhost"


def scope_request_host(server) -> "str | None":
    if not isinstance(server, (tuple, list)) or len(server) < 2:
        return None
    host = server[0]
    if not isinstance(host, str) or not host:
        return None
    return wildcard_loopback_host(host) or host


def prefer_loopback(current: "str | None", candidate: str) -> str:
    """A wildcard bind reports each request's interface, which can change; loopback stays valid."""
    if current is not None and is_loopback_host(current):
        return current
    return candidate


def self_request_host(app_state, server = None) -> str:
    """server_request_host is authoritative: run_server publishes it from the live listener sockets."""
    published = getattr(app_state, "server_request_host", None)
    if isinstance(published, str) and published:
        return published
    return scope_request_host(server) or LOOPBACK_FALLBACK_HOST


_TAURI_CORS_ORIGINS = (
    "tauri://localhost",
    "http://tauri.localhost",
    "http://localhost",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)

_LOOPBACK_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?$"


def _is_desktop_cors_lockdown(api_only: bool, secure: bool) -> bool:
    return api_only and not secure


def cors_origins_for_mode(*, api_only: bool, secure: bool) -> list[str]:
    """Without desktop lockdown this is ["*"], never narrowed: the webview would lose access when a tunnel drops."""
    if not _is_desktop_cors_lockdown(api_only, secure):
        return ["*"]
    custom = [
        origin.strip()
        for origin in os.environ.get("UNSLOTH_CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]
    return list(dict.fromkeys(list(_TAURI_CORS_ORIGINS) + custom))


def cors_origin_regex_for_mode(*, api_only: bool, secure: bool) -> str | None:
    """Never an operator regex: Origin is matched pre-auth, so a nested quantifier is a ReDoS."""
    if not _is_desktop_cors_lockdown(api_only, secure):
        return None
    if os.environ.get("UNSLOTH_CORS_ALLOW_LOOPBACK") == "1":
        return _LOOPBACK_ORIGIN_REGEX
    return None


def apply_stdio_mcp_loopback_default(host: str, *, is_colab: bool = False) -> None:
    """Colab is excluded: its loopback is a hosted VM reachable through Colab's proxy."""
    global _auto_enabled, _local_bind, _loopback_bind
    _loopback_bind = not is_external_host(host)
    _local_bind = _loopback_bind and not is_colab
    current = os.environ.get("UNSLOTH_STUDIO_ALLOW_STDIO_MCP")
    # If our auto-default was changed, relinquish it: =0 stays disabled, cleared uses the host default.
    if _auto_enabled and current != "1":
        _auto_enabled = False
    if current is not None and not _auto_enabled:
        return
    if is_colab or is_external_host(host):
        if _auto_enabled:
            os.environ.pop("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", None)
            _auto_enabled = False
    else:
        os.environ["UNSLOTH_STUDIO_ALLOW_STDIO_MCP"] = "1"
        _auto_enabled = True


def serves_this_machine_only() -> bool:
    return _local_bind and not remote_connector_active()


def loopback_default_active() -> bool:
    return _auto_enabled


def loopback_bind_active() -> bool:
    return _loopback_bind


def set_remote_connector_active(active: bool) -> None:
    global _remote_connector_active
    _remote_connector_active = bool(active)


def set_lan_connector_active(active: bool) -> None:
    global _lan_connector_active
    _lan_connector_active = bool(active)


def tunnel_connector_active() -> bool:
    return _remote_connector_active


def lan_connector_active() -> bool:
    return _lan_connector_active


def remote_connector_active() -> bool:
    return _remote_connector_active or _lan_connector_active


def _reset_loopback_default_state() -> None:
    global \
        _auto_enabled, \
        _local_bind, \
        _loopback_bind, \
        _remote_connector_active, \
        _lan_connector_active
    _auto_enabled = False
    _local_bind = False
    _loopback_bind = False
    _remote_connector_active = False
    _lan_connector_active = False
