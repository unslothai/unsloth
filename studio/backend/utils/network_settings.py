# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Saved proxy, applied as the environment variables that requests, httpx, the
Hub libraries, urllib and child processes (uv, pip, git, engine installers) already read"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
import threading
import time
import urllib.request
from contextlib import closing
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional
from urllib.parse import quote, unquote, urlsplit

from loggers import get_logger
from storage import sqlite_gate

logger = get_logger(__name__)

SETTINGS_KEY = "network_settings"
SYSTEM = "system"
CUSTOM = "custom"
DIRECT = "none"
PROXY_MODES = (SYSTEM, CUSTOM, DIRECT)
MASK = "••••"
TEST_TIMEOUT_S = 10.0

_PROXY_ENV = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_NO_PROXY_ENV = ("NO_PROXY", "no_proxy")
# "::1" without brackets: httpx refuses to build a client when NO_PROXY holds "[::1]".
_ALWAYS_BYPASSED = ("localhost", "127.0.0.1", "::1")
_MAX_BYPASS = 200

_CAPTURED_ENV = (*_PROXY_ENV, *_NO_PROXY_ENV)

_PROXY_SECRET = ("network_proxy", "password")

_HOST = re.compile(r"\.?[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*")

_inherited_env: dict[str, str | None] | None = None
_apply_lock = threading.Lock()
_update_lock = threading.Lock()
_refresh_failed = False
_stale_server: Any = None


class NetworkSettingsError(ValueError):
    """Its message is shown to the user, so it never quotes an address, which may hold a password."""


@dataclass(frozen = True)
class NetworkSettings:
    proxy_mode: str = SYSTEM
    proxy_url: str = ""
    proxy_password: str = field(default = "", repr = False)
    proxy_bypass: tuple[str, ...] = ()


def _capture_inherited_env() -> dict[str, str | None]:
    global _inherited_env
    if _inherited_env is None:
        _inherited_env = {name: os.environ.get(name) for name in _CAPTURED_ENV}
    return _inherited_env


def _split(value: str, what: str):
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise NetworkSettingsError(f"{what} must not contain spaces.")
    try:
        parts = urlsplit(value)
        host, _ = parts.hostname, parts.port
    except ValueError:
        raise NetworkSettingsError(f"{what} is not a valid address.") from None
    if not host:
        raise NetworkSettingsError(f"{what} needs a host name.")
    if not host.isascii():
        raise NetworkSettingsError(f"{what} must use the xn-- form of an international host name.")
    if not (_HOST.fullmatch(host) or ":" in host):
        raise NetworkSettingsError(f"{what} has an invalid host name.")
    return parts


def _origin(parts) -> str:
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    return f"{parts.scheme.lower()}://{host}" + (f":{parts.port}" if parts.port else "")


def _with_userinfo(url: str, userinfo: str) -> str:
    scheme, _, rest = url.partition("://")
    return f"{scheme}://{userinfo}@{rest}" if userinfo else url


def _parse_proxy(raw: str, saved: NetworkSettings) -> tuple[str, str]:
    value = raw.strip()
    if not value:
        return "", ""
    if "://" not in value:
        value = "http://" + value
    scheme = value.partition("://")[0].lower()
    # requests needs PySocks, which Studio does not install, and urllib, which downloads the engines,
    # speaks no SOCKS at all: accepting one would send only part of the traffic through it.
    if scheme.startswith("socks"):
        raise NetworkSettingsError(
            "SOCKS proxies are not supported. Enter the address of an HTTP proxy."
        )
    # urllib would send the CONNECT request, password included, to an https:// proxy unencrypted.
    if scheme == "https":
        raise NetworkSettingsError(
            "Proxy addresses that start with https:// are not supported. Use the proxy's http:// "
            "address. Secure websites still work through it."
        )
    if scheme != "http":
        raise NetworkSettingsError("The proxy address must start with http://.")
    parts = _split(value, "The proxy address")
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        raise NetworkSettingsError(
            "The proxy address must end after the port. In a password, write / as %2F, ? as %3F "
            "and # as %23."
        )
    if not parts.port:
        # Without one curl picks 1080 and everything else 80.
        raise NetworkSettingsError(
            "The proxy address needs a port, for example http://proxy.example.com:8080."
        )
    user, password = unquote(parts.username or ""), unquote(parts.password or "")
    if password and not user:
        raise NetworkSettingsError("The proxy address has a password but no user name.")
    url = _with_userinfo(_origin(parts), quote(user, safe = ""))
    if password == MASK:
        old = urlsplit(saved.proxy_url)
        if not saved.proxy_password:
            raise NetworkSettingsError("Enter the proxy password.")
        if (old.hostname, old.username) != (parts.hostname, urlsplit(url).username):
            raise NetworkSettingsError(
                "Enter the proxy password again: the host or the user name changed."
            )
        password = saved.proxy_password
    return url, password


def _parse_bypass(entries: list[str]) -> tuple[str, ...]:
    hosts: dict[str, None] = {}
    for entry in entries:
        host = entry.strip().lower()
        if not host:
            continue
        if host == "*":
            raise NetworkSettingsError(
                "To use no proxy for any address, turn the proxy off instead of adding *."
            )
        host = host.removeprefix("*") if host.startswith("*.") else host
        if not _is_bypass_host(host.strip("[]")):
            raise NetworkSettingsError(
                "Enter each address that skips the proxy as a host name or an IP address. Ranges "
                "such as 10.0.0.0/8 are not supported."
            )
        hosts[host.strip("[]")] = None
    if len(hosts) > _MAX_BYPASS:
        raise NetworkSettingsError(f"Enter at most {_MAX_BYPASS} addresses that skip the proxy.")
    return tuple(hosts)


def _is_bypass_host(host: str) -> bool:
    # No CIDR ranges: requests honours them, httpx and urllib would still use the proxy.
    try:
        ipaddress.IPv6Address(host)
        return True
    except ValueError:
        pass
    name, colon, port = host.partition(":")
    if colon and not (port.isascii() and port.isdigit() and 0 < int(port) < 65536):
        return False
    return len(name) <= 253 and _HOST.fullmatch(name) is not None


def _read_stored() -> dict:
    from utils.account_context import OWNER, run_as

    if "storage.studio_db" in sys.modules:
        from storage.studio_db import get_app_settings
        return run_as(OWNER, get_app_settings, [SETTINGS_KEY]).get(SETTINGS_KEY) or {}
    # The startup read must not create or migrate studio.db, as in hub_settings.
    from utils.paths.storage_roots import studio_db_path

    path = run_as(OWNER, studio_db_path)
    if not path.exists():
        return {}
    with closing(sqlite_gate.connect(f"{path.resolve().as_uri()}?mode=ro", uri = True)) as conn:
        row = conn.execute(
            "SELECT value_json FROM app_settings WHERE key = ?", (SETTINGS_KEY,)
        ).fetchone()
    return (json.loads(row[0]) or {}) if row else {}


def _seal(secret: tuple[str, str], value: str) -> str:
    from storage.credential_secrets import seal
    return seal(*secret, value) if value else ""


def _unseal(secret: tuple[str, str], value: Any) -> str:
    from storage.credential_secrets import is_sealed, unseal
    return (unseal(*secret, value) or "") if is_sealed(value) else ""


def _load() -> NetworkSettings:
    stored = _read_stored()
    url = value if isinstance(value := stored.get("proxy_url"), str) else ""
    mode = stored.get("proxy_mode")
    if mode not in PROXY_MODES or (mode == CUSTOM and not url):
        mode = SYSTEM
    password = stored.get("proxy_password")
    return NetworkSettings(
        proxy_mode = mode,
        proxy_url = url,
        proxy_password = _unseal(_PROXY_SECRET, password) if password else "",
        proxy_bypass = tuple(h for h in stored.get("proxy_bypass") or () if isinstance(h, str)),
    )


def get_network_settings() -> NetworkSettings:
    try:
        return _load()
    except Exception as exc:  # noqa: BLE001 - an unreadable db keeps the environment's values
        logger.warning("Saved network settings could not be read (%s)", exc)
        return NetworkSettings()


def _save(settings: NetworkSettings) -> None:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    stored = {
        "proxy_mode": settings.proxy_mode,
        "proxy_url": settings.proxy_url,
        "proxy_password": _seal(_PROXY_SECRET, settings.proxy_password),
        "proxy_bypass": list(settings.proxy_bypass),
    }
    run_as(OWNER, upsert_app_settings, {SETTINGS_KEY: stored}, read_back = False)


def _proxy_env(settings: NetworkSettings) -> dict[str, str | None]:
    inherited = _capture_inherited_env()
    if settings.proxy_mode == CUSTOM:
        url = _proxy_with_password(settings, quote(settings.proxy_password, safe = ""))
        bypass = ",".join(dict.fromkeys((*_ALWAYS_BYPASSED, *settings.proxy_bypass)))
        return dict.fromkeys(_PROXY_ENV, url) | dict.fromkeys(_NO_PROXY_ENV, bypass)
    if settings.proxy_mode == DIRECT:
        # Any proxy variable, this one included, stops urllib, requests and httpx from reading the
        # system proxies on macOS and Windows; reqwest (hf_xet, uv) checks "*" before either.
        return dict.fromkeys(_PROXY_ENV) | dict.fromkeys(_NO_PROXY_ENV, "*")
    return {name: inherited[name] for name in (*_PROXY_ENV, *_NO_PROXY_ENV)}


def _write_env(env: Mapping[str, str | None]) -> bool:
    changed = {name: value for name, value in env.items() if os.environ.get(name) != value}
    for name, value in changed.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    return bool(changed)


def apply_network_settings(settings: Optional[NetworkSettings] = None) -> None:
    with _apply_lock:
        _capture_inherited_env()
        settings = settings or get_network_settings()
        if _write_env(_proxy_env(settings)):
            _refresh_clients()


def _refresh_clients() -> None:
    global _refresh_failed
    for refresh in (
        _keep_modelscope_direct,
        lambda: urllib.request.install_opener(None),
        _drop_hub_client,
        _drop_relay_clients,
        _rebuild_provider_clients,
        _close_mcp_sessions,
        _forget_reachability,
        _note_running_lemonade,
    ):
        try:
            refresh()
        except Exception:  # noqa: BLE001 - the saved settings still apply after a restart
            logger.exception("A network client kept the previous proxy settings")
            _refresh_failed = True


def _keep_modelscope_direct() -> None:
    hub_settings = sys.modules.get("utils.hub_settings")
    if hub_settings is not None and hub_settings.active_source() == hub_settings.MODELSCOPE:
        hub_settings._bypass_proxy_for(os.environ.get("HF_ENDPOINT", ""))


def _drop_hub_client() -> None:
    # Dropped, never closed: closing aborts live downloads.
    http = sys.modules.get("huggingface_hub.utils._http")
    lock = getattr(http, "_CLIENT_LOCK", None)
    if lock is not None and hasattr(http, "_GLOBAL_CLIENT"):
        with lock:
            http._GLOBAL_CLIENT = None


def _drop_relay_clients() -> None:
    for name in ("hub.endpoint_proxy", "hub.modelscope.upstream"):
        module = sys.modules.get(name)
        if module is not None:
            with module._clients_lock:
                module._clients.clear()


def _rebuild_provider_clients() -> None:
    provider = sys.modules.get("core.inference.external_provider")
    if provider is not None:
        provider.rebuild_shared_http_client()
    connection = sys.modules.get("core.rag.embed_connection")
    backend = getattr(sys.modules.get("core.rag.embeddings"), "_backend", None)
    if connection is not None and isinstance(backend, connection.ConnectionEmbeddingBackend):
        backend._http = connection._remote_http_client()


def _close_mcp_sessions() -> None:
    mcp_client = sys.modules.get("core.inference.mcp_client")
    if mcp_client is not None:
        mcp_client.close_remote_mcp_sessions()


def _forget_reachability() -> None:
    utils_module = sys.modules.get("utils.utils")
    if utils_module is not None:
        utils_module.reset_hf_reachability_cache()


def _note_running_lemonade() -> None:
    global _stale_server
    npu = sys.modules.get("core.inference.npu_backend")
    server = getattr(getattr(npu, "_backend", None), "_server", None)
    if server is not None and server.is_alive():
        _stale_server = server


def restart_required() -> bool:
    return _refresh_failed or (_stale_server is not None and _stale_server.is_alive())


def _proxy_with_password(settings: NetworkSettings, password: str) -> str:
    if not settings.proxy_password:
        return settings.proxy_url
    head, _, host = settings.proxy_url.rpartition("@")
    return f"{head}:{password}@{host}"


def describe_network_settings(settings: Optional[NetworkSettings] = None) -> dict[str, Any]:
    settings = settings or get_network_settings()
    inherited = _capture_inherited_env()
    return {
        "proxy_mode": settings.proxy_mode,
        "proxy_url": _proxy_with_password(settings, MASK),
        "proxy_bypass": list(settings.proxy_bypass),
        "inherited_proxy": any((inherited[name] or "").strip() for name in _PROXY_ENV),
        "restart_required": restart_required(),
    }


def update_network_settings(changes: Mapping[str, Any]) -> dict[str, Any]:
    with _update_lock:
        # Unlike get_network_settings, a failed read raises: saving over it would lose the rest.
        settings = _changed(_load(), dict(changes))
        _save(settings)
        apply_network_settings(settings)
        return describe_network_settings(settings)


def _changed(settings: NetworkSettings, changes: dict[str, Any]) -> NetworkSettings:
    if (mode := changes.get("proxy_mode")) is not None:
        if mode not in PROXY_MODES:
            raise NetworkSettingsError("The proxy mode must be system, custom or none.")
        settings = replace(settings, proxy_mode = mode)
    if (value := changes.get("proxy_url")) is not None:
        url, password = _parse_proxy(value, settings)
        settings = replace(settings, proxy_url = url, proxy_password = password)
    if (value := changes.get("proxy_bypass")) is not None:
        settings = replace(settings, proxy_bypass = _parse_bypass(value))
    if settings.proxy_mode == CUSTOM and not settings.proxy_url:
        raise NetworkSettingsError("Enter the address of the proxy.")
    return settings


def _test_error(exc: Exception, host: str, proxy: Optional[str]) -> str:
    import httpx

    text = str(exc)
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        through = " through the proxy" if proxy else ""
        return f"{host} did not answer{through} within {TEST_TIMEOUT_S:.0f} seconds."
    if "CERTIFICATE_VERIFY_FAILED" in text or "certificate verify failed" in text:
        return "The security certificate is not trusted on this computer."
    if isinstance(exc, httpx.ProxyError):
        if text.startswith("407"):
            return "The proxy did not accept the user name and password."
        return f"The proxy refused to connect to {host}."
    if isinstance(exc, httpx.ConnectError) and proxy:
        parts = urlsplit(proxy if "://" in proxy else "http://" + proxy)
        return f"Could not connect to the proxy at {parts.hostname}."
    return f"Could not reach {host}."


def test_connection() -> dict[str, Any]:
    import httpx

    from utils.hub_settings import hugging_face_endpoint
    from utils.utils import call_with_deadline, hf_proxy_for_endpoint

    url = hugging_face_endpoint()
    host = urlsplit(url).hostname or url
    proxy = hf_proxy_for_endpoint(url)
    error = milliseconds = None

    def request() -> int:
        with httpx.Client(proxy = proxy, timeout = TEST_TIMEOUT_S) as client:
            with client.stream("GET", url) as response:
                return response.status_code

    started = time.monotonic()
    try:
        status = call_with_deadline(request, TEST_TIMEOUT_S, name = "network-test")
        milliseconds = round((time.monotonic() - started) * 1000)
        if status == 407:
            error = "The proxy did not accept the user name and password."
        elif status >= 400:
            error = f"{host} answered with error {status}."
    except Exception as exc:  # noqa: BLE001 - every failure is the answer to the question asked
        logger.info("Network test failed (%s)", type(exc).__name__)
        error = _test_error(exc, host, proxy)
    return {
        "ok": error is None,
        "via": "proxy" if proxy else "direct",
        "milliseconds": milliseconds,
        "error": error,
    }
