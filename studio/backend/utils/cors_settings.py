# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Web origins the owner admits from Settings, on top of the desktop CORS lockdown in host_policy."""

from __future__ import annotations

import ipaddress
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit

import idna

from utils.account_context import OWNER, is_owner_context, run_as

CORS_ORIGINS_KEY = "cors_allowed_origins"
CORS_LOOPBACK_KEY = "cors_allow_loopback"

MAX_ALLOWED_ORIGINS = 50
MAX_BLOCKED_ORIGINS = 8
# A page that keeps retrying is one incident; a refusal after this long a pause starts a new one.
INCIDENT_GAP_SECONDS = 5 * 60

_DEFAULT_PORTS = {"http": 80, "https": 443}
_LOOPBACK_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?$")

_lock = threading.Lock()
_blocked_lock = threading.Lock()
# Held across the database write and the cache update, so two saves cannot publish out of order.
_write_lock = threading.Lock()
_saved: Optional[tuple[tuple[str, ...], bool]] = None
_READ_RETRY_SECONDS = 5.0
_retry_read_at = 0.0
_blocked: "OrderedDict[str, tuple[float, float]]" = (
    OrderedDict()
)  # origin -> (incident start, last refusal)


def normalize_origin(value: Any) -> Optional[str]:
    """``scheme://host[:port]`` with the default port dropped, or None. A path, query or credentials are refused, not trimmed."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > 255 or any(ch.isspace() or ord(ch) < 32 for ch in text):
        return None
    try:
        parts = urlsplit(text)
        port = parts.port
        host = parts.hostname
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if (
        scheme not in _DEFAULT_PORTS
        or not host
        or "*" in host
        or parts.username is not None
        or parts.password is not None
    ):
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    if port == 0:
        return None
    if ":" in host:
        try:
            host = f"[{ipaddress.IPv6Address(host).compressed}]" if "%" not in host else None
        except ValueError:
            return None
        if host is None:
            return None
    elif not host.isascii():
        try:
            # UTS #46 without the transitional mapping, which is what browsers serialize ("ß" stays "xn--fa-hia").
            host = idna.encode(host, uts46 = True, transitional = False).decode("ascii")
        except (idna.IDNAError, UnicodeError):
            return None
    origin = f"{scheme}://{host.lower()}"
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        origin += f":{port}"
    return origin


def env_origins() -> list[str]:
    """Origins from UNSLOTH_CORS_ORIGINS; host_policy admits them, Settings only shows them."""
    found: list[str] = []
    for entry in os.environ.get("UNSLOTH_CORS_ORIGINS", "").split(","):
        origin = entry.strip()
        # The startup middleware compares configured origins to the browser header verbatim.
        if normalize_origin(origin) == origin and origin not in found:
            found.append(origin)
    return found


def env_allow_loopback() -> bool:
    return os.environ.get("UNSLOTH_CORS_ALLOW_LOOPBACK") == "1"


class CorsSettingsUnavailable(RuntimeError):
    pass


def _read_saved() -> Optional[tuple[tuple[str, ...], bool]]:
    try:
        from storage.studio_db import get_app_settings
        keys = [CORS_ORIGINS_KEY, CORS_LOOPBACK_KEY]
        # Installation-wide and cached, so a managed account's own database must never be what it reads.
        stored = (
            get_app_settings(keys) if is_owner_context() else run_as(OWNER, get_app_settings, keys)
        )
    except Exception:
        return None
    raw = stored.get(CORS_ORIGINS_KEY)
    cleaned = (normalize_origin(item) for item in raw) if isinstance(raw, list) else ()
    return tuple(dict.fromkeys(origin for origin in cleaned if origin is not None)), (
        stored.get(CORS_LOOPBACK_KEY) is True
    )


def needs_policy_read() -> bool:
    return _saved is None and time.monotonic() >= _retry_read_at


def saved_settings(*, for_update: bool = False) -> tuple[tuple[str, ...], bool]:
    global _saved, _retry_read_at
    with _lock:
        if _saved is None:
            # A busy SQLite read can block for seconds. Only an explicit edit retries immediately.
            if not for_update and time.monotonic() < _retry_read_at:
                return (), False
            _saved = _read_saved()
            if _saved is None:
                _retry_read_at = time.monotonic() + _READ_RETRY_SECONDS
                if for_update:
                    raise CorsSettingsUnavailable("Could not read saved web origins. Try again.")
                return (), False
        return _saved


def update_settings(
    *,
    add: Sequence[str] = (),
    remove: Sequence[str] = (),
    allow_loopback: Optional[bool] = None,
) -> tuple[tuple[str, ...], bool]:
    """Apply a change to the current list under one lock, so concurrent changes cannot overwrite each other."""
    global _saved
    added: list[str] = []
    for entry in add:
        origin = normalize_origin(entry)
        if origin is None:
            raise ValueError(
                f"{str(entry)[:80]!r} is not a web origin. Use the scheme, host and port, like http://localhost:3000."
            )
        added.append(origin)
    removed = {origin for origin in map(normalize_origin, remove) if origin is not None}
    from storage.studio_db import upsert_app_settings

    with _write_lock:
        current, loopback = saved_settings(for_update = True)
        origins = list(dict.fromkeys([*(o for o in current if o not in removed), *added]))
        if len(origins) > MAX_ALLOWED_ORIGINS:
            raise ValueError(f"At most {MAX_ALLOWED_ORIGINS} origins can be allowed.")
        loopback = loopback if allow_loopback is None else allow_loopback
        values = {CORS_ORIGINS_KEY: origins, CORS_LOOPBACK_KEY: loopback}
        try:
            run_as(OWNER, upsert_app_settings, values, read_back = False)
        except Exception:
            # SQLite may have committed. The next decision must reload its policy.
            with _lock:
                _saved = None
            raise
        with _lock:
            _saved = (tuple(origins), loopback)
        with _blocked_lock:
            for origin in origins:
                _blocked.pop(origin, None)
        return _saved


def origin_allowed(origin: str) -> bool:
    canonical = normalize_origin(origin)
    if canonical is None:
        return False
    snapshot = _saved
    if snapshot is None:
        return False
    origins, allow_loopback = snapshot
    if canonical in origins:
        return True
    return allow_loopback and _LOOPBACK_ORIGIN.match(canonical) is not None


def note_blocked(origin: str, *, request_host: Optional[str] = None) -> None:
    """Remember recently refused origins (memory only), except the page Studio itself served (``request_host``)."""
    canonical = normalize_origin(origin)
    if canonical is None:
        return
    if (
        request_host
        and normalize_origin(f"{canonical.split(':', 1)[0]}://{request_host}") == canonical
    ):
        return
    with _blocked_lock:
        now = time.time()
        previous = _blocked.pop(canonical, None)
        since = previous[0] if previous and now - previous[1] <= INCIDENT_GAP_SECONDS else now
        _blocked[canonical] = (since, now)
        while len(_blocked) > MAX_BLOCKED_ORIGINS:
            _blocked.popitem(last = False)


def blocked_origins() -> list[dict[str, Any]]:
    """Newest first, minus anything admitted since."""
    saved, allow_loopback = saved_settings()
    env = set(env_origins())
    with _blocked_lock:
        items = list(_blocked.items())
    return [
        {"origin": origin, "since": since, "last_seen": last}
        for origin, (since, last) in reversed(items)
        if origin not in saved
        and origin not in env
        and not (allow_loopback and _LOOPBACK_ORIGIN.match(origin))
    ]


def _reset_for_tests() -> None:
    global _saved, _retry_read_at
    with _lock:
        _saved = None
        _retry_read_at = 0.0
    with _blocked_lock:
        _blocked.clear()
