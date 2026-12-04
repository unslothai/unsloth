# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Web origins the owner admits from Settings, on top of the desktop CORS lockdown in host_policy.

The desktop backend only answers its own webview. A web app on another origin (Open WebUI, a local dev
server) is refused by the browser, so Settings lists what was refused and lets the owner admit it.
"""

from __future__ import annotations

import ipaddress
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional
from urllib.parse import urlsplit

CORS_ORIGINS_KEY = "cors_allowed_origins"
CORS_LOOPBACK_KEY = "cors_allow_loopback"

MAX_ALLOWED_ORIGINS = 50
MAX_BLOCKED_ORIGINS = 8

_DEFAULT_PORTS = {"http": 80, "https": 443}
_LOOPBACK_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:[0-9]{1,5})?$")

_lock = threading.Lock()
_saved: Optional[tuple[tuple[str, ...], bool]] = None
_saved_set: frozenset[str] = frozenset()
_blocked: "OrderedDict[str, float]" = OrderedDict()


def normalize_origin(value: Any) -> Optional[str]:
    """``scheme://host[:port]`` with the default port dropped, or None for anything that is not one.

    A wildcard, ``null`` and any value with a path, query or credentials are refused rather than trimmed,
    so a pasted page URL is reported instead of silently admitting a different origin.
    """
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
            ipaddress.IPv6Address(host)
        except ValueError:
            return None
        host = f"[{host}]"
    origin = f"{scheme}://{host.lower()}"
    if port is not None and port != _DEFAULT_PORTS[scheme]:
        origin += f":{port}"
    return origin


def env_origins() -> list[str]:
    """Origins from UNSLOTH_CORS_ORIGINS; host_policy admits them at startup, Settings only shows them."""
    found: list[str] = []
    for entry in os.environ.get("UNSLOTH_CORS_ORIGINS", "").split(","):
        origin = normalize_origin(entry)
        if origin is not None and origin not in found:
            found.append(origin)
    return found


def env_allow_loopback() -> bool:
    return os.environ.get("UNSLOTH_CORS_ALLOW_LOOPBACK") == "1"


def _read_saved() -> tuple[tuple[str, ...], bool]:
    """Anything unreadable counts as nothing admitted: this widens who may call the API."""
    try:
        from storage.studio_db import get_app_settings
        stored = get_app_settings([CORS_ORIGINS_KEY, CORS_LOOPBACK_KEY])
    except Exception:
        return (), False
    raw = stored.get(CORS_ORIGINS_KEY)
    cleaned = (normalize_origin(item) for item in raw) if isinstance(raw, list) else ()
    return tuple(dict.fromkeys(origin for origin in cleaned if origin is not None)), (
        stored.get(CORS_LOOPBACK_KEY) is True
    )


def saved_settings() -> tuple[tuple[str, ...], bool]:
    """Admitted origins in the order the owner added them, and the any-localhost-port switch."""
    global _saved, _saved_set
    with _lock:
        if _saved is None:
            _saved = _read_saved()
            _saved_set = frozenset(_saved[0])
        return _saved


def save_settings(origins: list[str], allow_loopback: bool) -> tuple[tuple[str, ...], bool]:
    """Replace the admitted origins. Raises ValueError naming the first entry that is not an origin."""
    global _saved, _saved_set
    cleaned: list[str] = []
    for entry in origins:
        origin = normalize_origin(entry)
        if origin is None:
            raise ValueError(
                f"{str(entry)[:80]!r} is not a web origin. Use the scheme, host and port, like http://localhost:3000."
            )
        if origin not in cleaned:
            cleaned.append(origin)
    if len(cleaned) > MAX_ALLOWED_ORIGINS:
        raise ValueError(f"At most {MAX_ALLOWED_ORIGINS} origins can be allowed.")
    from storage.studio_db import upsert_app_settings

    upsert_app_settings({CORS_ORIGINS_KEY: cleaned, CORS_LOOPBACK_KEY: bool(allow_loopback)})
    with _lock:
        _saved = (tuple(cleaned), bool(allow_loopback))
        _saved_set = frozenset(cleaned)
        for origin in cleaned:
            _blocked.pop(origin, None)
        return _saved


def origin_allowed(origin: str) -> bool:
    """Whether Settings admits this Origin header value."""
    canonical = normalize_origin(origin)
    if canonical is None:
        return False
    _, allow_loopback = saved_settings()
    if canonical in _saved_set:
        return True
    return allow_loopback and _LOOPBACK_ORIGIN.match(canonical) is not None


def note_blocked(origin: str, *, own_port: Optional[int] = None) -> None:
    """Remember the latest refused origins, memory only, so Settings can offer to admit one.

    Studio's own page sends its Origin on same-origin writes; that is not a refusal, so ``own_port`` skips it.
    """
    canonical = normalize_origin(origin)
    if canonical is None:
        return
    if own_port is not None and _LOOPBACK_ORIGIN.match(canonical):
        port = urlsplit(canonical).port or _DEFAULT_PORTS[canonical.split(":", 1)[0]]
        if port == own_port:
            return
    with _lock:
        _blocked.pop(canonical, None)
        _blocked[canonical] = time.time()
        while len(_blocked) > MAX_BLOCKED_ORIGINS:
            _blocked.popitem(last = False)


def blocked_origins() -> list[dict[str, Any]]:
    """Newest first, minus anything admitted since."""
    saved, allow_loopback = saved_settings()
    env = set(env_origins())
    with _lock:
        items = list(_blocked.items())
    return [
        {"origin": origin, "last_seen": stamp}
        for origin, stamp in reversed(items)
        if origin not in saved
        and origin not in env
        and not (allow_loopback and _LOOPBACK_ORIGIN.match(origin))
    ]


def _reset_for_tests() -> None:
    global _saved, _saved_set
    with _lock:
        _saved = None
        _saved_set = frozenset()
        _blocked.clear()
