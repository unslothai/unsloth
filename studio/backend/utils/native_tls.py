# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import os
import ssl
import sys
from pathlib import Path

_NATIVE_TLS_ENV = "UNSLOTH_STUDIO_NATIVE_TLS"
_DESKTOP_OWNER_KIND_ENV = "UNSLOTH_STUDIO_DESKTOP_OWNER_KIND"
_DEFAULT_ON_PLATFORMS = ("darwin", "win32")
_TRUTHY = ("1", "true", "yes")
_FALSEY = ("0", "false", "no")

_VENDOR_DIR = str(Path(__file__).resolve().parent.parent / "vendor")

_logger = logging.getLogger(__name__)
_activated = False


def native_tls_enabled() -> bool:
    flag = os.environ.get(_NATIVE_TLS_ENV, "").strip().lower()
    if flag in _TRUTHY:
        return True
    if flag in _FALSEY:
        return False
    if sys.platform in _DEFAULT_ON_PLATFORMS:
        return True
    if sys.platform.startswith("linux"):
        return _desktop_owned_process()
    return False


def _desktop_owned_process() -> bool:
    return os.environ.get(_DESKTOP_OWNER_KIND_ENV, "") == "tauri"


def _uv_system_certs_wanted() -> bool:
    if os.environ.get(_NATIVE_TLS_ENV, "").strip().lower() in _TRUTHY:
        return True
    return sys.platform in _DEFAULT_ON_PLATFORMS


# Children running this gate must supply os, sys and _TRUSTSTORE_VENDOR.
_INLINE_GATE = """\
_flag = os.environ.get({env!r}, '').strip().lower()
_owned = os.environ.get({owner_env!r}, '') == 'tauri'
if _flag in {truthy!r} or (
    _flag not in {falsey!r}
    and (sys.platform in {platforms!r} or (sys.platform.startswith('linux') and _owned))
):
    try:
        if _TRUSTSTORE_VENDOR not in sys.path:
            sys.path.append(_TRUSTSTORE_VENDOR)
        import truststore
        if 'urllib3' in sys.modules or 'requests' in sys.modules:
            truststore.inject_into_ssl()
        else:
            import ssl
            ssl.SSLContext = truststore.SSLContext
    except Exception:
        pass
del _flag, _owned
"""


def vendor_dir() -> str:
    return _VENDOR_DIR


def inline_gate_source() -> str:
    return _INLINE_GATE.format(
        env = _NATIVE_TLS_ENV,
        owner_env = _DESKTOP_OWNER_KIND_ENV,
        truthy = _TRUTHY,
        falsey = _FALSEY,
        platforms = _DEFAULT_ON_PLATFORMS,
    )


def activate_native_tls() -> bool:
    global _activated
    if _activated:
        return True
    if not native_tls_enabled():
        return False
    # main.py pops the desktop marker; set env for children.
    uv_default = "1" if _uv_system_certs_wanted() else "0"
    os.environ[_NATIVE_TLS_ENV] = "1"
    # Set both uv variables to one value, even 0: uv opts in on either.
    os.environ.setdefault("UV_SYSTEM_CERTS", os.environ.get("UV_NATIVE_TLS", uv_default))
    os.environ.setdefault("UV_NATIVE_TLS", os.environ["UV_SYSTEM_CERTS"])
    # Appended so a user's truststore wins.
    if _VENDOR_DIR not in sys.path:
        sys.path.append(_VENDOR_DIR)
    try:
        import truststore
        if "urllib3" in sys.modules or "requests" in sys.modules:
            truststore.inject_into_ssl()
        else:
            # The same, without importing both: they copy the class from ssl when something needs them.
            ssl.SSLContext = truststore.SSLContext
    except Exception as exc:  # noqa: BLE001
        _logger.warning("native TLS unavailable (%s); TLS keeps certifi defaults", exc)
        return False
    _activated = True
    return True
