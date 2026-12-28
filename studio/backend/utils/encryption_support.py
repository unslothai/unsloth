# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows can refuse the library of cryptography or cffi: Studio then starts, and only encryption waits for it."""

from __future__ import annotations

import logging
import sys
import threading
import time

from utils.code_integrity import refused_library_message

logger = logging.getLogger(__name__)

# Windows can show a notice for every try, and saved keys are read often.
_SECONDS_OF_THE_SAME_ANSWER = 300.0
_lock = threading.Lock()
_refused: tuple[str, float] | None = None


class EncryptionUnavailable(RuntimeError):
    """Nothing is stored without encryption: callers let this reach the user (HTTP 503)."""


def _remember(error: ImportError) -> str:
    global _refused
    message = refused_library_message(error, "Encryption for saved keys and passwords") or (
        "Encryption for saved keys and passwords is not available: the cryptography package does not load "
        f"({error})."
    )
    message += " Keys that are already saved stay saved."
    _refused = message, time.monotonic() + _SECONDS_OF_THE_SAME_ANSWER
    logger.warning(message)
    return message


def require_encryption() -> None:
    """Call before importing from cryptography. Raises EncryptionUnavailable when it does not load."""
    global _refused
    if _refused is None and "cryptography.hazmat.primitives.ciphers.aead" in sys.modules:
        return
    with _lock:
        if _refused is not None and time.monotonic() < _refused[1]:
            raise EncryptionUnavailable(_refused[0])
        try:
            import cryptography.hazmat.primitives.ciphers.aead  # noqa: F401
        except ImportError as error:
            raise EncryptionUnavailable(_remember(error)) from error
        came_back, _refused = _refused is not None, None
    if came_back and (network := sys.modules.get("utils.network_settings")) is not None:
        network.apply_again()


def encryption_available() -> bool:
    try:
        require_encryption()
    except EncryptionUnavailable:
        return False
    return True


def import_jwt():
    """Sign-in uses HS256, which PyJWT does with hashlib. It goes on without a cryptography that is missing,
    but not without one that is refused, so a refused one counts as missing while PyJWT loads."""
    try:
        import jwt
        return jwt
    except ModuleNotFoundError:
        raise
    except ImportError as error:
        _remember(error)
    loaded = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name.partition(".")[0] == "cryptography"
    }
    sys.modules["cryptography"] = None
    try:
        import jwt
    finally:
        del sys.modules["cryptography"]
        sys.modules.update(loaded)
    return jwt
