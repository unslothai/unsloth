# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Password hashing utilities using PBKDF2."""

from __future__ import annotations


import hashlib
import hmac
import secrets
from typing import Tuple


def hash_password(password: str, salt: str | None = None) -> Tuple[str, str]:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    )
    return salt, dk.hex()


def verify_password(password: str, salt: str, hashed: str) -> bool:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    )
    return hmac.compare_digest(dk.hex(), hashed)


# A miss must cost the same PBKDF2 round as a real account.
_EQUALIZE_SALT = "0" * 32
_EQUALIZE_HASH = "0" * 64


def equalize_login_work(password: str) -> None:
    verify_password(password, _EQUALIZE_SALT, _EQUALIZE_HASH)
