# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import hmac
import os
import re

from fastapi import Request

from auth import storage
from utils.client_ip import request_via_trusted_proxy

_SECRET_HEADER = "x-unsloth-proxy-secret"
_RESERVED = {
    "authorization",
    "cookie",
    "host",
    "x-api-key",
    "forwarded",
    "x-real-ip",
    "cf-connecting-ip",
    _SECRET_HEADER,
}


def trusted_user_header() -> str | None:
    header = os.getenv("UNSLOTH_STUDIO_TRUSTED_USER_HEADER", "").strip().lower()
    if not header or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", header):
        return None
    if header in _RESERVED or header.startswith(("x-forwarded-", "sec-")):
        return None
    return header


def proxy_account(request: Request) -> dict | None:
    header = trusted_user_header()
    if not header or not request_via_trusted_proxy(request.scope):
        return None
    if request.headers.getlist("sec-fetch-site") != ["same-origin"]:
        return None

    # The allowlist identifies the destination, not the local process connecting to it.
    expected = os.getenv("UNSLOTH_STUDIO_TRUSTED_PROXY_SECRET", "").strip()
    proofs = request.headers.getlist(_SECRET_HEADER)
    names = request.headers.getlist(header)
    if not expected or len(proofs) != 1 or len(names) != 1:
        return None
    if not hmac.compare_digest(proofs[0].encode("latin-1"), expected.encode("utf-8")):
        return None

    name = names[0].strip(" \t")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{3,32}", name):
        return None
    record = storage.get_user_record(storage.resolve_login_username(name.lower()))
    if not record or not record["is_active"] or record["must_change_password"]:
        return None
    return record if record["jwt_secret"] else None
