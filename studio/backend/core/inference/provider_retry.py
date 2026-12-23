# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import email.utils
import ipaddress
import math
import os
import random
import re
import ssl
import time
from typing import Mapping, Optional
from urllib.parse import urlsplit

import httpx

from core.inference.cloud_compaction import is_context_overflow_error

# 1s doubling to 10s per gap, about 75s when every attempt fails.
MAX_RETRIES = 10
BASE_DELAY_S = 1.0
MAX_DELAY_S = 10.0
JITTER_MIN = 0.8
JITTER_MAX = 1.2
MAX_TRANSPORT_RETRIES = 3
RETRY_AFTER_MAX_S = 60.0
# From the first attempt, so a gateway's slow 504s are not multiplied by the budget.
RETRY_WINDOW_S = 120.0
# The cause is stated up front; scanning a gateway's whole HTML page would block the event loop.
_SCANNED_CHARS = 8192

_ACCOUNT_CAP_RE = re.compile(
    r'"(?:code|type)"\s*:\s*"(?:'
    r"insufficient_quota|usage_not_included|gousagelimiterror|"
    r"budgetlimiterror|freeusagelimiterror|freelimitgoactiveerror|creditlimitexceeded"
    r')"|'
    r"insufficient[-_\s]?(?:quota|balance|credits?)|budget exceeded|usage limit|"
    r"billing[-_ ](?:hard[-_ ])?(?:error|limit)|credit[-_ ]?balance|out of credits|"
    r"credits?[-_ ](?:exhausted|depleted)|"
    r"(?<!rate)(?<!rate[-_ ])limit exhausted|"
    r"per[-_ ]?(?:day|week|month)|\b(?:daily|weekly|monthly)[-_ ](?:\w+[-_ ])?(?:limit|quota)|"
    r"package has expired|plan does not yet include",
    re.IGNORECASE,
)
_QUOTA_RE = re.compile(
    r"(?<!token_)quota[-_\s]?exceeded|exceeded your current quota", re.IGNORECASE
)
# Gemini words a per-minute throttle and a spent quota alike; only the metric tells them apart.
_SHORT_WINDOW_RE = re.compile(r"per[-_ ]?(?:minute|second)|\b[rt]p[ms]\b", re.IGNORECASE)


def is_quota_exhausted(error_text: str) -> bool:
    if _ACCOUNT_CAP_RE.search(error_text):
        return True
    return bool(_QUOTA_RE.search(error_text)) and not _SHORT_WINDOW_RE.search(error_text)


def is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 409, 429) or (500 <= status_code <= 599 and status_code != 501)


def is_local_url(base_url: str) -> bool:
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return False
    try:
        return not ipaddress.ip_address(host.split("%", 1)[0]).is_global
    except ValueError:
        return host in ("localhost", "host.docker.internal") or host.endswith(".local")


def retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
    try:
        seconds = float(headers.get("retry-after-ms", "")) / 1000.0
    except ValueError:
        raw = headers.get("retry-after", "").strip()
        try:
            seconds = float(raw)
        except ValueError:
            try:
                seconds = email.utils.parsedate_to_datetime(raw).timestamp() - time.time()
            except (TypeError, ValueError, IndexError, OverflowError):
                return None
    return max(seconds, 0.0) if math.isfinite(seconds) else None


def _is_tls_refusal(exc: Optional[BaseException]) -> bool:
    while exc is not None and not isinstance(exc, ssl.SSLError):
        exc = exc.__cause__ or exc.__context__
    # A dropped connection mid-handshake is transient; a bad certificate or protocol is not.
    return exc is not None and not isinstance(exc, (ssl.SSLEOFError, ssl.SSLZeroReturnError))


def _retry_limit() -> int:
    try:
        return int(os.environ.get("UNSLOTH_STUDIO_PROVIDER_RETRIES", MAX_RETRIES))
    except ValueError:
        return MAX_RETRIES


class RetryBudget:
    def __init__(self, base_url: str) -> None:
        self._base_url = base_url
        self.attempt = 0
        self._transport_retries = 0
        self._started = time.monotonic()

    def _next(self, requested: float = 0.0) -> Optional[float]:
        if self.attempt >= _retry_limit() or is_local_url(self._base_url):
            return None
        delay = requested
        if self.attempt or not requested:
            # Past the first retry the provider's own estimate was already wrong once.
            backoff = min(BASE_DELAY_S * 2**self.attempt, MAX_DELAY_S)
            delay = max(backoff * random.uniform(JITTER_MIN, JITTER_MAX), requested)
        if time.monotonic() - self._started + delay > RETRY_WINDOW_S:
            return None
        self.attempt += 1
        return delay

    def after_response(
        self, status_code: int, headers: Mapping[str, str], body: bytes
    ) -> Optional[float]:
        requested = retry_after_seconds(headers) or 0.0
        if not is_retryable_status(status_code) or requested > RETRY_AFTER_MAX_S:
            return None
        text = body[:_SCANNED_CHARS].decode("utf-8", errors = "replace")
        # Some gateways answer 500 for a prompt that is too long; the caller compacts and resends it.
        if is_context_overflow_error(text, status_code):
            return None
        if status_code == 429 and is_quota_exhausted(text):
            return None
        return self._next(requested)

    def after_error(self, exc: httpx.TransportError) -> Optional[float]:
        if (
            self._transport_retries >= MAX_TRANSPORT_RETRIES
            or isinstance(exc, (httpx.UnsupportedProtocol, httpx.LocalProtocolError))
            or _is_tls_refusal(exc)
        ):
            return None
        self._transport_retries += 1
        return self._next()
