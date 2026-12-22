# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which cloud provider failures are worth resending before a reply starts, and when."""

from __future__ import annotations

import email.utils
import ipaddress
import math
import random
import re
import ssl
import time
from typing import Mapping, Optional
from urllib.parse import urlsplit

import httpx

from core.inference.cloud_compaction import is_context_overflow_error

# OpenCode's model-retry budget: 2s doubling to 10s per gap, about 84s when every attempt fails.
MAX_RETRIES = 10
BASE_DELAY_S = 2.0
MAX_DELAY_S = 10.0
JITTER_MIN = 0.8
JITTER_MAX = 1.2
# Nothing answered: a server that is down or a mistyped URL should not hold the chat for the full budget.
MAX_TRANSPORT_RETRIES = 3
# Per-minute rate limits fit; a longer request surfaces the error instead of a silent wait.
RETRY_AFTER_MAX_S = 60.0
# From the first attempt, so slow failures (a gateway's own 504) are not multiplied by the budget.
RETRY_WINDOW_S = 120.0

# Account caps arrive as 429 too, but resending cannot lift them.
_QUOTA_RE = re.compile(
    r'"(?:code|type)"\s*:\s*"(?:'
    r"insufficient_quota|usage_not_included|billing_error|gousagelimiterror|"
    r"budgetlimiterror|freeusagelimiterror|freelimitgoactiveerror|creditlimitexceeded"
    r')"|'
    r"insufficient[-_\s]?(?:quota|balance)|(?<!token_)quota[-_\s]?exceeded|"
    r"exceeded your current quota|budget exceeded|usage limit|"
    r"(?<!rate)(?<!rate[-_ ])limit exhausted|"
    r"\bper[-_ ](?:day|week|month)\b|\b(?:daily|weekly|monthly)[-_ ](?:\w+[-_ ])?(?:limit|quota)|"
    r"package has expired|plan does not yet include",
    re.IGNORECASE,
)


def is_quota_exhausted(error_text: str) -> bool:
    return bool(_QUOTA_RE.search(error_text))


def is_retryable_status(status_code: int) -> bool:
    return status_code in (408, 409, 429) or (500 <= status_code <= 599 and status_code != 501)


def is_local_url(base_url: str) -> bool:
    """A server on this machine or LAN: when it is down, the user needs the error now."""
    try:
        host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return False
    try:
        return not ipaddress.ip_address(host.split("%", 1)[0]).is_global
    except ValueError:
        return host in ("localhost", "host.docker.internal") or host.endswith(".local")


def retry_after_seconds(headers: Mapping[str, str]) -> Optional[float]:
    """The delay a provider asked for (retry-after-ms, delta-seconds or an HTTP-date)."""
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
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLError):
            # A dropped connection mid-handshake is transient; a bad certificate or protocol is not.
            return not isinstance(exc, (ssl.SSLEOFError, ssl.SSLZeroReturnError))
        exc = exc.__cause__ or exc.__context__
    return False


class RetryBudget:
    """One request's retries. Each method returns the delay before resending, or None to surface the failure."""

    def __init__(self) -> None:
        self.attempt = 0
        self._transport_retries = 0
        self._started = time.monotonic()

    def _next(self, minimum: float = 0.0) -> Optional[float]:
        if self.attempt >= MAX_RETRIES:
            return None
        backoff = min(BASE_DELAY_S * 2**self.attempt, MAX_DELAY_S)
        delay = max(backoff * random.uniform(JITTER_MIN, JITTER_MAX), minimum)
        if time.monotonic() - self._started + delay > RETRY_WINDOW_S:
            return None
        self.attempt += 1
        return delay

    def after_response(
        self, status_code: int, headers: Mapping[str, str], error_text: str
    ) -> Optional[float]:
        if not is_retryable_status(status_code):
            return None
        if status_code == 429 and is_quota_exhausted(error_text):
            return None
        # Some gateways answer 500 for a prompt that is too long; the caller compacts and resends it.
        if is_context_overflow_error(error_text, status_code):
            return None
        requested = retry_after_seconds(headers) or 0.0
        return None if requested > RETRY_AFTER_MAX_S else self._next(requested)

    def after_error(self, exc: httpx.TransportError) -> Optional[float]:
        if (
            self._transport_retries >= MAX_TRANSPORT_RETRIES
            or isinstance(exc, (httpx.UnsupportedProtocol, httpx.LocalProtocolError))
            or _is_tls_refusal(exc)
        ):
            return None
        delay = self._next()
        if delay is not None:
            self._transport_retries += 1
        return delay
