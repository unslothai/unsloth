# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Retry policy for transient upstream LLM provider failures.

Cloud providers regularly answer with transient failures: 429 "provider capacity is
exhausted", 502/503 while a backend restarts, or a connection dropped before the
stream starts. Retrying those before any output reaches the client turns a failed
chat turn into a slightly slower one, the same way OpenCode's model retry policy does.

Once a response is delivered to the caller this module is out of the loop: replaying
a stream that already emitted tokens or tool calls would duplicate visible output.
"""

from __future__ import annotations

import datetime
import email.utils
import math
import random
import re
import ssl
import time
from typing import Any, Mapping, Optional

import httpx

# Mirrors OpenCode's model-retry budget: exponential from 2s capped at 10s per gap,
# 10 retries, about 84s of waiting when every attempt fails (~67-101s with jitter).
MAX_RETRIES = 10
BASE_DELAY_S = 2.0
MAX_DELAY_S = 10.0
JITTER_MIN = 0.8
JITTER_MAX = 1.2
# A provider-requested delay longer than this surfaces the error instead of stalling
# the chat request; OpenCode caps Retry-After at 15 minutes.
RETRY_AFTER_MAX_S = 900.0
# A timed-out attempt may already have waited minutes, so retries for timeouts are
# capped separately, as in OpenCode.
MAX_TIMEOUT_RETRIES = 3

# Account/quota limits arrive as 429 too, but repeating the request cannot fix them.
_QUOTA_CODES_RE = re.compile(
    r'"(?:code|type)"\s*:\s*"(?:'
    r"insufficient_quota|usage_not_included|billing_error|gousagelimiterror|"
    r"budgetlimiterror|freeusagelimiterror|freelimitgoactiveerror|creditlimitexceeded"
    r')"',
    re.IGNORECASE,
)
_QUOTA_TEXT_RE = re.compile(
    r"insufficient[-_\s]?(?:quota|balance)|(?<!token_)quota[-_\s]?exceeded|"
    r"budget exceeded|usage limit|"
    r"(?<!rate)(?<!rate-)(?<!rate_)(?<!rate )limit exhausted|"
    r"package has expired|plan does not yet include",
    re.IGNORECASE,
)


def is_quota_exhausted(error_text: str) -> bool:
    """Whether a 429 body is an account/quota cap rather than transient throttling."""
    return bool(_QUOTA_CODES_RE.search(error_text) or _QUOTA_TEXT_RE.search(error_text))


def is_retryable_status(status_code: int, error_text: str = "") -> bool:
    """Transient HTTP statuses worth resending before any reply byte is delivered."""
    if status_code == 429:
        return not is_quota_exhausted(error_text)
    # 408: request timeout; 409: concurrent mutation / provider busy; 5xx: server-side failure.
    return status_code in (408, 409) or 500 <= status_code <= 599


def parse_retry_after_seconds(value: Any, *, now: Optional[float] = None) -> Optional[float]:
    """Parse a Retry-After header (delta-seconds or HTTP-date) into non-negative seconds."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            # HTTP-date is GMT; a naive value is treated as such.
            when = when.replace(tzinfo = datetime.timezone.utc)
        seconds = when.timestamp() - (time.time() if now is None else now)
    if not math.isfinite(seconds):
        return None
    return max(seconds, 0.0)


def _retry_after_seconds(headers: Optional[Mapping[str, str]]) -> Optional[float]:
    if not headers:
        return None
    # Header lookup is case-insensitive for httpx.Headers; plain dicts get a scan.
    lowered = {str(k).lower(): v for k, v in headers.items()}
    milliseconds = lowered.get("retry-after-ms")
    if milliseconds is not None:
        try:
            ms = float(str(milliseconds).strip())
        except ValueError:
            ms = math.nan
        if math.isfinite(ms):
            return max(ms, 0.0) / 1000.0
    return parse_retry_after_seconds(lowered.get("retry-after"))


def backoff_delay(attempt: int, *, rng: random.Random = random) -> float:
    """Jittered exponential delay for a zero-based retry attempt."""
    base = min(BASE_DELAY_S * (2**attempt), MAX_DELAY_S)
    return base * rng.uniform(JITTER_MIN, JITTER_MAX)


def http_retry_delay(
    status_code: int,
    headers: Optional[Mapping[str, str]],
    error_text: str,
    attempt: int,
) -> Optional[float]:
    """Delay before resending a failed HTTP response, or None to surface the error."""
    if attempt >= MAX_RETRIES or not is_retryable_status(status_code, error_text):
        return None
    delay = backoff_delay(attempt)
    requested = _retry_after_seconds(headers)
    if requested is not None:
        if requested > RETRY_AFTER_MAX_S:
            return None
        delay = max(delay, requested)
    return delay


def _has_certificate_failure(exc: BaseException) -> bool:
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return True
        current = current.__cause__ or current.__context__
    return False


def is_retryable_transport_error(exc: BaseException) -> bool:
    """Transient connection/protocol failures before the response starts."""
    if not isinstance(exc, httpx.TransportError):
        return False
    # A malformed URL or protocol mismatch cannot be fixed by resending.
    if isinstance(exc, (httpx.UnsupportedProtocol, httpx.LocalProtocolError)):
        return False
    return not _has_certificate_failure(exc)


def transport_retry_delay(exc: BaseException, attempt: int, *, timeout_retries: int = 0) -> Optional[float]:
    """Delay before reconnecting after a transport error, or None to surface it."""
    if attempt >= MAX_RETRIES or not is_retryable_transport_error(exc):
        return None
    if isinstance(exc, httpx.TimeoutException) and timeout_retries >= MAX_TIMEOUT_RETRIES:
        return None
    return backoff_delay(attempt)


class ProviderRetryState:
    """Per-request retry accounting shared by the stream context manager."""

    def __init__(self) -> None:
        self.attempt = 0
        self.timeout_retries = 0

    def next_http_delay(
        self,
        status_code: int,
        headers: Optional[Mapping[str, str]],
        error_text: str,
    ) -> Optional[float]:
        delay = http_retry_delay(status_code, headers, error_text, self.attempt)
        if delay is None:
            return None
        self.attempt += 1
        return delay

    def next_transport_delay(self, exc: BaseException) -> Optional[float]:
        delay = transport_retry_delay(exc, self.attempt, timeout_retries=self.timeout_retries)
        if delay is None:
            return None
        self.attempt += 1
        if isinstance(exc, httpx.TimeoutException):
            self.timeout_retries += 1
        return delay
