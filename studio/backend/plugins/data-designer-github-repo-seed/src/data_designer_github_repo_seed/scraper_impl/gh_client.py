# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GitHub GraphQL client with rate-limit awareness and retry."""

from __future__ import annotations

import json
import time
import logging
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, Optional

import requests

log = logging.getLogger("gh_client")

GRAPHQL_URL = "https://api.github.com/graphql"
MIN_REMAINING_GRAPHQL = 100
BASE_HEADERS = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
    "User-Agent": "github-data-gatherer/1.0",
}


class GitHubAuthError(RuntimeError):
    """Raised when GitHub returns 401/403 due to invalid or insufficient credentials."""


def _retry_after_seconds(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return max(0, int(value))
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo = timezone.utc)
    return max(0, int(retry_at.timestamp() - time.time()))


class GitHubClient:
    def __init__(self, token: str, token_source: str):
        self._token_source = token_source
        self.session = requests.Session()
        self.session.headers.update({**BASE_HEADERS, "Authorization": f"Bearer {token}"})
        self.graphql_remaining: Optional[int] = None
        self.graphql_reset: Optional[int] = None

    def _sleep_until(
        self,
        reset_ts: int,
        buffer_s: int = 10,
    ) -> None:
        now = int(time.time())
        wait = max(0, reset_ts - now) + buffer_s
        log.warning("Rate limit hit. Sleeping %ds until reset.", wait)
        time.sleep(wait)

    def _is_rate_limit_response(self, r: "requests.Response") -> bool:
        if r.headers.get("Retry-After"):
            return True
        if r.headers.get("X-RateLimit-Remaining") == "0":
            return True
        body = (r.text or "").lower()
        return any(
            marker in body
            for marker in (
                "api rate limit exceeded",
                "rate limit exceeded",
                "secondary rate limit",
                "secondary limit",
                "abuse detection mechanism",
                "abuse detection",
            )
        )

    def _is_auth_failure(self, r: "requests.Response") -> bool:
        """401 is always auth; 403 is auth unless it carries a rate-limit signal."""
        if r.status_code == 401:
            return True
        if r.status_code == 403:
            return not self._is_rate_limit_response(r)
        return False

    def _raise_auth_error(self, r: "requests.Response", endpoint: str) -> None:
        snippet = (r.text or "").strip()[:200]
        request_id = r.headers.get("X-GitHub-Request-Id")
        request_id_message = f" Request ID: {request_id}." if request_id else ""
        raise GitHubAuthError(
            f"GitHub {endpoint} returned {r.status_code} {r.reason}. "
            f"Token source: {self._token_source}. "
            f"The token is invalid, expired, or missing required scopes — "
            f"retrying will not recover.{request_id_message} Response: {snippet}"
        )

    def _check_rate_and_wait(self) -> None:
        if self.graphql_remaining is not None and self.graphql_remaining < MIN_REMAINING_GRAPHQL:
            if self.graphql_reset:
                self._sleep_until(self.graphql_reset)
                # Reset remaining so we don't spin
                self.graphql_remaining = None

    def graphql(
        self,
        query: str,
        variables: Optional[Dict[str, Any]] = None,
        max_retries: int = 20,
    ) -> Dict[str, Any]:
        self._check_rate_and_wait()
        backoff = 2
        last_err = None
        for attempt in range(max_retries):
            try:
                r = self.session.post(
                    GRAPHQL_URL,
                    json = {"query": query, "variables": variables or {}},
                    timeout = 120,
                )
                rem = r.headers.get("X-RateLimit-Remaining")
                rst = r.headers.get("X-RateLimit-Reset")
                if rem is not None:
                    try:
                        self.graphql_remaining = int(rem)
                    except ValueError:
                        pass
                if rst is not None:
                    try:
                        self.graphql_reset = int(rst)
                    except ValueError:
                        pass
                if r.status_code in (502, 503, 504):
                    log.warning("GraphQL %s transient, retrying", r.status_code)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
                if self._is_auth_failure(r):
                    self._raise_auth_error(r, "GraphQL")
                if r.status_code == 403 or r.status_code == 429:
                    # Secondary/abuse rate limit
                    retry_after = _retry_after_seconds(r.headers.get("Retry-After"))
                    if retry_after is not None:
                        log.warning("Secondary rate limit. Sleep %ds.", retry_after)
                        time.sleep(retry_after + 2)
                        continue
                    if self.graphql_reset:
                        self._sleep_until(self.graphql_reset)
                        continue
                    time.sleep(60)
                    continue
                r.raise_for_status()
                data = r.json()
                if "errors" in data and data["errors"]:
                    # Allow partial data; retry on RATE_LIMITED
                    errs = data["errors"]
                    for e in errs:
                        if e.get("type") == "RATE_LIMITED":
                            self._sleep_until((self.graphql_reset or int(time.time()) + 60))
                            break
                    else:
                        # No rate-limit error: log and return partial
                        log.warning("GraphQL errors: %s", json.dumps(errs)[:400])
                        return data
                    continue
                return data
            except requests.RequestException as e:
                last_err = e
                log.warning("GraphQL network error: %s. Retry.", e)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
        raise RuntimeError(f"GraphQL failed after {max_retries} retries: {last_err}")
