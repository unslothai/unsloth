# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Token usage of one account's API requests, by time, model, key and endpoint."""

from __future__ import annotations

import csv
import io
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Iterable, Optional

from auth import storage as auth_storage
from storage.api_usage_db import NO_API_KEY, canonical_api_subject
from storage.profile_stats_db import _csv_text, _model_label, _resolve_zone, _row_model_id
from storage.studio_db import get_connection
from utils.account_context import current_account

# "24h" is the last 24 hours by the hour; the rest are calendar days, today included.
RANGES = {"24h": 1, "7d": 7, "30d": 30, "90d": 90}
_HOUR_MS = 3_600_000
# Every timezone's hours and days start on a quarter hour.
_SLOT_MS = 900_000


@dataclass
class _Tokens:
    requests: int = 0
    input: int = 0
    output: int = 0
    total: int = 0
    cached: Optional[int] = None

    def add(self, other: "_Tokens") -> None:
        self.requests += other.requests
        self.input += other.input
        self.output += other.output
        self.total += other.total
        if other.cached is not None:
            self.cached = (self.cached or 0) + other.cached

    def payload(self) -> dict[str, Optional[int]]:
        return {
            "requests": self.requests,
            "inputTokens": self.input,
            "cachedTokens": self.cached,
            "outputTokens": self.output,
            "totalTokens": self.total,
        }


@dataclass(frozen = True)
class _Row:
    at_ms: int
    model: str
    key_id: Optional[int]
    endpoint: str
    tokens: _Tokens


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def _buckets(range_name: str, zone, now_ms: int) -> list[int]:
    """Each bucket's first millisecond, then the end of the last."""
    if range_name == "24h":
        # Zones off by a half hour start their hours there too.
        local = datetime.fromtimestamp(now_ms / 1000, tz = zone)
        last = now_ms // 60_000 * 60_000 - local.minute * 60_000
        return [last - back * _HOUR_MS for back in range(23, -2, -1)]
    today = datetime.fromtimestamp(now_ms / 1000, tz = zone).date()
    days = RANGES[range_name]
    return [
        _ms(datetime.combine(today - timedelta(days = back), datetime.min.time(), tzinfo = zone))
        for back in range(days - 1, -2, -1)
    ]


def _read(subject: str, since_ms: int, until_ms: int) -> list[_Row]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT created_at / ? * ? AS slot, model, api_key_id, endpoint,
                   COUNT(*) AS requests, SUM(prompt_tokens) AS input,
                   SUM(completion_tokens) AS output, SUM(total_tokens) AS total,
                   SUM(cached_tokens) AS cached
            FROM api_usage_events
            WHERE subject = ? AND created_at >= ? AND created_at < ?
            GROUP BY slot, model, api_key_id, endpoint
            ORDER BY slot
            """,
            (_SLOT_MS, _SLOT_MS, subject, since_ms, until_ms),
        ).fetchall()
    finally:
        conn.close()
    return [
        _Row(
            row["slot"],
            _row_model_id(row["model"]),
            row["api_key_id"],
            row["endpoint"],
            _Tokens(row["requests"], row["input"], row["output"], row["total"], row["cached"]),
        )
        for row in rows
    ]


def _key_names(subject: str) -> dict[int, dict[str, Any]]:
    account = current_account()
    # The owner's older keys carry no account id.
    scope = None if account.is_owner else account.account_id
    rows = auth_storage.list_api_keys(subject, include_internal = True, account_id = scope)
    return {key["id"]: key for key in rows}


def _describe_key(key_id: Optional[int], keys: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if key_id is None:
        return {"id": "earlier", "label": "Before keys were tracked", "detail": None}
    if key_id == NO_API_KEY:
        return {"id": "none", "label": "No API key", "detail": None}
    key = keys.get(key_id)
    if key is None:
        return {"id": str(key_id), "label": "Deleted key", "detail": None}
    prefix = f"{auth_storage.API_KEY_PREFIX}{key['key_prefix']}…"
    return {
        "id": str(key_id),
        "label": key["name"] or prefix,
        "detail": prefix if key["is_active"] else f"{prefix} · revoked",
    }


def _breakdown(
    rows: Iterable[_Row], of: Callable[[_Row], Any], describe: Callable[[Any], dict[str, Any]]
) -> list[dict[str, Any]]:
    groups: dict[Any, _Tokens] = defaultdict(_Tokens)
    for row in rows:
        groups[of(row)].add(row.tokens)
    found = [{**describe(group), **tokens.payload()} for group, tokens in groups.items()]
    return sorted(found, key = lambda item: (-item["totalTokens"], -item["requests"], item["label"]))


def _window(range_name: str, tz_offset_minutes: int, tz_name: str, now_ms: Optional[int]):
    if range_name not in RANGES:
        raise ValueError("Unknown usage range.")
    zone = _resolve_zone(tz_name, tz_offset_minutes)
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    return zone, now_ms, _buckets(range_name, zone, now_ms)


def usage_report(
    range_name: str,
    *,
    subject: str,
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    now_ms: Optional[int] = None,
) -> dict[str, Any]:
    _zone, now_ms, edges = _window(range_name, tz_offset_minutes, tz_name, now_ms)
    owner = canonical_api_subject(subject)
    rows = _read(owner, edges[0], edges[-1])
    totals, series = _Tokens(), [_Tokens() for _ in edges[1:]]
    position = 0
    for row in rows:
        while row.at_ms >= edges[position + 1]:
            position += 1
        series[position].add(row.tokens)
        totals.add(row.tokens)

    # As much of the previous period as has passed of this one, or a new day always reads as a drop.
    earlier = _Tokens()
    span = edges[-1] - edges[0]
    for row in _read(owner, edges[0] - span, now_ms - span):
        earlier.add(row.tokens)
    keys = _key_names(subject) if rows else {}
    return {
        "range": range_name,
        "resolution": "hour" if range_name == "24h" else "day",
        "totals": totals.payload(),
        "previousTotalTokens": earlier.total,
        "series": [{"start": start, **tokens.payload()} for start, tokens in zip(edges, series)],
        "models": _breakdown(
            rows,
            lambda row: row.model,
            lambda model: {"id": model, "label": _model_label(model), "detail": model},
        ),
        "keys": _breakdown(rows, lambda row: row.key_id, lambda key: _describe_key(key, keys)),
        "endpoints": _breakdown(
            rows,
            lambda row: row.endpoint,
            lambda endpoint: {"id": endpoint, "label": endpoint, "detail": None},
        ),
    }


CSV_COLUMNS = (
    "period_start",
    "model",
    "api_key",
    "endpoint",
    "requests",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "total_tokens",
)


def usage_csv(
    range_name: str,
    *,
    subject: str,
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    now_ms: Optional[int] = None,
) -> str:
    """The report's rows: one per hour or day, model, key and endpoint."""
    zone, now_ms, edges = _window(range_name, tz_offset_minutes, tz_name, now_ms)
    keys = _key_names(subject)
    groups: dict[tuple, _Tokens] = defaultdict(_Tokens)
    position = 0
    for row in _read(canonical_api_subject(subject), edges[0], edges[-1]):
        while row.at_ms >= edges[position + 1]:
            position += 1
        groups[(edges[position], row.model, row.key_id, row.endpoint)].add(row.tokens)

    out = io.StringIO()
    writer = csv.writer(out, lineterminator = "\n")
    writer.writerow(CSV_COLUMNS)
    pattern = "%Y-%m-%d %H:%M" if range_name == "24h" else "%Y-%m-%d"
    for (start, model, key_id, endpoint), tokens in groups.items():
        writer.writerow(
            [
                datetime.fromtimestamp(start / 1000, tz = zone).strftime(pattern),
                _csv_text(model),
                _csv_text(_describe_key(key_id, keys)["label"]),
                _csv_text(endpoint),
                tokens.requests,
                tokens.input,
                "" if tokens.cached is None else tokens.cached,
                tokens.output,
                tokens.total,
            ]
        )
    return out.getvalue()
