# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import csv
import io
import json
import threading
import time
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from typing import Any, Callable, Iterable, NamedTuple, Optional
from urllib.parse import unquote

from auth import storage as auth_storage
from core.inference import connection_api
from core.inference.model_prices import (
    DATE_SUFFIX,
    PEAK_HOURS_UTC,
    ModelPrice,
    PriceBook,
    at_peak,
)
from storage import providers_db
from storage.api_usage_db import APP, NO_API_KEY, canonical_api_subject
from storage.profile_stats_db import (
    _as_int,
    _csv_text,
    _fold_messages,
    _model_label,
    _resolve_zone,
    _row_model_id,
    picked_model_id,
    reply_provider,
)
from storage.studio_db import get_app_setting, get_connection, upsert_app_setting_map_entry
from utils.account_context import current_account, current_account_id
from utils.paths import studio_db_path

RANGES = {"24h": 1, "7d": 7, "30d": 30, "90d": 90}
CHATS, API, UNSLOTH = "chats", "api", "unsloth"
SOURCES = (CHATS, API, UNSLOTH)
LOCAL, REMOVED = "local", "removed"
_HOUR_MS = 3_600_000
_REPLIES_TTL_S = 600.0

_CUSTOM_PRICES_KEY = "usageModelPrices"


class _Call(NamedTuple):
    input: int
    cached: int
    written: int
    hour_written: int
    output: int
    charged_nano: Optional[int] = None
    # Rows from before calls were kept have only the sum and the largest prompt.
    largest: int = 0


@dataclass
class _Tokens:
    requests: int = 0
    input: int = 0
    output: int = 0
    total: int = 0
    cached: Optional[int] = None
    cache_known: int = 0
    cache_written: int = 0
    priced: int = 0
    input_usd: float = 0.0
    cache_read_usd: float = 0.0
    cache_write_usd: float = 0.0
    output_usd: float = 0.0
    saved_usd: float = 0.0
    unsplit_usd: float = 0.0
    charged_usd: float = 0.0

    def add(self, other: "_Tokens") -> None:
        self.requests += other.requests
        self.input += other.input
        self.output += other.output
        self.total += other.total
        self.cache_known += other.cache_known
        self.cache_written += other.cache_written
        if other.priced:
            self.priced += other.priced
            self.input_usd += other.input_usd
            self.cache_read_usd += other.cache_read_usd
            self.cache_write_usd += other.cache_write_usd
            self.output_usd += other.output_usd
            self.saved_usd += other.saved_usd
            self.unsplit_usd += other.unsplit_usd
            self.charged_usd += other.charged_usd
        if other.cached is not None:
            self.cached = (self.cached or 0) + other.cached

    @property
    def cost(self) -> float:
        split = self.input_usd + self.cache_read_usd + self.cache_write_usd + self.output_usd
        return split + self.unsplit_usd

    def price(
        self,
        price: Optional[ModelPrice],
        calls: list[_Call],
        *,
        times: int = 1,
        fast: bool = False,
        peak: bool = False,
    ) -> None:
        per_token = times / 1e6
        if price:
            per_token *= (price.fast if fast else 1.0) * (price.peak if peak else 1.0)
        known = [call for call in calls if price or call.charged_nano is not None]
        for call in known:
            parts = [0.0] * 5
            if price:
                rates = price.rates(call.largest or call.input)
                hour = min(call.hour_written, call.written)
                parts = [
                    max(0, call.input - call.cached - call.written) * rates.input * per_token,
                    call.cached * rates.cache_read * per_token,
                    ((call.written - hour) * rates.cache_write + hour * rates.hour_write)
                    * per_token,
                    call.output * rates.output * per_token,
                    call.cached * (rates.input - rates.cache_read) * per_token,
                ]
            if call.charged_nano is not None:
                charged, estimate = call.charged_nano * times / 1e9, sum(parts[:4])
                self.charged_usd += charged
                if estimate:
                    parts = [part * charged / estimate for part in parts]
                else:
                    self.unsplit_usd += charged
            self.input_usd += parts[0]
            self.cache_read_usd += parts[1]
            self.cache_write_usd += parts[2]
            self.output_usd += parts[3]
            self.saved_usd += parts[4]
        self.priced = (
            self.total
            if len(known) == len(calls)
            else times * sum(call.input + call.output for call in known)
        )

    def payload(self) -> dict[str, Any]:
        return {
            "requests": self.requests,
            "inputTokens": self.input,
            "cachedTokens": self.cached,
            "cacheKnownInputTokens": self.cache_known,
            "cacheWriteTokens": self.cache_written,
            "outputTokens": self.output,
            "totalTokens": self.total,
            "pricedTokens": self.priced,
            "cost": {
                "total": round(self.cost, 6),
                "input": round(self.input_usd, 6),
                "cacheRead": round(self.cache_read_usd, 6),
                "cacheWrite": round(self.cache_write_usd, 6),
                "output": round(self.output_usd, 6),
                "cacheSavings": round(self.saved_usd, 6),
                "unsplit": round(self.unsplit_usd, 6),
                "charged": round(self.charged_usd, 6),
            }
            if self.priced
            else None,
        }


class _Provider(NamedTuple):
    id: str
    label: str = ""
    kind: Optional[str] = None


_ON_THIS_COMPUTER = _Provider(LOCAL, "This computer", LOCAL)
_GONE = _Provider(REMOVED, "Removed provider")


@dataclass(frozen = True)
class _Row:
    bucket: int
    source: str
    provider: str
    model: str
    tokens: _Tokens = field(compare = False)
    key_id: Optional[int] = None
    endpoint: str = ""


class _Reply(NamedTuple):
    at_ms: int
    provider: _Provider
    model: str
    input: int
    output: int
    total: int
    cached: int
    cache_written: int
    fast: bool
    calls: list[_Call]


_replies_lock = threading.Lock()
_replies: dict[str, tuple[tuple, float, list[_Reply]]] = {}


def _ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def _buckets(range_name: str, zone, now_ms: int) -> list[int]:
    if range_name == "24h":
        local = datetime.fromtimestamp(now_ms / 1000, tz = zone)
        last = now_ms // 60_000 * 60_000 - local.minute * 60_000
        return [last - back * _HOUR_MS for back in range(23, -2, -1)]
    today = datetime.fromtimestamp(now_ms / 1000, tz = zone).date()
    days = RANGES[range_name]
    return [
        _ms(datetime.combine(today - timedelta(days = back), datetime.min.time(), tzinfo = zone))
        for back in range(days - 1, -2, -1)
    ]


def _external_model(model: str) -> Optional[tuple[str, str]]:
    if not model.startswith("external::"):
        return None
    provider, _, name = model.removeprefix("external::").partition("::")
    return (provider, unquote(name)) if provider and name else None


def _reply_model(answered: str, picked_id: str) -> str:
    picked = _external_model(picked_id)
    if picked and DATE_SUFFIX.sub("", answered) == picked[1]:
        return picked[1]
    own = _external_model(answered)
    return own[1] if own else _row_model_id(answered)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _read_calls(raw: Any, prompt: int, output: int) -> list[_Call]:
    try:
        calls = [_Call(*map(int, call[:6])) for call in raw or ()]
    except (TypeError, ValueError):
        return []
    whole = sum(call.input for call in calls) == prompt and sum(c.output for c in calls) == output
    return calls if whole and all(min(call[:5]) >= 0 for call in calls) else []


def _read_replies(conn) -> list[_Reply]:
    found: list[_Reply] = []

    def collect(at_ms, _source, model, _prompt, _output, _total, _cached, calls) -> None:
        for (prompt, output, total, cached), metadata in calls:
            if not total:
                continue
            usage = _dict(metadata.get("contextUsage"))
            provider, wrote = _ON_THIS_COMPUTER, reply_provider(metadata)
            if wrote:
                name = wrote.get("providerName", "")
                provider = _Provider(
                    wrote.get("providerId") or name, name, wrote.get("providerType")
                )
            written = min(_as_int(usage.get("cacheWriteTokens")), prompt)
            charged = usage.get("costNanoUsd")
            # Older tool replies saved only the summed prompt and the last context.
            largest = _as_int(usage.get("largestPromptTokens")) or min(
                prompt, _as_int(usage.get("contextTokens")) or prompt
            )
            whole = _Call(
                prompt,
                min(cached, prompt),
                written,
                _as_int(usage.get("cacheWriteHourTokens")),
                output,
                _as_int(charged) if isinstance(charged, int) else None,
                largest,
            )
            found.append(
                _Reply(
                    at_ms,
                    provider,
                    _reply_model(model, picked_model_id(metadata)),
                    prompt,
                    output,
                    total,
                    whole.cached,
                    written,
                    usage.get("speed") == "fast",
                    _read_calls(usage.get("calls"), prompt, output) or [whole],
                )
            )

    _fold_messages(conn, timezone.utc, on_usage = collect)
    return found


def _chat_fingerprint(conn) -> tuple:
    """A reply gains its token counts after it is first saved."""
    return (
        str(studio_db_path()),
        *conn.execute(
            """
            SELECT COUNT(*), MAX(created_at),
                   (SELECT COUNT(*) FROM chat_usage_history),
                   (SELECT SUM(LENGTH(metadata_json)) FROM
                       (SELECT metadata_json FROM chat_messages ORDER BY rowid DESC LIMIT 200))
            FROM chat_messages
            """
        ).fetchone(),
    )


def _chat_replies(conn) -> list[_Reply]:
    account_id = current_account_id()
    fingerprint = _chat_fingerprint(conn)
    with _replies_lock:
        kept = _replies.get(account_id)
    if kept and kept[0] == fingerprint and kept[1] > time.monotonic():
        return kept[2]
    found = _read_replies(conn)
    with _replies_lock:
        _replies[account_id] = (fingerprint, time.monotonic() + _REPLIES_TTL_S, found)
    return found


class _Reader:
    def __init__(self, subject: str, source: str, catalog: Optional[dict]) -> None:
        self.subject = canonical_api_subject(subject)
        self.source = source
        self.prices = PriceBook(catalog, get_app_setting(_CUSTOM_PRICES_KEY))
        self.providers = {
            LOCAL: _ON_THIS_COMPUTER,
            REMOVED: _GONE,
            **{
                row["id"]: _Provider(row["id"], row["display_name"], row["provider_type"])
                for row in providers_db.list_providers()
            },
        }
        self._published: Optional[dict[str, dict]] = None

    def price_of(self, provider: str, model: str) -> Optional[ModelPrice]:
        return self.prices.find(provider, self.providers[provider].kind, model)

    def rows(self, edges: list[int]) -> list[_Row]:
        found: list[_Row] = []
        conn = get_connection()
        try:
            if self.source in ("", CHATS):
                found += self._chat_rows(conn, edges)
            if self.source != CHATS:
                for bucket, (since_ms, until_ms) in enumerate(pairwise(edges)):
                    found += self._receipt_rows(conn, bucket, since_ms, until_ms)
        finally:
            conn.close()
        return found

    def _chat_rows(self, conn, edges: list[int]) -> Iterable[_Row]:
        for reply in _chat_replies(conn):
            if not edges[0] <= reply.at_ms < edges[-1]:
                continue
            provider = self.providers.get(reply.provider.id)
            if provider is None:
                provider = reply.provider
                if not provider.label:
                    provider = provider._replace(label = _GONE.label) if provider.id else _GONE
                self.providers[provider.id] = provider
            tokens = _Tokens(
                1,
                reply.input,
                reply.output,
                reply.total,
                reply.cached,
                reply.input,
                reply.cache_written,
            )
            tokens.price(
                self.price_of(provider.id, reply.model),
                reply.calls,
                fast = reply.fast,
                peak = at_peak(reply.at_ms),
            )
            bucket = bisect_right(edges, reply.at_ms) - 1
            yield _Row(bucket, CHATS, provider.id, reply.model, tokens)

    def _receipt_rows(self, conn, bucket: int, since_ms: int, until_ms: int) -> Iterable[_Row]:
        wanted = {API: "AND origin IS NULL", UNSLOTH: "AND origin IS NOT NULL"}
        largest = "COALESCE(largest_prompt_tokens, prompt_tokens)"
        peak = (
            f"(COALESCE(provider_type, '') = 'deepseek' AND created_at / 3600000 % 24 IN {PEAK_HOURS_UTC}"
            " AND (created_at / 86400000 + 4) % 7 BETWEEN 1 AND 5)"
        )
        price_tier = " + ".join([f"({largest} > ?)"] * len(self.prices.thresholds))
        rows = conn.execute(
            f"""
            SELECT model, api_key_id, endpoint, origin, provider_id, provider_model,
                   provider_name, provider_type, COALESCE(fast, 0) AS fast,
                   MAX({largest}) AS largest_prompt,
                   COUNT(*) AS requests, SUM(prompt_tokens) AS input,
                   SUM(completion_tokens) AS output, SUM(total_tokens) AS total,
                   SUM(cached_tokens) AS cached,
                   SUM(CASE WHEN cached_tokens IS NULL THEN 0 ELSE prompt_tokens END)
                       AS cache_known,
                   COALESCE(SUM(cache_write_tokens), 0) AS cache_written,
                   COALESCE(SUM(cache_write_hour_tokens), 0) AS hour_writes,
                   SUM(cost_nano_usd) AS charged, calls, {peak} AS peak
            FROM api_usage_events
            WHERE subject = ? AND created_at >= ? AND created_at < ? {wanted.get(self.source, "")}
            GROUP BY model, api_key_id, endpoint, origin, provider_id, provider_model,
                     provider_name, provider_type, COALESCE(fast, 0), {price_tier},
                     cost_nano_usd IS NULL, calls, {peak}
            """,
            (self.subject, since_ms, until_ms, *self.prices.thresholds),
        ).fetchall()
        for row in rows:
            in_app = row["origin"] == APP
            provider, model = self._served_by(row)
            tokens = _Tokens(
                row["requests"],
                row["input"],
                row["output"],
                row["total"],
                row["cached"],
                row["cache_known"],
                row["cache_written"],
            )
            times = row["requests"]
            calls = _read_calls(
                json.loads(row["calls"] or "null"), row["input"] // times, row["output"] // times
            )
            whole = _Call(
                row["input"],
                row["cached"] or 0,
                row["cache_written"],
                row["hour_writes"],
                row["output"],
                row["charged"],
                row["largest_prompt"],
            )
            tokens.price(
                self.price_of(provider, model),
                calls or [whole],
                times = times if calls else 1,
                fast = bool(row["fast"]),
                peak = bool(row["peak"]),
            )
            yield _Row(
                bucket,
                UNSLOTH if in_app else API,
                provider,
                model,
                tokens,
                row["api_key_id"],
                row["endpoint"],
            )

    def _served_by(self, row) -> tuple[str, str]:
        provider_id, model = row["provider_id"], row["provider_model"]
        if model and row["provider_name"]:
            saved = _Provider(provider_id, row["provider_name"], row["provider_type"])
            self.providers.setdefault(provider_id, saved)
        elif not model:
            model = row["model"]
            if connection_api.is_published_id(model):
                if self._published is None:
                    self._published = connection_api.available_models()
                entry = self._published.get(model)
                if entry:
                    return entry["provider_id"], entry["model"]
                label = model.removeprefix(connection_api.PREFIX).rpartition("-")[0]
                return REMOVED, label or model
            if external := _external_model(model):
                provider_id, model = external
            elif row["endpoint"] == "data-recipe":
                provider_id = "recipe"
                self.providers.setdefault("recipe", _Provider("recipe", "Data Recipes endpoint"))
            else:
                return LOCAL, _row_model_id(model)
        return (provider_id if provider_id in self.providers else REMOVED), model


def _key_names(subject: str) -> dict[int, dict[str, Any]]:
    account = current_account()
    # The owner's older keys have no account id.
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


def _describe_price(price: Optional[ModelPrice]) -> Optional[dict[str, Any]]:
    if price is None:
        return None
    return {
        "input": price.base.input,
        "cachedInput": price.base.cache_read,
        "output": price.base.output,
        "source": price.source,
    }


def save_model_price(model_id: str, price: Optional[dict[str, float]]) -> None:
    upsert_app_setting_map_entry(_CUSTOM_PRICES_KEY, model_id, price)


def _breakdown(
    rows: Iterable[_Row],
    buckets: int,
    of: Callable[[_Row], Any],
    describe: Callable[[Any], dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[Any, _Tokens] = defaultdict(_Tokens)
    totals: dict[Any, list[int]] = defaultdict(lambda: [0] * buckets)
    costs: dict[Any, list[float]] = defaultdict(lambda: [0.0] * buckets)
    for row in rows:
        group = of(row)
        groups[group].add(row.tokens)
        totals[group][row.bucket] += row.tokens.total
        costs[group][row.bucket] += row.tokens.cost
    found = [
        {
            **describe(group),
            **tokens.payload(),
            "tokenSeries": totals[group],
            "costSeries": [round(cost, 6) for cost in costs[group]],
        }
        for group, tokens in groups.items()
    ]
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
    source: str = "",
    provider: str = "",
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    catalog: Optional[dict[str, Any]] = None,
    now_ms: Optional[int] = None,
) -> dict[str, Any]:
    _zone, now_ms, edges = _window(range_name, tz_offset_minutes, tz_name, now_ms)
    reader = _Reader(subject, source, catalog)
    every_row = reader.rows(edges)
    rows = [row for row in every_row if provider in ("", row.provider)]
    totals, series = _Tokens(), [_Tokens() for _ in edges[1:]]
    for row in rows:
        totals.add(row.tokens)
        series[row.bucket].add(row.tokens)

    earlier = _Tokens()
    span = edges[-1] - edges[0]
    for row in reader.rows([edges[0] - span, now_ms - span]):
        if provider in ("", row.provider):
            earlier.add(row.tokens)

    buckets = len(series)
    api_rows = [row for row in rows if row.source == API]
    keys = _key_names(subject) if api_rows else {}

    def describe_provider(provider_id: str) -> dict[str, Any]:
        known = reader.providers[provider_id]
        return {"id": known.id, "label": known.label, "detail": None, "kind": known.kind}

    return {
        "range": range_name,
        "resolution": "hour" if range_name == "24h" else "day",
        "source": source,
        "provider": provider,
        "totals": totals.payload(),
        "previousTotalTokens": earlier.total,
        "series": [{"start": start, **tokens.payload()} for start, tokens in zip(edges, series)],
        "providers": _breakdown(every_row, buckets, lambda row: row.provider, describe_provider),
        "models": _breakdown(
            rows,
            buckets,
            lambda row: (row.provider, row.model),
            lambda pair: {
                "id": "::".join(pair),
                "label": _model_label(pair[1]) or "Unknown model",
                "detail": pair[1] or None,
                "provider": pair[0],
                "price": _describe_price(reader.price_of(*pair)),
            },
        ),
        "keys": _breakdown(
            api_rows, buckets, lambda row: row.key_id, lambda key: _describe_key(key, keys)
        ),
        "endpoints": _breakdown(
            api_rows,
            buckets,
            lambda row: row.endpoint,
            lambda endpoint: {"id": endpoint, "label": endpoint, "detail": None},
        ),
    }


CSV_COLUMNS = (
    "period_start",
    "source",
    "provider",
    "model",
    "api_key",
    "endpoint",
    "requests",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "charged_cost_usd",
)


def usage_csv(
    range_name: str,
    *,
    subject: str,
    source: str = "",
    provider: str = "",
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    catalog: Optional[dict[str, Any]] = None,
    now_ms: Optional[int] = None,
) -> str:
    zone, now_ms, edges = _window(range_name, tz_offset_minutes, tz_name, now_ms)
    reader = _Reader(subject, source, catalog)
    keys = _key_names(subject)
    groups: dict[tuple, _Tokens] = defaultdict(_Tokens)
    for row in reader.rows(edges):
        if provider in ("", row.provider):
            key = _describe_key(row.key_id, keys)["label"] if row.source == API else ""
            name = reader.providers[row.provider].label
            groups[(edges[row.bucket], row.source, name, row.model, key, row.endpoint)].add(
                row.tokens
            )

    out = io.StringIO()
    writer = csv.writer(out, lineterminator = "\n")
    writer.writerow(CSV_COLUMNS)
    pattern = "%Y-%m-%d %H:%M" if range_name == "24h" else "%Y-%m-%d"
    for (start, *names), tokens in sorted(groups.items(), key = lambda item: item[0]):
        writer.writerow(
            [
                datetime.fromtimestamp(start / 1000, tz = zone).strftime(pattern),
                *map(_csv_text, names),
                tokens.requests,
                tokens.input,
                "" if tokens.cached is None else tokens.cached,
                tokens.output,
                tokens.total,
                f"{tokens.cost:.6f}" if tokens.priced else "",
                f"{tokens.charged_usd:.6f}" if tokens.charged_usd else "",
            ]
        )
    return out.getvalue()
