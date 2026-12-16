# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Usage stats: chat and training are install-wide, API receipts per subject."""

import csv
import io
import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from typing import Any, Callable, Optional

from loggers import get_logger

from core.inference.model_ids import hf_cache_repo_id
from storage.api_usage_db import APP, canonical_api_subject
from storage.studio_db import chat_attachment_counts, get_connection
from utils.account_context import current_account_id
from utils.paths import studio_db_path

logger = get_logger(__name__)

# Gap that ends a session, so a thread reopened a week later is not a week-long chat.
SESSION_GAP_SECONDS = 30 * 60
MAX_DAILY_DAYS = 366
# Widest real UTC offset is 14h; anything beyond that is a bad client value.
MAX_TZ_OFFSET_MINUTES = 14 * 60
TOP_MODELS = 8
RECENT_RUNS = 5
# TTL even with an unchanged fingerprint, so a mid-stream chat still refreshes.
CACHE_TTL_SECONDS = 20.0

USAGE_CSV_COLUMNS = (
    "time",
    "date",
    "source",
    "model",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
)

# ((prompt, completion, total, cached), metadata) of one model call.
UsageCall = tuple[tuple[int, int, int, int], dict[str, Any]]
# (created_at_ms, source, model_id, prompt, completion, total, cached, its calls) per response.
UsageSink = Callable[[int, str, str, int, int, int, int, list[UsageCall]], None]

_cache_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] = {}


def _as_float(value: Any) -> Optional[float]:
    """float() overflows on huge JSON ints; one such counter must not 500 the panel."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except (OverflowError, ValueError):
            return None
        return number if number == number and number not in (float("inf"), float("-inf")) else None
    return None


def _as_int(value: Any) -> int:
    number = _as_float(value)
    if number is None or number < 0:
        return 0
    return int(number)


def _iso(day: date) -> str:
    return day.isoformat()


def _clean_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _resolve_zone(tz_name: str, tz_offset_minutes: int):
    """Prefer the IANA name: a fixed offset is wrong half the year and can shift dates."""
    if tz_name:
        try:
            return ZoneInfo(tz_name)
        except (ValueError, ZoneInfoNotFoundError, OSError):
            logger.debug("unknown timezone %r, falling back to fixed offset", tz_name)
    return timezone(timedelta(minutes = -tz_offset_minutes))


def _local_stamp(created_at_ms: int, zone) -> Optional[datetime]:
    """A client-supplied created_at outside datetime's range is dropped, not raised."""
    if created_at_ms <= 0:
        return None
    try:
        return datetime.fromtimestamp(created_at_ms / 1000, tz = zone).replace(tzinfo = None)
    except (ValueError, OverflowError, OSError):
        return None


def _streaks(days: set[date], today: date) -> dict[str, Any]:
    """Future-dated days are dropped so a skewed client clock cannot pad the longest streak."""
    days = {day for day in days if day <= today}
    if not days:
        return {"current": 0, "longest": 0, "lastActiveDay": None}

    ordered = sorted(days)
    longest = 1
    running = 1
    for previous, current in zip(ordered, ordered[1:]):
        running = running + 1 if current - previous == timedelta(days = 1) else 1
        longest = max(longest, running)

    last = ordered[-1]
    current_streak = 0
    if today - last <= timedelta(days = 1):
        current_streak = 1
        cursor = last
        while cursor - timedelta(days = 1) in days:
            cursor -= timedelta(days = 1)
            current_streak += 1

    return {"current": current_streak, "longest": longest, "lastActiveDay": _iso(last)}


def _row_model_id(model_id: str) -> str:
    # Only the snapshot folder itself merges: files and subfolders inside are other quants or checkpoints.
    if model_id.replace("\\", "/").rstrip("/").split("/")[-2:-1] == ["snapshots"]:
        return hf_cache_repo_id(model_id) or model_id
    return model_id


def _model_label(model_id: str) -> str:
    cleaned = model_id.strip().replace("\\", "/").rstrip("/")
    return _row_model_id(cleaned).split("/")[-1] or cleaned


class _MessageFold:
    def __init__(self) -> None:
        self.threads: set[str] = set()
        self.messages = 0
        self.user_messages = 0
        self.assistant_messages = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cached_tokens = 0
        self.tool_calls = 0
        self.attachments = 0
        self.session_seconds = 0.0
        self.longest_chat: dict[str, Any] = {
            "threadId": None,
            "title": None,
            "seconds": 0.0,
            "messages": 0,
        }
        self.by_day: dict[date, dict[str, Any]] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.speed_samples: list[float] = []
        self.best_speed = 0.0
        self.best_speed_model: Optional[str] = None
        self.response_ms: list[float] = []
        self.first_token_ms: list[float] = []

    def note_model(self, model_id: str, tokens: int) -> None:
        model_id = _row_model_id(model_id)
        entry = self.models.setdefault(
            model_id, {"id": model_id, "label": _model_label(model_id), "messages": 0, "tokens": 0}
        )
        entry["messages"] += 1
        entry["tokens"] += tokens

    def note_day(self, day: date, tokens: int, thread_id: str) -> None:
        bucket = self.by_day.setdefault(day, {"tokens": 0, "messages": 0, "threads": set()})
        bucket["tokens"] += tokens
        bucket["messages"] += 1
        bucket["threads"].add(thread_id)


class _ApiUsageFold:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cached_tokens = 0
        self.by_day: dict[date, int] = {}
        self.requests_by_day: dict[date, int] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.requests = 0
        self.app_prompt_tokens = 0
        self.app_completion_tokens = 0
        self.app_tokens = 0


def _fold_api_usage(
    conn,
    zone,
    subject: str,
    on_usage: Optional[UsageSink] = None,
) -> _ApiUsageFold:
    fold = _ApiUsageFold()
    rows = conn.execute(
        """
        SELECT model, prompt_tokens, completion_tokens, total_tokens, created_at,
               origin, cached_tokens
        FROM api_usage_events
        WHERE subject = ?
        ORDER BY created_at
        """,
        (subject,),
    )
    for row in rows:
        prompt_tokens = _as_int(row["prompt_tokens"])
        completion_tokens = _as_int(row["completion_tokens"])
        total_tokens = _as_int(row["total_tokens"])
        cached_tokens = _as_int(row["cached_tokens"])
        fold.prompt_tokens += prompt_tokens
        fold.completion_tokens += completion_tokens
        # Keep the provider's total even when it differs from the input/output sum.
        fold.total_tokens += total_tokens
        fold.cached_tokens += cached_tokens
        in_app = row["origin"] == APP
        if in_app:
            fold.app_prompt_tokens += prompt_tokens
            fold.app_completion_tokens += completion_tokens
            fold.app_tokens += total_tokens
        else:
            fold.requests += 1

        created_at = _as_int(row["created_at"])
        stamp = _local_stamp(created_at, zone)
        if stamp is not None:
            day = stamp.date()
            fold.by_day[day] = fold.by_day.get(day, 0) + total_tokens
            if not in_app:
                fold.requests_by_day[day] = fold.requests_by_day.get(day, 0) + 1

        model_id = _clean_str(row["model"])
        if on_usage is not None:
            on_usage(
                created_at,
                APP if in_app else "api",
                model_id,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                _as_int(row["cached_tokens"]),
                [],
            )
        if model_id:
            model_id = _row_model_id(model_id)
            model = fold.models.setdefault(
                model_id,
                {"id": model_id, "label": _model_label(model_id), "messages": 0, "tokens": 0},
            )
            # One terminal API request counts as one model response.
            model["messages"] += 1
            model["tokens"] += total_tokens
    return fold


def _merge_api_activity(chat: _MessageFold, api: _ApiUsageFold) -> None:
    for day, tokens in api.by_day.items():
        bucket = chat.by_day.setdefault(day, {"tokens": 0, "messages": 0, "threads": set()})
        bucket["tokens"] += tokens
        bucket["apiRequests"] = bucket.get("apiRequests", 0) + api.requests_by_day.get(day, 0)
    for model_id, api_model in api.models.items():
        model = chat.models.setdefault(
            model_id,
            {"id": model_id, "label": api_model["label"], "messages": 0, "tokens": 0},
        )
        model["messages"] += api_model["messages"]
        model["tokens"] += api_model["tokens"]


def _usage_role(role: str) -> str:
    return role if role in ("user", "assistant", "system", "tool") else "other"


_FORK_ANCESTRY = """
    WITH RECURSIVE ancestry(tid, mid, source, original) AS (
        SELECT id, fork_boundary_message_id, forked_from_thread_id, forked_from_message_id
        FROM chat_threads WHERE fork_boundary_message_id IS NOT NULL
        UNION
        SELECT a.tid, m.parent_id, a.source, p.parent_id FROM ancestry a
        JOIN chat_messages m ON m.id = a.mid AND m.thread_id = a.tid
        LEFT JOIN chat_messages p ON p.id = a.original AND p.thread_id = a.source
        WHERE m.parent_id IS NOT NULL
    )
"""


def _fork_origin(mid, clones):
    seen = set()
    while mid in clones and mid not in seen:
        seen.add(mid)
        mid = clones[mid][0]
    return mid


def _fork_clones(
    conn,
    deleting: Optional[set[str]] = None,
    pruned: Optional[set[str]] = None,
):
    # Walking every chat's ancestry is slow, and only forks need it.
    if not conn.execute(
        "SELECT 1 FROM chat_threads WHERE forked_from_thread_id IS NOT NULL "
        "UNION ALL SELECT 1 FROM chat_usage_links LIMIT 1"
    ).fetchone():
        return {}, {}
    clones = {}
    sources = {}
    keepers = {}
    children = {}
    removed_copies = set()
    for mid, thread, source, stamp, role, prior, original, archived in conn.execute(
        _FORK_ANCESTRY
        + """
        SELECT m.id, m.thread_id, t.forked_from_thread_id, m.created_at, m.role, c.usage_id,
               CASE WHEN c.usage_id IS NOT NULL THEN
                   (SELECT id FROM chat_messages WHERE id = c.usage_id)
               WHEN p.id IS NOT NULL THEN p.id
               ELSE
                   (SELECT s.id FROM chat_messages s WHERE s.thread_id = t.forked_from_thread_id
                    AND s.created_at = m.created_at AND s.role = m.role ORDER BY s.id LIMIT 1)
               END,
               CASE WHEN c.usage_id IS NOT NULL THEN
                   (SELECT usage_id FROM chat_usage_history WHERE usage_id = c.usage_id)
               ELSE
                   (SELECT a.usage_id FROM chat_usage_history a WHERE a.thread_id = t.forked_from_thread_id
                    AND a.created_at = m.created_at AND a.role = m.role ORDER BY a.usage_id LIMIT 1)
               END
        FROM chat_threads t JOIN chat_messages m ON m.thread_id = t.id
        LEFT JOIN chat_usage_links c ON c.message_id = m.id
        LEFT JOIN ancestry f ON f.tid = m.thread_id AND f.mid = m.id
        LEFT JOIN chat_messages p ON p.id = f.original AND p.thread_id = f.source
            AND p.created_at = m.created_at AND p.role = m.role
        WHERE c.usage_id IS NOT NULL OR (t.forked_from_thread_id IS NOT NULL AND (
            (t.fork_boundary_message_id IS NULL AND m.created_at < t.created_at)
            OR f.mid IS NOT NULL))
        ORDER BY m.thread_id
        """
    ):
        usage_id = original or archived
        if not usage_id:
            owner, usage_id = keepers.setdefault(prior or (source, stamp, role), (thread, mid))
            if owner == thread:
                if prior:
                    sources[mid] = prior
                continue
        clones[mid] = (usage_id, not original and bool(archived))
        if deleting:
            children.setdefault(usage_id, []).append(mid)
            if thread in deleting and (pruned is None or mid in pruned):
                removed_copies.add(mid)

    inherited = [(mid, _fork_origin(mid, clones)) for mid in removed_copies]
    for mid in list(children):
        if mid not in children or (pruned is not None and mid not in pruned):
            continue
        if mid in clones and mid not in removed_copies:
            continue
        origin = _fork_origin(mid, clones)
        live = conn.execute(
            "SELECT thread_id, metadata_json FROM chat_messages WHERE id = ?", (origin,)
        ).fetchone()
        if mid == origin and (not live or live[0] not in deleting):
            continue
        usage_id = (live and _usage_source(live[1])) or sources.get(origin, origin)
        pending = [mid]
        while pending:
            for child in children.pop(pending.pop(), ()):
                inherited.append((child, usage_id))
                pending.append(child)
    if inherited:
        conn.executemany(
            "INSERT OR REPLACE INTO chat_usage_links (message_id, usage_id) VALUES (?, ?)",
            inherited,
        )
    return clones, sources


_USAGE_FIELDS = {
    "contextUsage": (
        "priorToolInput",
        "priorToolCache",
        "promptTokens",
        "completionTokens",
        "totalTokens",
        "cachedTokens",
        "cacheWriteTokens",
        "cacheWriteHourTokens",
        "contextTokens",
        "largestPromptTokens",
    ),
    "researchUsage": (
        "promptTokens",
        "completionTokens",
        "totalTokens",
        "cachedTokens",
        "cacheWriteTokens",
        "cacheWriteHourTokens",
    ),
    "serverTimings": ("prompt_n", "cache_n", "predicted_n"),
    "timing": (
        "tokenCount",
        "toolCallCount",
        "tokensPerSecond",
        "totalStreamTime",
        "firstTokenTime",
    ),
}


def _usage_source(raw: Optional[str]) -> Optional[str]:
    if not raw or "usageSourceId" not in raw:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None
    return _clean_str(data.get("usageSourceId")) if isinstance(data, dict) else None


def _restored_source(conn, raw, clones):
    source = _usage_source(raw)
    if not source:
        return None
    link = conn.execute(
        "SELECT usage_id FROM chat_usage_links WHERE message_id = ?", (source,)
    ).fetchone()
    return _fork_origin(link[0] if link else source, clones)


def _usage_owner(conn, source: str):
    return conn.execute(
        """SELECT m.thread_id, t.pair_id, m.created_at FROM chat_messages m
           JOIN chat_threads t ON t.id = m.thread_id WHERE m.id = ?1
           UNION ALL SELECT thread_id, pair_id, created_at FROM chat_usage_history
           WHERE usage_id = ?1 LIMIT 1""",
        (source,),
    ).fetchone()


def _metadata_dict(metadata: dict[str, Any], name: str) -> dict[str, Any]:
    found = metadata.get(name)
    return found if isinstance(found, dict) else {}


def _reply_model_id(metadata: dict[str, Any]) -> str:
    return (
        _clean_str(_metadata_dict(metadata, "responseDetails").get("responseModelId"))
        or _clean_str(_metadata_dict(metadata, "contextUsage").get("modelId"))
        or _clean_str(_metadata_dict(metadata, "modelStamp").get("modelId"))
    )


def picked_model_id(metadata: dict[str, Any]) -> str:
    for name in ("responseDetails", "contextUsage", "modelStamp"):
        picked = _clean_str(_metadata_dict(metadata, name).get("modelId"))
        if picked.startswith("external::"):
            return picked
    return ""


def reply_provider(metadata: dict[str, Any]) -> dict[str, str]:
    details = {
        **_metadata_dict(metadata, "modelStamp"),
        **_metadata_dict(metadata, "responseDetails"),
    }
    kind = _clean_str(details.get("providerType"))
    if kind == "local":
        return {}
    found = {key: _clean_str(details.get(key)) for key in ("providerId", "providerName")}
    if not found["providerId"] and (picked := picked_model_id(metadata)):
        found["providerId"] = picked.split("::")[1]
    if not (kind or found["providerId"]):
        return {}
    return {key: value for key, value in {"providerType": kind, **found}.items() if value}


def _reply_finish(metadata: Any, created_at: int) -> int:
    details = metadata.get("responseDetails") if isinstance(metadata, dict) else None
    if not isinstance(details, dict) or created_at <= 0:
        return 0
    finish = _as_int(details.get("finishedAt"))
    # A resumed reply can span an idle break. startedAt can predate a continued reply's row.
    valid = (
        0 < finish - created_at <= SESSION_GAP_SECONDS * 1000
        and _as_int(details.get("startedAt")) <= finish
    )
    return finish if valid else 0


def _usage_json(raw: Optional[str], created_at: int) -> Optional[str]:
    try:
        metadata = json.loads(raw) if raw else None
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(metadata, dict):
        return None
    usage = {}
    if finish := _reply_finish(metadata, created_at):
        usage["responseDetails"] = {"finishedAt": finish}
    for name, fields in _USAGE_FIELDS.items():
        data = metadata.get(name)
        if isinstance(data, dict):
            usage[name] = {k: data[k] for k in fields if _as_float(data.get(k)) is not None}
    if model := _reply_model_id(metadata):
        usage.setdefault("contextUsage", {})["modelId"] = model
    if _metadata_dict(metadata, "contextUsage").get("speed") == "fast":
        usage["contextUsage"]["speed"] = "fast"
    if provider := reply_provider(metadata):
        picked = picked_model_id(metadata)
        details = usage.setdefault("responseDetails", {})
        details.update(provider, **({"modelId": picked} if picked else {}))
    if "researchUsage" in usage:
        report = metadata["researchUsage"]
        for key in ("modelId", "providerId", "providerName", "providerType", "speed"):
            usage["researchUsage"][key] = _clean_str(report.get(key))
    return json.dumps(usage, separators = (",", ":"))


def _token_counts(usage, server, timing):
    # llama.cpp's prompt_n excludes cache hits, unlike contextUsage.
    prompt = _as_int(usage.get("promptTokens")) or (
        _as_int(server.get("prompt_n")) + _as_int(server.get("cache_n"))
    )
    completion = (
        _as_int(usage.get("completionTokens"))
        or _as_int(server.get("predicted_n"))
        or _as_int(timing.get("tokenCount"))
    )
    total = _as_int(usage.get("totalTokens")) or prompt + completion
    cached = _as_int(usage.get("cachedTokens")) or _as_int(server.get("cache_n"))
    prior = _as_int(usage.get("priorToolInput"))
    return prompt + prior, completion, total + prior, cached + _as_int(usage.get("priorToolCache"))


def _usage_parts(metadata: dict[str, Any]) -> list[tuple[str, tuple[int, ...], list[UsageCall]]]:
    """Calls to one model share a part, but keep their own counts: each is priced by itself."""
    model = _reply_model_id(metadata)
    names = ("contextUsage", "serverTimings", "timing", "researchUsage")
    *reply, report = (_metadata_dict(metadata, name) for name in names)
    call = (_token_counts(*reply), metadata)
    if not report:
        return [(model, call[0], [call])]
    report_model = _clean_str(report.get("modelId"))
    details = {"contextUsage": report, "responseDetails": {**report, "modelId": ""}}
    report_call = (_token_counts(report, {}, {}), details)
    if _row_model_id(model) == _row_model_id(report_model):
        counts = tuple(map(sum, zip(call[0], report_call[0])))
        return [(report_model, counts, [call, report_call])]
    return [(model, call[0], [call]), (report_model, report_call[0], [report_call])]


def _better_usage(first, second):
    if not first or not second or first == second:
        return first or second

    def rank(data):
        usage = data.get("contextUsage", {})
        server = data.get("serverTimings", {})
        timing = data.get("timing", {})
        prompt, completion, total, cached = map(
            sum, zip(*(counts for _, counts, _ in _usage_parts(data)))
        )
        # timing.tokenCount can be a character-based estimate, even on an interrupted reply.
        reported = _as_int(usage.get("completionTokens")) or _as_int(server.get("predicted_n"))
        return (
            bool(reported or _as_int(usage.get("totalTokens"))),
            bool(prompt),
            total,
            completion,
            cached,
            bool(usage.get("modelId")),
            len(timing),
            bool(reply_provider(data)),
        )

    # A partial backup may have the finish but lack the best token counters.
    a, b = json.loads(first), json.loads(second)
    best = max(a, b, key = rank)
    finish = max(data.get("responseDetails", {}).get("finishedAt", 0) for data in (a, b))
    if finish:
        best.setdefault("responseDetails", {})["finishedAt"] = finish
    return json.dumps(best, separators = (",", ":"))


def archive_chat_usage(
    conn,
    thread_ids: set[str],
    pruned: Optional[set[str]] = None,
) -> None:
    if not thread_ids:
        return
    clones, sources = _fork_clones(conn, thread_ids, pruned)
    kept = {source: mid for mid, source in sources.items()}
    conn.create_function("better_usage", 2, _better_usage)
    conn.executemany(
        "DELETE FROM chat_usage_history WHERE thread_id = ? AND usage_id IS NULL AND EXISTS "
        "(SELECT 1 FROM chat_threads WHERE id = ?)",
        ((tid, tid) for tid in thread_ids),
    )

    def events():
        timelines = None
        for tid in sorted(thread_ids):
            counted = inherited = False
            for mid, pair, role, stamp, raw, attachments in conn.execute(
                """
                SELECT m.id, t.pair_id, m.role, m.created_at, m.metadata_json,
                       (SELECT COUNT(*) FROM chat_attachment_inventory WHERE message_id = m.id)
                FROM chat_messages m JOIN chat_threads t ON t.id = m.thread_id
                WHERE m.thread_id = ?1
                  AND (?2 IS NULL OR m.id IN (SELECT value FROM json_each(?2)))
                ORDER BY m.created_at
                """,
                (tid, json.dumps(sorted(pruned)) if pruned is not None else None),
            ):
                if mid in clones:
                    inherited |= clones[mid][1]
                    continue
                source = _restored_source(conn, raw, clones)
                timeline = timelines.get(tid) if timelines else None
                usage = _usage_json(raw, stamp) if role == "assistant" else None
                if source and source != mid:
                    if timelines is None:
                        timelines, _, _, owners = _restored_usage(conn, clones, kept)
                        conn.executemany(
                            "UPDATE chat_usage_history SET thread_id = ?, pair_id = ? WHERE thread_id = ?",
                            ((owner, group, key) for key, (owner, group) in timelines.items()),
                        )
                    timeline = timelines.get(tid)
                    keeper = kept.get(source)
                    if keeper and keeper != mid and usage:
                        current = conn.execute(
                            "SELECT metadata_json FROM chat_messages WHERE id = ?", (keeper,)
                        ).fetchone()[0]
                        usage = _better_usage(_usage_json(current, stamp), usage)
                    if owner := _usage_owner(conn, keeper or source) or owners.get(source):
                        timeline = timelines.get(owner[0], owner[:2])
                        stamp = owner[2]
                counted = True
                yield (
                    source or sources.get(mid, mid),
                    *(timeline or (tid, pair)),
                    _usage_role(role),
                    stamp,
                    usage,
                    attachments,
                )
            if inherited and not counted:
                yield None, tid, pair, None, 0, None, 0

    conn.executemany(
        """INSERT INTO chat_usage_history
           (usage_id, thread_id, pair_id, role, created_at, usage_json, attachments)
           VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(usage_id) DO UPDATE SET
           usage_json = better_usage(chat_usage_history.usage_json, excluded.usage_json)""",
        events(),
    )


def _restored_usage(conn, clones, kept):
    seen = {}
    timelines = {}
    duplicates = set()
    snapshots = {}

    def root(thread, group):
        while thread in timelines:
            parent = timelines[thread]
            timelines[thread] = timelines.get(parent[0], parent)
            thread, group = timelines[thread]
        return thread, group

    for mid, tid, pair, role, raw, stamp, inherited in conn.execute(
        _FORK_ANCESTRY
        + """SELECT m.id, m.thread_id, t.pair_id, m.role, m.metadata_json, m.created_at,
                  (t.id, m.id) IN (SELECT tid, mid FROM ancestry) AS inherited
           FROM chat_messages m JOIN chat_threads t ON t.id = m.thread_id
           WHERE instr(m.metadata_json, '"usageSourceId"') > 0
           ORDER BY inherited, COUNT(*) OVER (PARTITION BY m.thread_id) DESC, m.thread_id, m.created_at, m.id"""
    ):
        if mid in clones or not (source := _restored_source(conn, raw, clones)) or source == mid:
            continue
        if role == "assistant":
            snapshots[source] = _better_usage(snapshots.get(source), _usage_json(raw, stamp))
        if source in kept and kept[source] != mid:
            duplicates.add(mid)
            continue
        owner = seen.get(source) or _usage_owner(conn, source)
        if owner:
            duplicates.add(mid)
            if inherited:
                continue
            current = root(tid, pair)[0]
            target = root(*owner[:2])
            if current != target[0]:
                timelines[current] = target
        seen.setdefault(source, (tid, pair, stamp))
    for tid in timelines:
        timelines[tid] = root(tid, None)
    return timelines, duplicates, snapshots, seen


class _ChatDuration:
    def __init__(self) -> None:
        self.previous: Optional[int] = None
        self.covered_until = 0
        self.milliseconds = 0

    def add(self, created_at: int, finish: int) -> None:
        # Sessions still split on creation gaps, even after a long reply.
        if self.previous is None or created_at - self.previous > SESSION_GAP_SECONDS * 1000:
            self.covered_until = created_at
        self.previous = created_at
        end = max(created_at, finish, self.covered_until)
        self.milliseconds += end - self.covered_until
        self.covered_until = end


def _fold_messages(
    conn,
    zone,
    on_usage: Optional[UsageSink] = None,
) -> _MessageFold:
    fold = _MessageFold()
    clones, sources = _fork_clones(conn)
    attachments = chat_attachment_counts(conn)
    kept = {source: mid for mid, source in sources.items()}
    timelines, duplicates, snapshots, _ = _restored_usage(conn, clones, kept)
    rows = conn.execute(
        """
        SELECT m.id, m.thread_id, m.role, m.metadata_json, m.created_at,
               t.title, t.pair_id, 0 AS attachments, h.usage_json AS prior, m.id AS usage_id
        FROM chat_messages m LEFT JOIN chat_threads t ON t.id = m.thread_id
        LEFT JOIN chat_usage_history h ON h.usage_id = m.id
        UNION ALL
        SELECT NULL, thread_id, role, usage_json, created_at, NULL, pair_id, attachments, NULL, usage_id
        FROM chat_usage_history
        WHERE (usage_id IS NOT NULL AND usage_id NOT IN (SELECT id FROM chat_messages))
           OR (usage_id IS NULL AND thread_id NOT IN (SELECT id FROM chat_threads))
        ORDER BY thread_id, created_at
        """
    )

    current_thread: Optional[str] = None
    thread_title: Optional[str] = None
    thread_messages = 0
    live = _ChatDuration()
    lifetime = _ChatDuration()
    merged = {owner: [] for owner, _ in timelines.values()}

    def close_thread() -> None:
        if current_thread is None:
            return
        fold.session_seconds += lifetime.milliseconds / 1000
        thread_seconds = live.milliseconds / 1000
        if thread_seconds > fold.longest_chat["seconds"]:
            fold.longest_chat = {
                "threadId": current_thread,
                "title": thread_title,
                "seconds": thread_seconds,
                "messages": thread_messages,
            }

    for row in rows:
        thread_id = row["thread_id"]
        created_at = _as_int(row["created_at"])
        if thread_id != current_thread:
            close_thread()
            current_thread = thread_id
            thread_messages = 0
            live = _ChatDuration()
            lifetime = _ChatDuration()

        # Compare-mode panes share a pair_id and show as one conversation.
        owner, pair = timelines.get(thread_id, (thread_id, row["pair_id"]))
        conversation_id = pair or owner

        duplicate = row["id"] in duplicates
        if not duplicate:
            fold.threads.add(conversation_id)

        if row["role"] is None or row["id"] in clones:
            continue

        role = row["role"]
        metadata: Any = None
        if role == "assistant":
            raw_metadata = row["metadata_json"]
            if not duplicate and (row["prior"] or snapshots):
                source = _restored_source(conn, raw_metadata, clones) or sources.get(
                    row["id"], row["usage_id"]
                )
                alternative = _better_usage(row["prior"], snapshots.get(source))
                if alternative:
                    raw_metadata = _better_usage(_usage_json(raw_metadata, created_at), alternative)
            if raw_metadata:
                try:
                    metadata = json.loads(raw_metadata)
                except (ValueError, TypeError, RecursionError):
                    metadata = None

        finish = _reply_finish(metadata, created_at)
        archived = row["id"] is None
        if not archived:
            thread_title = row["title"]
            thread_messages += 1
            live.add(created_at, finish)
        if duplicate:
            continue
        if owner in merged:
            merged[owner].append((created_at, finish))
        else:
            lifetime.add(created_at, finish)
        fold.messages += 1

        stamp = _local_stamp(created_at, zone)
        if role == "user":
            fold.user_messages += 1
        elif role == "assistant":
            fold.assistant_messages += 1

        fold.attachments += row["attachments"] if archived else attachments.get(row["id"], 0)

        message_tokens = 0
        if isinstance(metadata, dict):
            timing = metadata.get("timing")
            timing = timing if isinstance(timing, dict) else {}
            fold.tool_calls += _as_int(timing.get("toolCallCount"))
            parts = _usage_parts(metadata)
            for model_id, counts, calls in parts:
                prompt_tokens, completion_tokens, total_tokens, cached_tokens = counts
                fold.prompt_tokens += prompt_tokens
                fold.completion_tokens += completion_tokens
                fold.total_tokens += total_tokens
                fold.cached_tokens += cached_tokens
                message_tokens += total_tokens
                if model_id:
                    fold.note_model(model_id, total_tokens)
                if on_usage is not None:
                    on_usage(created_at, "chat", model_id, *counts, calls)

            speed = _as_float(timing.get("tokensPerSecond"))
            # llama.cpp reports absurd rates on no-op turns.
            if speed is not None and 0 < speed < 100_000:
                fold.speed_samples.append(speed)
                if speed > fold.best_speed:
                    fold.best_speed = speed
                    fold.best_speed_model = _model_label(parts[0][0]) if parts[0][0] else None

            stream_ms = _as_float(timing.get("totalStreamTime"))
            if stream_ms is not None and stream_ms > 0:
                fold.response_ms.append(stream_ms)
            # firstTokenTime is already an elapsed duration, not a timestamp.
            first_token = _as_float(timing.get("firstTokenTime"))
            if first_token is not None and first_token > 0:
                fold.first_token_ms.append(first_token)

        if stamp is not None:
            fold.note_day(stamp.date(), message_tokens, conversation_id)

    close_thread()
    for stamps in merged.values():
        duration = _ChatDuration()
        stamps.sort()
        for created_at, finish in stamps:
            duration.add(created_at, finish)
        fold.session_seconds += duration.milliseconds / 1000
    return fold


def _daily_series(fold: _MessageFold, today: date, days: int) -> list[dict[str, Any]]:
    start = today - timedelta(days = days - 1)
    series: list[dict[str, Any]] = []
    for offset in range(days):
        day = start + timedelta(days = offset)
        bucket = fold.by_day.get(day)
        series.append(
            {
                "date": _iso(day),
                "tokens": int(bucket["tokens"]) if bucket else 0,
                "messages": int(bucket["messages"]) if bucket else 0,
                "chats": len(bucket["threads"]) if bucket else 0,
                "apiRequests": int(bucket.get("apiRequests", 0)) if bucket else 0,
            }
        )
    return series


def _superseded(prefix: str = "r.") -> str:
    """A continuation must exist, as resume_blocked alone also matches cancels; prefix must name the outer row."""
    return f"""
        {prefix}resume_blocked = 1
        AND EXISTS (
            SELECT 1 FROM training_runs continuation
            WHERE (
                continuation.resumed_from_run_id = {prefix}id
                OR (
                    continuation.resumed_from_run_id IS NULL
                    AND {prefix}output_dir IS NOT NULL
                    AND continuation.output_dir = {prefix}output_dir
                    AND continuation.started_at > {prefix}started_at
                )
            )
            AND continuation.id <> {prefix}id
            AND COALESCE(continuation.final_step, 0)
                >= COALESCE({prefix}final_step, 0)
        )
    """


def _training_stats(conn) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT COUNT(*) AS runs,
               SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed,
               SUM(COALESCE(duration_seconds, 0)) AS seconds,
               COUNT(DISTINCT model_name) AS models,
               COUNT(DISTINCT dataset_name) AS datasets,
               MIN(final_loss) AS best_loss
        FROM training_runs
        """
    ).fetchone()

    # Only resume-superseded runs are dropped; cancelled runs keep their work.
    steps = conn.execute(
        f"SELECT COALESCE(SUM(r.final_step), 0) FROM training_runs r WHERE NOT ({_superseded()})"
    ).fetchone()[0]

    # num_tokens is a running total, so take each run's final value rather than summing.
    tokens = conn.execute(
        f"""
        SELECT COALESCE(SUM(run_tokens), 0) FROM (
            SELECT MAX(m.num_tokens) AS run_tokens
            FROM training_metrics m
            JOIN training_runs r ON r.id = m.run_id
            WHERE NOT ({_superseded("r.")})
            GROUP BY m.run_id
        )
        """
    ).fetchone()[0]

    recent = conn.execute(
        """
        SELECT id, display_name, model_name, dataset_name,
               status, final_loss, final_step, duration_seconds, started_at
        FROM training_runs
        ORDER BY started_at DESC
        LIMIT ?
        """,
        (RECENT_RUNS,),
    ).fetchall()

    return {
        "runs": _as_int(row["runs"]),
        "completed": _as_int(row["completed"]),
        "steps": _as_int(steps),
        "tokens": _as_int(tokens),
        "seconds": _as_float(row["seconds"]) or 0.0,
        "models": _as_int(row["models"]),
        "datasets": _as_int(row["datasets"]),
        "bestLoss": _as_float(row["best_loss"]),
        "recent": [
            {
                "id": item["id"],
                "name": _clean_str(item["display_name"]) or _model_label(item["model_name"] or ""),
                "modelLabel": _model_label(item["model_name"] or ""),
                "datasetLabel": _model_label(item["dataset_name"] or ""),
                "status": item["status"],
                "finalLoss": _as_float(item["final_loss"]),
                "steps": _as_int(item["final_step"]),
                "seconds": _as_float(item["duration_seconds"]) or 0.0,
                "startedAt": item["started_at"],
            }
            for item in recent
        ],
    }


def _fingerprint(conn, subject: str) -> tuple:
    message_row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(created_at), 0) FROM chat_messages"
    ).fetchone()
    run_row = conn.execute(
        "SELECT COUNT(*), COALESCE(MAX(started_at), '') FROM training_runs"
    ).fetchone()
    api_row = conn.execute(
        """
        SELECT COUNT(*), COALESCE(MAX(created_at), 0)
        FROM api_usage_events
        WHERE subject = ?
        """,
        (subject,),
    ).fetchone()
    archived = conn.execute("SELECT COUNT(*) FROM chat_usage_history").fetchone()[0]
    return (
        message_row[0],
        message_row[1],
        archived,
        run_row[0],
        run_row[1],
        subject,
        api_row[0],
        api_row[1],
    )


def compute_profile_stats(
    days: int = MAX_DAILY_DAYS,
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    *,
    subject: str = "",
) -> dict[str, Any]:
    """An empty subject sees no API receipts (fail-closed); chat and training history is install-wide."""
    days = max(1, min(int(days), MAX_DAILY_DAYS))
    tz_offset_minutes = max(
        -MAX_TZ_OFFSET_MINUTES, min(int(tz_offset_minutes), MAX_TZ_OFFSET_MINUTES)
    )
    zone = _resolve_zone(tz_name, tz_offset_minutes)
    subject = canonical_api_subject(subject)
    conn = get_connection()
    try:
        # The path is in the fingerprint, so a reused account id cannot read another database.
        fingerprint = (
            str(studio_db_path()),
            _fingerprint(conn, subject),
            days,
            tz_offset_minutes,
            tz_name,
        )
        now = time.monotonic()
        account_id = current_account_id()
        with _cache_lock:
            cached = _cache.get(account_id)
            if (
                cached is not None
                and cached["fingerprint"] == fingerprint
                and cached["expires_at"] > now
            ):
                return cached["payload"]

        started = time.perf_counter()
        fold = _fold_messages(conn, zone)
        api_fold = _fold_api_usage(conn, zone, subject)
        _merge_api_activity(fold, api_fold)
        training = _training_stats(conn)

        # 'Today' must use the same zone as the buckets or streaks drift by a day.
        today = (_local_stamp(int(time.time() * 1000), zone) or datetime.now()).date()
        streak = _streaks(set(fold.by_day.keys()), today)
        daily = _daily_series(fold, today, days)

        # Ignore future days so a skewed client clock cannot name a peak outside the chart.
        past_days = {day: bucket for day, bucket in fold.by_day.items() if day <= today}
        peak_day = max(past_days.items(), key = lambda item: item[1]["tokens"], default = None)
        models = sorted(
            fold.models.values(), key = lambda item: (item["tokens"], item["messages"]), reverse = True
        )[:TOP_MODELS]

        speed_samples = fold.speed_samples
        payload = {
            "generatedAt": int(time.time() * 1000),
            "days": days,
            "totals": {
                "threads": len(fold.threads),
                "messages": fold.messages,
                "userMessages": fold.user_messages,
                "assistantMessages": fold.assistant_messages,
                "promptTokens": fold.prompt_tokens + api_fold.prompt_tokens,
                "completionTokens": fold.completion_tokens + api_fold.completion_tokens,
                "totalTokens": fold.total_tokens + api_fold.total_tokens,
                "chatPromptTokens": fold.prompt_tokens,
                "chatCompletionTokens": fold.completion_tokens,
                "chatTokens": fold.total_tokens,
                "apiPromptTokens": api_fold.prompt_tokens - api_fold.app_prompt_tokens,
                "apiCompletionTokens": api_fold.completion_tokens - api_fold.app_completion_tokens,
                "apiTokens": api_fold.total_tokens - api_fold.app_tokens,
                "appTokens": api_fold.app_tokens,
                "apiCachedTokens": api_fold.cached_tokens,
                "cachedTokens": fold.cached_tokens + api_fold.cached_tokens,
                "toolCalls": fold.tool_calls,
                "attachments": fold.attachments,
                "activeDays": len(past_days),
                "chatSeconds": round(fold.session_seconds),
            },
            "streak": streak,
            "peakDay": (
                {"date": _iso(peak_day[0]), "tokens": int(peak_day[1]["tokens"])}
                if peak_day and peak_day[1]["tokens"] > 0
                else None
            ),
            "longestChat": (
                {
                    "threadId": fold.longest_chat["threadId"],
                    "title": fold.longest_chat["title"],
                    "seconds": round(fold.longest_chat["seconds"]),
                    "messages": fold.longest_chat["messages"],
                }
                if fold.longest_chat["seconds"] > 0
                else None
            ),
            "daily": daily,
            "models": models,
            "speed": {
                "averageTokensPerSecond": (
                    sum(speed_samples) / len(speed_samples) if speed_samples else None
                ),
                "bestTokensPerSecond": fold.best_speed or None,
                "bestTokensPerSecondModel": fold.best_speed_model,
                "averageResponseMs": (
                    sum(fold.response_ms) / len(fold.response_ms) if fold.response_ms else None
                ),
                "averageFirstTokenMs": (
                    sum(fold.first_token_ms) / len(fold.first_token_ms)
                    if fold.first_token_ms
                    else None
                ),
                "samples": len(speed_samples),
            },
            "training": training,
        }

        logger.debug(
            "profile stats computed in %.1f ms (%d messages, %d API requests)",
            (time.perf_counter() - started) * 1000,
            fold.messages,
            api_fold.requests,
        )

        with _cache_lock:
            _cache[account_id] = {
                "fingerprint": fingerprint,
                "expires_at": time.monotonic() + CACHE_TTL_SECONDS,
                "payload": payload,
            }
        return payload
    finally:
        conn.close()


def invalidate_profile_stats_cache() -> None:
    with _cache_lock:
        _cache.pop(current_account_id(), None)


def _csv_text(value: str) -> str:
    """Model ids are client-supplied; a leading formula character would run in a spreadsheet."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def export_usage_csv(
    tz_offset_minutes: int = 0,
    tz_name: str = "",
    *,
    subject: str = "",
) -> str:
    """Same folds and scoping as compute_profile_stats, so totals match the Profile tab."""
    tz_offset_minutes = max(
        -MAX_TZ_OFFSET_MINUTES, min(int(tz_offset_minutes), MAX_TZ_OFFSET_MINUTES)
    )
    zone = _resolve_zone(tz_name, tz_offset_minutes)
    subject = canonical_api_subject(subject)
    rows: list[tuple[int, str, str, int, int, int, int]] = []

    def collect(*row) -> None:
        if row[3] or row[4] or row[5]:
            rows.append(row[:7])

    conn = get_connection()
    try:
        _fold_messages(conn, zone, on_usage = collect)
        _fold_api_usage(conn, zone, subject, on_usage = collect)
    finally:
        conn.close()
    rows.sort(key = lambda row: row[0])

    out = io.StringIO()
    writer = csv.writer(out, lineterminator = "\n")
    writer.writerow(USAGE_CSV_COLUMNS)
    for created_at, source, model_id, prompt, completion, total, cached in rows:
        stamp = _local_stamp(created_at, zone)
        writer.writerow(
            [
                stamp.strftime("%Y-%m-%d %H:%M:%S") if stamp else "",
                _iso(stamp.date()) if stamp else "",
                source,
                _csv_text(model_id),
                prompt,
                completion,
                total,
                cached,
            ]
        )
    return out.getvalue()
