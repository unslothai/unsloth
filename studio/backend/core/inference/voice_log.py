# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The voice decision log: one JSONL row per judge / filler / interject verdict, plus the outcome
the loop reports later. Rows hold only what training needs (the transcript the model got, its
verdict, the outcome, timing): no audio, no reply text, no paths."""

import json
import os
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core.inference.voice_models import MODELS

# /voice/judge reports ``finished`` against this bar unless the request sends its own.
JUDGE_SEND_THRESHOLD = 0.65

# A verdict is wrong when the outcome contradicts it; "restart" and a quiet filler have no observable error yet.
ERROR_KINDS: dict[str, dict[tuple[str, str], str]] = {
    "judge": {
        ("finished", "continued_quickly"): "finished_but_continued",
        ("hold", "flushed"): "held_but_flushed",
    },
    "interject": {
        ("ignore", "repeated"): "ignored_but_repeated",
        ("queue", "reasked"): "queued_but_reasked",
    },
    "filler": {("say", "echoed"): "echoed", ("say", "too_late"): "too_late"},
}

_LOCK = threading.Lock()
# (account, thread) deleted in this process: a decision still in flight then must not log its words again.
_DELETED: set[tuple[str, str]] = set()
_accounts: Optional[tuple[Path, dict[str, Optional[str]]]] = None


def log_dir() -> Path:
    try:
        from utils.paths.storage_roots import studio_root
        root = studio_root()
    except Exception:  # noqa: BLE001 - the legacy root is the fallback everywhere else too
        root = Path.home() / ".unsloth" / "studio"
    return Path(os.environ.get("UNSLOTH_VOICE_LOG_DIR") or (root / "voice"))


def log_path() -> Path:
    return log_dir() / "laya-log.jsonl"


def outcomes_path() -> Path:
    # Outcomes live in a side file keyed by row id and merge on read: an append never rewrites the
    # log under a concurrent judge call.
    return log_dir() / "laya-outcomes.jsonl"


def _append_locked(path: Path, row: dict) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(path, "a", encoding = "utf-8") as f:
        f.write(json.dumps(row, ensure_ascii = False) + "\n")


def _accounts_locked() -> dict[str, Optional[str]]:
    global _accounts
    path = log_path()
    if _accounts is None or _accounts[0] != path:
        _accounts = (path, {r["id"]: r.get("account") for r in _read_lines(path) if r.get("id")})
    return _accounts[1]


def _read_lines(path: Path) -> list[dict]:
    try:
        with open(path, encoding = "utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return []
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


TRACE_DIR_ENV = "UNSLOTH_VOICE_TRACE_DIR"


def trace_enabled() -> bool:
    return bool(os.environ.get(TRACE_DIR_ENV))


def append_trace(event: str, detail: Optional[dict], t: Optional[float]) -> bool:
    folder = os.environ.get(TRACE_DIR_ENV)
    if not folder:
        return False
    root = Path(folder)
    root.mkdir(parents = True, exist_ok = True)
    line = json.dumps({"at": time.time(), "t": t, "event": event, "detail": detail or {}})
    with open(root / "voice-trace.jsonl", "a", encoding = "utf-8") as f:
        f.write(line + "\n")
    return True


def judge_verdict(p_complete: float, threshold: Optional[float] = None) -> str:
    bar = JUDGE_SEND_THRESHOLD if threshold is None else threshold
    return "finished" if p_complete >= bar else "hold"


def append(
    model: str,
    inputs: dict,
    verdict: str,
    confidence: Optional[float],
    latency_ms: float,
    *,
    thread_id: Optional[str] = None,
    source: str = "app",
    account: Optional[str] = None,
) -> str:
    row_id = uuid.uuid4().hex
    row = {
        "id": row_id,
        "t": datetime.now(timezone.utc).isoformat(timespec = "milliseconds"),
        "model": model,
        "thread_id": thread_id or None,
        "source": source,
        "account": account,
        "input": inputs,
        "verdict": verdict,
        "confidence": None if confidence is None else round(float(confidence), 4),
        "latency_ms": round(float(latency_ms), 2),
        "outcome": None,
    }
    from utils.account_context import OWNER_ACCOUNT_ID

    with _LOCK:
        if thread_id and (account or OWNER_ACCOUNT_ID, str(thread_id)) in _DELETED:
            return row_id
        path = log_path()
        _append_locked(path, row)
        if _accounts is not None and _accounts[0] == path:
            _accounts[1][row_id] = account
    return row_id


def _owned_by(row: dict, account: Optional[str]) -> bool:
    from utils.account_context import OWNER_ACCOUNT_ID

    # ``None`` rows predate accounts and are the owner's.
    return account is None or (row.get("account") or OWNER_ACCOUNT_ID) == account


def set_outcome(
    row_id: str,
    outcome: str,
    detail: Optional[dict] = None,
    account: Optional[str] = None,
) -> bool:
    """Record what happened after ``row_id``; False when the row is gone or, with ``account``, not its."""
    row = {"id": row_id, "outcome": outcome, "detail": detail or None, "at": time.time()}
    # Under the lock delete_thread_rows takes, so an outcome racing a chat delete cannot leave its words behind.
    with _LOCK:
        accounts = _accounts_locked()
        if row_id not in accounts or not _owned_by({"account": accounts[row_id]}, account):
            return False
        _append_locked(outcomes_path(), row)
    return True


def read_rows(account: Optional[str] = None) -> list[dict]:
    """Every log row (with ``account``, only that account's) with its latest outcome merged in."""
    rows = [r for r in _read_lines(log_path()) if _owned_by(r, account)]
    outcomes: dict[str, dict] = {}
    for o in _read_lines(outcomes_path()):
        if o.get("id"):
            outcomes[o["id"]] = o
    for row in rows:
        o = outcomes.get(row.get("id", ""))
        if o:
            row["outcome"] = o.get("outcome")
            if isinstance(o.get("at"), (int, float)):
                row["outcome_t"] = datetime.fromtimestamp(o["at"], timezone.utc).isoformat(
                    timespec = "milliseconds"
                )
            if o.get("detail"):
                row["outcome_detail"] = o["detail"]
    return rows


def error_kind(row: dict) -> Optional[str]:
    outcome = row.get("outcome")
    if not outcome:
        return None
    return ERROR_KINDS.get(row.get("model", ""), {}).get((str(row.get("verdict")), str(outcome)))


def disagrees(row: dict) -> bool:
    return error_kind(row) is not None


def _percentile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def stats(rows: Optional[list[dict]] = None, account: Optional[str] = None) -> dict:
    rows = read_rows(account) if rows is None else rows
    per: dict[str, Any] = {}
    for model in MODELS:
        mine = [r for r in rows if r.get("model") == model]
        judged = [r for r in mine if r.get("outcome")]
        kinds = list(ERROR_KINDS[model].values())
        counts = {k: 0 for k in kinds}
        for r in judged:
            k = error_kind(r)
            if k:
                counts[k] += 1
        wrong = sum(counts.values())
        lat = [
            float(r["latency_ms"]) for r in mine if isinstance(r.get("latency_ms"), (int, float))
        ]
        per[model] = {
            "verdicts": len(mine),
            "with_outcome": len(judged),
            "accuracy": None if not judged else round((len(judged) - wrong) / len(judged), 4),
            "errors": counts,
            "latency_p50_ms": _percentile(lat, 0.5),
            "latency_p95_ms": _percentile(lat, 0.95),
        }
    try:
        size = log_path().stat().st_size + (
            outcomes_path().stat().st_size if outcomes_path().exists() else 0
        )
    except OSError:
        size = 0
    return {"models": per, "rows": len(rows), "log_bytes": size, "path": str(log_path())}


def _training_label(row: dict) -> str:
    """The label a trainer should learn for this row: the verdict when the outcome agreed with it, the
    corrected one when it did not."""
    model, verdict = row.get("model"), str(row.get("verdict"))
    wrong = disagrees(row)
    if model == "judge":
        finished = (verdict == "finished") != wrong
        return "complete" if finished else "incomplete"
    if model == "interject":
        return "restart" if wrong else verdict
    if model == "filler":
        return "none" if wrong else str((row.get("input") or {}).get("class") or verdict)
    return verdict


def _training_text(row: dict) -> str:
    inp = row.get("input") or {}
    return str(inp.get("text") or inp.get("utterance") or "")


def to_training_row(row: dict) -> dict:
    out = {
        "text": _training_text(row),
        "label": _training_label(row),
        "model": row.get("model"),
        "verdict": row.get("verdict"),
        "outcome": row.get("outcome"),
        "confidence": row.get("confidence"),
        "t": row.get("t"),
        "thread_id": row.get("thread_id"),
    }
    inp = row.get("input") or {}
    for key in ("prompt", "prev_q", "elapsed_s"):
        if key in inp:
            out[key] = inp[key]
    return out


def export_rows(
    rows: Optional[list[dict]] = None,
    *,
    model: str = "all",
    only: str = "disagreements",
    thread_id: Optional[str] = None,
    since: Optional[str] = None,
    mix: bool = False,
    rng: Optional[random.Random] = None,
    account: Optional[str] = None,
) -> list[dict]:
    rows = read_rows(account) if rows is None else rows
    if model != "all":
        rows = [r for r in rows if r.get("model") == model]
    if thread_id:
        rows = [r for r in rows if r.get("thread_id") == thread_id]
    if since:
        # A later outcome can turn an old decision into a disagreement: it counts as new.
        rows = [
            r for r in rows if max(str(r.get("t") or ""), str(r.get("outcome_t") or "")) >= since
        ]
    if only == "all":
        picked = rows
    else:
        picked = [r for r in rows if disagrees(r)]
        if mix:
            # One agreeing row per disagreement keeps a fine-tune from only ever seeing corrections.
            agreeing = [r for r in rows if r.get("outcome") and not disagrees(r)]
            draw = rng or random
            extra = draw.sample(agreeing, min(len(agreeing), len(picked))) if agreeing else []
            picked = sorted(picked + extra, key = lambda r: str(r.get("t") or ""))
    return [to_training_row(r) for r in picked]


def to_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii = False) + "\n" for r in rows)


def _rewrite(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding = "utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii = False) + "\n")
    os.replace(tmp, path)


def clear(account: Optional[str] = None) -> int:
    """Drop every row (with ``account``, only that account's) and their outcomes."""
    global _accounts
    with _LOCK:
        _accounts = None
        rows = _read_lines(log_path())
        keep = [r for r in rows if account is not None and not _owned_by(r, account)]
        if not keep:
            for p in (log_path(), outcomes_path()):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
        elif len(keep) != len(rows):
            kept = {r.get("id") for r in keep}
            _rewrite(log_path(), keep)
            if outcomes_path().exists():
                _rewrite(
                    outcomes_path(),
                    [o for o in _read_lines(outcomes_path()) if o.get("id") in kept],
                )
    return len(rows) - len(keep)


def delete_thread_rows(thread_ids, account: Optional[str] = None) -> int:
    """Drop the given chats' rows and their outcomes; with ``account``, only that account's (the log is shared)."""
    ids = {str(t) for t in thread_ids or [] if t}
    if not ids:
        return 0

    def doomed(r) -> bool:
        return r.get("thread_id") in ids and _owned_by(r, account)

    global _accounts
    with _LOCK:
        if account is not None:
            _DELETED.update((account, t) for t in ids)
        _accounts = None
        rows = _read_lines(log_path())
        keep = [r for r in rows if not doomed(r)]
        if len(keep) == len(rows):
            return 0
        gone = {r.get("id") for r in rows if doomed(r)}
        _rewrite(log_path(), keep)
        if outcomes_path().exists():
            _rewrite(
                outcomes_path(),
                [o for o in _read_lines(outcomes_path()) if o.get("id") not in gone],
            )
    return len(rows) - len(keep)
