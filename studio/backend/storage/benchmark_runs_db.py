# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Benchmark runs in studio.db, stored like training runs: one row per run, one row per
measurement. `kind` is the benchmark family (config sweeps today; llama-bench and quality
suites later), so the same tables carry every phase."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from storage.studio_db import get_connection

RESULT_COLUMNS = (
    "variant",
    "rep",
    "warmup",
    "prompt_index",
    "tps",
    "prompt_tps",
    "prompt_tokens",
    "gen_tokens",
    "ttft_ms",
    "wall_ms",
    "client_tps",
    "draft_n",
    "draft_accepted",
    "load_ms",
    "at",
    "streams",
    "stream",
    "turn",
    "tools",
    "cached_tokens",
)

# The wire shape is the frontend's camelCase; the table keeps snake_case like its siblings.
_RESULT_KEYS = {
    "variant": "variant",
    "rep": "rep",
    "warmup": "warmup",
    "prompt_index": "promptIndex",
    "tps": "tps",
    "prompt_tps": "promptTps",
    "prompt_tokens": "promptTokens",
    "gen_tokens": "genTokens",
    "ttft_ms": "ttftMs",
    "wall_ms": "wallMs",
    "client_tps": "clientTps",
    "draft_n": "draftN",
    "draft_accepted": "draftAccepted",
    "load_ms": "loadMs",
    "at": "at",
    "streams": "streams",
    "stream": "stream",
    "turn": "turn",
    "tools": "tools",
    "cached_tokens": "cachedTokens",
}

# Added after the table first shipped on this branch; a database that has it gets them added.
_ADDED_RESULT_COLUMNS = (
    ("streams", "INTEGER"),
    ("stream", "INTEGER"),
    ("turn", "INTEGER"),
    ("tools", "TEXT"),
    ("cached_tokens", "INTEGER"),
)


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_runs (
            id TEXT NOT NULL PRIMARY KEY,
            kind TEXT NOT NULL DEFAULT 'sweep',
            sweep TEXT NOT NULL,
            model TEXT NOT NULL,
            gguf_variant TEXT,
            kv TEXT,
            context INTEGER,
            config_json TEXT NOT NULL,
            meta_json TEXT NOT NULL,
            base_json TEXT NOT NULL,
            outcomes_json TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            finished_at INTEGER
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_benchmark_runs_created_at ON benchmark_runs(created_at)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS benchmark_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
            variant TEXT NOT NULL,
            rep INTEGER NOT NULL,
            warmup INTEGER NOT NULL DEFAULT 0,
            prompt_index INTEGER NOT NULL DEFAULT 0,
            tps REAL,
            prompt_tps REAL,
            prompt_tokens INTEGER,
            gen_tokens INTEGER,
            ttft_ms REAL,
            wall_ms REAL NOT NULL,
            client_tps REAL,
            draft_n INTEGER,
            draft_accepted INTEGER,
            load_ms REAL,
            at INTEGER NOT NULL,
            streams INTEGER,
            stream INTEGER,
            turn INTEGER,
            tools TEXT,
            cached_tokens INTEGER
        )
        """
    )
    have = {row[1] for row in conn.execute("PRAGMA table_info(benchmark_results)")}
    for name, kind in _ADDED_RESULT_COLUMNS:
        if name not in have:
            conn.execute(f"ALTER TABLE benchmark_results ADD COLUMN {name} {kind}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_benchmark_results_run ON benchmark_results(run_id, variant, rep)"
    )


def _loads(value: str | None, fallback: Any) -> Any:
    if value is None:
        return fallback
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii = False, separators = (",", ":"))


def _summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "kind": row["kind"],
        "sweep": row["sweep"],
        "model": row["model"],
        "ggufVariant": row["gguf_variant"],
        "kv": row["kv"],
        "context": row["context"],
        "config": _loads(row["config_json"], {}),
        "meta": _loads(row["meta_json"], {}),
        "base": _loads(row["base_json"], []),
        "outcomes": _loads(row["outcomes_json"], []),
        "createdAt": row["created_at"],
        "finishedAt": row["finished_at"],
    }


def _result_from_row(row: sqlite3.Row) -> dict[str, Any]:
    out = {key: row[col] for col, key in _RESULT_KEYS.items()}
    out["warmup"] = bool(row["warmup"])
    return out


def _result_params(run_id: str, result: dict[str, Any]) -> tuple:
    values: list[Any] = [run_id]
    for col in RESULT_COLUMNS:
        value = result.get(_RESULT_KEYS[col])
        values.append(int(bool(value)) if col == "warmup" else value)
    return tuple(values)


def _row_rate(rows: list[sqlite3.Row], concurrent: bool) -> float | None:
    if concurrent:
        # As the page's repSpanMs: a rep lasts from its first request's start to its last one's end,
        # and never less than its slowest stream's turns added up. A rep with a stream of unknown token count is left
        # out, as the page's aggregate does, rather than counted as zero tokens.
        unknown = {r["rep"] for r in rows if r["gen_tokens"] is None}
        tokens = 0.0
        stream_wall: dict[tuple[int, int], float] = {}
        starts: dict[int, float] = {}
        ends: dict[int, float] = {}
        for r in rows:
            if r["rep"] in unknown:
                continue
            tokens += r["gen_tokens"] or 0
            key = (r["rep"], r["stream"] or 0)
            wall_ms = r["wall_ms"] or 0
            stream_wall[key] = stream_wall.get(key, 0.0) + wall_ms
            starts[r["rep"]] = min(starts.get(r["rep"], r["at"]), r["at"] - wall_ms)
            ends[r["rep"]] = max(ends.get(r["rep"], r["at"]), r["at"])
        rep_wall: dict[int, float] = {rep: end - starts[rep] for rep, end in ends.items()}
        for (rep, _), w in stream_wall.items():
            rep_wall[rep] = max(rep_wall.get(rep, 0.0), w)
        wall = sum(rep_wall.values())
        return tokens / wall * 1000 if wall > 0 else None
    tokens = seconds = 0.0
    for r in rows:
        rate = r["tps"] if r["tps"] is not None else r["client_tps"]
        if rate is None or rate <= 0:
            continue
        n = r["gen_tokens"] if r["gen_tokens"] and r["gen_tokens"] > 0 else 1
        tokens += n
        seconds += n / rate
    return tokens / seconds if seconds > 0 else None


def list_runs(limit: int = 100, kind: str = "sweep") -> list[dict[str, Any]]:
    """Newest first, results left out: the list is for picking a run, not reading it. Each
    run carries its per-row mean throughput and per-rep range so the history can say what won,
    or that the top rows tie, without the measurements."""
    conn = get_connection()
    try:
        ensure_schema(conn)
        rows = conn.execute(
            "SELECT * FROM benchmark_runs WHERE kind = ? ORDER BY created_at DESC LIMIT ?",
            (kind, int(limit)),
        ).fetchall()
        counts: dict[str, int] = {}
        means: dict[str, dict[str, float]] = {}
        ranges: dict[str, dict[str, list[float]]] = {}
        run_ids = [row["id"] for row in rows]
        sweeps = {row["id"]: row["sweep"] for row in rows}
        # The row's rate is total tokens over total decode time, as the page's aggregate; a parallel
        # slots run counts every stream's tokens over each run's wall time instead.
        # Scoped to the listed runs so the scan does not grow with every run ever stored.
        placeholders = ",".join("?" for _ in run_ids)
        measured = (
            conn.execute(
                "SELECT run_id, variant, rep, streams, stream, gen_tokens, tps, client_tps, wall_ms, at"
                f" FROM benchmark_results WHERE warmup = 0 AND run_id IN ({placeholders})",
                run_ids,
            ).fetchall()
            if run_ids
            else []
        )
        by_run: dict[str, list[sqlite3.Row]] = {}
        for r in measured:
            by_run.setdefault(r["run_id"], []).append(r)
        for run_id, results in by_run.items():
            counts[run_id] = len(results)
            concurrent = sweeps[run_id] == "parallel"
            by_variant: dict[str, list[sqlite3.Row]] = {}
            for r in results:
                by_variant.setdefault(r["variant"], []).append(r)
            for variant, rows_v in by_variant.items():
                rate = _row_rate(rows_v, concurrent)
                if rate is not None:
                    means.setdefault(run_id, {})[variant] = round(rate, 3)
                by_rep: dict[int, list[sqlite3.Row]] = {}
                for r in rows_v:
                    by_rep.setdefault(r["rep"], []).append(r)
                reps = [
                    x for x in (_row_rate(v, concurrent) for v in by_rep.values()) if x is not None
                ]
                if reps:
                    ranges.setdefault(run_id, {})[variant] = [
                        round(min(reps), 3),
                        round(max(reps), 3),
                    ]
        out = []
        for row in rows:
            summary = _summary_from_row(row)
            summary["resultCount"] = counts.get(row["id"], 0)
            summary["rowMeans"] = means.get(row["id"], {})
            summary["rowRanges"] = ranges.get(row["id"], {})
            out.append(summary)
        return out
    finally:
        conn.close()


def get_run(run_id: str) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        ensure_schema(conn)
        row = conn.execute("SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        run = _summary_from_row(row)
        run["results"] = [
            _result_from_row(r)
            for r in conn.execute(
                "SELECT * FROM benchmark_results WHERE run_id = ? ORDER BY at, rep", (run_id,)
            ).fetchall()
        ]
        return run
    finally:
        conn.close()


def upsert_run(run: dict[str, Any]) -> dict[str, Any]:
    """Save a run whole. The frontend sends the run again as rows land, so the results are
    replaced rather than appended: a partial save after a crash never doubles a row."""
    conn = get_connection()
    try:
        ensure_schema(conn)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO benchmark_runs (
                id, kind, sweep, model, gguf_variant, kv, context, config_json, meta_json,
                base_json, outcomes_json, created_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kind = excluded.kind,
                sweep = excluded.sweep,
                model = excluded.model,
                gguf_variant = excluded.gguf_variant,
                kv = excluded.kv,
                context = excluded.context,
                config_json = excluded.config_json,
                meta_json = excluded.meta_json,
                base_json = excluded.base_json,
                outcomes_json = excluded.outcomes_json,
                finished_at = excluded.finished_at
            """,
            (
                run["id"],
                run.get("kind") or "sweep",
                run["sweep"],
                run["model"],
                run.get("ggufVariant"),
                run.get("kv"),
                run.get("context"),
                _dumps(run.get("config") or {}),
                _dumps(run.get("meta") or {}),
                _dumps(run.get("base") or []),
                _dumps(run.get("outcomes") or []),
                int(run["createdAt"]),
                run.get("finishedAt"),
            ),
        )
        conn.execute("DELETE FROM benchmark_results WHERE run_id = ?", (run["id"],))
        conn.executemany(
            f"INSERT INTO benchmark_results (run_id, {', '.join(RESULT_COLUMNS)}) "
            f"VALUES ({', '.join('?' for _ in range(len(RESULT_COLUMNS) + 1))})",
            [_result_params(run["id"], r) for r in run.get("results") or []],
        )
        conn.commit()
        return get_run(run["id"]) or run
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def delete_run(run_id: str) -> bool:
    conn = get_connection()
    try:
        ensure_schema(conn)
        cur = conn.execute("DELETE FROM benchmark_runs WHERE id = ?", (run_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()
