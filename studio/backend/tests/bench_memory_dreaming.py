# SPDX-License-Identifier: AGPL-3.0-only
"""Dreaming and capture benchmark on synthetic data. Run with the Studio Python:

    python tests/bench_memory_dreaming.py --label corrected --work ./synthetic-bench --out out.json
    python tests/bench_memory_dreaming.py --backend <other tree>/studio/backend ...

Every sample runs on a fresh copy of one seeded database through the real
studio_db connection, settings reader, WAL, migrations and FTS triggers. No
model, no network (sockets are refused), no real user data. Wall times are
medians of small samples on an uncontrolled desktop: compare them, do not
quote tails. SQL counts come from a separate traced run so tracing is never
charged to the timings.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import random
import re
import socket
import sqlite3
import statistics
import tempfile
import sys
import time
from pathlib import Path

TEMPLATES = (
    "I prefer cobalt notebooks for task {i} number {j}.",
    "This project uses cedar library {i} number {j}.",
    "How does this work?",
    "I prefer short answers for stage {i} number {j}.",
)
WORDS = (
    "python rust sqlite memory project preference answer style editor terminal "
    "database schema retrieval latency local privacy cache prompt token budget"
).split()
SUBJECTS = ("user", "project", "team", "workspace", "assistant")


def _fact(index: int) -> str:
    return (
        f"The {random.choice(SUBJECTS)} prefers {random.choice(WORDS)} "
        f"{random.choice(WORDS)} setting number {index}."
    )


def _remove(path: Path) -> None:
    # The settings reader may still hold a finished sample open; the caller
    # deletes the work folder after the process exits.
    for suffix in ("", "-wal", "-shm"):
        try:
            Path(str(path) + suffix).unlink(missing_ok = True)
        except PermissionError:
            pass


def _deny(*args, **kwargs):
    raise OSError("network is disabled in this benchmark")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default = str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--label", required = True)
    parser.add_argument("--work", required = True)
    parser.add_argument("--out", required = True)
    parser.add_argument("--sizes", default = "1000,10000,50000")
    args = parser.parse_args()

    backend = Path(args.backend).resolve()
    sys.path.insert(0, str(backend))
    os.environ.update(HF_HUB_OFFLINE = "1", TRANSFORMERS_OFFLINE = "1")
    socket.create_connection = _deny
    socket.getaddrinfo = _deny

    from storage import studio_db
    from core.memory import dreaming, store

    root = Path(args.work).resolve()
    root.mkdir(parents = True, exist_ok = True)
    work = Path(tempfile.mkdtemp(dir = root))
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.label):
        parser.error("Use a simple label")
    current: dict = {"path": None}
    studio_db.studio_db_path = lambda: current["path"]
    dreaming._inference_running = lambda: False
    forced = "force" in inspect.signature(dreaming.run_once).parameters
    queued = int(getattr(store, "SCHEMA_VERSION", 0)) >= 4

    def run_worker() -> dict:
        if forced:
            return dreaming.run_once(force = True)
        return dreaming.run_once()

    def connect():
        return studio_db.get_connection()

    def insert_turns(
        thread_id: str,
        project: str | None,
        texts: list[str],
        start: int = 1,
    ):
        conn = connect()
        try:
            conn.execute(
                "INSERT INTO chat_threads(id, title, model_type, model_id, project_id, archived, "
                "created_at, updated_at) VALUES(?, 'Bench', 'base', 'stub', ?, 0, 1, 1)",
                (thread_id, project),
            )
            conn.executemany(
                "INSERT INTO chat_messages(id, thread_id, role, content_json, created_at) "
                "VALUES(?, ?, 'user', ?, ?)",
                [
                    (
                        f"{thread_id}-{k}",
                        thread_id,
                        json.dumps([{"type": "text", "text": text}]),
                        start + k,
                    )
                    for k, text in enumerate(texts)
                ],
            )
            if queued:
                # The chat request marks a saved turn as sent; the bench stands in for it.
                conn.execute("UPDATE memory_pending SET ready=1 WHERE thread_id=?", (thread_id,))
            conn.commit()
        finally:
            conn.close()

    def seed(n: int) -> Path:
        path = work / f"{args.label}-base-{n}.db"
        _remove(path)
        current["path"] = path
        studio_db.upsert_app_settings(
            {
                "learned_memory_enabled": False,
                "memory_auto_capture": False,
                "memory_dreaming_enabled": False,
                "memory_semantic_enabled": False,
                "memory_retrieval_enabled": True,
            }
        )
        conn = connect()
        store.ensure_schema(conn)
        conn.execute(
            "INSERT INTO chat_projects(id, name, archived, created_at, updated_at) "
            "VALUES('p', 'Project', 0, 1, 1)"
        )
        conn.commit()
        random.seed(7)
        profiles = ["default"] + [f"alt{k}" for k in range(1, n // 1500 + 2)]
        for profile in profiles[1:]:
            store.upsert_profile(conn, profile, profile)
        rows = []
        far = store.now_ns() + 10**15
        for i in range(n):
            scope = "project" if i % 3 == 0 else "personal"
            fact = _fact(i)
            rows.append(
                (
                    f"r{i}",
                    scope,
                    "p" if scope == "project" else None,
                    profiles[i // 1500],
                    "project" if scope == "project" else "preference",
                    f"bench_{i}",
                    fact,
                    store.fact_hash(fact),
                    i + 100,
                    i + 100,
                    1 if i % 25 == 0 else 0,
                    0.9 if i % 25 == 0 else 0.5,
                    far if i == 25 else None,
                )
            )
        conn.executemany(
            "INSERT INTO memory_records(id, scope, project_id, profile, category, key, fact, "
            "fact_hash, created_at, updated_at, pinned, importance, valid_from, status, "
            "provenance) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,'active','explicit')",
            rows,
        )
        conn.commit()
        # Prior conversations, already captured: inert history the worker must not rescan.
        for h in range(n // 100):
            thread_id = f"h{h}"
            conn.execute(
                "INSERT INTO chat_threads(id, title, model_type, model_id, project_id, archived, "
                "created_at, updated_at) VALUES(?, 'History', 'base', 'stub', NULL, 0, 1, 1)",
                (thread_id,),
            )
            conn.executemany(
                "INSERT INTO chat_messages(id, thread_id, role, content_json, created_at) "
                "VALUES(?, ?, 'user', ?, ?)",
                [
                    (
                        f"{thread_id}-{k}",
                        thread_id,
                        json.dumps([{"type": "text", "text": "How does this work?"}]),
                        k + 1,
                    )
                    for k in range(100)
                ],
            )
            conn.execute(
                "INSERT INTO memory_checkpoints(thread_id, last_message_at, last_message_id, "
                "updated_at, status) VALUES(?, 100, ?, 1, 'done')",
                (thread_id, f"{thread_id}-99"),
            )
        conn.commit()
        conn.close()
        studio_db.upsert_app_settings(
            {
                "learned_memory_enabled": True,
                "memory_auto_capture": True,
                "memory_dreaming_enabled": True,
            }
        )
        # Settle: the base is a steady state with no pending maintenance.
        for _ in range(200):
            result = run_worker()
            if (
                not result.get("more")
                and not result.get("consolidated")
                and not result.get("expired")
            ):
                break
        conn = connect()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
        return path

    def copy(base: Path, target: Path) -> None:
        _remove(target)
        src = sqlite3.connect(base)
        dst = sqlite3.connect(target)
        src.backup(dst)
        dst.execute("PRAGMA journal_mode=WAL")
        dst.close()
        src.close()

    def prepare(scenario: str) -> None:
        if scenario == "A":
            for i in range(8):
                insert_turns(f"t{i}", "p", [TEMPLATES[k].format(i = i, j = k) for k in range(4)])
        if scenario in ("C", "D"):
            insert_turns("t100", "p", [TEMPLATES[0].format(i = 100, j = 0)], start = 101)
        if scenario == "D":
            insert_turns(
                "t101", "p", [TEMPLATES[k % 4].format(i = 101, j = k) for k in range(7)], start = 101
            )
        if scenario == "E":
            conn = connect()
            # 24 automatic duplicate pairs sharing keys, scope and evidence lineage.
            for i in range(48):
                fact = f"User likes tea number {i // 2}."
                conn.execute(
                    "INSERT INTO memory_records(id,scope,profile,category,key,fact,fact_hash,"
                    "created_at,updated_at,source_message_ids,status,provenance) "
                    "VALUES(?,'personal','default','preference',?,?,?,?,?,?,'active','dreaming')",
                    (
                        f"dupe{i}",
                        f"tea_{i // 2}",
                        fact,
                        store.fact_hash(fact),
                        100 + i,
                        100 + i,
                        json.dumps([f"source{i}"]),
                    ),
                )
            conn.commit()
            conn.close()
            insert_turns("te", "p", ["How does this work?"])
        if scenario == "G":
            insert_turns("tg", None, ["I prefer sea glass."])
            conn = connect()
            row, _ = store.add(conn, scope = "personal", fact = "User prefers sea glass.", key = "glass")
            assert store.forget_record(conn, row["id"])
            conn.commit()
            conn.close()
        if scenario == "H":
            insert_turns("th", None, ["I prefer blueberry muffins."])
            # Reopen persisted queue and checkpoint with no process-local cursor.
            if queued:
                dreaming._cursors.clear()
            studio_db._schema_ready.clear()
        if scenario == "J":
            insert_turns("tj", None, ["I prefer black tea."])
        if scenario in ("F", "idleF"):
            conn = connect()
            conn.execute(
                "UPDATE memory_records SET expires_at=? WHERE rowid IN "
                "(SELECT rowid FROM memory_records ORDER BY rowid LIMIT 100)",
                (store.now_ns() - 10**9,),
            )
            for i in (25, 50):
                # Proposals against pinned incumbents: they must stay open.
                store.add(
                    conn,
                    scope = "personal",
                    fact = f"Alternative bench setting {i}.",
                    key = f"bench_{i}",
                    provenance = "dreaming",
                )
            conn.commit()
            conn.close()
            if scenario == "F":
                insert_turns("tf", "p", ["How does this work?"], start = 101)

    def oracle(result: dict) -> dict:
        conn = connect()
        try:
            rows = conn.execute(
                "SELECT scope, IFNULL(project_id, ''), profile, key, fact_hash, status, pinned, "
                "source_message_ids, provenance, revision, importance, confidence "
                "FROM memory_records ORDER BY scope, IFNULL(project_id, ''), profile, key, fact_hash, status"
            ).fetchall()
            conflicts = conn.execute(
                "SELECT COUNT(*) FROM memory_conflicts WHERE resolved=0"
            ).fetchone()[0]
            if queued:
                assert not conn.execute("SELECT 1 FROM memory_pending").fetchone()
                assert not conn.execute("SELECT 1 FROM memory_dirty").fetchone()
            checkpoints = [
                list(r)
                for r in conn.execute(
                    "SELECT thread_id,last_message_at,last_message_id,status FROM memory_checkpoints ORDER BY thread_id"
                )
            ]
            tombstones = [
                list(r)
                for r in conn.execute(
                    "SELECT scope,project_id,profile,fact_hash FROM memory_tombstones ORDER BY id"
                )
            ]
            assert all(r[4] != store.fact_hash("User prefers sea glass.") for r in rows)
        finally:
            conn.close()
        digest = hashlib.sha256(
            json.dumps([sorted(list(r) for r in rows), checkpoints, tombstones]).encode()
        ).hexdigest()[:16]
        keep = (
            "contention",
            "passes",
            "added",
            "expired",
            "deduped",
            "consolidated",
            "threads",
            "messages",
            "archived",
        )
        return dict(
            state = digest,
            active = sum(1 for r in rows if r[5] == "active"),
            open_conflicts = conflicts,
            result = {k: result[k] for k in keep if isinstance(result.get(k), int)},
        )

    def one(base: Path, n: int, scenario: str, k: int, trace: bool) -> dict:
        path = work / f"{args.label}-{n}-{scenario}-{k}.db"
        copy(base, path)
        current["path"] = path
        prepare_start = time.perf_counter()
        prepare(scenario)
        prep_ms = (time.perf_counter() - prepare_start) * 1000
        warm = connect()  # schema check and keeper outside the timing
        store.settings()

        def sizes():
            return [p.stat().st_size if p.exists() else 0 for p in (path, Path(str(path) + "-wal"))]

        before = sizes()
        counter = {"sql": 0, "dml": 0, "read_rows": 0, "changes": 0}
        real = studio_db.get_connection
        if trace:

            def traced(*a, **kw):
                conn = real(*a, **kw)

                def note(sql: str) -> None:
                    if sql.lstrip().startswith("--"):
                        return
                    counter["sql"] += 1
                    if re.match(r"\s*(INSERT|UPDATE|DELETE|REPLACE)\b", sql, re.I):
                        counter["dml"] += 1

                conn.set_trace_callback(note)

                class Traced:
                    def __getattr__(self, attr):
                        return getattr(conn, attr)

                    def execute(self, sql, *args):
                        cursor = conn.execute(sql, *args)
                        if cursor.description and "memory_records" in sql:

                            def counted():
                                for row in cursor:
                                    counter["read_rows"] += 1
                                    yield row

                            class Rows:
                                def __iter__(self):
                                    return counted()

                                def fetchall(self):
                                    return list(counted())

                                def fetchone(self):
                                    return next(counted(), None)

                            return Rows()
                        return cursor

                    def close(self):
                        counter["changes"] += conn.total_changes
                        conn.close()

                return Traced()

            studio_db.get_connection = traced
        try:

            def activity():
                with sqlite3.connect(path) as writer:
                    writer.execute("UPDATE chat_threads SET updated_at=updated_at+1 WHERE id='h0'")
                writer.close()

            from concurrent.futures import ThreadPoolExecutor

            pool = ThreadPoolExecutor(1) if scenario == "J" else None
            started = time.perf_counter()
            cpu = time.process_time()
            job = pool.submit(activity) if pool else None
            if scenario == "R":
                conn = connect()
                records = store.retrieve(
                    conn, query = "sqlite editor", scopes = [("personal", None), ("project", "p")]
                )
                conn.close()
                result = {"ids": [r["id"] for r in records]}
            elif scenario == "I":
                conn = connect()
                block = store.context_block(
                    conn,
                    scopes = [("personal", None), ("project", "p")],
                    query = "sqlite editor",
                    budget_bytes = 2048,
                )
                conn.close()
                result = {
                    "facts": len(block["facts"]),
                    "bytes": len(block["text"].encode()),
                    "hash": hashlib.sha256(block["text"].encode()).hexdigest()[:16],
                }
                assert result["bytes"] <= 2048
            else:
                result = {"passes": 0}
                for _ in range(30):
                    try:
                        tick = run_worker()
                    except sqlite3.OperationalError as exc:
                        if not job or exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                            raise
                        tick = {"errors": 1}
                    if (
                        tick.get("errors")
                        or tick.get("retrying")
                        or tick.get("skipped") == "database_busy"
                    ):
                        # An actual competing chat write may win the 50 ms lock.
                        # Include the wait and subsequent work in the wall time.
                        assert job and queued, tick
                        job.result()
                        result["contention"] = result.get("contention", 0) + 1
                        time.sleep(1.05)
                        continue
                    result["passes"] += 1
                    for key in (
                        "added",
                        "expired",
                        "deduped",
                        "consolidated",
                        "threads",
                        "messages",
                    ):
                        result[key] = result.get(key, 0) + tick.get(key, 0)
                    if not tick.get("more"):
                        break
                else:
                    raise RuntimeError("worker did not drain")
                if job:
                    job.result()
                    pool.shutdown()
            cpu_ms = (time.process_time() - cpu) * 1000
            elapsed = (time.perf_counter() - started) * 1000
        finally:
            studio_db.get_connection = real
        sample = dict(ms = round(elapsed, 2), **(counter if trace else {}), **oracle(result))
        sample.update(
            cpu_ms = cpu_ms, prep_ms = prep_ms, growth = [a - b for a, b in zip(sizes(), before)]
        )
        if scenario in ("I", "R"):
            sample["result"] = result
        if scenario in ("A", "C", "D", "E", "G", "H", "J"):
            assert (
                sample["active"]
                == n + {"A": 24, "C": 1, "D": 6, "E": 24, "G": 0, "H": 1, "J": 1}[scenario]
            ), sample
        if queued and scenario in ("F", "idleF"):
            assert result["expired"] == 100 and sample["open_conflicts"] == 2, sample
        warm.close()
        _remove(path)
        return sample

    started = time.time()
    report = dict(
        label = args.label,
        backend = str(backend),
        python = platform.python_version(),
        sqlite = sqlite3.sqlite_version,
        platform = platform.platform(),
        processor = platform.processor(),
        api = "run_once(force=True)" if forced else "run_once()",
        scenarios = {},
    )
    for n in [int(x) for x in args.sizes.split(",") if x]:
        seed_started = time.perf_counter()
        base = seed(n)
        report.setdefault("seed_seconds", {})[str(n)] = round(time.perf_counter() - seed_started, 2)
        samples = 3
        for scenario in ("A", "B", "C", "D", "E", "idleF", "F", "G", "H", "I", "R", "J"):
            one(base, n, scenario, -1, trace = False)
            runs = [one(base, n, scenario, k, trace = False) for k in range(samples)]
            traced = one(base, n, scenario, samples, trace = True)
            report["scenarios"][f"{scenario}{n}"] = dict(
                samples_ms = [r["ms"] for r in runs],
                median_ms = round(statistics.median(r["ms"] for r in runs), 2),
                prep_ms = round(statistics.median(r["prep_ms"] for r in runs), 3),
                cpu_ms = round(statistics.median(r["cpu_ms"] for r in runs), 3),
                growth = traced["growth"],
                changes = traced["changes"],
                read_rows = traced["read_rows"],
                sql = traced["sql"],
                dml = traced["dml"],
                oracle = {k: traced[k] for k in ("state", "active", "open_conflicts", "result")},
                oracle_stable = len({r["state"] for r in runs} | {traced["state"]}) == 1,
            )
            Path(args.out).write_text(json.dumps(report, indent = 2), encoding = "utf-8")
            print(scenario, n, report["scenarios"][f"{scenario}{n}"]["median_ms"], flush = True)
        _remove(base)
    report["total_seconds"] = round(time.time() - started, 1)
    try:
        import psutil
        report["peak_rss_bytes"] = psutil.Process().memory_info().peak_wset  # Windows
    except Exception:
        pass
    Path(args.out).write_text(json.dumps(report, indent = 2), encoding = "utf-8")


if __name__ == "__main__":
    main()
