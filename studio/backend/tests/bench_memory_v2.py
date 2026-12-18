# SPDX-License-Identifier: AGPL-3.0-only
"""Local benchmark for structured memory. Run with the Studio Python:

    python tests/bench_memory_v2.py            # 500 facts
    python tests/bench_memory_v2.py 10000      # scale run

It uses a temporary SQLite database, no model and no network. Results are
measured, not estimates; they are a regression baseline, not a public claim.
Profiles are used to keep each scope under MAX_RECORDS_PER_SCOPE at large sizes.
"""

from __future__ import annotations

import json
import math
import random
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.memory import store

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


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


def _profile(index: int, profiles: int) -> str:
    return "bench" if profiles == 1 else f"bench_{index % profiles}"


def main() -> None:
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    profiles = max(1, math.ceil(size / 1500))
    probe = 25 if size <= 1000 else 20
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.db"
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            "CREATE TABLE chat_projects(id TEXT PRIMARY KEY, name TEXT, archived INTEGER DEFAULT 0)"
        )
        conn.execute("INSERT INTO chat_projects(id, name) VALUES('p', 'Project')")
        conn.commit()
        original = store.studio_db.get_connection
        original_setting = store.studio_db.get_app_setting

        def connect(*args, **kwargs):
            db = sqlite3.connect(path)
            db.row_factory = sqlite3.Row
            return db

        store.studio_db.get_connection = connect
        store.studio_db.get_app_setting = lambda key, fallback = None: (
            False if key == "memory_semantic_enabled" else fallback
        )
        try:
            random.seed(7)
            add_times: list[float] = []
            added: list[tuple[int, str]] = []
            start = time.perf_counter()
            for index in range(size):
                scope = "project" if index % 3 == 0 else "personal"
                profile = _profile(index, profiles)
                fact_start = time.perf_counter()
                store.add(
                    conn,
                    scope = scope,
                    project_id = "p" if scope == "project" else None,
                    fact = _fact(index),
                    key = f"bench_{index}",
                    category = "preference" if scope == "personal" else "project",
                    profile = profile,
                    pinned = index % 25 == 0,
                    importance = 0.9 if index % 25 == 0 else 0.5,
                )
                add_times.append((time.perf_counter() - fact_start) * 1000)
                added.append((index, profile))
            conn.commit()
            add_total = (time.perf_counter() - start) * 1000

            retrieve_times: list[float] = []
            hits = 0
            for probe_index in range(100):
                query = " ".join(random.sample(WORDS, 2))
                profile = _profile(probe_index, profiles)
                query_start = time.perf_counter()
                result = store.retrieve(
                    conn,
                    query = query,
                    scopes = [("personal", None), ("project", "p")],
                    profile = profile,
                    limit = 12,
                )
                retrieve_times.append((time.perf_counter() - query_start) * 1000)
                hits += 1 if result else 0

            context_times: list[float] = []
            context_sizes: list[int] = []
            for probe_index in range(50):
                profile = _profile(probe_index, profiles)
                query_start = time.perf_counter()
                block = store.context_block(
                    conn,
                    scopes = [("personal", None), ("project", "p")],
                    query = "database schema retrieval",
                    budget_bytes = 4096,
                    profile = profile,
                    thread_id = "t1",
                )
                context_times.append((time.perf_counter() - query_start) * 1000)
                context_sizes.append(len(block["text"].encode("utf-8")))

            # Controlled relevance: the unique number in each query selects one
            # fact, and the labelled profile fixes the expected scope.
            top3 = top5 = 0
            step = max(1, size // probe)
            for probe_index in range(probe):
                target_index = (probe_index * step) % size
                _, profile = added[target_index]
                result = store.retrieve(
                    conn,
                    query = f"setting number {target_index}",
                    scopes = [("personal", None), ("project", "p")],
                    profile = profile,
                    limit = 5,
                )
                order = [
                    position
                    for position, row in enumerate(result)
                    if row["fact"].endswith(f"number {target_index}.")
                ]
                if order and order[0] < 3:
                    top3 += 1
                if order:
                    top5 += 1

            status = store.status(conn)
            result = dict(
                records = status["records"],
                profiles = profiles,
                requested_records = size,
                add_total_ms = round(add_total, 1),
                add_mean_ms = round(statistics.mean(add_times), 3),
                add_p95_ms = round(_p95(add_times), 3),
                retrieve_mean_ms = round(statistics.mean(retrieve_times), 3),
                retrieve_p50_ms = round(statistics.median(retrieve_times), 3),
                retrieve_p95_ms = round(_p95(retrieve_times), 3),
                retrieve_hit_rate = round(hits / 100, 3),
                context_mean_ms = round(statistics.mean(context_times), 3),
                context_p50_ms = round(statistics.median(context_times), 3),
                context_p95_ms = round(_p95(context_times), 3),
                context_max_bytes = max(context_sizes),
                context_budget_bytes = 4096,
                quality_top3 = round(top3 / probe, 3),
                quality_top5 = round(top5 / probe, 3),
                fts = status["fts"],
                database_bytes = status["database_bytes"],
                file_bytes = path.stat().st_size,
            )
            print(json.dumps(result, indent = 2))
        finally:
            store.studio_db.get_connection = original
            store.studio_db.get_app_setting = original_setting
            conn.close()


if __name__ == "__main__":
    main()
