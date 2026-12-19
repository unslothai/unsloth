# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from core.training.account_jobs import (
    account_process_spec,
    init_job_owner,
    job_busy,
    job_control,
    job_pump,
    job_read,
    owned_job,
    validate_recipe_access,
    worker_alive,
)
from utils.account_context import account_thread
import asyncio
import json
import os
import queue
import threading
import time
import uuid
from pathlib import Path
from collections import deque
from dataclasses import dataclass
from typing import Any

import multiprocessing as mp

from ..jsonable import image_column_names, render_image_columns, to_preview_jsonable_row
from .constants import (
    EVENT_JOB_CANCELLING,
    EVENT_JOB_CANCELLED,
    EVENT_JOB_COMPLETED,
    EVENT_JOB_ENQUEUED,
    EVENT_JOB_ERROR,
    EVENT_JOB_STARTED,
)
from .parse import apply_update, coerce_event, parse_log_message
from .types import Job
from loggers import get_logger
from loggers.job_errors import log_job_error

logger = get_logger(__name__)


_CTX = mp.get_context("spawn")


def _github_source_estimated_total(recipe: dict) -> int | None:
    seed_config = recipe.get("seed_config")
    if not isinstance(seed_config, dict):
        return None
    source = seed_config.get("source")
    if not isinstance(source, dict) or source.get("seed_type") != "github_repo":
        return None

    repos_raw = source.get("repos")
    repos = (
        [repo for repo in repos_raw if isinstance(repo, str) and repo.strip()]
        if isinstance(repos_raw, list)
        else []
    )
    item_types_raw = source.get("item_types")
    item_types = (
        [
            item
            for item in item_types_raw
            if isinstance(item, str) and item in {"issues", "pulls", "commits"}
        ]
        if isinstance(item_types_raw, list)
        else []
    )
    try:
        limit = int(source.get("limit") or 0)
    except (TypeError, ValueError):
        return None
    if not repos or not item_types or limit <= 0:
        return None
    return len(repos) * len(item_types) * limit


def _source_progress_status(job: Job) -> dict[str, Any] | None:
    progress = job.source_progress
    if progress is None:
        return None
    return {
        "source": progress.source,
        "status": progress.status,
        "repo": progress.repo,
        "resource": progress.resource,
        "page": progress.page,
        "page_items": progress.page_items,
        "fetched_items": progress.fetched_items,
        "estimated_total": progress.estimated_total,
        "percent": progress.percent,
        "rate_remaining": progress.rate_remaining,
        "retry_after_sec": progress.retry_after_sec,
        "message": progress.message,
        "updated_at": progress.updated_at,
    }


@dataclass
class Subscription:
    replay: list[dict]
    _q: queue.Queue
    _next_id: int = 0

    async def next_event(self, *, timeout_sec: float) -> dict | None:
        """Wait for next event (SSE), w/ timeout so we can check disconnects."""
        try:
            return await asyncio.to_thread(self._q.get, True, timeout_sec)
        except queue.Empty:
            return None

    def format_sse(self, event: dict) -> bytes:
        """Turn event dict into SSE bytes (id/event/data)."""
        event_id = event.get("seq")
        if event_id is None:
            self._next_id += 1
            event_id = self._next_id
        body = json.dumps(event, separators = (",", ":"), ensure_ascii = False)
        event_type = event.get("type") or "message"
        return (f"id: {event_id}\n" f"event: {event_type}\n" f"data: {body}\n\n").encode("utf-8")


_SHARD_ROWS_CACHE: dict[str, tuple[tuple, tuple[tuple[str, int], ...]]] = {}
_SHARD_ROWS_CACHE_MAX = 8
_SHARD_ROWS_CACHE_LOCK = threading.Lock()
# A stamp this close to the read may hide a same-tick write, so it is never trusted.
_SHARD_ROWS_SETTLE_NS = 2_000_000_000


def _stat_key(path: str, settled_before_ns: int) -> tuple | None:
    st = os.stat(path)
    if st.st_mtime_ns >= settled_before_ns or st.st_ctime_ns >= settled_before_ns:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _shard_rows_signature(
    parquet_dir: Path,
    file_names,
    read_started_ns: int | None = None,
) -> tuple | None:
    # Stamps predate the read by the settle window; mid-read writes never pair with old counts.
    if read_started_ns is None:
        read_started_ns = time.time_ns()
    settled_before_ns = read_started_ns - _SHARD_ROWS_SETTLE_NS
    # Cheapest first: a shard landing mid run moves the dir stamps, so most misses stop at one stat.
    try:
        dir_key = _stat_key(str(parquet_dir), settled_before_ns)
        if dir_key is None:
            return None
        # Names too: FAT leaves a dir mtime alone on add; DuckDB globs match dot-prefixed names.
        listed = sorted(
            entry for entry in os.listdir(parquet_dir) if entry.lower().endswith(".parquet")
        )
        if listed != sorted(os.path.basename(name) for name in file_names):
            return None
        file_keys = []
        for name in file_names:
            key = _stat_key(name, settled_before_ns)
            if key is None:
                return None
            file_keys.append(key)
    except (OSError, ValueError):
        return None
    return (dir_key, tuple(file_keys))


def _cached_shard_rows(parquet_dir: Path, key: str) -> list[tuple[str, int]] | None:
    with _SHARD_ROWS_CACHE_LOCK:
        entry = _SHARD_ROWS_CACHE.get(key)
    if entry is None:
        return None
    signature, shards = entry
    if _shard_rows_signature(parquet_dir, [name for name, _ in shards]) != signature:
        with _SHARD_ROWS_CACHE_LOCK:
            if _SHARD_ROWS_CACHE.get(key) is entry:
                del _SHARD_ROWS_CACHE[key]
        return None
    return list(shards)


def _remember_shard_rows(parquet_dir: Path, key: str, shards, read_started_ns: int) -> None:
    shards = [(str(name), int(num_rows)) for name, num_rows in shards]
    signature = _shard_rows_signature(parquet_dir, [name for name, _ in shards], read_started_ns)
    with _SHARD_ROWS_CACHE_LOCK:
        _SHARD_ROWS_CACHE.pop(key, None)
        if signature is None:
            return
        while len(_SHARD_ROWS_CACHE) >= _SHARD_ROWS_CACHE_MAX:
            del _SHARD_ROWS_CACHE[next(iter(_SHARD_ROWS_CACHE))]
        _SHARD_ROWS_CACHE[key] = (signature, tuple(shards))


class JobManager:
    def __init__(self) -> None:
        """Single-job runner (in-mem). Simple on purpose, not a whole platform."""
        init_job_owner(
            self,
            lambda: worker_alive(self),
            lambda: self.cancel(self._job.job_id) if self._job else None,
            self._clear_account_result,
        )
        self._lock = threading.Lock()
        self._job: Job | None = None
        self._proc: mp.Process | None = None
        self._mp_q: Any | None = None
        self._events: deque[dict] = deque(maxlen = 5000)
        self._subs: list[queue.Queue] = []
        self._pump_thread: threading.Thread | None = None
        self._seq: int = 0

    def _clear_account_result(self):
        self._job = None
        self._events.clear()
        # Old subscribers retain their private queues but never receive a successor's events.
        self._subs.clear()

    @owned_job()
    def start(
        self,
        *,
        recipe: dict,
        run: dict,
        internal_api_key_id: int | None = None,
    ) -> str:
        """Spawn the job subprocess (one at a time, no cap).

        ``internal_api_key_id`` is a workflow-scoped sk-unsloth-* key row id
        minted by the route layer; revoked on terminal state so the key's
        live window is no longer than the run.
        """
        validate_recipe_access(recipe)
        model_columns = recipe.get("columns") or []
        model_column_count = 0
        if isinstance(model_columns, list):
            for column in model_columns:
                if not isinstance(column, dict):
                    continue
                column_type = str(column.get("column_type") or "").strip().lower()
                if column_type.startswith("llm") or column_type == "image":
                    model_column_count += 1
        if model_column_count <= 0:
            model_column_count = 1

        with self._lock:
            if self._proc is not None and self._proc.is_alive():
                raise RuntimeError("job already running")

            job_id = uuid.uuid4().hex
            self._job = Job(job_id = job_id, status = "pending", started_at = time.time())
            self._job.progress_columns_total = model_column_count
            self._job.source_progress_estimated_total = _github_source_estimated_total(recipe)
            self._job.internal_api_key_id = internal_api_key_id
            self._job.image_columns = image_column_names(recipe)
            self._events.clear()
            self._seq = 0

            run_payload = dict(run)
            run_payload["_job_id"] = job_id
            from utils.native_path_leases import (
                native_path_secret_removed_for_child_start,
                run_without_native_path_secret,
            )
            from utils.hf_cache_settings import child_environment_for_spawn, get_hf_cache_paths

            cache_env = get_hf_cache_paths().child_env({})

            with (
                child_environment_for_spawn(cache_env),
                native_path_secret_removed_for_child_start(),
            ):
                mp_q = _CTX.Queue()
                process_args, process_kwargs = account_process_spec(
                    "core.data_recipe.jobs.worker",
                    "run_job_process",
                    cache_env,
                    {"event_queue": mp_q, "recipe": recipe, "run": run_payload},
                )
                proc = _CTX.Process(
                    target = run_without_native_path_secret,
                    args = process_args,
                    kwargs = process_kwargs,
                    daemon = True,
                )
                from utils.process_lifetime import adopt_pid, spawn_on_lifetime_thread

                # Linux PDEATHSIG follows the spawning thread, and a sync request's pool thread can retire.
                spawn_on_lifetime_thread(proc.start)

                adopt_pid(proc.pid)

            self._mp_q = mp_q
            self._proc = proc
            self._pump_thread = account_thread(target = self._pump_loop, daemon = True)
            self._pump_thread.start()

            self._emit({"type": EVENT_JOB_ENQUEUED, "ts": time.time(), "job_id": job_id})
            return job_id

    @job_control
    def cancel(self, job_id: str) -> bool:
        """Hard stop. We terminate the subprocess. Quick + reliable."""
        with self._lock:
            if self._job is None or self._job.job_id != job_id:
                return False
            if self._job.status in {"completed", "error", "cancelled"}:
                # The job already settled while its worker is still exiting: a cancel now must
                # not flip it to cancelling or SIGTERM a finishing worker.
                return True
            if self._proc is None or not self._proc.is_alive():
                return True
            self._job.status = "cancelling"
            self._emit({"type": EVENT_JOB_CANCELLING, "ts": time.time(), "job_id": job_id})
            try:
                self._proc.terminate()
            except (AttributeError, OSError):
                pass
            return True

    @job_read(lambda self, *args, **kwargs: None)
    def get_status(self, job_id: str) -> dict | None:
        """UI-friendly structured snapshot; an alternative to SSE."""
        with self._lock:
            if self._job is None or self._job.job_id != job_id:
                return None
            job = self._job
            return {
                "job_id": job.job_id,
                "status": job.status,
                "stage": job.stage,
                "current_column": job.current_column,
                "completed_columns": list(job.completed_columns),
                "batch": {"idx": job.batch.idx, "total": job.batch.total},
                "progress": {
                    "done": job.progress.done,
                    "total": job.progress.total,
                    "percent": job.progress.percent,
                    "eta_sec": job.progress.eta_sec,
                    "rate": job.progress.rate,
                    "ok": job.progress.ok,
                    "failed": job.progress.failed,
                },
                "column_progress": {
                    "done": job.column_progress.done,
                    "total": job.column_progress.total,
                    "percent": job.column_progress.percent,
                    "eta_sec": job.column_progress.eta_sec,
                    "rate": job.column_progress.rate,
                    "ok": job.column_progress.ok,
                    "failed": job.column_progress.failed,
                },
                "source_progress": _source_progress_status(job),
                "model_usage": {
                    name: {
                        "model": usage.model,
                        "tokens": {
                            "input": usage.input_tokens,
                            "output": usage.output_tokens,
                            "total": usage.total_tokens,
                            "tps": usage.tps,
                        },
                        "requests": {
                            "success": usage.requests_success,
                            "failed": usage.requests_failed,
                            "total": usage.requests_total,
                            "rpm": usage.rpm,
                        },
                    }
                    for name, usage in job.model_usage.items()
                },
                "rows": job.rows,
                "cols": job.cols,
                "error": job.error,
                "has_analysis": job.analysis is not None,
                "dataset_rows": None if job.dataset is None else len(job.dataset),
                "artifact_path": job.artifact_path,
                "execution_type": job.execution_type,
                "started_at": job.started_at,
                "finished_at": job.finished_at,
            }

    @job_read(lambda self: {"status": "busy" if job_busy(self) else "idle"})
    def get_current_status(self) -> dict | None:
        """Single-job convenience (last/current)."""
        job_id = self.get_current_job_id()
        if job_id is None:
            return None
        return self.get_status(job_id)

    @job_read(lambda self, *args, **kwargs: None)
    def get_current_job_id(self) -> str | None:
        with self._lock:
            return None if self._job is None else self._job.job_id

    @job_read(lambda self, *args, **kwargs: None)
    def get_analysis(self, job_id: str) -> dict | None:
        """Final profiling output (only after job completes)."""
        with self._lock:
            if self._job is None or self._job.job_id != job_id:
                return None
            return self._job.analysis

    @job_read(lambda self, *args, **kwargs: None)
    def get_dataset(
        self,
        job_id: str,
        *,
        limit: int,
        offset: int = 0,
        raw: bool = False,
    ) -> dict[str, Any] | None:
        """Load dataset page (offset + limit) and include total rows."""
        with self._lock:
            if self._job is None or self._job.job_id != job_id:
                return None
            in_memory_dataset = self._job.dataset
            artifact_path = self._job.artifact_path
            job_status = self._job.status
            image_columns = [] if raw else list(self._job.image_columns)

        if in_memory_dataset is not None:
            total = len(in_memory_dataset)
            rows = in_memory_dataset[offset : offset + limit]
            return {"dataset": render_image_columns(rows, image_columns), "total": total}
        if not artifact_path:
            if job_status in {"completed", "error", "cancelled"}:
                return {"error": "artifact path missing"}
            return None

        try:
            base_dataset_path = Path(artifact_path)
            parquet_dir = base_dataset_path / "parquet-files"
            if not parquet_dir.exists():
                if job_status in {"completed", "error", "cancelled"}:
                    return {"error": f"dataset path missing: {parquet_dir}"}
                return None
            if job_status not in {"completed", "error", "cancelled"}:
                # DuckDB opens with FILE_SHARE_DELETE; pyarrow would block the merge rmtree on Windows.
                page = self._load_dataset_page_with_duckdb(
                    parquet_dir = parquet_dir, limit = limit, offset = offset
                )
            else:
                page = self._load_dataset_page(parquet_dir = parquet_dir, limit = limit, offset = offset)
            if page is not None:
                page["dataset"] = render_image_columns(
                    page["dataset"], image_columns, dataset_dir = base_dataset_path
                )
            return page
        except Exception as exc:
            return {"error": f"dataset load failed: {exc}"}

    @staticmethod
    def _load_dataset_page(*, parquet_dir: Path, limit: int, offset: int) -> dict[str, Any]:
        dataset_page = JobManager._load_dataset_page_with_duckdb(
            parquet_dir = parquet_dir,
            limit = limit,
            offset = offset,
        )
        if dataset_page is not None:
            return dataset_page
        return JobManager._load_dataset_page_with_data_designer(
            parquet_dir = parquet_dir,
            limit = limit,
            offset = offset,
        )

    @staticmethod
    def _load_dataset_page_with_duckdb(
        *, parquet_dir: Path, limit: int, offset: int
    ) -> dict[str, Any] | None:
        parquet_glob = str((parquet_dir / "*.parquet").resolve())
        try:
            import duckdb  # type: ignore
        except Exception:
            return None

        try:
            conn = duckdb.connect(":memory:")
            try:
                # Scan only the shards the page covers; the live preview polls page 1.
                shards = _cached_shard_rows(parquet_dir, parquet_glob)
                if shards is None:
                    read_started_ns = time.time_ns()
                    shards = conn.execute(
                        "SELECT file_name, num_rows FROM parquet_file_metadata(?) ORDER BY file_name",
                        [parquet_glob],
                    ).fetchall()
                    _remember_shard_rows(parquet_dir, parquet_glob, shards, read_started_ns)
                total = sum(int(num_rows) for _, num_rows in shards)
                frames = []
                skip, remaining = int(offset), int(limit)
                for file_name, num_rows in shards:
                    if remaining <= 0:
                        break
                    if skip >= int(num_rows):
                        skip -= int(num_rows)
                        continue
                    frame = conn.execute(
                        "SELECT * FROM read_parquet(?) LIMIT ? OFFSET ?",
                        [file_name, remaining, skip],
                    ).fetchdf()
                    frames.append(frame)
                    remaining -= len(frame.index)
                    skip = 0
            finally:
                conn.close()
        except (RuntimeError, ValueError, duckdb.Error):
            return None

        import pandas as pd

        dataframe = pd.concat(frames, ignore_index = True) if frames else pd.DataFrame()
        rows = dataframe.to_dict(orient = "records")
        return {"dataset": to_preview_jsonable_row(rows), "total": total}

    @staticmethod
    def _load_dataset_page_with_data_designer(
        *, parquet_dir: Path, limit: int, offset: int
    ) -> dict[str, Any]:
        from data_designer.config.utils.io_helpers import read_parquet_dataset

        dataframe = read_parquet_dataset(parquet_dir)
        total = int(len(dataframe.index))
        rows = dataframe.iloc[offset : offset + limit].to_dict(orient = "records")
        return {"dataset": to_preview_jsonable_row(rows), "total": total}

    @job_read(lambda self, *args, **kwargs: None)
    def subscribe(
        self,
        job_id: str,
        *,
        after_seq: int | None = None,
    ) -> Subscription | None:
        """SSE subscribe: get replay buffer + live events stream."""
        with self._lock:
            if self._job is None or self._job.job_id != job_id:
                return None
            q: queue.Queue = queue.Queue(maxsize = 2000)
            self._subs.append(q)
            if after_seq is None:
                replay = list(self._events)
            else:
                replay = [e for e in self._events if int(e.get("seq") or 0) > after_seq]
            return Subscription(replay = replay, _q = q)

    def unsubscribe(self, sub: Subscription) -> None:
        """Drop SSE subscriber (client disconnected)."""
        with self._lock:
            self._subs = [q for q in self._subs if q is not sub._q]

    def _emit(self, event: dict) -> None:
        """Broadcast event to replay buffer + all subscribers."""
        self._seq += 1
        event["seq"] = self._seq
        self._events.append(event)
        stale: list[queue.Queue] = []
        for q in self._subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                stale.append(q)
        if stale:
            self._subs = [q for q in self._subs if q not in stale]

    def _snapshot(self) -> tuple[Job, mp.Process, Any] | None:
        """Grab pointers for the pump loop (avoid holding lock too long)."""
        with self._lock:
            if self._job is None or self._proc is None or self._mp_q is None:
                return None
            return self._job, self._proc, self._mp_q

    @staticmethod
    def _read_queue_with_timeout(q: Any, *, timeout_sec: float) -> dict | None:
        """Try read 1 event from mp queue. Timeout = pump stays responsive."""
        try:
            return coerce_event(q.get(timeout = timeout_sec))
        except queue.Empty:
            return None
        except (EOFError, OSError, ValueError):
            return None

    @staticmethod
    def _drain_queue(q: Any) -> list[dict]:
        """Drain mp queue fast (used on process exit)."""
        events: list[dict] = []
        while True:
            try:
                events.append(coerce_event(q.get_nowait()))
            except queue.Empty:
                return events
            except Exception:
                # Return what we have so the run still finalizes rather than wedging "active".
                logger.exception(
                    "Data-recipe job pump: queue drain failed; finalizing with drained events"
                )
                return events

    def _safe_handle_event(self, job: Job, event: dict) -> None:
        """Apply one event, swallowing any handler error so the pump can't die."""
        # Guarded so an error can't strand the run "active".
        try:
            self._handle_event(job, event)
        except Exception:
            etype = event.get("type") if isinstance(event, dict) else type(event).__name__
            logger.exception("Data-recipe job pump: failed to handle %s event; skipping", etype)

    @job_pump
    def _pump_loop(self) -> None:
        """Background thread: consume worker events and update the job snapshot.

        Guarded so no single event can end the loop; it is the sole writer of the
        snapshot the UI polls, so its death would freeze status/SSE.
        """
        # Bound once: a later start() swaps in the next run, which has its own pump. Re-reading the
        # snapshot here let this pump finalize that run as "process exited" and revoke its key.
        snap = self._snapshot()
        if snap is None:
            return
        job, proc, mp_q = snap
        while True:
            try:
                event = self._read_queue_with_timeout(mp_q, timeout_sec = 0.25)
            except Exception:
                # Only retry while the worker is alive; otherwise finalize instead of spinning forever.
                logger.exception("Data-recipe job pump: queue read failed; continuing")
                if proc.is_alive():
                    time.sleep(0.1)
                    continue
                event = None

            if event is not None:
                self._safe_handle_event(job, event)
                continue

            if proc.is_alive():
                continue

            try:
                for e in self._drain_queue(mp_q):
                    self._safe_handle_event(job, e)

                retired_job: Job | None = None
                with self._lock:
                    if job.status in {
                        "pending",
                        "active",
                        "cancelling",
                    }:
                        if job.status == "cancelling":
                            job.status = "cancelled"
                        else:
                            job.status = "error"
                            job.error = job.error or "process exited"
                        job.finished_at = time.time()
                        event_type = (
                            EVENT_JOB_CANCELLED if job.status == "cancelled" else EVENT_JOB_ERROR
                        )
                        if self._job is job:
                            self._emit(
                                {
                                    "type": event_type,
                                    "ts": time.time(),
                                    "job_id": job.job_id,
                                }
                            )
                        retired_job = job
                if retired_job is not None:
                    self._retire_workflow_key(retired_job)
                    if retired_job.status == "error":
                        log_job_error("data recipe", retired_job.error, retired_job.job_id)
            except Exception:
                logger.exception("Data-recipe job pump: finalization after worker exit failed")
            return

    def _handle_event(self, job: Job, event: dict) -> None:
        """Apply event -> job state + forward to SSE."""
        et = event.get("type")
        msg = event.get("message") if et == "log" else None

        terminal = False
        with self._lock:
            if self._job is None or self._job.job_id != job.job_id:
                return
            if et == EVENT_JOB_STARTED:
                if self._job.status in {"cancelling", "cancelled", "completed", "error"}:
                    return
                self._job.status = "active"
                self._job.artifact_path = event.get("artifact_path") or self._job.artifact_path
                self._job.execution_type = event.get("execution_type") or self._job.execution_type
            if et == EVENT_JOB_COMPLETED:
                self._job.status = "completed"
                self._job.finished_at = time.time()
                self._job.analysis = event.get("analysis")
                self._job.artifact_path = event.get("artifact_path")
                self._job.execution_type = event.get("execution_type")
                self._job.dataset = event.get("dataset")
                if isinstance(self._job.dataset, list):
                    event = {
                        **event,
                        "dataset": render_image_columns(self._job.dataset, self._job.image_columns),
                    }
                self._job.processor_artifacts = event.get("processor_artifacts")
                if self._job.progress.total and self._job.progress.total > 0:
                    self._job.progress.done = self._job.progress.total
                    self._job.progress.percent = 100.0
                terminal = True
            if et == EVENT_JOB_ERROR:
                if self._job.status in {"completed", "error", "cancelled"}:
                    return
                self._job.status = "error"
                self._job.finished_at = time.time()
                self._job.error = event.get("error") or "error"
                terminal = True
            if et == EVENT_JOB_CANCELLED:
                terminal = True

            if msg:
                upd = parse_log_message(msg)
                if upd:
                    apply_update(self._job, upd)

            self._emit(event)

        if terminal:
            self._retire_workflow_key(job)

        if et == EVENT_JOB_ERROR:
            log_job_error("data recipe", job.error, job.job_id, stack = event.get("stack"))

    def _retire_workflow_key(self, job: Job) -> None:
        """Best-effort: errors are swallowed, since the key expires on its own after 24h."""
        key_id = getattr(job, "internal_api_key_id", None)
        if not key_id:
            return
        try:
            from auth import storage  # deferred: avoid circular import
            storage.revoke_internal_api_key(int(key_id))
        except Exception:
            pass
        job.internal_api_key_id = None


_JOB_MANAGER: JobManager | None = None


def get_job_manager() -> JobManager:
    """Singleton JobManager (we only run 1 job anyway)."""
    global _JOB_MANAGER
    if _JOB_MANAGER is None:
        _JOB_MANAGER = JobManager()
    return _JOB_MANAGER
