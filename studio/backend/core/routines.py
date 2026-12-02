# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, TimeoutError
from typing import Any

from starlette.requests import Request

from auth.storage import get_account_by_id
from core.training.account_jobs import (
    account_is_retired,
    job_accounts,
    startup_reconciliation_accounts,
)
from loggers import get_logger
from models.data_recipe import RecipePayload
from storage import routines_db as db
from utils.account_context import AccountContext, account_thread, run_as

logger = get_logger(__name__)


class RoutineSupervisor:
    def __init__(self, app: Any):
        self.app = app
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._workers: dict[str, threading.Thread] = {}
        self._recovery_pending: dict[str, AccountContext] = {}
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._recovery_pending = {
            account.account_id: account for account in startup_reconciliation_accounts()
        }
        self.stop_event.clear()
        self._thread = threading.Thread(target = self._loop, name = "studio-routines", daemon = True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        deadline = time.monotonic() + 5
        if self._thread:
            self._thread.join(timeout = max(0, deadline - time.monotonic()))
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            if worker.is_alive():
                worker.join(timeout = max(0, deadline - time.monotonic()))

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            for account_id, account in list(self._recovery_pending.items()):
                if self.stop_event.is_set():
                    return
                if run_as(account, account_is_retired):
                    del self._recovery_pending[account_id]
                    continue
                try:
                    run_as(account, db.fail_interrupted_runs)
                except Exception:
                    logger.exception("Could not recover interrupted routines for %s", account_id)
                else:
                    del self._recovery_pending[account_id]
            try:
                accounts = job_accounts()
                for account in accounts:
                    if self.stop_event.is_set():
                        return
                    if account.account_id in self._recovery_pending:
                        continue
                    with self._lock:
                        busy = account.account_id in self._workers
                    if busy:
                        continue
                    run_as(account, db.claim_due)
                    queued = run_as(account, db.claim_queued_run)
                    if queued is None:
                        continue
                    try:
                        worker = account_thread(
                            account = account,
                            target = self._execute,
                            args = (account.account_id, queued),
                            name = f"studio-routine-{account.account_id}",
                            daemon = True,
                        )
                        with self._lock:
                            self._workers[account.account_id] = worker
                        worker.start()
                    except Exception:
                        with self._lock:
                            self._workers.pop(account.account_id, None)
                        run_as(
                            account,
                            db.update_run,
                            queued["id"],
                            status = "failed",
                            error = "Studio could not start this routine",
                        )
                        raise
            except Exception:
                logger.exception("Routine scheduling failed")
            self.stop_event.wait(2)

    def _request(self) -> Request:
        port = getattr(self.app.state, "server_port", None) or 8888
        return Request(
            {
                "type": "http",
                "app": self.app,
                "method": "POST",
                "path": "/api/data-recipe/jobs",
                "raw_path": b"/api/data-recipe/jobs",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("127.0.0.1", port),
            }
        )

    def _wait_job(self, job_id: str, completion: Future[dict] | None) -> dict:
        if completion is not None:
            while not self.stop_event.is_set():
                try:
                    return completion.result(timeout = 2)
                except TimeoutError:
                    continue
            raise RuntimeError("Studio stopped before the job finished")

        from core.rag.folder_sync import get_job

        while not self.stop_event.wait(2):
            job = get_job(job_id)
            if job is None:
                raise RuntimeError("The underlying job is no longer available")
            if job["status"] in {"completed", "failed"}:
                return job
        raise RuntimeError("Studio stopped before the job finished")

    def _start_step(
        self,
        step: dict,
        completion: Future[dict] | None = None,
    ) -> str:
        from utils.account_context import current_account

        if self.stop_event.is_set():
            raise RuntimeError("Studio stopped before the job started")
        if step["kind"] == "recipe":
            from routes.data_recipe.jobs import start_recipe_job
            payload = RecipePayload.model_validate(step["recipe"])
            return start_recipe_job(
                payload,
                self._request(),
                credential = (current_account().username, None),
                via_api_key = False,
                completion = completion,
            )["job_id"]
        from core.rag.folder_sync import FolderSyncInProgress, request_sync

        while not self.stop_event.is_set():
            if account_is_retired() or get_account_by_id(current_account().account_id) is None:
                raise RuntimeError("The account is no longer active")
            try:
                return request_sync(step["folder_id"], defer_running = True)
            except FolderSyncInProgress:
                self.stop_event.wait(2)
            except KeyError as exc:
                raise RuntimeError(
                    "The linked folder was removed. Edit this routine to choose another folder."
                ) from exc
        raise RuntimeError("Studio stopped before the job started")

    def _execute(self, account_id: str, run: dict) -> None:
        statuses = [
            {"kind": step["kind"], "label": step["label"], "status": "pending"}
            for step in run["steps"]
        ]
        try:
            db.update_run(run["id"], status = "running", step_statuses = statuses)
            for index, step in enumerate(run["steps"]):
                if self.stop_event.is_set():
                    raise RuntimeError("Studio stopped before the job started")
                if account_is_retired() or get_account_by_id(account_id) is None:
                    raise RuntimeError("The account is no longer active")
                statuses[index]["status"] = "running"
                db.update_run(
                    run["id"], status = "running", current_step = index, step_statuses = statuses
                )
                completion = Future() if step["kind"] == "recipe" else None
                job_id = self._start_step(step, completion)
                statuses[index]["job_id"] = job_id
                db.update_run(run["id"], status = "running", step_statuses = statuses)
                result = self._wait_job(job_id, completion)
                if result["status"] != "completed":
                    raise RuntimeError(str(result.get("error") or f"{step['label']} failed")[:1000])
                statuses[index]["status"] = "completed"
                if step["kind"] == "recipe":
                    statuses[index]["artifact_path"] = result.get("artifact_path")
                else:
                    statuses[index]["summary"] = {
                        key: result[key]
                        for key in ("added", "changed", "deleted", "failed")
                        if key in result
                    }
                db.update_run(run["id"], status = "running", step_statuses = statuses)
            db.update_run(
                run["id"], status = "completed", current_step = len(statuses), step_statuses = statuses
            )
        except Exception as exc:
            logger.exception("Routine run %s failed", run["id"])
            active = next((item for item in statuses if item["status"] == "running"), None)
            if active:
                active["status"] = "failed"
                active["error"] = str(exc)[:1000]
            if not account_is_retired():
                db.update_run(
                    run["id"], status = "failed", step_statuses = statuses, error = str(exc)[:1000]
                )
        finally:
            with self._lock:
                self._workers.pop(account_id, None)
