# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The job runner: scheduled and manual job runs and the heartbeat, each in its own archived
thread of the Claw project (watchable live from the Jobs tab), with what a run reports delivered
into the conversation and, when the owner wants, to Telegram."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import engine, jobs, prompt, store, workspace
from core.claw.channels.base import Outgoing
from core.claw.engine import TurnFailed, answer_parts, chat_sampling
from core.claw.lane import _file_view, final_text, reply_text
from core.claw.live import RunMirror
from core.claw.models import is_connection

if TYPE_CHECKING:
    from core.claw.service import ClawService
    from core.claw.tools import ClawContext

logger = get_logger(__name__)

JOB_POLL_S = 15.0
# A nudge needs at least this much of its run's time left to be worth starting.
MIN_NUDGE_S = 5.0


class JobRunner:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wake: Optional[asyncio.Event] = None
        self.tasks: dict[str, asyncio.Task] = {}
        # job id -> slug, and job id -> (thread id, live run id), while it runs
        self.slugs: dict[str, str] = {}
        self.live: dict[str, tuple[str, Optional[str]]] = {}

    def reset(self) -> None:
        self.wake = asyncio.Event()

    async def loop(self) -> None:
        claw = self.claw
        limit = max(1, int((claw.config.get("jobs") or {}).get("max_parallel") or 2))
        while claw.running:
            # Cleared before looking, so a wake during this pass (a run finishing, /run) is kept.
            self.wake.clear()
            # Due schedules become queued runs; manual runs are queued the same way.
            await asyncio.to_thread(store.claim_due_runs, store.now_ms(), _following_run)
            for run in await asyncio.to_thread(store.queued_runs):
                if run["jobId"] in self.tasks or len(self.tasks) >= limit:
                    continue
                job = await asyncio.to_thread(store.get_job_by_id, run["jobId"])
                if job is None:
                    continue
                if not job["enabled"] and run["source"] == "schedule":
                    # Paused while it waited for a slot; a manual /run of a paused job still runs.
                    await asyncio.to_thread(store.delete_run, run["id"])
                    continue
                task = asyncio.create_task(self.run_job(job, run), name = f"claw-job-{job['slug']}")
                self.tasks[job["id"]] = task
                self.slugs[job["id"]] = job["slug"]
                task.add_done_callback(lambda _t, job_id = job["id"]: self.job_done(job_id))
            next_due = await asyncio.to_thread(store.next_due_at)
            delay = JOB_POLL_S
            if next_due is not None:
                delay = max(1.0, min(JOB_POLL_S, (next_due - store.now_ms()) / 1000))
            try:
                await asyncio.wait_for(self.wake.wait(), timeout = delay)
            except asyncio.TimeoutError:
                pass

    def job_done(self, job_id: str) -> None:
        self.tasks.pop(job_id, None)
        self.slugs.pop(job_id, None)
        self.live.pop(job_id, None)
        # A run queued meanwhile for this job (or waiting for a free slot) starts now.
        if self.wake is not None:
            self.wake.set()

    async def run_job(self, job: dict, run: dict) -> None:
        from storage import studio_db

        claw = self.claw
        kind = job["kind"]
        context, cancel, mirror, thread_id = None, threading.Event(), None, None
        outcome, message, status, error_code, error = None, "", "succeeded", None, None
        parts: list[dict] = []
        # Everything after the run is claimed is inside the try: any failure finishes the run as
        # failed, with the usual notices, instead of leaving it queued.
        try:
            if kind == "heartbeat":
                tasks = await asyncio.to_thread(workspace.heartbeat_tasks)
                if not tasks and run["source"] == "schedule":
                    # Nothing open: no model call and no run in the history.
                    await asyncio.to_thread(store.delete_run, run["id"])
                    return
            recent = await asyncio.to_thread(store.recent_runs, job["id"], 2)
            previous = next((item for item in recent if item["id"] != run["id"]), None)
            started = store.now_ms()
            thread_id = str(uuid.uuid4())
            await asyncio.to_thread(
                studio_db.upsert_chat_thread,
                {
                    "id": thread_id,
                    "title": f"{job['slug']} {time.strftime('%Y-%m-%d %H:%M')}",
                    "modelType": "base",
                    "modelId": job.get("model") or claw.config.get("model") or "claw",
                    "createdAt": started,
                    "updatedAt": started,
                    "projectId": await asyncio.to_thread(
                        store.get_state, workspace.PROJECT_STATE_KEY
                    ),
                    "archived": True,
                },
            )
            await asyncio.to_thread(store.start_run, run["id"], thread_id)
            self.live[job["id"]] = (thread_id, None)
            claw.emit(
                "job_run",
                f"{job['slug']}: started",
                job = job["slug"],
                phase = "started",
                thread_id = thread_id,
            )
            context = claw.context(kind, job["slug"])
            if kind == "heartbeat":
                user = await asyncio.to_thread(
                    jobs.heartbeat_user_message,
                    tasks,
                    started,
                    job["timezone"],
                    await asyncio.to_thread(store.last_delivered_message, job["id"]),
                )
            else:
                user = await asyncio.to_thread(jobs.run_user_message, job, started, previous)
            user_id = str(uuid.uuid4())
            brief = {"jobRunId": run["id"], "brief": kind, "job": job["slug"]}
            await asyncio.to_thread(self._save_job_user, thread_id, user_id, user, brief)
            state = await self.wait_model(job, cancel)
            system = await asyncio.to_thread(
                claw.system_prompt,
                "heartbeat" if kind == "heartbeat" else "job",
                context.workspace,
                job["timezone"],
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            mirror = await RunMirror.open(
                thread_id = thread_id,
                user_message_id = user_id,
                owner_subject = claw.owner_subject,
                kind = kind,
                origins = [],
                model = job.get("model") or claw.models.turn_model() or state.get("model"),
                session_id = workspace.session_id(),
                on_cancel = cancel.set,
            )
            self.live[job["id"]] = (thread_id, mirror.run_id)
            claw.emit("job_live", job = job["slug"], thread_id = thread_id, run_id = mirror.run_id)
            clock: dict = {}
            result = await self.job_turn(
                job, run["id"], messages, context, cancel, state, thread_id, clock, mirror
            )
            if context.job_done is None and claw.running:
                # The run as it happened, tool results included: its report rests on what it found.
                done = prompt._assistant_messages(
                    [*result.steps, {"type": "text", "text": final_text(result.content)}],
                    [0],
                    result.replay,
                )
                if not done or done[-1].get("tool_calls"):
                    done.append({"role": "assistant", "content": "(no reply)"})
                nudge = [
                    *messages,
                    *done,
                    {
                        "role": "user",
                        "content": "You did not call job_done. Call job_done now with notify, "
                        "message and state for this run. Do not start new work.",
                    },
                ]
                try:
                    nudged = await self.job_turn(
                        job,
                        run["id"] + "-nudge",
                        nudge,
                        context,
                        cancel,
                        state,
                        thread_id,
                        clock,
                        mirror,
                    )
                except TurnFailed as failure:
                    if failure.code != "timeout":
                        raise
                    # Out of time: the run ends unreported, as one the model never finished.
                    nudged = None
                if nudged is not None:
                    result.steps.extend(nudged.steps)
                    if nudged.content.strip():
                        result.content = nudged.content
            parts, metadata = answer_parts(result, {"jobRunId": run["id"]})
            await mirror.settle("completed", parts, metadata, result.finish_reason)
            mirror = None
            done = context.job_done
            if done is not None:
                outcome = "finding" if done["notify"] else "nothing"
                message = done["message"] or ""
            elif jobs.looks_like_error(final_text(result.content)):
                status, error_code, error = (
                    "failed",
                    "error_reply",
                    final_text(result.content)[:400],
                )
            else:
                outcome = "unreported"
                message = reply_text(result)
        except TurnFailed as failure:
            if failure.code == "cancelled" and not claw.running:
                if mirror is not None:
                    mirror.discard_now("The claw stopped.")
                raise asyncio.CancelledError from None  # shutdown, as below
            status, error_code, error = "failed", failure.code, failure.message
            parts = failure.partial
        except asyncio.CancelledError:
            # Shutting down: the run stays 'running' and the next start runs it again.
            if mirror is not None:
                mirror.discard_now("The claw stopped.")
            raise
        except Exception as exc:
            logger.exception("claw: job %s crashed", job["slug"])
            status, error_code, error = "failed", "internal", str(exc)[:400]
        if mirror is not None:
            # A failed run keeps what it did in its thread, marked as failed.
            try:
                await mirror.settle(
                    "failed", parts, {"claw": {"jobRunId": run["id"]}}, "error", error
                )
            except Exception:
                logger.exception("claw: could not settle the live run of %s", job["slug"])
        if thread_id is not None and context is not None and context.mcp:
            # MCP sessions are kept per thread, and nothing uses this run's thread again.
            from core.inference.tools import close_mcp_thread_sessions
            try:
                await asyncio.to_thread(close_mcp_thread_sessions, thread_id)
            except Exception:
                logger.exception("claw: could not close the MCP sessions of %s", job["slug"])
        files = context.files if context is not None else []
        await self.settle_job(job, run, status, outcome, message, error_code, error, files)

    async def wait_model(self, job: dict, cancel: threading.Event) -> dict:
        if job.get("model") and is_connection(job["model"]):
            return {"ready": True, "vision": False, "context": None}
        # Studio may have unloaded the model while idle: load the configured one, quietly.
        return await self.claw.models.ensure_model(cancel, notify = False, wait_s = 15 * 60)

    async def job_turn(
        self,
        job: dict,
        run_id: str,
        messages: list[dict],
        context: "ClawContext",
        cancel: threading.Event,
        state: dict,
        thread_id: str,
        clock: dict,
        mirror: Optional[RunMirror] = None,
    ):
        """One completion of a run. `clock` holds the run's deadline: set when its first completion
        starts, so a nudge gets what is left of the job's limit, not a limit of its own."""
        claw = self.claw
        # Chat first: a job waits while the owner is being answered, up to five minutes.
        waited = 0.0
        while claw.lane.turn_active and waited < 300 and claw.running:
            await asyncio.sleep(2)
            waited += 2
        deadline = clock.setdefault(
            "deadline", time.monotonic() + float(job.get("timeoutS") or 900)
        )
        left = deadline - time.monotonic()
        if left < MIN_NUDGE_S:
            raise TurnFailed("timeout", "No time left in this run.")
        kind = "heartbeat" if job["kind"] == "heartbeat" else "job"
        # The heartbeat's approvals follow its own policy, not that of jobs.
        origin = "heartbeat" if kind == "heartbeat" else f"job:{job['slug']}"
        # The run's approval policy, bounded by what is left of its time.
        claw.cancel_event(kind, time_left_s = left, event = cancel)
        model = claw.models.turn_model(job.get("model"))
        return await engine.run_turn(
            claw.app,
            run_id = run_id,
            owner_subject = claw.owner_subject,
            messages = messages,
            tool_fields = claw.tool_fields(
                kind, state.get("vision", False), nudge = True, context = context
            ),
            model = model,
            timezone = job["timezone"],
            cancel_event = cancel,
            timeout_s = left,
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                "session_id": workspace.session_id(),
                "context_overflow": "truncate_oldest",
                "context_policy": "rolling",
                # A nudge replays the run's own tool calls from Studio's tool loop.
                **({"studio_tool_history": True} if prompt.has_tool_history(messages) else {}),
            },
            claw_context = context,
            on_event = claw.turn_events(mirror, origin, thread_id, [], []),
            confirmation_rule = claw.confirmation_rule(kind),
            private_attrs = claw.mcp_attrs(context),
        )

    @staticmethod
    def _save_job_user(thread_id: str, user_id: str, text: str, brief: dict) -> None:
        from storage import studio_db
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": user_id,
                    "threadId": thread_id,
                    "parentId": None,
                    "role": "user",
                    "content": [{"type": "text", "text": text}],
                    # The window shows this run brief folded, under the job's name.
                    "metadata": {"claw": brief},
                    "createdAt": store.now_ms(),
                }
            ],
            return_rows = False,
        )

    async def settle_job(
        self, job, run, status, outcome, message, error_code, error, files
    ) -> None:
        claw = self.claw
        fresh = await asyncio.to_thread(store.get_job_by_id, job["id"]) or job
        to_telegram = bool((claw.config.get("notify") or {}).get("telegram", True))
        pushed = ("telegram",) if to_telegram else ()
        deliveries: list[dict] = []
        entries: list[dict] = []
        header = (
            f"**{job['slug']}** · {jobs._local(store.now_ms(), job['timezone'])[-5:]}\n\n"
            if job["kind"] == "job"
            else ""
        )

        async def alert(text: str) -> None:
            # Into the conversation, and through the outbox to Telegram (durable: the outage that
            # failed the run must not also lose the notice).
            deliveries.append(_delivery("alert", job, text.removeprefix("[claw] "), []))
            rows = [
                {"channel": channel.name, "source": "notice", "steps": [{"plain": text}]}
                | channel.address()
                for channel in claw.delivery.targets(pushed)
            ]
            for row in rows:
                await asyncio.to_thread(store.queue_outbox, row)
                claw.delivery.wake(row["channel"])

        if status == "failed":
            failures = int(fresh.get("consecutiveFailures") or 0) + 1
            await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = failures)
            if failures == 1 and job["deliver"] != "never":
                await alert(
                    f"[claw] Job {job['slug']} failed ({error_code}): {(error or '')[:300]}"
                )
            # Paused already (by the owner during this run, or before a manual run): nothing to
            # pause, and saying so would contradict the pause.
            if failures == 5 and fresh.get("enabled"):
                await asyncio.to_thread(store.update_job, job["id"], enabled = False)
                resume = f"/resume {job['slug']}"
                if job["kind"] == "heartbeat":
                    # Off in claw.json too, so a restart keeps it paused.
                    claw.config.setdefault("heartbeat", {})["enabled"] = False
                    await asyncio.to_thread(claw.persist_config)
                    resume = "/heartbeat on"
                await alert(
                    f"[claw] Job {job['slug']} failed 5 times in a row and was paused. "
                    f"{resume} to try again."
                )
        else:
            if int(fresh.get("consecutiveFailures") or 0) > 0:
                await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = 0)
                # Paused while this run went on: "working again" would read as undoing the pause.
                paused_meanwhile = job["enabled"] and not fresh.get("enabled")
                if job["deliver"] != "never" and not paused_meanwhile:
                    deliveries.append(
                        _delivery("alert", job, f"Job {job['slug']} is working again.", [])
                    )
                    for channel in claw.delivery.targets(pushed):
                        await channel.notice(f"[claw] Job {job['slug']} is working again.")
            wants = job["deliver"] == "always" or (
                job["deliver"] == "on_finding" and outcome == "finding"
            )
            if wants and (message.strip() or files):
                # A finding is news once: one that repeats the last one sent is held back. A job
                # that delivers always (a reminder, a daily summary) sends every run.
                repeat = False
                if job["deliver"] == "on_finding" and not files:
                    last = await asyncio.to_thread(store.last_delivered_message, job["id"])
                    repeat = jobs.is_repeat(message, last)
                if repeat:
                    outcome = f"{outcome}-repeat"
                else:
                    deliveries.append(
                        _delivery("finding", job, message.strip(), [_file_view(f) for f in files])
                    )
                    entries = claw.delivery.entries(
                        Outgoing(
                            "delivery", header + message.strip(), tuple(files), f"job {job['slug']}"
                        ),
                        pushed,
                    )
        delivered = any(item["kind"] == "finding" for item in deliveries)
        await asyncio.to_thread(
            store.finish_run,
            run["id"],
            status,
            outcome = outcome,
            message = message or None,
            error_code = error_code,
            error = error,
            deliver = tuple(entries),
            delivered = delivered,
        )
        for entry in entries:
            claw.delivery.wake(entry["channel"])
        for item in deliveries:
            item["telegram"] = (
                bool(entries) if item["kind"] == "finding" else bool(claw.delivery.targets(pushed))
            )
        if deliveries:
            await asyncio.to_thread(claw.conversation.queue_deliveries, deliveries)
            claw.lane.wake.set()
        where = "queued for Telegram" if entries else "in the Claw window" if delivered else ""
        delivery = where or "not delivered"
        said = (message or error or "").replace(chr(10), " ")[:200]
        line = (
            f"{time.strftime('%Y-%m-%d %H:%M')} {status} {outcome or error_code} "
            f"delivered={int(delivered)} {said}"
        )
        await asyncio.to_thread(workspace.log_job_run, job["slug"], line)
        claw.emit(
            "job_run",
            f"{job['slug']}: {status}, {outcome or error_code}, {delivery}",
            job = job["slug"],
            phase = "finished",
            status = status,
            outcome = outcome,
            delivered = delivered,
            message = message,
            error = error,
        )

    def sync_heartbeat(self) -> None:
        claw = self.claw
        settings = claw.config.get("heartbeat") or {}
        minutes = max(5, min(1440, int(settings.get("every_minutes") or 30)))
        schedule = {"kind": "interval", "minutes": minutes}
        job = store.get_job(jobs.HEARTBEAT_SLUG)
        enabled = bool(settings.get("enabled"))
        if job is None:
            from core.claw.schedule_text import next_run_ms

            # Kept while off too: Run now checks the list once without turning it on.
            job = store.create_job(
                jobs.HEARTBEAT_SLUG,
                "Heartbeat",
                schedule,
                claw.timezone,
                "on_finding",
                next_run_ms(schedule, claw.timezone, store.now_ms()) if enabled else None,
                kind = "heartbeat",
                timeout_s = 600,
            )
            if not enabled:
                store.update_job(job["id"], enabled = False)
            return
        fields: dict[str, Any] = {"enabled": enabled}
        turned_on = enabled and not job["enabled"]
        if turned_on:
            fields["consecutiveFailures"] = 0
        # Turned on, the first check is one interval from now: the next run left from before the
        # pause is stale, and running it at once would put the run after it on the old cadence,
        # possibly seconds later.
        if job["schedule"] != schedule or turned_on or (enabled and not job["nextRunAt"]):
            from core.claw.schedule_text import next_run_ms
            fields["schedule"] = schedule
            # The cadence counts from here, as a job's schedule update does, not the old anchor.
            fields["nextRunAt"] = fields["anchorAt"] = next_run_ms(
                schedule, claw.timezone, store.now_ms()
            )
        store.update_job(job["id"], **fields)


def _delivery(kind: str, job: dict, text: str, files: list[dict]) -> dict:
    return {
        "id": uuid.uuid4().hex,
        "kind": kind,
        "job": job["slug"],
        "jobKind": job["kind"],
        "text": text,
        "files": files,
        "at": store.now_ms(),
    }


def _following_run(job: dict) -> Optional[int]:
    """When a job runs next after its due run is claimed; None ends a one-off job."""
    from core.claw.schedule_text import next_run_ms

    now = store.now_ms()
    try:
        return next_run_ms(
            job["schedule"], job["timezone"], max(now, job["nextRunAt"] or now), job.get("anchorAt")
        )
    except Exception:
        return None
