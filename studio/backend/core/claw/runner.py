# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import carry, engine, jobs, prompt, store, workspace
from core.claw.channels.base import Outgoing
from core.claw.conversation import save_message
from core.claw.engine import TRANSIENT_CODES, TurnFailed, answer_parts, chat_sampling
from core.claw.lane import _file_view, final_text, reply_text
from core.claw.live import RunMirror
from core.claw.models import WAITING, connection_problem, connection_vision, is_connection

if TYPE_CHECKING:
    from core.claw.service import ClawService
    from core.claw.tools import ClawContext

logger = get_logger(__name__)

JOB_POLL_S = 15.0
LOAD_END_S = 15.0
MIN_NUDGE_S = 5.0
RETRY_DELAYS_S = (60, 300, 900)
AWAY_POLL_S = 120
AWAY_LIMIT_MS = 24 * 3600 * 1000


class JobRunner:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wake: Optional[asyncio.Event] = None
        self.tasks: dict[str, asyncio.Task] = {}
        self.slugs: dict[str, str] = {}
        self.live: dict[str, tuple[str, Optional[str]]] = {}
        self.cancels: dict[str, threading.Event] = {}
        self.stopping: set[str] = set()
        self.swaps: list[Any] = []
        # Swaps whose load the agent's stop ended: the job's model is not there, nor maybe the earlier one.
        self.cut_short: list[Any] = []
        self.borrowing: set[str] = set()
        # The going jobs that need a local model; True for one that brings its own in place of what is loaded.
        self.local: dict[str, bool] = {}
        self._giving_back = asyncio.Lock()

    def reset(self) -> None:
        self.wake = asyncio.Event()

    def own_model(self, job: dict) -> Optional[str]:
        if job["kind"] == "heartbeat":
            return (self.claw.config.get("heartbeat") or {}).get("model")
        return job.get("model")

    async def takes_model(self, job: dict) -> bool:
        """Whether the job can start now. A job that brings its own model runs alone among the local ones,
        from its start until the earlier model is back: another would lose its model, or put back the wrong one.
        """
        from core.scheduled_tasks.scheduler import _model_is_loaded

        own = self.own_model(job)
        if is_connection(own or self.claw.config.get("model")):
            return True
        if self.swaps or self.cut_short or any(self.local.values()):
            return False
        brings = bool(own) and not await asyncio.to_thread(_model_is_loaded, own)
        if brings and self.local:
            return False
        self.local[job["id"]] = brings
        return True

    async def give_back_models(self) -> None:
        # A restart can come while the stopped agent is still giving a model back.
        async with self._giving_back:
            for swap in list(self.swaps):
                if self.tasks.get(str(swap.task_id).removeprefix("claw:")) is not None:
                    continue
                if await self.claw.models.give_back(swap):
                    self.swaps.remove(swap)
            for swap in list(self.cut_short):
                if await self.claw.models.give_back(swap, loaded = False):
                    self.cut_short.remove(swap)

    async def end_loads(self) -> None:
        """Before the jobs are cancelled: a load ends by its event, and only then is it known what is loaded."""
        for job_id in self.borrowing & self.cancels.keys():
            self.cancels[job_id].set()
        if tasks := [self.tasks[job_id] for job_id in self.borrowing & self.tasks.keys()]:
            await asyncio.wait(tasks, timeout = LOAD_END_S)

    async def give_back_after_stop(self) -> None:
        """The job loop gives models back, and it ended with the agent."""
        while (self.swaps or self.cut_short) and not self.claw.running:
            await self.give_back_models()
            if self.swaps or self.cut_short:
                await asyncio.sleep(JOB_POLL_S)

    async def loop(self) -> None:
        claw = self.claw
        for run in await asyncio.to_thread(store.interrupted_runs):
            await self.give_up(run)
        while claw.running:
            self.wake.clear()
            limit = max(1, int((claw.config.get("jobs") or {}).get("max_parallel") or 2))
            for job_id in list(self.cancels):
                if await asyncio.to_thread(store.get_job_by_id, job_id) is None:
                    self.cancel_run(job_id)
            await self.give_back_models()
            await asyncio.to_thread(store.claim_due_runs, store.now_ms(), self.following_run)
            for run in await asyncio.to_thread(store.queued_runs):
                if run["jobId"] in self.tasks or len(self.tasks) >= limit:
                    continue
                job = await asyncio.to_thread(store.get_job_by_id, run["jobId"])
                if job is None:
                    continue
                if not job["enabled"] and run["source"] == "schedule":
                    await asyncio.to_thread(store.delete_run, run["id"])
                    continue
                if not await self.takes_model(job):
                    continue
                task = asyncio.create_task(self.run_job(job, run), name = f"claw-job-{job['slug']}")
                self.tasks[job["id"]] = task
                self.slugs[job["id"]] = job["slug"]
                self.cancels[job["id"]] = threading.Event()
                task.add_done_callback(lambda _t, job_id = job["id"]: self.job_done(job_id))
            next_due = await asyncio.to_thread(store.next_due_at)
            delay = JOB_POLL_S
            if next_due is not None:
                delay = max(1.0, min(JOB_POLL_S, (next_due - store.now_ms()) / 1000))
            try:
                await asyncio.wait_for(self.wake.wait(), timeout = delay)
            except asyncio.TimeoutError:
                pass

    async def give_up(self, run: dict) -> None:
        job = await asyncio.to_thread(store.get_job_by_id, run["jobId"])
        if job is None:
            return
        error = f"Unsloth stopped {run['restarts'] + 1} times while this run was going."
        await self.settle_job(job, run, "failed", None, "", "interrupted", error, [])

    def following_run(self, job: dict) -> Optional[int]:
        from core.claw.schedule_text import next_run_ms

        now = store.now_ms()
        try:
            following = next_run_ms(
                job["schedule"],
                job["timezone"],
                max(now, job["nextRunAt"] or now),
                job.get("anchorAt"),
            )
        except Exception:
            return None
        return self.after_quiet(job, following)

    def after_quiet(self, job: dict, at: Optional[int]) -> Optional[int]:
        if at is None or job["kind"] != "heartbeat":
            return at
        settings = self.claw.config.get("heartbeat") or {}
        return jobs.quiet_until(settings, job["timezone"], at) or at

    def job_done(self, job_id: str) -> None:
        self.tasks.pop(job_id, None)
        self.slugs.pop(job_id, None)
        self.live.pop(job_id, None)
        self.cancels.pop(job_id, None)
        self.local.pop(job_id, None)
        self.stopping.discard(job_id)
        if self.wake is not None:
            self.wake.set()

    def cancel_run(self, job_id: str) -> bool:
        cancel = self.cancels.get(job_id)
        if cancel is None:
            return False
        self.stopping.add(job_id)
        cancel.set()
        thread_id, _ = self.live.get(job_id) or (None, None)
        self.claw.broker.expire_turn(thread_id, chat_only = False)
        return True

    async def stop(self, name: str) -> str:
        try:
            job = await asyncio.to_thread(jobs._find, name, heartbeat = True)
        except jobs.JobError as exc:
            return f"Error: {exc}"
        job_id = job["id"]
        while True:
            going = self.cancel_run(job_id)
            # Saved right away: a restart must not bring the run back.
            run = await asyncio.to_thread(store.stop_run, job_id, going, self.following_run)
            if run is not None and run["status"] == "queued":
                await self.settle_job(job, run, "stopped", None, "", None, None, [])
            if going or run is not None:
                return await asyncio.to_thread(jobs.stopped_text, job)
            task = self.tasks.get(job_id)
            if task is None:
                return jobs.not_running_text(job)
            if job_id not in self.cancels:
                await asyncio.wait({task})

    @staticmethod
    def keep_steps(
        mirror: RunMirror, steps: list[dict], thread_id: str, cut: list[str], files: list[dict]
    ) -> None:
        mirror.keep_now(steps, "The agent stopped.", files)
        if steps:
            carry.forget(thread_id, cut)

    def closing(self, job_id: str) -> bool:
        self.cancels.pop(job_id, None)
        return job_id in self.stopping

    async def run_job(self, job: dict, run: dict) -> None:
        from storage import studio_db

        claw = self.claw
        kind = job["kind"]
        context, cancel, mirror, thread_id = None, self.cancels[job["id"]], None, None
        outcome, message, status, error_code, error = None, "", "succeeded", None, None
        parts: list[dict] = []
        clock: dict = {}
        before: list[dict] = []
        cut: list[str] = []
        # Everything after the claim is inside the try, so a failure never leaves the run queued.
        try:
            if kind == "heartbeat":
                tasks = await asyncio.to_thread(workspace.heartbeat_tasks)
                now = store.now_ms()
                quiet = self.after_quiet(job, now) != now
                if (quiet or not tasks) and run["source"] == "schedule":
                    await asyncio.to_thread(store.delete_run, run["id"])
                    if not quiet:
                        await self.tell_taken(job)
                    return
            recent = await asyncio.to_thread(store.recent_runs, job["id"], 2)
            previous = next((item for item in recent if item["id"] != run["id"]), None)
            started = store.now_ms()
            question, before, cut = await asyncio.to_thread(carry.of_run, run["threadId"])
            new_thread = run["threadId"] if question else str(uuid.uuid4())
            if not await asyncio.to_thread(store.start_run, run["id"], new_thread):
                return
            thread_id = new_thread
            await asyncio.to_thread(
                studio_db.upsert_chat_thread,
                {
                    "id": thread_id,
                    "title": f"{job['slug']} {time.strftime('%Y-%m-%d %H:%M')}",
                    "modelType": "base",
                    "modelId": self.own_model(job) or claw.config.get("model") or "claw",
                    "createdAt": started,
                    "updatedAt": started,
                    "projectId": await asyncio.to_thread(
                        store.get_state, workspace.PROJECT_STATE_KEY
                    ),
                    "archived": True,
                },
            )
            self.live[job["id"]] = (thread_id, None)
            claw.emit(
                "job_run",
                f"{job['slug']}: started",
                job = job["slug"],
                phase = "started",
                thread_id = thread_id,
            )
            context = claw.context(kind, job["slug"])
            context.thread_id, context.job_id = thread_id, job["id"]
            context.files += await asyncio.to_thread(carry.queued, thread_id, cut)
            context.job_done = carry.job_done(before)
            orders = tasks if kind == "heartbeat" else workspace.read_job_goal(job["slug"])
            context.orders = "\n".join(orders)
            window = None
            if not is_connection(self.turn_model(job)):
                window = (await claw.models.model_state()).get("context")
            user_id = question["id"] if question else str(uuid.uuid4())
            brief = {"jobRunId": run["id"], "brief": kind, "job": job["slug"]}

            def write_brief(window: Optional[int]) -> str:
                if kind == "heartbeat":
                    last = store.last_delivered_message(job["id"])
                    text = jobs.heartbeat_user_message(
                        tasks, started, job["timezone"], last, window
                    )
                else:
                    text = jobs.run_user_message(job, started, previous, run, window)
                # The window it was fitted to: a run that goes on later can have a smaller one.
                note = {**brief, "window": window}
                save_message(thread_id, user_id, None, "user", text, note, started)
                return text

            if question:
                user = prompt.user_text(question)
                window = ((question.get("metadata") or {}).get("claw") or {}).get("window")
            else:
                user = await asyncio.to_thread(write_brief, window)
            state = await self.wait_model(job, run, cancel)
            # The model that runs the job is loaded only now, and its window decides how much fits.
            fits = state.get("context")
            smaller = fits is not None and (window is None or fits < window)
            if smaller or (fits != window and not question):
                user = await asyncio.to_thread(write_brief, fits)
            served = self.turn_model(job) or state.get("model")
            await asyncio.to_thread(store.set_run_model, run["id"], served)
            system = await asyncio.to_thread(
                claw.system_prompt,
                "heartbeat" if kind == "heartbeat" else "job",
                context,
                job["timezone"],
                state.get("context"),
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                *carry.as_messages(before),
            ]
            mirror = await RunMirror.open(
                thread_id = thread_id,
                user_message_id = user_id,
                owner_subject = claw.owner_subject,
                kind = kind,
                origins = [],
                model = served,
                session_id = workspace.session_id(),
                on_cancel = lambda: claw.spawn(self.stop(job["slug"]), "claw-job-stop"),
            )
            self.live[job["id"]] = (thread_id, mirror.run_id)
            claw.emit("job_live", job = job["slug"], thread_id = thread_id, run_id = mirror.run_id)
            result = await self.job_turn(
                job, run["id"], messages, context, cancel, state, thread_id, clock, mirror
            )
            parts, metadata = answer_parts(result, {"jobRunId": run["id"]})
            if context.job_done is None and claw.running:
                done = prompt._assistant_messages(
                    [*result.steps, {"type": "text", "text": final_text(result.content)}],
                    [0],
                    result.replay,
                )
                if not done or done[-1].get("tool_calls"):
                    done.append({"role": "assistant", "content": "(no reply)"})
                from core.inference.context_window import JOB_DONE_NUDGE

                nudge = [
                    *messages,
                    *done,
                    {"role": "user", "content": JOB_DONE_NUDGE},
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
                    nudged = None
                if nudged is not None:
                    result.steps.extend(nudged.steps)
                    if nudged.content.strip():
                        result.content = nudged.content
                    parts, metadata = answer_parts(result, {"jobRunId": run["id"]})
            if self.closing(job["id"]):
                raise TurnFailed("cancelled")
            await mirror.settle("completed", parts, metadata, result.finish_reason, before = before)
            mirror = None
            await asyncio.to_thread(carry.forget, thread_id, cut)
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
                    done = carry.finished(failure.partial)
                    self.keep_steps(mirror, [*before, *parts, *done], thread_id, cut, context.files)
                raise asyncio.CancelledError from None
            status, error_code, error = "failed", failure.code, failure.message
            if error_code == "timeout" and time.monotonic() >= clock.get("deadline", float("inf")):
                error = jobs.limit_reached(job)
            parts = [*parts, *failure.partial]
        except asyncio.CancelledError:
            if mirror is not None:
                done = carry.live_parts(context.live)
                self.keep_steps(mirror, [*before, *parts, *done], thread_id, cut, context.files)
            raise
        except Exception as exc:
            logger.exception("claw: job %s crashed", job["slug"])
            status, error_code, error = "failed", "internal", str(exc)[:400]
        ended, reason = "failed", "error"
        if self.closing(job["id"]):
            status, error_code, error = "stopped", None, None
            ended = reason = "cancelled"
            if thread_id is not None:
                from core.inference import tool_tasks
                for task in tool_tasks.thread_tasks(thread_id):
                    task.stop("user")
        if mirror is not None:
            try:
                source = {"jobRunId": run["id"], carry.UNFINISHED: status == "failed"}
                if status == "failed":
                    source[carry.QUEUED] = list(context.files)
                await mirror.settle(ended, parts, {"claw": source}, reason, error, before = before)
                await asyncio.to_thread(carry.forget, thread_id, cut)
            except Exception:
                logger.exception("claw: could not settle the live run of %s", job["slug"])
        if thread_id is not None and context is not None and context.mcp:
            from core.inference.tools import close_mcp_thread_sessions
            try:
                await asyncio.to_thread(close_mcp_thread_sessions, thread_id)
            except Exception:
                logger.exception("claw: could not close the MCP sessions of %s", job["slug"])
        if thread_id is not None:
            claw.broker.expire_turn(thread_id, chat_only = False)
        files = context.files if context is not None else []
        if status == "failed" and await self.retry_later(job, run, error_code, error):
            return
        await self.settle_job(job, run, status, outcome, message, error_code, error, files)

    async def retry_later(
        self, job: dict, run: dict, code: Optional[str], error: Optional[str]
    ) -> bool:
        if code == WAITING:
            return await self.wait_until_away(job, run, error)
        attempt = int(run.get("attempt") or 0)
        if code not in (*TRANSIENT_CODES, "model_failed") or attempt >= len(RETRY_DELAYS_S):
            return False
        fresh = await asyncio.to_thread(store.get_job_by_id, job["id"])
        if fresh is None or (not fresh["enabled"] and run["source"] == "schedule"):
            return False
        at = store.now_ms() + int(RETRY_DELAYS_S[attempt] * 1000)
        if fresh["enabled"] and fresh["nextRunAt"] and fresh["nextRunAt"] <= at:
            return False
        await asyncio.to_thread(store.retry_run, run["id"], at, code, error)
        minutes = max(1, round(RETRY_DELAYS_S[attempt] / 60))
        self.claw.emit(
            "job_run",
            f"{job['slug']}: failed ({code}), trying again in {minutes} min",
            job = job["slug"],
            phase = "retrying",
        )
        return True

    async def wait_until_away(self, job: dict, run: dict, error: Optional[str]) -> bool:
        now = store.now_ms()
        fresh = await asyncio.to_thread(store.get_job_by_id, job["id"])
        if fresh is None or not fresh["enabled"] or now - run["createdAt"] > AWAY_LIMIT_MS:
            return False
        at = now + AWAY_POLL_S * 1000
        if fresh["nextRunAt"] and fresh["nextRunAt"] <= at:
            following = await asyncio.to_thread(self.following_run, fresh)
            await asyncio.to_thread(store.update_job, job["id"], nextRunAt = following)
        await asyncio.to_thread(store.retry_run, run["id"], at, WAITING, error, counts = False)
        self.claw.emit(
            "job_run",
            f"{job['slug']}: waits until its model can load",
            job = job["slug"],
            phase = "waiting",
        )
        return True

    def turn_model(self, job: dict) -> Optional[str]:
        return self.own_model(job) or self.claw.models.turn_model()

    async def wait_model(self, job: dict, run: dict, cancel: threading.Event) -> dict:
        from core.scheduled_tasks.scheduler import _model_is_loaded

        own = self.own_model(job)
        if is_connection(own):
            problem = await asyncio.to_thread(connection_problem, own)
            if problem:
                raise TurnFailed("connection_unavailable", problem)
            vision = await asyncio.to_thread(connection_vision, own)
            return {"ready": True, "vision": vision, "context": None, "model": own}
        if own:
            if not await asyncio.to_thread(_model_is_loaded, own):
                self.borrowing.add(job["id"])
                try:
                    swap = await self.claw.models.borrow(
                        job, own, run["source"] == "schedule", cancel
                    )
                finally:
                    self.borrowing.discard(job["id"])
                self.swaps.append(swap)
            return await self.claw.models.model_state(own)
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
        from state.tool_policy import TOOL_CALLS_PAUSED_MESSAGE, tool_calls_paused

        claw = self.claw
        if tool_calls_paused():
            raise TurnFailed("tools_paused", TOOL_CALLS_PAUSED_MESSAGE)
        waited = 0.0
        while claw.lane.turn_active and waited < 300 and claw.running and not cancel.is_set():
            await asyncio.sleep(0.5)
            waited += 0.5
        if cancel.is_set():
            raise TurnFailed("cancelled")
        deadline = clock.setdefault(
            "deadline", time.monotonic() + (float(job.get("timeoutS") or 0) or float("inf"))
        )
        left = deadline - time.monotonic()
        if left < MIN_NUDGE_S:
            raise TurnFailed("timeout", "No time left in this run.")
        limited = left if left != float("inf") else None
        kind = "heartbeat" if job["kind"] == "heartbeat" else "job"
        origin = "heartbeat" if kind == "heartbeat" else f"job:{job['slug']}"
        claw.cancel_event(kind, time_left_s = limited, event = cancel)
        model = self.turn_model(job)
        for message in messages:
            context.saw(message.get("content"))
            context.brought_in(message.get("name"), message.get("content"))
        effort = job.get("reasoningEffort") or claw.config.get("reasoning_effort")
        return await engine.run_turn(
            claw.app,
            run_id = run_id,
            owner_subject = claw.owner_subject,
            messages = messages,
            tool_fields = claw.tool_fields(
                kind, bool(state.get("vision")), nudge = True, context = context
            ),
            model = model,
            timezone = job["timezone"],
            cancel_event = cancel,
            timeout_s = limited,
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                "max_tool_calls_per_message": claw.lane.chat_tool_calls(),
                "session_id": workspace.session_id(),
                "context_overflow": "truncate_oldest",
                **({"studio_tool_history": True} if prompt.has_tool_history(messages) else {}),
            },
            claw_context = context,
            effort = effort,
            on_event = claw.turn_events(mirror, origin, thread_id, [], [], context, limited),
            confirmation_rule = claw.confirmation_rule(context),
            private_attrs = claw.mcp_attrs(context),
        )

    async def settle_job(
        self, job, run, status, outcome, message, error_code, error, files
    ) -> None:
        claw = self.claw
        fresh = await asyncio.to_thread(store.get_job_by_id, job["id"]) or job
        pushed = self.pushed()
        taken = await asyncio.to_thread(workspace.taken_tasks) if job["kind"] == "heartbeat" else []
        told: list[str] = []
        deliveries: list[dict] = []
        entries: list[dict] = []
        header = (
            f"**{job['slug']}** · {jobs._local(store.now_ms(), job['timezone'])[-5:]}\n\n"
            if job["kind"] == "job"
            else ""
        )

        async def alert(text: str) -> None:
            deliveries.append(_delivery("alert", job, text.removeprefix("[Agent] "), []))
            rows = [
                {"channel": channel.name, "source": "notice", "steps": [{"plain": text}]}
                | channel.address()
                for channel in claw.delivery.targets(pushed)
            ]
            for row in rows:
                await asyncio.to_thread(store.queue_outbox, row)
                claw.delivery.wake(row["channel"])

        if status == "failed":
            if run.get("attempt"):
                error = (
                    f"{(error or error_code or '').rstrip('.')} (tried {run['attempt'] + 1} times)."
                )
            failures = int(fresh.get("consecutiveFailures") or 0) + 1
            if error_code == "token_limit":
                # Over once the limit resets: told once, never a reason to pause the job.
                failures = min(failures, 4)
            await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = failures)
            if failures == 1 and job["deliver"] != "never":
                await alert(
                    f"[Agent] Job {job['slug']} failed ({error_code}): {(error or '')[:300]}"
                )
            if failures == 5 and fresh.get("enabled"):
                await asyncio.to_thread(store.update_job, job["id"], enabled = False)
                resume = f"/resume {job['slug']}"
                if job["kind"] == "heartbeat":
                    await asyncio.to_thread(claw.set_heartbeat, False)
                    resume = "/heartbeat on"
                await alert(
                    f"[Agent] Job {job['slug']} failed 5 times in a row and was paused. "
                    f"{resume} to try again."
                )
        elif status != "stopped":
            if int(fresh.get("consecutiveFailures") or 0) > 0:
                await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = 0)
                paused_meanwhile = job["enabled"] and not fresh.get("enabled")
                if job["deliver"] != "never" and not paused_meanwhile:
                    deliveries.append(
                        _delivery("alert", job, f"Job {job['slug']} is working again.", [])
                    )
                    for channel in claw.delivery.targets(pushed):
                        await channel.notice(f"[Agent] Job {job['slug']} is working again.")
            wants = job["deliver"] == "always" or (
                job["deliver"] == "on_finding" and outcome == "finding"
            )
            if wants and (message.strip() or files):
                repeat = False
                if job["deliver"] == "on_finding" and not files:
                    last = await asyncio.to_thread(store.last_delivered_message, job["id"])
                    repeat = jobs.is_repeat(message, last)
                if repeat:
                    outcome = f"{outcome}-repeat"
                else:
                    text, told = message.strip(), taken
                    if taken:
                        text = f"{text}\n\n{workspace.taken_text(taken)}".strip()
                    deliveries.append(
                        _delivery("finding", job, text, [_file_view(f) for f in files])
                    )
                    entries = claw.delivery.entries(
                        Outgoing("delivery", header + text, tuple(files), f"job {job['slug']}"),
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
        if told:
            await asyncio.to_thread(workspace.taken_told, told)
        elif taken:
            await self.tell_taken(job)
        where = "queued for Telegram" if entries else "in the Agent window" if delivered else ""
        delivery = where or "not delivered"
        said = (message or error or "").replace(chr(10), " ")[:200]
        result = outcome or error_code or "by the owner"
        line = (
            f"{time.strftime('%Y-%m-%d %H:%M')} {status} {result} "
            f"delivered={int(delivered)} {said}"
        )
        await asyncio.to_thread(jobs.log_run, job, line)
        if await asyncio.to_thread(store.get_job_by_id, job["id"]) is None:
            # Deleted while it ran: the run wrote the folder again, and its own chat is still there.
            await asyncio.to_thread(jobs.remove_files, job)
            thread_id, _ = self.live.get(job["id"]) or (None, None)
            if thread_id:
                await asyncio.to_thread(store.delete_run_threads, [thread_id])
        claw.emit(
            "job_run",
            f"{job['slug']}: {status}, {result}, {delivery}",
            job = job["slug"],
            phase = "finished",
            thread_id = (self.live.get(job["id"]) or (None,))[0],
            status = status,
            outcome = outcome,
            delivered = delivered,
            message = message,
            error = error,
        )

    def pushed(self) -> tuple[str, ...]:
        to_telegram = bool((self.claw.config.get("notify") or {}).get("telegram", True))
        return ("telegram",) if to_telegram else ()

    async def tell_taken(self, job: dict) -> None:
        """A message of its own, where the heartbeat sent none."""
        claw = self.claw
        tasks = await asyncio.to_thread(workspace.taken_tasks)
        if tasks and job["deliver"] != "never":
            text = workspace.taken_text(tasks)
            rows = claw.delivery.entries(Outgoing("delivery", text, (), "heartbeat"), self.pushed())
            for row in rows:
                await asyncio.to_thread(store.queue_outbox, row)
                claw.delivery.wake(row["channel"])
            note = {**_delivery("note", job, text, []), "telegram": bool(rows)}
            await asyncio.to_thread(claw.conversation.queue_deliveries, [note])
            claw.lane.wake.set()
        await asyncio.to_thread(workspace.taken_told, tasks)

    def sync_heartbeat(self) -> None:
        claw = self.claw
        from core.claw.schedule_text import next_run_ms

        settings = claw.config.get("heartbeat") or {}
        minutes = max(5, min(1440, int(settings.get("every_minutes") or 30)))
        schedule = {"kind": "interval", "minutes": minutes}
        job = store.get_job(jobs.HEARTBEAT_SLUG)
        enabled = bool(settings.get("enabled"))
        if job is None:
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
            fields = {"enabled": enabled}
            if enabled:
                fields["nextRunAt"] = self.after_quiet(job, job["nextRunAt"])
            store.update_job(job["id"], **fields)
            return
        fields: dict[str, Any] = {"enabled": enabled, "timezone": claw.timezone}
        turned_on = enabled and not job["enabled"]
        if turned_on:
            fields["consecutiveFailures"] = 0
        now = store.now_ms()
        anchor = job.get("anchorAt")
        if job["schedule"] != schedule or turned_on or (enabled and not job["nextRunAt"]):
            fields["schedule"] = schedule
            anchor = fields["nextRunAt"] = fields["anchorAt"] = next_run_ms(
                schedule, claw.timezone, now
            )
        if enabled and (fields.get("nextRunAt") or job["nextRunAt"]) > now:
            moved = {**job, "timezone": claw.timezone}
            fields["nextRunAt"] = self.after_quiet(
                moved, next_run_ms(schedule, claw.timezone, now, anchor)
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
