# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import fit, jobs, prompt, research, store, workspace
from core.claw.approvals import (
    RULE_FILES,
    ApprovalBroker,
    TurnInfo,
    claw_confirmation_rule,
    trusted_prefixes,
)
from core.claw.browser import CLAW_BROWSER_TOOLS, BrowserHosts
from core.claw.channels.base import Channel, Inbound
from core.claw.channels.studio import StudioChannel, recent_notices
from core.claw.commands import CommandRouter, help_items
from core.claw.conversation import Conversation
from core.claw.delivery import Delivery
from core.claw.engine import _task_cancelling
from core.claw.events import ClawEvents
from core.claw.files import FORWARDED
from core.claw.lane import ChatLane
from core.claw.live import RunMirror
from core.claw.models import ModelKeeper, find_model, model_problem
from core.claw.runner import JobRunner
from core.claw.tools import ClawContext, own_tools
from core.claw.watch import StudioWatcher

logger = get_logger(__name__)

WATCHDOG_S = 120.0
STOP_WAIT_S = 10.0
OWNER_STATE_KEY = "owner_subject"
STARTED_STATE_KEY = "first_started_at"
INTRO_STATE_KEY = "intro_seen_at"
SUMMARY_STATE_KEY = "summary_open"
MENU_PINS_STATE_KEY = "menu_pins"
CHAT_VIEW_STATE_KEY = "chat_view"
EXPAND_THINKING_STATE_KEY = "expand_thinking"

STATUS_KEYS = (
    STARTED_STATE_KEY,
    INTRO_STATE_KEY,
    SUMMARY_STATE_KEY,
    MENU_PINS_STATE_KEY,
    CHAT_VIEW_STATE_KEY,
    EXPAND_THINKING_STATE_KEY,
    workspace.PROJECT_STATE_KEY,
    "thread_id",
)

JOB_TOOLS = [
    "web_search",
    "python",
    "terminal",
    "edit_file",
    "view_image",
    "generate_image",
    "generate_video",
]
CHAT_TOOLS = [*JOB_TOOLS, "search_conversation"]

_service: Optional["ClawService"] = None


def get_service(app: Any = None) -> "ClawService":
    global _service
    if _service is None:
        _service = ClawService(app)
    elif app is not None and _service.app is None:
        _service.app = app
    return _service


_AUTOSTART_RETRY_S = (2, 4, 8, 16)


async def autostart(app: Any, delay_s: float = 3.0) -> None:
    from utils.account_context import OWNER_USERNAME

    try:
        # Also for an agent that stays off: its window shows these files.
        await asyncio.to_thread(workspace.take_restored)
    except Exception:
        logger.exception("claw: could not take the memory files of a restored backup")
    try:
        config = await asyncio.to_thread(claw_config.load_config)
    except ValueError as exc:
        logger.warning("claw: not started: %s", exc)
        return
    if not config.get("enabled"):
        return
    await asyncio.sleep(delay_s)
    service = get_service(app)
    subject = await asyncio.to_thread(store.get_state, OWNER_STATE_KEY)
    try:
        for wait_s in (*_AUTOSTART_RETRY_S, None):
            try:
                await service.start(owner_subject = str(subject or OWNER_USERNAME))
                return
            except ClawConflict:
                if wait_s is None or service.running:
                    raise
                await asyncio.sleep(wait_s)
    except Exception as exc:
        service.last_error = str(exc)[:400]
        logger.exception("claw: could not start at Unsloth's start")


class ClawConflict(Exception):
    pass


class ClawNotConfigured(Exception):
    pass


class ClawService:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.running = False
        # The owner stops the agent: what goes on is ended, and nothing new begins.
        self.ending = False
        self.starting = False
        self.controller: Optional[str] = None
        self.lease_id: Optional[str] = None
        self.started_at: Optional[int] = None
        self.config: dict = {}
        self.owner_subject = ""
        self.account = None
        self.full_access = False
        self.last_error: Optional[str] = None
        self.events = ClawEvents()
        self.models = ModelKeeper(self)
        self.conversation = Conversation(self)
        self.lane = ChatLane(self)
        self.runner = JobRunner(self)
        self.commands = CommandRouter(self)
        self.delivery = Delivery(self)
        self.broker = ApprovalBroker(self)
        self.hosts = BrowserHosts(self)
        self.studio = StudioChannel(self)
        self.watcher = StudioWatcher(self)
        self.telegram = None
        self.telegram_paused = False
        self._turns: dict[str, TurnInfo] = {}
        self._threads: set[str] = set()
        self._full_access_flag = False
        self._home_lock = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tasks: list[asyncio.Task] = []
        self._telegram_tasks: list[asyncio.Task] = []
        self._background: set[asyncio.Task] = set()
        self._stopper: Optional[asyncio.Task] = None
        self._giving_back: Optional[asyncio.Task] = None
        self._given_up = 0
        self._lock = asyncio.Lock()
        # Held from writing a choice to claw.json until it is in use: no other writer gets in between.
        self.config_lock = asyncio.Lock()

    def emit(
        self,
        kind: str,
        text: str = "",
        /,
        **extra: Any,
    ) -> dict:
        return self.events.emit(kind, text, **extra)

    def emit_queue(self) -> None:
        if self._loop is not None:
            self.spawn(self._emit_queue(), "claw-queue")

    async def _emit_queue(self) -> None:
        self.emit("queue", queue = await asyncio.to_thread(self.queue_view))

    def queue_view(self) -> list[dict]:
        return [
            {
                "inbound_id": row["id"],
                "channel": row["channel"],
                "client_id": row["key"].removeprefix("studio:")
                if row["channel"] == "studio" and row["key"].startswith("studio:")
                else None,
                "text": row["text"][:300],
                "files": len(row["files"]),
                "created_at": row["createdAt"],
            }
            for row in store.queued_inbound(self.telegram_binding())
        ]

    def spawn(self, coroutine: Any, name: str) -> asyncio.Task:
        task = asyncio.create_task(coroutine, name = name)
        self._background.add(task)

        def done(finished: asyncio.Task) -> None:
            self._background.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.error("claw: %s failed: %r", name, finished.exception())

        task.add_done_callback(done)
        return task

    @property
    def channels(self) -> list[Channel]:
        return [self.studio, *([self.telegram] if self.telegram is not None else [])]

    def telegram_binding(self):
        return self.telegram.binding() if self.telegram is not None else None

    def _wants_telegram(self) -> Optional[str]:
        token = claw_config.load_token()
        telegram = self.config.get("telegram") or {}
        if self.telegram_paused:
            return None
        if token and claw_config.is_paired(self.config) and telegram.get("enabled", True):
            return token
        return None

    async def refresh_telegram(self) -> None:
        if not self.running:
            return
        token = self._wants_telegram()
        current = self.telegram
        if current is not None and (token is None or token != current.token):
            for task in self._telegram_tasks:
                task.cancel()
            if self._telegram_tasks:
                await asyncio.wait(self._telegram_tasks, timeout = 15)
            self._telegram_tasks = []
            await current.stop()
            self.telegram = None
        if token is not None and self.telegram is None:
            from core.claw.channels.telegram_channel import TelegramChannel

            self.telegram = channel = TelegramChannel(self, token)
            try:
                await asyncio.wait_for(channel.connect(), timeout = 15)
            except Exception as exc:
                channel.last_error = channel.redact(str(exc) or type(exc).__name__)
            self._telegram_tasks = [
                self._supervised("telegram", channel.poll_loop),
                self._supervised("delivery", lambda: self.delivery.sender_loop(channel)),
            ]
        if self.lane.wake is not None:
            self.lane.wake.set()
        self.emit("status", channels = self.channels_view())

    async def reload_telegram_config(self) -> None:
        if self.running:
            try:
                self.config["telegram"] = claw_config.load_config()["telegram"]
            except ValueError:
                pass
            await self.refresh_telegram()
        else:
            self.emit("status", channels = self.channels_view())

    async def pause_telegram(self) -> None:
        self.telegram_paused = True
        await self.refresh_telegram()

    async def pairing_done(self, session: Any) -> None:
        if session.state == "saving":

            def save() -> None:
                claw_config.update_config(
                    lambda on_disk: on_disk.setdefault("telegram", {}).update(
                        {
                            "owner_user_id": session.owner_user_id,
                            "owner_chat_id": session.owner_chat_id,
                            "bot_username": session.bot_username,
                        }
                    )
                )

            try:
                await asyncio.to_thread(save)
                session.state = "paired"
            except Exception as exc:
                session.state, session.error = "failed", f"Could not save the pairing: {exc}"
        self.telegram_paused = False
        self.emit("pairing", **session.view())
        await self.reload_telegram_config()

    async def apply_settings(self, patch: dict) -> dict:
        """Save the owner's changes and put them to use; ValueError when they are not valid."""
        from core.claw import settings

        turn = self.models.next_turn()
        async with self.config_lock:
            saved = await asyncio.to_thread(
                claw_config.update_config, lambda on_disk: settings.apply_patch(on_disk, patch)
            )
            if patch.get("timezone"):
                await asyncio.to_thread(jobs.move_time_zone, patch["timezone"])
            if not self.running:
                self.emit("settings")
                return saved
            fresh = claw_config.load_config()
            previous = self.config.get("model")
            model = previous if "model" not in patch else fresh.get("model")
            self.config = {**fresh, "model": model}
            if "access" in patch:
                self._full_access_flag = False
            self.full_access = self._full_access_flag or fresh.get("access") == "full"
            if "model" in patch:
                await self.models.pick(previous, turn = turn)
        if "heartbeat" in patch or "timezone" in patch:
            await asyncio.to_thread(self.runner.sync_heartbeat)
            if self.runner.wake is not None:
                self.runner.wake.set()
        if "telegram" in patch:
            await self.refresh_telegram()
        self.emit("settings")
        return saved

    def turn_info_for(self, thread_id: Optional[str]) -> Optional[TurnInfo]:
        if thread_id and thread_id in self._turns:
            return self._turns[thread_id]
        if self.lane.turn_active and self.lane.thread_id in self._turns:
            return self._turns[self.lane.thread_id]
        return None

    async def start(
        self,
        *,
        owner_subject: str,
        lease_id: Optional[str] = None,
        model: Optional[str] = None,
        full_access: bool = False,
    ) -> dict:
        async with self._lock:
            if self.running:
                if lease_id is not None and lease_id == self.lease_id:
                    return self.status()
                if lease_id is not None and self.controller == "studio":
                    return {**self.status(), "attached": True}
                if lease_id is None and self.controller == "studio":
                    return self.status()
                raise ClawConflict(
                    "The agent is already running in a terminal. Stop it there first (Ctrl+C)."
                )
            try:
                config = claw_config.load_config()
            except ValueError as exc:
                raise ClawNotConfigured(str(exc)) from None
            from filelock import FileLock, Timeout

            from utils.account_context import current_account

            # One claw per Studio home across processes: start-up requeues running work.
            claw_config.claw_home().mkdir(parents = True, exist_ok = True)
            home_lock = FileLock(str(claw_config.claw_home() / ".claw.lock"))
            try:
                home_lock.acquire(timeout = 0)
            except Timeout:
                raise ClawConflict(
                    "Another Unsloth on this computer is still running the agent."
                ) from None
            self.starting = True
            try:
                self.config = config
                if model:
                    self.config["model"] = model
                self.owner_subject = owner_subject
                self.account = current_account()
                self._full_access_flag = bool(full_access)
                self.full_access = bool(full_access) or config.get("access") == "full"
                await asyncio.to_thread(self._prepare)
            except BaseException:
                home_lock.release()
                self.starting = False
                raise
            self._home_lock = home_lock
            self.lease_id = lease_id
            self.controller = "cli" if lease_id else "studio"
            self.last_error = None
            self.started_at = store.now_ms()
            self._loop = asyncio.get_running_loop()
            self.lane.reset()
            self.runner.reset()
            self.models.notice_sent = False
            self.models.notice_state = None
            self.models.keep_launch()
            self.running = True
            self.events.follower_seen = time.monotonic()
            await self.refresh_telegram()
            await self.studio.clear("model")
            self.starting = False
            self._tasks = [
                self._supervised("chat", self.lane.loop),
                self._supervised("jobs", self.runner.loop),
                self._supervised("prune", self.delivery.prune_loop),
                self._supervised("studio", self.watcher.loop),
            ]
            if self.controller == "cli":
                self._tasks.append(asyncio.create_task(self._watchdog(), name = "claw-watchdog"))
            else:
                await asyncio.to_thread(self._set_enabled, True)
            if self._given_up:
                await self.delivery.notify(
                    "[Agent] Unsloth stopped several times while answering your last message, so it was "
                    "not tried again. Send /retry to try once more.",
                    durable = True,
                    kind = "turn",
                    action = "retry",
                    window_text = "Unsloth stopped several times while answering your last message.",
                )
            self.models.start_failure_shown = False
            await self.models.preload()
            access = "full access" if self.full_access else "sandboxed"
            via = f" with Telegram @{self.telegram.bot_username}" if self.telegram else ""
            self.emit(
                "status",
                f"{workspace.identity_name() or 'Slothy'} started ({access}){via}.",
                running = True,
            )
            return self.status()

    def _prepare(self) -> None:
        workspace.ensure_project()
        store.set_state(STARTED_STATE_KEY, store.now_ms())
        workspace.take_restored()
        workspace.seed_templates()
        self.conversation.ensure_thread()
        store.set_state(OWNER_STATE_KEY, self.owner_subject)
        swept = RunMirror.sweep_orphans()
        self._given_up = store.give_up_running()
        messages, runs = store.requeue_running(), store.requeue_running_runs()
        if messages or runs or swept:
            logger.info(
                "claw: resuming %s messages and %s job runs (%s cut replies)", messages, runs, swept
            )
        directory = workspace.workspace_dir()
        for sub in ("inbox", "out", "jobs") if directory else ():
            try:
                (Path(directory) / sub).mkdir(parents = True, exist_ok = True)
            except OSError:
                pass
        self.runner.sync_heartbeat()

    def _set_enabled(self, enabled: bool) -> None:
        try:
            claw_config.update_config(lambda on_disk: on_disk.update(enabled = enabled))
        except Exception:
            logger.exception("claw: could not save claw.json")
        self.config["enabled"] = enabled

    async def stop(
        self,
        lease_id: Optional[str] = None,
        reason: str = "stopped",
        *,
        disable: bool = False,
        give_back: bool = True,
    ) -> dict:
        async with self._lock:
            if disable:
                await asyncio.to_thread(self._set_enabled, False)
            if not self.running:
                return self.status()
            if disable:
                self.ending = True
                try:
                    await self._end_work()
                finally:
                    self.ending = False
            if lease_id is not None and lease_id != self.lease_id:
                raise ClawConflict("The agent was started by another session.")
            self.running = False
            if self.lane.cancel is not None:
                self.lane.cancel.set()
            await self.broker.expire_all()
            await self.runner.end_load()
            tasks = self._tasks + self._telegram_tasks + list(self.runner.tasks.values())
            tasks += list(self._background)
            self._tasks, self._telegram_tasks = [], []
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout = 15)
            await asyncio.to_thread(store.release_running)
            self.runner.tasks.clear()
            self.runner.slugs.clear()
            self.runner.live.clear()
            self.runner.cancels.clear()
            self.runner.local.clear()
            self.runner.stopping.clear()
            if self.telegram is not None:
                await self.telegram.stop()
            self.telegram = None
            self.lease_id = None
            self.controller = None
            self.started_at = None
            if self._home_lock is not None:
                self._home_lock.release()
                self._home_lock = None
            self.emit("status", f"{workspace.identity_name() or 'Slothy'} {reason}.", running = False)
            if give_back and self.runner.loan is not None:
                self._giving_back = asyncio.create_task(
                    self.runner.give_back_after_stop(), name = "claw-give-back"
                )
            return self.status()

    async def shut_down(self) -> None:
        """Studio is closing: stop, and load no model."""
        if self.running:
            await self.stop(reason = "stopped (Studio is shutting down)", give_back = False)
        if self._giving_back is not None and not self._giving_back.done():
            self._giving_back.cancel()
            await asyncio.wait({self._giving_back}, timeout = 15)

    async def _end_work(self) -> None:
        self.lane.request_stop()
        for slug in list(self.runner.slugs.values()):
            await self.runner.stop(slug)
        until = time.monotonic() + STOP_WAIT_S
        while (self.lane.turn_active or self.runner.tasks) and time.monotonic() < until:
            await asyncio.sleep(0.05)
        await asyncio.to_thread(self._end_background)

    def _end_background(self) -> None:
        from core.inference import tool_tasks
        for thread_id in self._threads:
            for task in tool_tasks.thread_tasks(thread_id):
                task.stop("user")
        self._threads.clear()

    async def restart(self) -> dict:
        if not self.running:
            raise ClawConflict("The agent is not running.")
        if self.controller == "cli":
            raise ClawConflict("The agent was started from a terminal. Restart it there.")
        owner_subject = self.owner_subject
        await self.stop(reason = "is restarting")
        return await self.start(owner_subject = owner_subject)

    async def erase(self, remove_project: Callable[[str], Awaitable[None]]) -> dict:
        from filelock import FileLock, Timeout

        from core.claw.channels import telegram_pairing

        await self.stop(disable = True, reason = "was deleted")
        pairing = telegram_pairing.current()
        if pairing is not None and pairing.task is not None and not pairing.task.done():
            pairing.state = "cancelled"
            pairing.task.cancel()
        async with self._lock:
            if self.running:
                raise ClawConflict("The agent was started again. Stop it before deleting it.")
            home = claw_config.claw_home()
            home.mkdir(parents = True, exist_ok = True)
            home_lock = FileLock(str(home / ".claw.lock"))
            try:
                home_lock.acquire(timeout = 0)
            except Timeout:
                raise ClawConflict(
                    "Another Unsloth on this computer is still running the agent."
                ) from None
            try:
                project_id = await asyncio.to_thread(store.get_state, workspace.PROJECT_STATE_KEY)
                if project_id:
                    await remove_project(project_id)
                await asyncio.to_thread(store.erase)
                await asyncio.to_thread(claw_config.erase_home, home)
            finally:
                home_lock.release()
            self.config = {}
            self.last_error = None
        self.emit("status", "The agent was deleted.", running = False)
        return self.status()

    def _supervised(self, name: str, loop: Callable[[], Awaitable[None]]) -> asyncio.Task:
        async def run() -> None:
            while self.running:
                try:
                    await loop()
                except asyncio.CancelledError:
                    if not self.running or _task_cancelling():
                        raise
                    logger.exception("claw: the %s loop was cancelled from below", name)
                except Exception:
                    logger.exception("claw: the %s loop failed", name)
                    self.emit(
                        "error", f"The {name} loop failed and restarted; see the Unsloth log."
                    )
                if self.running:
                    await asyncio.sleep(1)

        # Not the context of the request that pressed Start: it would keep that request's rights, such as
        # tools over the public link.
        # create_task copies the context it is called in; its context argument needs Python 3.11.
        return _loop_context().run(asyncio.create_task, run(), name = f"claw-{name}")

    async def _watchdog(self) -> None:
        while self.running:
            await asyncio.sleep(10)
            if self.events.following(self.lease_id):
                self.events.follower_seen = time.monotonic()
            elif time.monotonic() - self.events.follower_seen > WATCHDOG_S:
                logger.warning("claw: no controller for %ss, stopping", int(WATCHDOG_S))
                self._stopper = asyncio.create_task(
                    self.stop(reason = "stopped (its terminal went away)")
                )
                return

    @property
    def timezone(self) -> str:
        return str(self.config.get("timezone") or "UTC")

    def save_model(self) -> None:
        self._save_field(lambda on_disk: on_disk.update(model = self.config.get("model")))

    def set_heartbeat(self, on: bool) -> None:
        self._save_field(lambda on_disk: on_disk.setdefault("heartbeat", {}).update(enabled = on))
        self.config.setdefault("heartbeat", {})["enabled"] = on

    def _save_field(self, change: Callable[[dict], None]) -> None:
        """Only that field: the others may have changed on disk and not here yet."""
        try:
            claw_config.update_config(change)
        except Exception:
            logger.exception("claw: could not save claw.json")

    def context(
        self,
        kind: str,
        slug: Optional[str] = None,
    ) -> ClawContext:
        loop = self._loop

        def wake_jobs() -> None:
            if loop is not None and self.runner.wake is not None:
                loop.call_soon_threadsafe(self.runner.wake.set)
                loop.call_soon_threadsafe(lambda: self.emit("jobs_changed"))

        def heartbeat_on() -> str:
            if (self.config.get("heartbeat") or {}).get("enabled"):
                return ""
            self.set_heartbeat(True)
            self.runner.sync_heartbeat()
            wake_jobs()
            minutes = int(self.config["heartbeat"].get("every_minutes") or 30)
            return f"The heartbeat is now on (every {minutes} min)."

        def run_async(coroutine: Any, timeout_s: float) -> Any:
            return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout_s)

        def loaded_model() -> Optional[str]:
            return run_async(self.models.model_state(), 30).get("model")

        def stop_job(name: str) -> str:
            return run_async(self.runner.stop(name), 30)

        def start_research(question: str) -> str:
            return research.start(self, question, loaded_model())

        def ask_rules(*change: str) -> bool:
            turn = self._turns.get(context.thread_id or "")
            if turn is None or turn.refuse:
                return False
            loop.call_soon_threadsafe(self.broker.open_rule_change, change, turn)
            return True

        mcp_key = "chat" if kind == "chat" else "jobs"
        context = ClawContext(
            kind = kind,
            workspace = workspace.workspace_dir(),
            full_access = self.full_access,
            timezone = self.timezone,
            job_slug = slug,
            default_timeout_s = int((self.config.get("jobs") or {}).get("default_timeout_s") or 0),
            wake = wake_jobs,
            stop_job = stop_job if loop is not None else None,
            status = self.commands.status_text,
            heartbeat_on = heartbeat_on,
            mcp = tuple(self.usable_mcp((self.config.get("mcp") or {}).get(mcp_key) or [])),
            knowledge = self.usable_knowledge(),
            run_async = run_async if loop is not None else None,
            ask_rules = ask_rules if loop is not None else None,
            web = self.web_offered(kind),
            research = start_research if loop is not None else None,
            loaded_model = loaded_model if loop is not None else None,
            find_model = find_model,
        )
        context.lowered = lambda: context.full_access and not self.full_access
        context.rules_ask = lambda: (
            (self.config.get("approvals") or {}).get("mode") != "never" or context.lowered()
        )
        return context

    def usable_knowledge(self) -> Optional[str]:
        base = (self.config.get("knowledge") or {}).get("base")
        if not base:
            return None
        from core.rag import store as rag_store
        from storage import rag_db

        try:
            conn = rag_db.get_metadata_connection()
            try:
                return base if rag_store.get_kb(conn, base) else None
            finally:
                conn.close()
        except Exception:
            logger.exception("claw: could not read the knowledge bases")
            return None

    def skills_offered(self) -> bool:
        return bool((self.config.get("skills") or {}).get("enabled", True))

    def image_model(self) -> Optional[str]:
        from auth import policy
        if policy.installation_has_managed_accounts():
            return None
        return (self.config.get("images") or {}).get("model")

    def web_offered(self, kind: str) -> bool:
        return bool((self.config.get("web") or {}).get("chat" if kind == "chat" else "jobs", True))

    def browser_offered(self, kind: str) -> bool:
        return bool((self.config.get("browser") or {}).get("chat" if kind == "chat" else "jobs"))

    def system_prompt(
        self,
        kind: str,
        context: ClawContext,
        tz: Optional[str] = None,
        window: Optional[int] = None,
        files: Optional[dict[str, str]] = None,
    ) -> str:
        enabled = self.enabled_tools(kind, True, context)
        chosen = fit.choose(window, enabled, own_tools(context))
        context.left_out, missing, context.tool_tokens = chosen
        context.missing = tuple(missing)
        text, context.memory_shown = prompt.system_prompt(
            kind,
            "full" if context.full_access else "sandbox",
            tz or self.timezone,
            context.workspace,
            browser = "browser_navigate" in enabled and "browser_navigate" not in context.left_out,
            training_alerts = bool((self.config.get("training") or {}).get("notify", True)),
            studio = "studio" not in context.left_out,
            missing = context.missing,
            window = window,
            tool_tokens = context.tool_tokens,
            files = files,
        )
        context.saw(text)
        shown = [*(files or {}).items(), *workspace.shown_files().items()]
        context.notes = tuple({note: None for name, note in shown if name not in RULE_FILES})
        return text

    def enabled_tools(self, kind: str, vision: bool, context: Optional[ClawContext]) -> list[str]:
        names = CHAT_TOOLS if kind == "chat" else JOB_TOOLS
        dropped = {
            *(() if vision else ("view_image",)),
            *(() if self.web_offered(kind) else ("web_search",)),
        }
        enabled = [name for name in names if name not in dropped]
        if self.browser_offered(kind):
            enabled += list(CLAW_BROWSER_TOOLS)
        if self.skills_offered():
            enabled += ["read_skill", "create_skill"] if kind == "chat" else ["read_skill"]
        if context is not None and context.knowledge:
            enabled.append("search_knowledge_base")
        return enabled

    def tool_fields(
        self,
        kind: str,
        vision: bool,
        nudge: bool = False,
        context: Optional[ClawContext] = None,
    ) -> dict:
        images = self.image_model()
        knowledge = context.knowledge if context is not None else None
        left_out = context.left_out if context is not None else ()
        enabled = self.enabled_tools(kind, vision, context)
        return {
            "enable_tools": True,
            "enabled_tools": [name for name in enabled if name not in left_out],
            "permission_mode": "full"
            if (context.full_access if context is not None else self.full_access)
            else "off",
            "confirm_tool_calls": True,
            "run_tools_locally": True,
            "mcp_enabled": bool(context is not None and context.mcp),
            "nudge_tool_calls": nudge,
            "background_tool_calls": "background_task" not in left_out,
            **({"rag_scope": {"kb_id": knowledge}} if knowledge else {}),
            **({"image_generator": images} if images else {}),
        }

    def approval_timeout_s(self, kind: str) -> float:
        approvals = self.config.get("approvals") or {}
        return float(max(1, min(240, int(approvals.get("timeout_minutes") or 30))) * 60)

    def _approval_wait_s(self, kind: str, time_left_s: Optional[float]) -> float:
        timeout = self.approval_timeout_s(kind)
        return timeout if time_left_s is None else max(5.0, min(timeout, time_left_s))

    def refuses(self, kind: str) -> bool:
        approvals = self.config.get("approvals") or {}
        if kind == "heartbeat":
            return approvals.get("heartbeat", "deny") != "ask"
        if kind == "job":
            return approvals.get("jobs", "ask") != "ask"
        return False

    def cancel_event(
        self,
        kind: str,
        time_left_s: Optional[float] = None,
        event: Optional[threading.Event] = None,
    ) -> threading.Event:
        event = event or threading.Event()
        event.approval_timeout_s = self._approval_wait_s(kind, time_left_s)
        event.approval_refuse = self.refuses(kind)
        return event

    def confirmation_rule(self, context: ClawContext):
        """The mode is read as it is now; the access is the one this turn's tools really run with."""

        def rule(name: str, arguments):
            approvals = self.config.get("approvals") or {}
            trusted = trusted_prefixes(list((self.config.get("mcp") or {}).get("trusted") or []))
            return claw_confirmation_rule(
                str(approvals.get("mode") or "risky"),
                context.full_access,
                workspace.workspace_dir(),
                trusted,
                lowered = context.lowered(),
                known_url = context.knows_url,
                copies_outside = context.copies_outside,
            )(name, arguments)

        def can_ask() -> bool:
            approvals = self.config.get("approvals") or {}
            return approvals.get("mode") != "never" and not self.refuses(context.kind)

        rule.can_ask = can_ask
        return rule

    def usable_mcp(self, server_ids: list[str]) -> list[str]:
        if not server_ids:
            return []
        try:
            from storage import mcp_servers_db
            servers = {s["id"]: s for s in mcp_servers_db.list_servers()}
        except Exception:
            logger.exception("claw: could not list the MCP servers")
            return []
        return [sid for sid in server_ids if (servers.get(sid) or {}).get("is_enabled")]

    def mcp_names(self, server_ids) -> list[str]:
        try:
            from storage import mcp_servers_db
            servers = {s["id"]: s for s in mcp_servers_db.list_servers()}
        except Exception:
            return list(server_ids)
        return [(servers.get(sid) or {}).get("display_name") or sid for sid in server_ids]

    @staticmethod
    def mcp_attrs(context: Optional[ClawContext]) -> Optional[dict]:
        if context is None or not context.mcp:
            return None
        return {"_scheduled_mcp_server_ids": frozenset(context.mcp)}

    def turn_events(
        self,
        mirror: Optional[RunMirror],
        origin: str,
        thread_id: str,
        origins: list[str],
        queued: list[dict],
        context: Optional[ClawContext] = None,
        time_left_s: Optional[float] = None,
    ) -> Callable[[dict], None]:
        kind = "chat" if origin == "chat" else "heartbeat" if origin == "heartbeat" else "job"
        turn = TurnInfo(
            origin = origin,
            thread_id = thread_id,
            run_id = mirror.run_id if mirror else None,
            origins = list(origins),
            timeout_s = self._approval_wait_s(kind, time_left_s),
            refuse = self.refuses(kind),
            full_access = context.full_access if context is not None else self.full_access,
            # The browser opens a site named here without asking, so only what the owner wrote counts.
            user_text = "\n".join(
                text
                for item in queued
                if not (text := str(item.get("text") or "")).startswith(FORWARDED)
            ),
            declined = context.declined if context is not None else set(),
        )
        self._turns[thread_id] = turn
        self._threads.add(thread_id)
        if len(self._turns) > 50:
            self._turns.pop(next(iter(self._turns)))

        def on_event(event: dict) -> None:
            if mirror is not None:
                mirror.feed(event)
            tool = event.get("_toolEvent") or event
            if context is not None and tool.get("type") == "tool_end":
                context.saw(tool.get("result"))
                context.brought_in(tool.get("tool_name"), tool.get("result"))
            try:
                self.broker.on_frame(event, turn)
                self.hosts.on_frame(event, turn)
            except Exception:
                logger.exception("claw: could not route a turn event")

        return on_event

    async def receive(self, inbound: Inbound) -> Optional[dict]:
        thread_id = await asyncio.to_thread(self.conversation.ensure_thread)
        address = inbound.address or {}
        row = await asyncio.to_thread(
            store.add_inbound,
            inbound.channel,
            inbound.key,
            inbound.text,
            inbound.files,
            sent_at = inbound.sent_at or store.now_ms(),
            thread_id = thread_id,
            reply_to = inbound.reply_to,
            bot_id = address.get("bot_id"),
            chat_id = address.get("chat_id"),
            message_id = address.get("message_id"),
        )
        if row is None:
            return None
        self.emit(
            "inbound",
            inbound.text or f"({len(inbound.files)} file(s))",
            files = [f["name"] for f in inbound.files],
            channel = inbound.channel,
            inbound_id = row["id"],
        )
        self.emit_queue()
        for channel in self.channels:
            if channel.name == inbound.channel:
                self.lane.note_arrival(channel)
        if inbound.settle_s:
            asyncio.get_running_loop().call_later(inbound.settle_s, self.lane.wake.set)
        else:
            self.lane.wake.set()
        return row

    async def run_command(
        self,
        origin: str,
        text: str,
        reply: Optional[Callable[..., Awaitable[None]]] = None,
    ) -> None:
        if reply is None:
            channel = next((c for c in self.channels if c.name == origin), self.studio)

            async def reply(line: str, markdown: bool = False) -> None:
                await channel.notice(line, markdown)

        await self.commands.handle(origin, text, reply)

    async def answer_press(self, data: str) -> tuple[str, bool]:
        parts = data.split(":")
        if len(parts) != 3 or parts[0] != "ap" or parts[2] not in ("a", "d"):
            return "", False
        request = self.broker.requests.get(parts[1])
        if request is None:
            return "Expired", True
        result = await self.broker.decide(
            parts[1], "allow" if parts[2] == "a" else "deny", "telegram"
        )
        if result == "studio_only":
            return "Decide in Unsloth", False
        if result == "stale":
            return (
                "Already answered" if request.outcome not in (None, "expired") else "Expired"
            ), False
        return ("Allowed" if parts[2] == "a" else "Denied"), False

    async def retry(self) -> str:
        thread_id = await asyncio.to_thread(self.conversation.ensure_thread)
        count = await asyncio.to_thread(store.requeue_failed, thread_id, self.telegram_binding())
        waiting = await asyncio.to_thread(store.outbox_count)
        parts = []
        if count:
            parts.append(f"Retrying {count} failed message(s).")
        if waiting:
            parts.append(f"Resending {waiting} undelivered message(s).")
        if count:
            self.lane.wake.set()
            self.emit_queue()
        if waiting:
            self.delivery.wake()
        return " ".join(parts) or "Nothing to retry."

    async def new_conversation(
        self,
        origin: str,
        reuse_empty: bool = False,
    ) -> str:
        from core.inference.tools import close_mcp_thread_sessions

        old = await asyncio.to_thread(self.conversation.ensure_thread)
        if reuse_empty and not self.lane.turn_active:
            from storage import studio_db
            if not await asyncio.to_thread(studio_db.list_chat_messages, old):
                return old
        new = await asyncio.to_thread(self.conversation.new_thread)
        try:
            await asyncio.to_thread(close_mcp_thread_sessions, old)
        except Exception:
            logger.exception("claw: could not close the old conversation's MCP sessions")
        self.emit("conversation_changed", thread_id = new, origin = origin)
        if origin != "telegram" and self.telegram is not None and self.telegram.bound():
            await self.telegram.notice("New conversation started from Unsloth.")
        return new

    def channels_view(self) -> dict:
        token = claw_config.load_token()
        telegram = self.config.get("telegram") or {}
        if not self.config:
            try:
                telegram = claw_config.load_config().get("telegram") or {}
            except ValueError:
                telegram = {}
        live = self.telegram.status() if self.telegram is not None else {}
        from core.claw.channels import telegram_pairing

        return {
            "telegram": {
                "token_set": bool(token),
                "token_from_env": claw_config.token_from_env(),
                "bot_username": live.get("bot_username") or telegram.get("bot_username") or "",
                "paired": bool(telegram.get("owner_user_id") and telegram.get("owner_chat_id")),
                "owner_user_id": telegram.get("owner_user_id"),
                "enabled": bool(telegram.get("enabled", True)),
                "connected": bool(live.get("connected")),
                "pairing": telegram_pairing.session_view(),
                "last_error": live.get("last_error"),
            }
        }

    async def full_status(self) -> dict:
        view = await asyncio.to_thread(self.status)
        if self.running:
            state = await self.models.model_state()
            configured = self.config.get("model")
            view["model"] = {
                "id": configured,
                "problem": state.get("problem") or await self._missing_model(state),
                "state": self.models.state_label(state),
                "name": self.models.picked or state.get("model") or self.models.pending_model(),
                "context": state.get("context"),
                "variant": state.get("variant"),
                "loaded_instead": bool(configured)
                and not self.models.picked
                and bool(state.get("ready"))
                and self.models.turn_model() is None,
            }
        return view

    async def _missing_model(self, state: dict) -> Optional[str]:
        if state.get("ready") or state.get("loading") or self.models.picked:
            return None
        return await asyncio.to_thread(model_problem, self.config.get("model"))

    def status(self) -> dict:
        try:
            config = self.config if self.running else claw_config.load_config()
        except ValueError as exc:
            return {"running": self.running, "configured": False, "last_error": str(exc)}
        states = store.get_states(STATUS_KEYS)
        project_id, thread_id = states.get(workspace.PROJECT_STATE_KEY), states.get("thread_id")
        name = workspace.identity_name() if project_id else None
        approvals = [request.view() for request in self.broker.pending()]
        return {
            "running": self.running,
            "starting": self.starting,
            "controller": self.controller,
            "enabled": bool(config.get("enabled")),
            "configured": states.get(STARTED_STATE_KEY) is not None,
            "intro": not states.get(INTRO_STATE_KEY) and _intro_due(project_id),
            "summary_open": states.get(SUMMARY_STATE_KEY),
            "menu_pins": states.get(MENU_PINS_STATE_KEY) or [],
            "chat_view": states.get(CHAT_VIEW_STATE_KEY) or "simple",
            "expand_thinking": bool(states.get(EXPAND_THINKING_STATE_KEY)),
            "name": name or "Slothy",
            "access": "full"
            if (self.full_access if self.running else config.get("access") == "full")
            else "sandbox",
            "timezone": config.get("timezone"),
            "model": {"id": config.get("model")},
            "reasoning_effort": config.get("reasoning_effort"),
            "thread_id": thread_id,
            "context_tokens": _last_usage(thread_id),
            "project_id": project_id,
            "session_id": f"project-{project_id}" if project_id else None,
            "started_at": self.started_at,
            "turn": {
                "active": self.lane.turn_active,
                "started_at": int(time.time() * 1000 - self.lane.elapsed() * 1000)
                if self.lane.turn_active
                else None,
                "origins": self.lane.origins,
                "run_id": self.lane.mirror.run_id if self.lane.mirror else None,
                "thread_id": self.lane.thread_id if self.lane.turn_active else None,
            },
            "queue": self.queue_view() if self.running else [],
            "approvals": approvals,
            "jobs_running": [
                {"slug": slug, "thread_id": (self.runner.live.get(job_id) or (None,))[0]}
                for job_id, slug in self.runner.slugs.items()
            ],
            "channels": self.channels_view(),
            "browser": {
                **(config.get("browser") or {}),
                "host_live": self.hosts.live() is not None,
            },
            "help": help_items(),
            "notices": recent_notices(),
            "events_seq": self.events.seq,
            "last_error": self.last_error,
            "workspace": workspace.workspace_dir() if project_id else None,
            "claw_home": str(claw_config.claw_home()),
        }


def _loop_context() -> contextvars.Context:
    from state import tool_policy

    context = contextvars.copy_context()
    context.run(tool_policy._direct_local.set, False)
    return context


def _intro_due(project: Optional[str]) -> bool:
    from storage import studio_db
    return not project or len(studio_db.list_project_threads_by_start(project, 2)) < 2


def _last_usage(thread_id: Optional[str]) -> Optional[int]:
    from core.claw.conversation import USAGE_PREFIX
    last = store.get_state(USAGE_PREFIX + thread_id) if thread_id else None
    return int(last["tokens"]) if isinstance(last, dict) and last.get("tokens") else None
