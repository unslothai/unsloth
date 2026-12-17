# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ClawService: the claw inside the backend. It wires the channels (the Claw window, Telegram)
to one inbound queue, one conversation and one chat lane, runs jobs and the heartbeat, and owns
the lifecycle: the Claw window starts and stops it, Studio starts an enabled one at boot, and
`unsloth claw` runs one for as long as its terminal follows it."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import prompt, store, workspace
from core.claw.approvals import ApprovalBroker, TurnInfo, claw_confirmation_rule, trusted_prefixes
from core.claw.browser import CLAW_BROWSER_TOOLS, BrowserHosts
from core.claw.channels.base import Channel, Inbound
from core.claw.channels.studio import StudioChannel, recent_notices
from core.claw.commands import CommandRouter, help_items
from core.claw.conversation import Conversation
from core.claw.delivery import Delivery
from core.claw.engine import _task_cancelling
from core.claw.events import ClawEvents
from core.claw.lane import ChatLane
from core.claw.live import RunMirror
from core.claw.models import ModelKeeper
from core.claw.runner import JobRunner
from core.claw.tools import ClawContext

logger = get_logger(__name__)

WATCHDOG_S = 120.0
OWNER_STATE_KEY = "owner_subject"
# Written by the first start; the window shows its first-run card until then.
STARTED_STATE_KEY = "first_started_at"

CHAT_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "search_conversation"]
JOB_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image"]

_service: Optional["ClawService"] = None


def get_service(app: Any = None) -> "ClawService":
    global _service
    if _service is None:
        _service = ClawService(app)
    elif app is not None and _service.app is None:
        _service.app = app
    return _service


async def autostart(app: Any, delay_s: float = 3.0) -> None:
    """At Studio's start: run the claw if it was left enabled. A failure is kept as the claw's
    last error; Studio starts anyway."""
    from utils.account_context import OWNER_USERNAME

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
        await service.start(owner_subject = str(subject or OWNER_USERNAME))
    except Exception as exc:
        service.last_error = str(exc)[:400]
        logger.exception("claw: could not start at Studio's start")


class ClawConflict(Exception):
    pass


class ClawNotConfigured(Exception):
    pass


class ClawService:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.running = False
        self.starting = False
        # "studio" (the Claw window, or Studio's start-up) or "cli" (an `unsloth claw` lease).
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
        self.telegram = None
        # Off while a pairing session reads the bot's updates (Telegram allows one reader).
        self.telegram_paused = False
        # The last turn info per thread, for browser questions that name their thread.
        self._turns: dict[str, TurnInfo] = {}
        self._full_access_flag = False
        self._home_lock = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tasks: list[asyncio.Task] = []
        self._telegram_tasks: list[asyncio.Task] = []
        self._background: set[asyncio.Task] = set()
        self._stopper: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    # Events

    def emit(
        self,
        kind: str,
        text: str = "",
        /,
        **extra: Any,
    ) -> dict:
        return self.events.emit(kind, text, **extra)

    def emit_queue(self) -> None:
        """The waiting messages changed (one arrived, a turn took some, one was taken back)."""
        if self._loop is not None:
            self.spawn(self._emit_queue(), "claw-queue")

    async def _emit_queue(self) -> None:
        self.emit("queue", queue = await asyncio.to_thread(self.queue_view))

    def queue_view(self) -> list[dict]:
        return [
            {
                "inbound_id": row["id"],
                "channel": row["channel"],
                # The window's own id for a message it sent, so it shows that message once
                # even before its send returns.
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

    # Channels

    @property
    def channels(self) -> list[Channel]:
        return [self.studio, *([self.telegram] if self.telegram is not None else [])]

    def telegram_binding(self):
        return self.telegram.binding() if self.telegram is not None else None

    def _wants_telegram(self) -> Optional[str]:
        """The bot token when Telegram should run: a token, a paired owner, Telegram on."""
        token = claw_config.load_token()
        telegram = self.config.get("telegram") or {}
        if self.telegram_paused:
            return None
        if token and claw_config.is_paired(self.config) and telegram.get("enabled", True):
            return token
        return None

    async def refresh_telegram(self) -> None:
        """Bring the Telegram channel in line with the settings, while running."""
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
                # Connected when start returns, as a rule; the poll loop retries a failure.
                await asyncio.wait_for(channel.connect(), timeout = 15)
            except Exception as exc:
                channel.last_error = channel.redact(str(exc) or type(exc).__name__)
            self._telegram_tasks = [
                self._supervised("telegram", channel.poll_loop),
                self._supervised("delivery", lambda: self.delivery.sender_loop(channel)),
            ]
        # Telegram's queued messages are answered only while it is bound.
        if self.lane.wake is not None:
            self.lane.wake.set()
        self.emit("status", channels = self.channels_view())

    async def reload_telegram_config(self) -> None:
        """The token or pairing changed on disk (the Claw window, or a pairing just done)."""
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
        """A pairing session ended: save the owner it found, and let the claw read the bot again."""
        if session.state == "saving":

            def save() -> None:
                on_disk = claw_config.load_config(apply_env = False)
                on_disk.setdefault("telegram", {}).update(
                    {
                        "owner_user_id": session.owner_user_id,
                        "owner_chat_id": session.owner_chat_id,
                        "bot_username": session.bot_username,
                    }
                )
                claw_config.save_config(on_disk)

            try:
                await asyncio.to_thread(save)
                session.state = "paired"
            except Exception as exc:
                session.state, session.error = "failed", f"Could not save the pairing: {exc}"
        self.telegram_paused = False
        self.emit("pairing", **session.view())
        await self.reload_telegram_config()

    async def apply_settings(self, patch: dict) -> None:
        """Settings saved from the window take effect between attempts of a running claw."""
        if not self.running:
            self.emit("settings")
            return
        try:
            fresh = claw_config.load_config()
        except ValueError:
            return
        model = self.config.get("model") if "model" not in patch else fresh.get("model")
        self.config = {**fresh, "model": model}
        self.full_access = self._full_access_flag or fresh.get("access") == "full"
        if "heartbeat" in patch or "timezone" in patch:
            await asyncio.to_thread(self.runner.sync_heartbeat)
            if self.runner.wake is not None:
                self.runner.wake.set()
        if "telegram" in patch:
            await self.refresh_telegram()
        self.emit("settings")

    def turn_info_for(self, thread_id: Optional[str]) -> Optional[TurnInfo]:
        if thread_id and thread_id in self._turns:
            return self._turns[thread_id]
        if self.lane.turn_active and self.lane.thread_id in self._turns:
            return self._turns[self.lane.thread_id]
        return None

    # Lifecycle

    async def start(
        self,
        *,
        owner_subject: str,
        lease_id: Optional[str] = None,
        model: Optional[str] = None,
        full_access: bool = False,
    ) -> dict:
        """Start the claw. Without a lease the Claw window (or Studio's start-up) runs it until it
        is stopped; with one, an `unsloth claw` does, for as long as it follows it. An `unsloth
        claw` against a claw the window started follows it without owning it."""
        async with self._lock:
            if self.running:
                if lease_id is not None and lease_id == self.lease_id:
                    return self.status()
                if lease_id is not None and self.controller == "studio":
                    return {**self.status(), "attached": True}
                if lease_id is None and self.controller == "studio":
                    return self.status()
                raise ClawConflict(
                    "A claw is already running. Stop it first (Ctrl+C in its terminal)."
                )
            try:
                config = claw_config.load_config()
            except ValueError as exc:
                raise ClawNotConfigured(str(exc)) from None
            from filelock import FileLock, Timeout

            from utils.account_context import current_account

            # One claw per Studio home, across processes: start-up requeues the work that was
            # running, which is only right when no other process is still running it.
            claw_config.claw_home().mkdir(parents = True, exist_ok = True)
            home_lock = FileLock(str(claw_config.claw_home() / ".claw.lock"))
            try:
                home_lock.acquire(timeout = 0)
            except Timeout:
                raise ClawConflict(
                    "Another Unsloth Studio process is running the claw for this Studio home."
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
                # A failed start holds nothing: the next one can try again.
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
            # A hand unload before the first turn leaves Studio no record of this launch.
            self.models.keep_launch()
            self.running = True
            self.events.follower_seen = time.monotonic()
            # Channels first: the loops route what they answer by the channels bound.
            await self.refresh_telegram()
            self.starting = False
            # Each loop starts by doing what is waiting: messages queued before a restart are
            # answered, and answers not sent yet go out.
            self._tasks = [
                self._supervised("chat", self.lane.loop),
                self._supervised("jobs", self.runner.loop),
            ]
            if self.controller == "cli":
                self._tasks.append(asyncio.create_task(self._watchdog(), name = "claw-watchdog"))
            else:
                await asyncio.to_thread(self._set_enabled, True)
            # Ready by the owner's first message: the configured model starts loading now when
            # nothing is served (Studio's start, an idle unload), in the background.
            self.models.start_failure_shown = False
            await self.models.preload()
            access = "full access" if self.full_access else "sandboxed"
            via = f" with Telegram @{self.telegram.bot_username}" if self.telegram else ""
            self.emit("status", f"Claw started ({access}){via}.", running = True)
            return self.status()

    def _prepare(self) -> None:
        workspace.ensure_project()
        # Set up for good once it has run: the window's first-run card goes away only then, not
        # when a tab merely opened the workspace.
        store.set_state(STARTED_STATE_KEY, store.now_ms())
        workspace.seed_templates()
        self.conversation.ensure_thread()
        store.set_state(OWNER_STATE_KEY, self.owner_subject)
        # Empty replies a restart cut off go; their messages are answered again.
        swept = RunMirror.sweep_orphans()
        # Nothing runs yet: a message or job run cut short by the last stop is taken up again.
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
                pass  # a convenience: tools can write the workspace, so it may not be a folder
        self.runner.sync_heartbeat()

    def _set_enabled(self, enabled: bool) -> None:
        try:
            on_disk = claw_config.load_config(apply_env = False)
            on_disk["enabled"] = enabled
            claw_config.save_config(on_disk)
        except Exception:
            logger.exception("claw: could not save claw.json")
        self.config["enabled"] = enabled

    async def stop(
        self,
        lease_id: Optional[str] = None,
        reason: str = "stopped",
        *,
        disable: bool = False,
    ) -> dict:
        """Stop the claw. With a lease, only that lease's claw; `disable` (Stop in the window)
        also turns off running it at Studio's start."""
        async with self._lock:
            if disable:
                await asyncio.to_thread(self._set_enabled, False)
            if not self.running:
                return self.status()
            if lease_id is not None and lease_id != self.lease_id:
                raise ClawConflict("This claw was started by another session.")
            self.running = False
            if self.lane.cancel is not None:
                self.lane.cancel.set()
            await self.broker.expire_all()
            # Background work too (a delivery, a memory update): none may outlive the claw it
            # was started by, or use the next start's pairing.
            tasks = self._tasks + self._telegram_tasks + list(self.runner.tasks.values())
            tasks += list(self._background)
            self._tasks, self._telegram_tasks = [], []
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout = 15)
            self.runner.tasks.clear()
            self.runner.slugs.clear()
            self.runner.live.clear()
            if self.telegram is not None:
                await self.telegram.stop()
            self.telegram = None
            self.lease_id = None
            self.controller = None
            self.started_at = None
            if self._home_lock is not None:
                self._home_lock.release()
                self._home_lock = None
            self.emit("status", f"Claw {reason}.", running = False)
            return self.status()

    def _supervised(self, name: str, loop: Callable[[], Awaitable[None]]) -> asyncio.Task:
        """Run a long-lived loop while the claw runs; a crash is logged and the loop restarted."""

        async def run() -> None:
            while self.running:
                try:
                    await loop()
                except asyncio.CancelledError:
                    if not self.running or _task_cancelling():
                        raise
                    # Studio's request gate raises CancelledError for a cancelled request.
                    logger.exception("claw: the %s loop was cancelled from below", name)
                except Exception:
                    logger.exception("claw: the %s loop failed", name)
                    self.emit("error", f"The {name} loop failed and restarted; see the Studio log.")
                if self.running:
                    await asyncio.sleep(1)

        return asyncio.create_task(run(), name = f"claw-{name}")

    async def _watchdog(self) -> None:
        """Stop a claw `unsloth claw` started once nothing has followed its lease for WATCHDOG_S."""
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

    # Settings shared by turns

    @property
    def timezone(self) -> str:
        return str(self.config.get("timezone") or "UTC")

    def persist_config(self) -> None:
        """Save what the claw changes itself (heartbeat, model) into claw.json."""
        try:
            on_disk = claw_config.load_config(apply_env = False)
            on_disk["heartbeat"] = self.config.get("heartbeat") or on_disk.get("heartbeat")
            if self.config.get("model"):
                on_disk["model"] = self.config["model"]
            claw_config.save_config(on_disk)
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
            self.config.setdefault("heartbeat", {})["enabled"] = True
            self.persist_config()
            self.runner.sync_heartbeat()
            wake_jobs()
            minutes = int(self.config["heartbeat"].get("every_minutes") or 30)
            return f"The heartbeat is now on (every {minutes} min)."

        mcp_key = "chat" if kind == "chat" else "jobs"
        return ClawContext(
            kind = kind,
            workspace = workspace.workspace_dir(),
            full_access = self.full_access,
            timezone = self.timezone,
            job_slug = slug,
            default_timeout_s = int((self.config.get("jobs") or {}).get("default_timeout_s") or 900),
            wake = wake_jobs,
            status = self.commands.status_text,
            heartbeat_on = heartbeat_on,
            mcp = tuple(self.usable_mcp((self.config.get("mcp") or {}).get(mcp_key) or [])),
        )

    def browser_offered(self, kind: str) -> str:
        """ "available", "window_closed" (the owner wants it, no window hosts it) or "off"."""
        wanted = (self.config.get("browser") or {}).get("chat" if kind == "chat" else "jobs")
        if not wanted:
            return "off"
        return "available" if self.hosts.live() else "window_closed"

    def system_prompt(
        self,
        kind: str,
        workspace_dir: Optional[str],
        tz: Optional[str] = None,
    ):
        return prompt.system_prompt(
            kind,
            "full" if self.full_access else "sandbox",
            tz or self.timezone,
            workspace_dir,
            browser = self.browser_offered(kind),
        )

    def tool_fields(
        self,
        kind: str,
        vision: bool,
        nudge: bool = False,
        context: Optional[ClawContext] = None,
    ) -> dict:
        names = CHAT_TOOLS if kind == "chat" else JOB_TOOLS
        enabled = [name for name in names if vision or name != "view_image"]
        if self.browser_offered(kind) == "available":
            enabled += list(CLAW_BROWSER_TOOLS)
        return {
            "enable_tools": True,
            "enabled_tools": enabled,
            "permission_mode": "full" if self.full_access else "off",
            # The claw's own rule decides what asks (confirmation_rule); Studio parks the call.
            "confirm_tool_calls": True,
            "run_tools_locally": True,
            "mcp_enabled": bool(context is not None and context.mcp),
            # Jobs only: an unattended run that stops at a plan gets one nudge. In chat the
            # model's reply to the nudge would reach the owner.
            "nudge_tool_calls": nudge,
            "background_tool_calls": True,
        }

    def approval_timeout_s(self, kind: str) -> float:
        approvals = self.config.get("approvals") or {}
        return float(max(1, min(240, int(approvals.get("timeout_minutes") or 30))) * 60)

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
        """A turn's cancel event, carrying how its approvals wait (state.tool_approvals)."""
        event = event or threading.Event()
        timeout = self.approval_timeout_s(kind)
        if time_left_s is not None:
            timeout = max(5.0, min(timeout, time_left_s))
        event.approval_timeout_s = timeout
        event.approval_refuse = self.refuses(kind)
        return event

    def confirmation_rule(self, kind: str):
        """Read at each tool call, as Chat's permission mode is: a change made during a reply
        applies to its next call."""

        def rule(name: str, arguments):
            approvals = self.config.get("approvals") or {}
            trusted = trusted_prefixes(list((self.config.get("mcp") or {}).get("trusted") or []))
            return claw_confirmation_rule(
                str(approvals.get("mode") or "risky"),
                self.full_access,
                workspace.workspace_dir(),
                trusted,
            )(name, arguments)

        return rule

    def usable_mcp(self, server_ids: list[str]) -> list[str]:
        """The chosen MCP servers that still exist and are enabled."""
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
    ) -> Callable[[dict], None]:
        """The on_event of a turn: frames to its live run, to the approval broker, and browser
        actions to the window that hosts them."""
        kind = "chat" if origin == "chat" else "heartbeat" if origin == "heartbeat" else "job"
        turn = TurnInfo(
            origin = origin,
            thread_id = thread_id,
            run_id = mirror.run_id if mirror else None,
            origins = list(origins),
            timeout_s = self.approval_timeout_s(kind),
            refuse = self.refuses(kind),
            user_text = "\n".join(str(item.get("text") or "") for item in queued),
        )
        self._turns[thread_id] = turn
        if len(self._turns) > 50:
            self._turns.pop(next(iter(self._turns)))

        def on_event(event: dict) -> None:
            if mirror is not None:
                mirror.feed(event)
            try:
                self.broker.on_frame(event, turn)
                self.hosts.on_frame(event, turn)
            except Exception:
                logger.exception("claw: could not route a turn event")

        return on_event

    # The hub channels call

    async def receive(self, inbound: Inbound) -> Optional[dict]:
        """Queue an owner message from a channel; None for a key already queued."""
        thread_id = await asyncio.to_thread(self.conversation.ensure_thread)
        address = inbound.address or {}
        row = await asyncio.to_thread(
            store.add_inbound,
            inbound.channel,
            inbound.key,
            inbound.text,
            inbound.files,
            sent_at = inbound.sent_at or store.now_ms(),
            # The conversation it was sent in: a follow-up sent before /new belongs to the old one.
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
        """A Telegram button press: (short answer for the button, whether the prompt is gone)."""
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
            return "Decide in Unsloth Studio", False
        if result == "stale":
            return (
                "Already answered" if request.outcome not in (None, "expired") else "Expired"
            ), False
        return ("Allowed" if parts[2] == "a" else "Denied"), False

    async def retry(self) -> str:
        """/retry: failed messages are answered again; undelivered replies go out as written."""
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

    async def new_conversation(self, origin: str) -> str:
        """/new from any channel: one current conversation for all of them."""
        from core.inference.tools import close_mcp_thread_sessions

        old = await asyncio.to_thread(self.conversation.ensure_thread)
        new = await asyncio.to_thread(self.conversation.new_thread)
        # Before the reply: a stop right after it still leaves the old conversation's note due.
        await asyncio.to_thread(self.conversation.set_pending, old, 0)
        try:
            await asyncio.to_thread(close_mcp_thread_sessions, old)
        except Exception:
            logger.exception("claw: could not close the old conversation's MCP sessions")
        self.emit("conversation_changed", thread_id = new, origin = origin)
        if origin != "telegram" and self.telegram is not None and self.telegram.bound():
            await self.telegram.notice("New conversation started from Unsloth Studio.")
        self.spawn(self.conversation.fold_pending(), "claw-consolidate")
        return new

    # Status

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
        """status, with the model as Studio serves it now (ready, loading, none)."""
        view = await asyncio.to_thread(self.status)
        if self.running:
            state = await self.models.model_state()
            view["model"] = {
                "id": self.config.get("model"),
                "state": self.models.state_label(state),
                # Nothing served yet: the model the claw is loading, or loads when needed.
                "name": state.get("model") or self.models.pending_model(),
                "context": state.get("context"),
                "variant": state.get("variant"),
            }
        return view

    def status(self) -> dict:
        try:
            config = self.config if self.running else claw_config.load_config()
        except ValueError as exc:
            return {"running": self.running, "configured": False, "last_error": str(exc)}
        name = workspace.identity_name() if store.get_state(workspace.PROJECT_STATE_KEY) else None
        approvals = [request.view() for request in self.broker.pending()]
        view = {
            "running": self.running,
            "starting": self.starting,
            "controller": self.controller,
            "enabled": bool(config.get("enabled")),
            "configured": store.get_state(STARTED_STATE_KEY) is not None,
            "name": name or "Claw",
            "access": "full"
            if (self.full_access if self.running else config.get("access") == "full")
            else "sandbox",
            "timezone": config.get("timezone"),
            "model": {"id": config.get("model")},
            "thread_id": store.get_state("thread_id"),
            # What the current conversation took in the model at its last reply (prompt plus
            # reply tokens, after Studio fitted it to the window): the window's context meter.
            "context_tokens": _last_usage(store.get_state("thread_id")),
            "project_id": store.get_state(workspace.PROJECT_STATE_KEY),
            "session_id": workspace.session_id(),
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
            "workspace": workspace.workspace_dir()
            if store.get_state(workspace.PROJECT_STATE_KEY)
            else None,
            "claw_home": str(claw_config.claw_home()),
        }
        # Kept for `unsloth claw` and its status command.
        view["full_access"] = view["access"] == "full"
        view["paired"] = view["channels"]["telegram"]["paired"]
        view["bot_username"] = view["channels"]["telegram"]["bot_username"]
        view["owner_user_id"] = view["channels"]["telegram"]["owner_user_id"]
        try:
            from core.claw.schedule_text import describe_schedule
            view["jobs"] = [
                {
                    "slug": job["slug"],
                    "title": job["title"],
                    "kind": job["kind"],
                    "schedule": describe_schedule(job["schedule"]),
                    "enabled": job["enabled"],
                    "deliver": job["deliver"],
                    "next_run_at": job["nextRunAt"],
                }
                for job in store.list_jobs()
            ]
        except Exception:
            logger.exception("claw status: jobs unavailable")
            view["jobs"] = []
        return view


def _last_usage(thread_id: Optional[str]) -> Optional[int]:
    from core.claw.conversation import USAGE_PREFIX
    last = store.get_state(USAGE_PREFIX + thread_id) if thread_id else None
    return int(last["tokens"]) if isinstance(last, dict) and last.get("tokens") else None
