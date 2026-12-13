# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ClawService: the Telegram channel, the chat lane, the job runner and the heartbeat, inside the
backend. `unsloth claw` starts it, follows its events, and stops it on Ctrl+C."""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import mimetypes
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import jobs, memory, prompt, store, workspace
from core.claw.engine import TurnFailed, _task_cancelling, answer_parts, chat_sampling, run_turn
from core.claw.tools import ClawContext

logger = get_logger(__name__)

THREAD_STATE_KEY = "thread_id"
THREAD_OWNER_KEY = "thread_owner"
OFFSET_STATE_KEY = "telegram_offset"
LEASE_STATE_KEY = "lease"
BOUNDARY_PREFIX = "boundary:"
USAGE_PREFIX = "usage:"
OUTBOX_RETRY_S = 20.0
LAST_INBOUND_KEY = "last_inbound_ms"

WATCHDOG_S = 120.0
TYPING_EVERY_S = 4.0
MODEL_WAIT_S = 30 * 60
RETRY_DELAYS_S = (5, 10, 20, 40, 80, 160, 300)
TEXT_INLINE_BYTES = 12 * 1024
IMAGE_INLINE_BYTES = 8 * 1024 * 1024
JOB_POLL_S = 15.0
LONG_TURN_NOTICE_S = 120.0
LONG_TURN_REPEAT_S = 600.0
ACK_AFTER_S = 20.0

CHAT_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "search_conversation"]
JOB_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image"]

HELP_TEXT = """Commands:
/help: this list
/status: model, jobs, heartbeat, and what is running
/context: tokens the conversation uses now, out of the model's window
/jobs: list scheduled jobs
/run NAME, /pause NAME, /resume NAME, /delete NAME: manage a job
/heartbeat on|off: periodic checks of HEARTBEAT.md
/model [ID]: show or switch the model
/stop: cancel the current reply
/retry: retry the last message that failed
/new: start a fresh conversation (the old one stays in Studio)
Anything else is a message to the assistant."""

_service: Optional["ClawService"] = None


def get_service(app: Any = None) -> "ClawService":
    global _service
    if _service is None:
        _service = ClawService(app)
    elif app is not None and _service.app is None:
        _service.app = app
    return _service


class ClawService:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.running = False
        self.lease_id: Optional[str] = None
        self.config: dict = {}
        self.token: Optional[str] = None
        self.client = None
        self._home_lock = None
        self.bot_username = ""
        self.bot_id: Optional[int] = None
        self.owner_subject = ""
        self.full_access = False
        self.last_error: Optional[str] = None
        self.strangers = 0
        self._tasks: list[asyncio.Task] = []
        self._job_tasks: dict[str, asyncio.Task] = {}
        self._lane_wake: Optional[asyncio.Event] = None
        self._jobs_wake: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._turn_cancel: Optional[threading.Event] = None
        self._turn_active = False
        self._stop_requested = False
        self._background: set[asyncio.Task] = set()
        self._outbox_lock = asyncio.Lock()
        self._outbox_tried = 0.0
        self._turn_started = 0.0
        self._turn_acked = False
        self._events: collections.deque = collections.deque(maxlen = 500)
        self._event_seq = 0
        self._subscribers: set[asyncio.Queue] = set()
        self._last_subscriber_at = 0.0
        self._model_notice_sent = False
        self._model_loading_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    # --- events ----------------------------------------------------------------------------

    def emit(
        self,
        kind: str,
        text: str = "",
        **extra: Any,
    ) -> None:
        self._event_seq += 1
        event = {
            "seq": self._event_seq,
            "type": kind,
            "time": store.now_ms(),
            "text": text,
            **extra,
        }
        self._events.append(event)
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        log = logger.warning if kind == "error" else logger.info
        log("claw %s: %s", kind, (text or "")[:300])

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize = 1000)
        self._subscribers.add(queue)
        self._last_subscriber_at = time.monotonic()
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._subscribers.discard(queue)
        self._last_subscriber_at = time.monotonic()

    def recent_events(self, after: int = 0) -> list[dict]:
        return [event for event in self._events if event["seq"] > after]

    # --- lifecycle ---------------------------------------------------------------------------

    def status(self) -> dict:
        try:
            config = claw_config.load_config()
        except ValueError as exc:
            return {
                "configured": False,
                "paired": False,
                "running": self.running,
                "last_error": str(exc),
            }
        token = claw_config.load_token()
        telegram = config.get("telegram") or {}
        job_rows = []
        try:
            from core.claw.schedule_text import describe_schedule
            for job in store.list_jobs():
                job_rows.append(
                    {
                        "slug": job["slug"],
                        "title": job["title"],
                        "kind": job["kind"],
                        "schedule": describe_schedule(job["schedule"]),
                        "enabled": job["enabled"],
                        "deliver": job["deliver"],
                        "next_run_at": job["nextRunAt"],
                    }
                )
        except Exception:
            logger.exception("claw status: jobs unavailable")
        return {
            "configured": bool(token),
            "paired": claw_config.is_paired(config),
            "running": self.running,
            "lease_id": self.lease_id if self.running else None,
            "bot_username": self.bot_username or telegram.get("bot_username") or "",
            "owner_user_id": telegram.get("owner_user_id"),
            "model": config.get("model"),
            "access": "full"
            if (self.full_access if self.running else config.get("access") == "full")
            else "sandbox",
            "timezone": config.get("timezone"),
            "claw_home": str(claw_config.claw_home()),
            "workspace": workspace.workspace_dir()
            if store.get_state(workspace.PROJECT_STATE_KEY)
            else None,
            "jobs": job_rows,
            "strangers_ignored": self.strangers,
            "subscribers": len(self._subscribers),
            "last_error": self.last_error,
        }

    async def start(
        self,
        *,
        lease_id: str,
        owner_subject: str,
        model: Optional[str] = None,
        full_access: bool = False,
    ) -> dict:
        async with self._lock:
            if self.running:
                if lease_id == self.lease_id:
                    return {
                        "running": True,
                        "lease_id": self.lease_id,
                        "bot_username": self.bot_username,
                    }
                raise ClawConflict(
                    "A claw is already running. Stop it first (Ctrl+C in its terminal)."
                )
            config = claw_config.load_config()
            token = claw_config.load_token()
            if not token:
                raise ClawNotConfigured("No Telegram bot token. Run `unsloth claw setup`.")
            if not claw_config.is_paired(config):
                raise ClawNotConfigured(
                    "No owner is paired. Run `unsloth claw setup` or `unsloth claw pair`."
                )
            from core.claw.channels.telegram import TelegramClient

            client = TelegramClient(token, config["telegram"]["api_base"])
            try:
                me = await client.get_me()
                await client.delete_webhook()
            except Exception as exc:
                await client.close()
                raise ClawNotConfigured(
                    f"Telegram did not accept the bot token: {claw_config.redact(str(exc), token)}"
                ) from None
            self.config = config
            self.token = token
            self.client = client
            self.bot_username = me.get("username") or ""
            self.bot_id = me.get("id")
            self.owner_subject = owner_subject
            self.full_access = bool(full_access) or config.get("access") == "full"
            if model:
                self.config["model"] = model
            self.lease_id = lease_id
            self.last_error = None
            self.strangers = 0
            self._loop = asyncio.get_running_loop()
            self._lane_wake = asyncio.Event()
            self._jobs_wake = asyncio.Event()
            self._model_notice_sent = False
            # One claw per Studio home, across processes: start-up recovery requeues work that
            # was running, which is only right when no other process is still running it.
            from filelock import FileLock, Timeout

            claw_config.claw_home().mkdir(parents = True, exist_ok = True)
            # Not thread-local: an abandoned start is released by its preparation thread.
            home_lock = FileLock(str(claw_config.claw_home() / ".claw.lock"), thread_local = False)
            try:
                home_lock.acquire(timeout = 0)
            except Timeout:
                await client.close()
                self.client = None
                raise ClawConflict(
                    "Another Unsloth Studio process is running the claw for this Studio home."
                ) from None
            self._home_lock = home_lock
            # Preparation requeues work, and its thread runs on even if this start is cancelled or
            # the event loop shuts down. Whichever ends last, the thread or an abandoned start,
            # releases the lock, so nobody else starts the claw while that thread can still write.
            handoff = threading.Lock()
            state = {"started": False, "done": False, "abandoned": False}

            def prepare() -> None:
                with handoff:
                    if state["abandoned"]:
                        return  # cancelled before it began; the start released the lock
                    state["started"] = True
                try:
                    self._prepare()
                finally:
                    with handoff:
                        state["done"] = True
                        release = state["abandoned"]
                    if release:
                        home_lock.release()

            try:
                await asyncio.to_thread(prepare)
            except BaseException:
                # A failed start leaves nothing held: the next start must be able to try again.
                with handoff:
                    state["abandoned"] = True
                    release = state["done"] or not state["started"]
                if release:
                    home_lock.release()
                self._home_lock = None
                await client.close()
                self.client = None
                raise
            self.running = True
            self._last_subscriber_at = time.monotonic()
            self._tasks = [
                asyncio.create_task(self._poll_loop(), name = "claw-telegram"),
                asyncio.create_task(self._lane_loop(), name = "claw-lane"),
                asyncio.create_task(self._jobs_loop(), name = "claw-jobs"),
                asyncio.create_task(self._watchdog(), name = "claw-watchdog"),
            ]
            # Messages queued before a restart are answered now, and answers not yet sent go out.
            self._lane_wake.set()
            self._spawn(self.flush_outbox(), "claw-outbox")
            self.emit(
                "status",
                f"Claw started as @{self.bot_username} ({'full access' if self.full_access else 'sandboxed'}).",
            )
            return {
                "running": True,
                "lease_id": lease_id,
                "bot_username": self.bot_username,
                "full_access": self.full_access,
            }

    def _prepare(self) -> None:
        workspace.seed_templates()
        workspace.ensure_project()
        self._ensure_thread()
        messages, runs = store.requeue_interrupted()
        if messages or runs:
            logger.info(
                "claw: requeued %s messages and %s job runs after a restart", messages, runs
            )
        directory = workspace.workspace_dir()
        if directory:
            for sub in ("inbox", "out", "jobs"):
                Path(directory, sub).mkdir(parents = True, exist_ok = True)
        self._sync_heartbeat_job()

    async def stop(
        self,
        lease_id: Optional[str] = None,
        reason: str = "stopped",
    ) -> dict:
        async with self._lock:
            if not self.running:
                return {"running": False}
            if lease_id is not None and lease_id != self.lease_id:
                raise ClawConflict("This claw was started by another session.")
            self.running = False
            if self._turn_cancel is not None:
                self._turn_cancel.set()
            # Background work too (a delivery, a memory update): none may outlive the claw it
            # was started by, or use the next start's pairing.
            tasks = self._tasks + list(self._job_tasks.values()) + list(self._background)
            self._tasks = []
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.wait(tasks, timeout = 15)
            self._job_tasks.clear()
            if self.client is not None:
                await self.client.close()
            self.client = None
            self.lease_id = None
            if self._home_lock is not None:
                self._home_lock.release()
                self._home_lock = None
            self.emit("status", f"Claw {reason}.")
            return {"running": False}

    def _revive_loops(self) -> None:
        """Restart a long-lived loop that ended while the claw still runs."""
        factories = {
            "claw-telegram": self._poll_loop,
            "claw-lane": self._lane_loop,
            "claw-jobs": self._jobs_loop,
        }
        for index, task in enumerate(self._tasks):
            name = task.get_name()
            if name in factories and task.done() and self.running:
                error = None if task.cancelled() else task.exception()
                logger.error("claw: %s ended (%r); restarting it", name, error)
                self.emit("error", f"{name} stopped unexpectedly and was restarted.")
                self._tasks[index] = asyncio.create_task(factories[name](), name = name)
                if name == "claw-lane":
                    self._lane_wake.set()

    async def _watchdog(self) -> None:
        while self.running:
            await asyncio.sleep(10)
            self._revive_loops()
            if self._subscribers:
                self._last_subscriber_at = time.monotonic()
                continue
            if time.monotonic() - self._last_subscriber_at > WATCHDOG_S:
                logger.warning("claw: no controller for %ss, stopping", int(WATCHDOG_S))
                asyncio.create_task(self.stop(reason = "stopped (its terminal went away)"))
                return

    # --- telegram ------------------------------------------------------------------------------

    @property
    def owner_chat(self) -> int:
        return int(self.config["telegram"]["owner_chat_id"])

    @property
    def owner_user(self) -> int:
        return int(self.config["telegram"]["owner_user_id"])

    @property
    def timezone(self) -> str:
        return str(self.config.get("timezone") or "UTC")

    async def notify(self, text: str) -> None:
        """A system notice to the owner, never presented as the assistant's reply."""
        if self.client is None:
            return
        try:
            await self.client.send_plain(self.owner_chat, text)
        except Exception as exc:
            self.last_error = claw_config.redact(str(exc), self.token)
            self.emit("error", f"Could not send a notice: {self.last_error}")

    def _outbox_entry(self, text: str, files: list[dict], source: str) -> dict:
        """A message for the owner, bound to the bot and chat it was written for and split into
        the chunks Telegram will receive. It is queued with store.record_answer or finish_run."""
        from core.claw.telegram_format import render_chunks
        return {
            "id": str(uuid.uuid4()),
            "bot_id": self.bot_id,
            "chat_id": self.owner_chat,
            "source": source,
            "payload": {
                "chunks": render_chunks(text) if text.strip() else [],
                "chunks_sent": 0,
                "files": [{**item, "sent": False} for item in files],
            },
        }

    async def flush_outbox(self) -> dict[str, str]:
        """Send queued messages oldest first, stopping at the first that has to wait. Returns
        each handled message's outcome by id."""
        outcomes: dict[str, str] = {}
        settled: list[tuple[dict, str]] = []
        async with self._outbox_lock:
            for row in await asyncio.to_thread(store.pending_outbox):
                outcome = await self._send_row(row)
                outcomes[row["id"]] = outcome
                if outcome == "waiting":
                    self._outbox_tried = time.monotonic()
                    break
                # Delivered when Telegram took any of it; refused parts are reported below.
                delivered = outcome != "dropped" and bool(row["payload"].get("accepted"))
                await asyncio.to_thread(store.settle_outbox, row["id"], delivered)
                settled.append((row, outcome))
        for row, outcome in settled:
            if outcome == "refused":
                refused = "; ".join(row["payload"].get("refused") or [])
                whole = not row["payload"].get("accepted")
                await self.notify(
                    f"[claw] Telegram refused {'a' if whole else 'part of a'} {row['source']}: "
                    f"{refused}."
                    + (" Ask again if you still need it." if whole and row["inboundIds"] else "")
                )
            elif outcome == "dropped":
                logger.warning("claw: dropped a %s meant for an earlier pairing", row["source"])
        return outcomes

    async def _send_row(self, row: dict) -> str:
        """Send what is still unsent of one queued message, recording each step Telegram accepts
        at once (each text chunk, each upload, each caption overflow chunk), so a retry neither
        repeats nor skips one. Returns 'sent', 'waiting' (Telegram is unreachable: try again
        later), 'refused' (Telegram rejected part of it; the rest still went out) or 'dropped'
        (written for a bot or chat that is no longer paired)."""
        from core.claw.telegram_format import render_chunks

        client = self.client
        if client is None:
            return "waiting"
        if row["botId"] != self.bot_id or row["chatId"] != self.owner_chat:
            return "dropped"
        chat = row["chatId"]  # every step goes to the recipient checked here, on this client
        payload = row["payload"]

        async def save() -> None:
            await asyncio.to_thread(store.save_outbox_progress, row["id"], payload)

        send = (client, chat, save)
        if await self._send_chunks(payload, payload, "chunks", "chunks_sent", "the text", send):
            return "waiting"
        for item in payload.get("files") or []:
            name = Path(item["path"]).name
            if not item.get("sent"):
                overflow = ""
                if not Path(item["path"]).exists():
                    self._refused(payload, f"{name} is no longer available")
                else:
                    try:
                        _, overflow = await client.upload_file(
                            chat, item["path"], item.get("caption") or None
                        )
                        payload["accepted"] = True
                    except Exception as exc:
                        if not self._is_refusal(exc):
                            return self._waiting(row, f"{name}: {exc}")
                        self._refused(payload, f"{name}: {exc}")
                item["sent"] = True
                item["overflow"] = render_chunks(overflow) if overflow.strip() else []
                await save()
            label = f"the caption of {name}"
            if await self._send_chunks(payload, item, "overflow", "overflow_sent", label, send):
                return "waiting"
        return "refused" if payload.get("refused") else "sent"

    async def _send_chunks(
        self, payload: dict, holder: dict, key: str, done_key: str, label: str, send: tuple
    ) -> bool:
        """Send holder[key][holder[done_key]:], one recorded chunk at a time; True when Telegram
        could not be reached and the rest has to wait. `send` is (client, chat, save)."""
        client, chat, save = send
        chunks = holder.get(key) or []
        while holder.get(done_key, 0) < len(chunks):
            index = holder.get(done_key, 0)
            try:
                await client.send_html_chunk(chat, chunks[index])
                payload["accepted"] = True
            except Exception as exc:
                if not self._is_refusal(exc):
                    self.last_error = self._redact(exc)
                    logger.warning("claw: delivery failed: %s", self.last_error)
                    return True
                self._refused(payload, f"part {index + 1} of {label}: {exc}")
            holder[done_key] = index + 1
            await save()
        return False

    @staticmethod
    def _is_refusal(exc: Exception) -> bool:
        from core.claw.channels.telegram import TelegramError
        return isinstance(exc, TelegramError) and _permanent(exc)

    def _waiting(self, row: dict, error: str) -> str:
        self.last_error = self._redact(error)
        logger.warning("claw: delivery of %s failed: %s", row["source"], self.last_error)
        return "waiting"

    def _refused(self, payload: dict, error: str) -> None:
        error = self._redact(error)
        self.last_error = error
        payload.setdefault("refused", []).append(error)
        logger.warning("claw: Telegram refused part of a message: %s", error)

    def _redact(self, value: Any) -> str:
        return claw_config.redact(str(value), self.token)

    async def _poll_loop(self) -> None:
        # Per bot: update ids of one bot mean nothing to another, and a stale higher offset would
        # make Telegram return nothing.
        offset_key = f"{OFFSET_STATE_KEY}:{self.bot_id}"
        offset = store.get_state(offset_key)
        backoff = 1.0
        while self.running:
            try:
                updates = await self.client.get_updates(offset, timeout = 30)
                backoff = 1.0
                # Telegram answers again: resend whatever could not be delivered earlier.
                if time.monotonic() - self._outbox_tried > OUTBOX_RETRY_S:
                    self._outbox_tried = time.monotonic()
                    if await asyncio.to_thread(store.outbox_count):
                        await self.flush_outbox()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = claw_config.redact(str(exc), self.token)
                self.last_error = error
                if "409" in error or "Conflict" in error:
                    self.emit(
                        "error",
                        "Another program is reading this bot's updates (Telegram 409). Stop it and restart the claw.",
                    )
                    await asyncio.sleep(30)
                else:
                    self.emit("error", f"Telegram polling failed: {error}")
                    await asyncio.sleep(backoff)
                    backoff = min(60.0, backoff * 2)
                continue
            for update in updates:
                try:
                    await self._handle_update(update)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("claw: update handling failed")
                    self.emit(
                        "error", "An incoming message could not be processed; see the Studio log."
                    )
                offset = int(update.get("update_id", 0)) + 1
                await asyncio.to_thread(store.set_state, offset_key, offset)

    async def _handle_update(self, update: dict) -> None:
        message = update.get("message") or update.get("edited_message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        if (
            chat.get("type") != "private"
            or sender.get("id") != self.owner_user
            or chat.get("id") != self.owner_chat
        ):
            self.strangers += 1
            self.emit(
                "ignored",
                f"Ignored a message from {sender.get('id')} in a {chat.get('type')} chat.",
            )
            return
        text = message.get("text") or message.get("caption") or ""
        if text.startswith("/") and not message.get("document") and not message.get("photo"):
            await self._command(text.strip())
            return
        files = await self._download(message)
        if not text.strip() and not files:
            if message.get("voice") or message.get("audio") or message.get("video_note"):
                await self.notify("[claw] Voice messages are not supported yet. Please type it.")
            elif message.get("sticker"):
                await self.notify("[claw] Stickers are not supported.")
            return
        reply_to = None
        quoted = message.get("reply_to_message")
        if isinstance(quoted, dict):
            reply_to = {"text": (quoted.get("text") or quoted.get("caption") or "")[:1500]}
        sent_ms = int(message.get("date") or time.time()) * 1000
        inbound = await asyncio.to_thread(
            store.add_inbound,
            # Telegram redelivers an unacknowledged update with the same update_id (per bot).
            f"tg:{self.bot_id}:{update.get('update_id')}",
            self.bot_id,
            chat.get("id"),
            message.get("message_id"),
            text,
            files,
            reply_to,
            sent_ms,
            # The conversation is fixed on arrival, in the order the owner sent messages and
            # /new: a follow-up sent before /new belongs to the conversation it followed.
            await asyncio.to_thread(self._ensure_thread),
        )
        if inbound is None:
            return
        self.emit("inbound", text or f"({len(files)} file(s))", files = [f["name"] for f in files])
        if (
            self._turn_active
            and not self._turn_acked
            and time.monotonic() - self._turn_started > ACK_AFTER_S
        ):
            self._turn_acked = True
            minutes = max(1, int((time.monotonic() - self._turn_started) // 60))
            await self.notify(
                f"[claw] Got it. I'm still on your previous request ({minutes} min so far) and will "
                "read this right after. /stop cancels the current one."
            )
        self._lane_wake.set()

    async def _download(self, message: dict) -> list[dict]:
        targets = []
        if message.get("photo"):
            biggest = max(message["photo"], key = lambda p: p.get("file_size") or p.get("width", 0))
            targets.append((biggest["file_id"], None, "image/jpeg"))
        document = message.get("document")
        if isinstance(document, dict):
            targets.append(
                (document["file_id"], document.get("file_name"), document.get("mime_type"))
            )
        for key in ("video", "animation", "audio"):
            item = message.get(key)
            if isinstance(item, dict):
                targets.append((item["file_id"], item.get("file_name"), item.get("mime_type")))
        if not targets:
            return []
        directory = workspace.workspace_dir()
        if not directory:
            return []
        day = time.strftime("%Y-%m-%d")
        saved = []
        for file_id, name, mime in targets:
            try:
                data, name = await self.client.download_bytes(file_id, name)
                # Confined and never replacing: tools can write in the workspace too.
                relative = await asyncio.to_thread(
                    workspace.write_new_file, f"inbox/{day}/{name}", data
                )
            except Exception as exc:
                error = claw_config.redact(str(exc), self.token)
                await self.notify(f"[claw] Could not download a file: {error}")
                continue
            saved.append(await asyncio.to_thread(_describe_file, relative, data, mime))
        return saved

    # --- the chat thread -----------------------------------------------------------------------

    def _ensure_thread(self) -> str:
        from storage import studio_db

        thread_id = store.get_state(THREAD_STATE_KEY)
        # A newly paired owner never inherits someone else's conversation.
        same_owner = store.get_state(THREAD_OWNER_KEY) == self.owner_user
        if thread_id and same_owner and studio_db.get_chat_thread(thread_id):
            return thread_id
        return self._new_thread()

    def _new_thread(self) -> str:
        from storage import studio_db

        thread_id = str(uuid.uuid4())
        now = store.now_ms()
        project_id = store.get_state(workspace.PROJECT_STATE_KEY)
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": f"Telegram {time.strftime('%Y-%m-%d')}",
                "modelType": "base",
                "modelId": self.config.get("model") or "claw",
                "createdAt": now,
                "updatedAt": now,
                "projectId": project_id,
                "archived": False,
            }
        )
        store.set_state(THREAD_STATE_KEY, thread_id)
        store.set_state(THREAD_OWNER_KEY, self.owner_user)
        return thread_id

    def _save_user_message(self, inbound: dict, thread_id: str) -> None:
        from storage import studio_db

        # The Studio message takes the inbound message's id, so saving again (after a failure
        # between the two writes below) finds it instead of adding a second copy.
        message_id = inbound["id"]
        if studio_db.get_chat_message(thread_id, message_id) is not None:
            store.set_inbound_message(inbound["id"], message_id)
            return
        previous = store.get_state(LAST_INBOUND_KEY)
        prefix = prompt.time_prefix(inbound["sentAt"], self.timezone, previous)
        store.set_state(LAST_INBOUND_KEY, inbound["sentAt"])
        body = inbound["text"].strip()
        notes = [f["note"] for f in inbound["files"] if f.get("note")]
        if inbound.get("replyTo") and inbound["replyTo"].get("text"):
            quoted = inbound["replyTo"]["text"].replace("\n", " ")[:600]
            body = f'(Replying to: "{quoted}")\n{body}'.strip()
        model_text = "\n\n".join(part for part in [body, *notes] if part)
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": message_id,
                    "threadId": thread_id,
                    "parentId": self._branch_leaf(thread_id),
                    "role": "user",
                    "content": [{"type": "text", "text": inbound["text"] or "(file)"}],
                    "metadata": {
                        "claw": {
                            "prefix": prefix,
                            "modelText": model_text,
                            "inboundId": inbound["id"],
                            "files": inbound["files"],
                        }
                    },
                    "createdAt": max(store.now_ms(), inbound["createdAt"]),
                }
            ],
            return_rows = False,
        )
        store.set_inbound_message(inbound["id"], message_id)

    @staticmethod
    def _branch_leaf(thread_id: str, role: Optional[str] = None) -> Optional[str]:
        """The last message of the branch Chat shows, or its last message with `role`."""
        from core.scheduled_tasks.scheduler import _shown_branch
        from storage import studio_db

        branch = _shown_branch(studio_db.list_chat_messages(thread_id))
        matching = [message for message in branch if role is None or message["role"] == role]
        return matching[-1]["id"] if matching else None

    # --- model state -----------------------------------------------------------------------------

    def _internal_request(self, path: str) -> Any:
        """A request object for calling Studio's own route functions in-process, shaped like a
        signed-in UI request. Nothing leaves the process, so no credential travels anywhere."""
        from starlette.requests import Request

        from utils.current_date_prompt_settings import CURRENT_DATE_TIMEZONE_HEADER
        from utils.keyless_api_access import KEYLESS_ADMISSION_STATE_KEY

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii", "ignore"),
            "query_string": b"",
            "headers": [
                (
                    CURRENT_DATE_TIMEZONE_HEADER.lower().encode("latin-1"),
                    self.timezone.encode("latin-1", "ignore"),
                )
            ],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 0),
            "app": self.app,
            "state": {"api_monitor_via_api_key": False, KEYLESS_ADMISSION_STATE_KEY: False},
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        return Request(scope, receive)

    async def model_state(self) -> dict:
        """{'ready': bool, 'loading': bool, 'model': str|None, 'context': int|None, 'vision': bool}."""
        from routes.inference import inference_status

        try:
            status = await inference_status(
                current_subject = self.owner_subject, via_api_key = False, model = None
            )
            data = status.model_dump() if hasattr(status, "model_dump") else dict(status)
        except Exception as exc:
            return {
                "ready": False,
                "loading": False,
                "model": None,
                "context": None,
                "vision": False,
                "error": str(exc),
            }
        configured = self.config.get("model")
        if configured and _is_connection(configured):
            return {
                "ready": True,
                "loading": False,
                "model": configured,
                "context": None,
                "vision": False,
            }
        loading = bool(data.get("loading")) or bool(data.get("load_in_flight"))
        active = data.get("active_model")
        return {
            "ready": bool(active) and not loading,
            "loading": loading,
            "model": active,
            "context": data.get("context_length"),
            "vision": bool(data.get("is_vision")),
        }

    async def ensure_model(
        self,
        cancel: threading.Event,
        *,
        notify: bool = True,
        wait_s: float = MODEL_WAIT_S,
    ) -> dict:
        """Wait until a model can answer, loading the configured one if nothing is loaded; tells
        the owner once per outage unless `notify` is off. Raises TurnFailed."""
        deadline = time.monotonic() + wait_s
        while True:
            state = await self.model_state()
            if state["ready"]:
                if self._model_notice_sent:
                    self._model_notice_sent = False
                return state
            if cancel.is_set() or not self.running:
                raise TurnFailed("cancelled")
            configured = self.config.get("model")
            if (
                not state["loading"]
                and configured
                and (self._model_loading_task is None or self._model_loading_task.done())
            ):
                self._model_loading_task = asyncio.create_task(self._load_model(configured))
            if notify and not self._model_notice_sent:
                self._model_notice_sent = True
                name = configured or state.get("model") or "the model"
                if state["loading"] or configured:
                    await self.notify(f"[claw] {name} is loading. I will reply when it is ready.")
                else:
                    await self.notify(
                        "[claw] No model is loaded in Unsloth Studio. Load one, or send /model ID."
                    )
                self.emit("notice", "Waiting for the model.")
            if time.monotonic() > deadline:
                raise TurnFailed(
                    "no_model", f"No model became available within {int(wait_s // 60)} minutes."
                )
            await asyncio.sleep(5)

    async def _load_model(self, model: str) -> tuple[bool, str]:
        repo, _, variant = model.partition(":")
        body: dict = {"model_path": repo}
        # Studio picks the context as it does for any load; claw.json may set one explicitly.
        context_length = (self.config.get("model_settings") or {}).get("context_length")
        if context_length:
            body["max_seq_length"] = int(context_length)
        if variant:
            body["gguf_variant"] = variant
        self.emit("status", f"Loading {model}.")
        from fastapi import HTTPException

        from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
        from hub.services.models.account_access import gpu_busy_error
        from models.inference import LoadRequest
        from routes.inference import load_model_gated

        # What POST /load runs, without its padding for proxies: a slow load answers through a
        # streaming body there, so only this await returns when the model is resident or failed.
        try:
            await load_model_gated(
                LoadRequest.model_validate(body),
                self._internal_request("/api/inference/load"),
                self.owner_subject,
                user_initiated = True,
            )
        except GpuBusyForAnotherAccountError:
            return False, _detail_text(gpu_busy_error().detail)
        except HTTPException as exc:
            return False, _detail_text(exc.detail)
        except Exception as exc:
            return False, str(exc)[:400]
        return True, ""

    # --- the chat lane ---------------------------------------------------------------------------

    async def _lane_loop(self) -> None:
        while self.running:
            await self._lane_wake.wait()
            self._lane_wake.clear()
            while self.running:
                try:
                    queued = await asyncio.to_thread(
                        store.queued_inbound, self.bot_id, self.owner_chat
                    )
                    if not queued:
                        break
                    await self._chat_turn(queued)
                except asyncio.CancelledError:
                    if not self.running or _task_cancelling():
                        raise
                    # A stray CancelledError from a lower layer must not end the lane for good.
                    logger.exception("claw: chat turn raised CancelledError; the lane continues")
                except Exception:
                    logger.exception("claw: chat lane iteration failed; the lane continues")
                    await asyncio.sleep(1)

    async def _progress_notices(self, started: float) -> None:
        """Opt-in (chat.progress_notices): a notice after two minutes, then every ten. Off by
        default; the owner can ask with /status, and a message sent mid-turn is acknowledged."""
        if not (self.config.get("chat") or {}).get("progress_notices"):
            return
        await asyncio.sleep(LONG_TURN_NOTICE_S)
        while True:
            minutes = int((time.monotonic() - started) // 60)
            await self.notify(
                f"[claw] Still working on it ({minutes} min so far). /stop cancels it."
            )
            await asyncio.sleep(LONG_TURN_REPEAT_S)

    async def _typing(self) -> None:
        while True:
            if self.client is not None:
                await self.client.send_chat_action(self.owner_chat, "typing")
            await asyncio.sleep(TYPING_EVERY_S)

    def _tool_fields(
        self,
        names: list[str],
        vision: bool,
        nudge: bool = False,
    ) -> dict:
        enabled = [name for name in names if vision or name != "view_image"]
        return {
            "enable_tools": True,
            "enabled_tools": enabled,
            "permission_mode": "full" if self.full_access else "off",
            "confirm_tool_calls": False,
            "run_tools_locally": True,
            # Jobs only: an unattended run that stops at a plan gets one nudge. In chat the
            # model's reply to the nudge would reach the owner.
            "nudge_tool_calls": nudge,
            "background_tool_calls": True,
        }

    def _context(
        self,
        kind: str,
        slug: Optional[str] = None,
    ) -> ClawContext:
        loop = self._loop

        def wake_jobs() -> None:
            if loop is not None and self._jobs_wake is not None:
                loop.call_soon_threadsafe(self._jobs_wake.set)

        def heartbeat_on() -> str:
            if (self.config.get("heartbeat") or {}).get("enabled"):
                return ""
            self.config.setdefault("heartbeat", {})["enabled"] = True
            self._persist_config()
            self._sync_heartbeat_job()
            wake_jobs()
            minutes = int(self.config["heartbeat"].get("every_minutes") or 30)
            return f"The heartbeat is now on (every {minutes} min)."

        return ClawContext(
            kind = kind,
            workspace = workspace.workspace_dir(),
            full_access = self.full_access,
            timezone = self.timezone,
            job_slug = slug,
            default_timeout_s = int((self.config.get("jobs") or {}).get("default_timeout_s") or 900),
            wake = wake_jobs,
            status = self.status_text_sync,
            heartbeat_on = heartbeat_on,
        )

    def _persist_config(self) -> None:
        try:
            on_disk = claw_config.load_config()
            on_disk["heartbeat"] = self.config.get("heartbeat") or on_disk.get("heartbeat")
            if self.config.get("model"):
                on_disk["model"] = self.config["model"]
            claw_config.save_config(on_disk)
        except Exception:
            logger.exception("claw: could not save claw.json")

    def _spawn(self, coroutine: Any, name: str) -> None:
        task = asyncio.create_task(coroutine, name = name)
        self._background.add(task)

        def done(finished: asyncio.Task) -> None:
            self._background.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.error("claw: %s failed: %r", name, finished.exception())

        task.add_done_callback(done)

    def _setting(self, section: str, key: str, default: int) -> int:
        try:
            return int((self.config.get(section) or {}).get(key) or default)
        except (TypeError, ValueError):
            return default

    def _chat_timeout_s(self) -> Optional[int]:
        """None by default: the owner is there to /stop, and a stalled stream already fails after
        twenty minutes without progress. chat.turn_timeout_s sets a wall-clock limit."""
        value = (self.config.get("chat") or {}).get("turn_timeout_s")
        return int(value) if value else None

    async def _chat_turn(self, queued: list[dict]) -> None:
        # One turn answers one conversation: the oldest queued message's, with the messages that
        # follow it in that conversation. Later ones (after a /new) get the next turn.
        current = await asyncio.to_thread(self._ensure_thread)
        thread_id = queued[0].get("threadId") or current
        batch = []
        for item in queued:
            if (item.get("threadId") or current) != thread_id:
                break
            batch.append(item)
        queued = batch
        ids = [item["id"] for item in queued]
        if not await asyncio.to_thread(_thread_exists, thread_id):
            # The owner deleted that conversation in Studio: its unanswered messages go with it.
            await asyncio.to_thread(store.skip_inbound, ids)
            await self.notify(
                f"[claw] {len(ids)} message(s) belonged to a conversation deleted in Studio and "
                "were not answered: send them again if they still need an answer."
            )
            return
        turn_id = str(uuid.uuid4())
        await asyncio.to_thread(store.mark_inbound, ids, "running", turn_id)
        self._stop_requested = False
        self._turn_active = True
        self._turn_started = time.monotonic()
        self._turn_acked = False
        typing = asyncio.create_task(self._typing())
        progress = asyncio.create_task(self._progress_notices(self._turn_started))
        try:
            # From here on every failure, setup included, settles the messages and ends the
            # typing tasks (the handlers and the finally below).
            context = self._context("chat")
            # Saved here, not on arrival: a message that lands mid-turn follows that turn's reply.
            for item in queued:
                if not item.get("userMessageId"):
                    await asyncio.to_thread(self._save_user_message, item, thread_id)
            attempt = 0
            with_tools = True
            while True:
                # A fresh event per attempt: Studio's gate refuses to start under a set one.
                cancel = threading.Event()
                self._turn_cancel = cancel
                if self._stop_requested:
                    raise TurnFailed("cancelled")
                try:
                    state = await self.ensure_model(cancel)
                    result = await self._run_chat(
                        thread_id, context, state, cancel, turn_id, queued, with_tools
                    )
                    break
                except TurnFailed as failure:
                    if failure.code == "cancelled" or not self.running:
                        raise
                    if failure.code == "failed" and with_tools:
                        # A replayed tool call the chat template rejects must not break the chat for good.
                        with_tools = False
                        self.emit(
                            "notice",
                            f"Turn failed ({failure.code}); retrying with text-only history.",
                        )
                        context.files.clear()
                        continue
                    if failure.transient and attempt < len(RETRY_DELAYS_S):
                        delay = RETRY_DELAYS_S[attempt]
                        attempt += 1
                        self.emit("notice", f"Turn failed ({failure.code}); retrying in {delay}s.")
                        context.files.clear()
                        await asyncio.sleep(delay)
                        continue
                    raise
            await asyncio.to_thread(self._save_reply, thread_id, result, turn_id)
            reply = _final_text(result.content)
            if not reply.strip() and not context.files:
                reply = "(The model returned an empty reply.)"
            if (result.finish_reason or "") == "length":
                reply += "\n\n[claw] The reply hit the length limit and was cut off."
            typing.cancel()
            progress.cancel()
            entry = self._outbox_entry(reply, context.files, "reply")
            # From here the answer is durable: a restart sends it instead of answering again.
            await asyncio.to_thread(store.record_answer, ids, entry)
            await self.flush_outbox()
            # Read back: the poll loop's flush may be the one that sent it.
            delivered = await asyncio.to_thread(store.all_done, ids)
            usage = result.usage or {}
            if usage.get("prompt_tokens"):
                # What the conversation occupied after this reply: /context falls back to it.
                await asyncio.to_thread(
                    store.set_state,
                    USAGE_PREFIX + thread_id,
                    {
                        "tokens": int(usage.get("prompt_tokens") or 0)
                        + int(usage.get("completion_tokens") or 0),
                        "at": store.now_ms(),
                    },
                )
            self.emit(
                "reply",
                reply,
                files = [Path(item["path"]).name for item in context.files],
                tools = result.tool_names,
                prompt_tokens = (result.usage or {}).get("prompt_tokens"),
                delivered = delivered,
            )
            await self._maybe_consolidate(thread_id, result, state)
        except TurnFailed as failure:
            typing.cancel()
            progress.cancel()
            if failure.code == "cancelled":
                await asyncio.to_thread(store.release_turn, ids, "done")
                await self.notify("[claw] Stopped.")
                self.emit("notice", "Turn cancelled.")
            else:
                await asyncio.to_thread(store.release_turn, ids, "failed")
                await self.notify(
                    f"[claw] Could not answer ({failure.code}): {failure.message[:300]}. Send /retry to try again."
                )
                self.emit("error", f"Turn failed: {failure.code}: {failure.message}")
        except asyncio.CancelledError:
            typing.cancel()
            progress.cancel()
            if not self.running or _task_cancelling():
                # Shutting down: the next start requeues whatever was not answered yet.
                raise
            logger.exception("claw: chat turn was cancelled from below")
            await asyncio.to_thread(store.release_turn, ids, "failed")
            await self.notify("[claw] The reply was interrupted. Send /retry to try again.")
            self.emit("error", "Turn interrupted (CancelledError).")
        except Exception as exc:
            typing.cancel()
            progress.cancel()
            logger.exception("claw: chat turn crashed")
            await asyncio.to_thread(store.release_turn, ids, "failed")
            await self.notify(f"[claw] Internal error: {str(exc)[:200]}. Send /retry to try again.")
            self.emit("error", f"Turn crashed: {exc}")
        finally:
            typing.cancel()
            progress.cancel()
            self._turn_active = False
            self._turn_cancel = None

    async def _run_chat(
        self,
        thread_id: str,
        context: ClawContext,
        state: dict,
        cancel: threading.Event,
        turn_id: str,
        queued: list[dict],
        with_tools: bool = True,
    ):
        boundary = await asyncio.to_thread(store.get_state, BOUNDARY_PREFIX + thread_id)
        system = await asyncio.to_thread(
            prompt.system_prompt,
            "chat",
            "full" if self.full_access else "sandbox",
            self.timezone,
            context.workspace,
        )
        history = await asyncio.to_thread(
            lambda: prompt.history_messages(thread_id, boundary, with_tools = with_tools)
        )
        # Answer the conversation up to its last message from the owner. A reply after it was
        # saved but never sent (a restart, or /retry after Telegram refused it) is answered
        # again, and the new reply becomes its sibling, as Regenerate does in the Chat UI.
        while history and history[-1]["role"] != "user":
            history.pop()
        if not history:
            raise TurnFailed("empty", "Nothing to answer.")
        if state.get("vision"):
            images = [f for item in queued for f in item["files"] if f.get("kind") == "image"]
            if images:
                history[-1] = {
                    "role": "user",
                    "content": _with_images(history[-1]["content"], images, context.workspace),
                }
        messages = [{"role": "system", "content": system}, *history]
        model = self.config.get("model") if _is_connection(self.config.get("model")) else None
        return await run_turn(
            self.app,
            run_id = turn_id,
            owner_subject = self.owner_subject,
            messages = messages,
            tool_fields = self._tool_fields(CHAT_TOOLS, state.get("vision", False)),
            model = model,
            timezone = self.timezone,
            cancel_event = cancel,
            timeout_s = self._chat_timeout_s(),
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                "session_id": workspace.session_id(),
                "context_overflow": "truncate_oldest",
                "context_policy": "checkpoint",
                # The replayed calls came from Studio's own tool loop, not a client contract.
                **({"studio_tool_history": True} if prompt.has_tool_history(history) else {}),
            },
            claw_context = context,
        )

    def _save_reply(self, thread_id: str, result, turn_id: str) -> None:
        from storage import studio_db
        parts, metadata = answer_parts(result, {"turnId": turn_id})
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": str(uuid.uuid4()),
                    "threadId": thread_id,
                    "parentId": self._branch_leaf(thread_id, role = "user"),
                    "role": "assistant",
                    "content": parts,
                    "metadata": metadata,
                    "createdAt": max(result.finished_at, store.now_ms()),
                }
            ],
            return_rows = False,
        )

    async def _maybe_consolidate(self, thread_id: str, result, state: dict) -> None:
        context = state.get("context")
        used = (result.usage or {}).get("prompt_tokens") or 0
        share = float((self.config.get("memory") or {}).get("consolidate_at") or 0.6)
        if not context or not used or used < share * context:
            return
        # In the background: folding old turns into memory must not hold up the next message.
        self._spawn(self.consolidate(thread_id, int(context)), "claw-consolidate")

    async def consolidate(self, thread_id: str, context_tokens: int) -> bool:
        from core.scheduled_tasks.scheduler import _shown_branch
        from storage import studio_db

        boundary = await asyncio.to_thread(store.get_state, BOUNDARY_PREFIX + thread_id)
        branch = await asyncio.to_thread(
            lambda: _shown_branch(studio_db.list_chat_messages(thread_id))
        )
        fold, new_boundary = memory.split_for_consolidation(branch, boundary)
        if not fold or new_boundary is None:
            return False
        messages = memory.build_request(fold, self.timezone, max_chars = int(context_tokens * 2))
        self.emit("status", f"Consolidating {len(fold)} older messages into memory.")
        try:
            result = await run_turn(
                self.app,
                run_id = str(uuid.uuid4()),
                owner_subject = self.owner_subject,
                messages = messages,
                tool_fields = {"tool_choice": "none", "enabled_tools": []},
                model = self.config.get("model")
                if _is_connection(self.config.get("model"))
                else None,
                timezone = self.timezone,
                cancel_event = threading.Event(),
                timeout_s = 600,
                extra_fields = {"enable_thinking": False, "temperature": 0.3},
            )
            history, facts = memory.parse_output(result.content)
        except TurnFailed as failure:
            history = f"[RAW] {len(fold)} messages could not be summarized ({failure.code})."
            facts = []
        added = await asyncio.to_thread(
            memory.apply,
            history,
            facts,
            fold[0].get("createdAt"),
            fold[-1].get("createdAt"),
            self.timezone,
        )
        await asyncio.to_thread(store.set_state, BOUNDARY_PREFIX + thread_id, new_boundary)
        self.emit("status", f"Memory updated: 1 history entry, {added} new facts.")
        return True

    # --- jobs ------------------------------------------------------------------------------------

    def _sync_heartbeat_job(self) -> None:
        settings = self.config.get("heartbeat") or {}
        minutes = max(5, min(1440, int(settings.get("every_minutes") or 30)))
        schedule = {"kind": "interval", "minutes": minutes}
        job = store.get_job(jobs.HEARTBEAT_SLUG)
        enabled = bool(settings.get("enabled"))
        if job is None:
            if not enabled:
                return
            from core.claw.schedule_text import next_run_ms

            store.create_job(
                jobs.HEARTBEAT_SLUG,
                "Heartbeat",
                schedule,
                self.timezone,
                "on_finding",
                next_run_ms(schedule, self.timezone, store.now_ms()),
                kind = "heartbeat",
                timeout_s = 600,
            )
            return
        fields: dict[str, Any] = {"enabled": enabled}
        if job["schedule"] != schedule:
            from core.claw.schedule_text import next_run_ms
            fields["schedule"] = schedule
            fields["nextRunAt"] = next_run_ms(schedule, self.timezone, store.now_ms())
        elif enabled and not job["nextRunAt"]:
            from core.claw.schedule_text import next_run_ms
            fields["nextRunAt"] = next_run_ms(schedule, self.timezone, store.now_ms())
        store.update_job(job["id"], **fields)

    def _max_parallel(self, state: dict) -> int:
        configured = int((self.config.get("jobs") or {}).get("max_parallel") or 2)
        return max(1, configured)

    async def _jobs_loop(self) -> None:
        while self.running:
            # Cleared before looking, so a wake during this pass (a run finishing, /run) is kept.
            self._jobs_wake.clear()
            try:
                limit = self._max_parallel({})
                # Due schedules become queued runs; manual runs are queued the same way.
                await asyncio.to_thread(store.claim_due_runs, store.now_ms(), _following_run)
                for queued in await asyncio.to_thread(store.queued_runs):
                    job = await asyncio.to_thread(store.get_job_by_id, queued["jobId"])
                    if job is None or job["id"] in self._job_tasks or len(self._job_tasks) >= limit:
                        continue
                    task = asyncio.create_task(
                        self._run_job(job, queued), name = f"claw-job-{job['slug']}"
                    )
                    self._job_tasks[job["id"]] = task
                    task.add_done_callback(lambda _t, job_id = job["id"]: self._job_done(job_id))
                next_due = await asyncio.to_thread(store.next_due_at)
                delay = JOB_POLL_S
                if next_due is not None:
                    delay = max(1.0, min(JOB_POLL_S, (next_due - store.now_ms()) / 1000))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("claw: job loop failed")
                delay = 10.0
            try:
                await asyncio.wait_for(self._jobs_wake.wait(), timeout = delay)
            except asyncio.TimeoutError:
                pass

    def _job_done(self, job_id: str) -> None:
        self._job_tasks.pop(job_id, None)
        # A run queued meanwhile for this job (or waiting for a free slot) starts now.
        if self._jobs_wake is not None:
            self._jobs_wake.set()

    async def _run_job(self, job: dict, run: dict) -> None:
        from storage import studio_db

        kind = job["kind"]
        context, thread_id, cancel, state_wait = None, None, threading.Event(), None
        outcome, message, status, error_code, error = None, "", "succeeded", None, None
        # Everything after the run is claimed is inside the try: any failure, setup included,
        # finishes the run as failed (with the usual notices) instead of leaving it queued.
        try:
            if kind == "heartbeat":
                tasks = await asyncio.to_thread(workspace.heartbeat_tasks)
                if not tasks and run["source"] == "schedule":
                    # Nothing open: no model call and no run in the history.
                    await asyncio.to_thread(store.delete_run, run["id"])
                    return
            previous = await asyncio.to_thread(store.last_run, job["id"])
            if previous is not None and previous["id"] == run["id"]:
                previous = (await asyncio.to_thread(store.list_runs, job["id"], 2) + [None])[1]
            run_number = len(await asyncio.to_thread(store.list_runs, job["id"], 1000))
            started = store.now_ms()
            project_id = await asyncio.to_thread(store.get_state, workspace.PROJECT_STATE_KEY)
            new_thread = str(uuid.uuid4())
            await asyncio.to_thread(
                studio_db.upsert_chat_thread,
                {
                    "id": new_thread,
                    "title": f"{job['slug']} {time.strftime('%Y-%m-%d %H:%M')}",
                    "modelType": "base",
                    "modelId": job.get("model") or self.config.get("model") or "claw",
                    "createdAt": started,
                    "updatedAt": started,
                    "projectId": project_id,
                    "archived": True,
                },
            )
            thread_id = new_thread
            await asyncio.to_thread(store.start_run, run["id"], thread_id)
            self.emit("job_run", f"{job['slug']}: started", job = job["slug"], phase = "started")
            context = self._context(kind, job["slug"])
            if kind == "heartbeat":
                user = jobs.heartbeat_user_message(
                    tasks,
                    started,
                    job["timezone"],
                    await asyncio.to_thread(store.last_delivered_message, job["id"]),
                )
            else:
                user = await asyncio.to_thread(
                    jobs.run_user_message, job, run_number, started, previous
                )
            state_wait = await self._wait_model_for_job(job, cancel)
            system = await asyncio.to_thread(
                prompt.system_prompt,
                "heartbeat" if kind == "heartbeat" else "job",
                "full" if self.full_access else "sandbox",
                job["timezone"],
                context.workspace,
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            result = await self._job_turn(
                job, run["id"], messages, context, cancel, state_wait, thread_id
            )
            if context.job_done is None and self.running:
                nudge = [
                    *messages,
                    {
                        "role": "assistant",
                        "content": _final_text(result.content) or "(no reply)",
                    },
                    {
                        "role": "user",
                        "content": "You did not call job_done. Call job_done now with notify, "
                        "message and state for this run. Do not start new work.",
                    },
                ]
                nudged = await self._job_turn(
                    job, run["id"] + "-nudge", nudge, context, cancel, state_wait, thread_id
                )
                result.steps.extend(nudged.steps)
                if nudged.content.strip():
                    result.content = nudged.content
            await asyncio.to_thread(self._save_job_chat, thread_id, user, result, run["id"])
            done = context.job_done
            if done is not None:
                outcome = "finding" if done["notify"] else "nothing"
                message = done["message"] or ""
            elif jobs.looks_like_error(_final_text(result.content)):
                status, error_code, error = (
                    "failed",
                    "error_reply",
                    _final_text(result.content)[:400],
                )
            else:
                outcome = "unreported"
                message = _final_text(result.content)
        except TurnFailed as failure:
            status, error_code, error = "failed", failure.code, failure.message
        except asyncio.CancelledError:
            # Shutting down: the run stays 'running' and the next start queues it again.
            raise
        except Exception as exc:
            logger.exception("claw: job %s crashed", job["slug"])
            status, error_code, error = "failed", "internal", str(exc)[:400]
        files = context.files if context is not None else []
        await self._settle_job(
            job, run, status, outcome, message, error_code, error, files, thread_id
        )

    async def _wait_model_for_job(self, job: dict, cancel: threading.Event) -> dict:
        if job.get("model") and _is_connection(job["model"]):
            return {"ready": True, "vision": False, "context": None}
        # Studio may have unloaded the model while idle: load the configured one, quietly.
        return await self.ensure_model(cancel, notify = False, wait_s = 15 * 60)

    async def _job_turn(
        self,
        job: dict,
        run_id: str,
        messages: list[dict],
        context: ClawContext,
        cancel: threading.Event,
        state: dict,
        thread_id: str,
    ):
        # Chat first: a job waits while the owner is being answered, up to five minutes.
        waited = 0.0
        while self._turn_active and waited < 300 and self.running:
            await asyncio.sleep(2)
            waited += 2
        model = (
            job.get("model")
            if _is_connection(job.get("model"))
            else (self.config.get("model") if _is_connection(self.config.get("model")) else None)
        )
        return await run_turn(
            self.app,
            run_id = run_id,
            owner_subject = self.owner_subject,
            messages = messages,
            tool_fields = self._tool_fields(JOB_TOOLS, state.get("vision", False), nudge = True),
            model = model,
            timezone = job["timezone"],
            cancel_event = cancel,
            timeout_s = float(job.get("timeoutS") or 900),
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                "session_id": workspace.session_id(),
                "context_overflow": "truncate_oldest",
                "context_policy": "rolling",
            },
            claw_context = context,
        )

    def _save_job_chat(self, thread_id: str, user: str, result, run_id: str) -> None:
        from storage import studio_db

        user_id = str(uuid.uuid4())
        parts, metadata = answer_parts(result, {"jobRunId": run_id})
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": user_id,
                    "threadId": thread_id,
                    "parentId": None,
                    "role": "user",
                    "content": [{"type": "text", "text": user}],
                    "metadata": {"claw": {"jobRunId": run_id}},
                    "createdAt": result.started_at,
                },
                {
                    "id": str(uuid.uuid4()),
                    "threadId": thread_id,
                    "parentId": user_id,
                    "role": "assistant",
                    "content": parts,
                    "metadata": metadata,
                    "createdAt": max(result.finished_at, result.started_at + 1),
                },
            ],
            return_rows = False,
        )

    async def _settle_job(
        self, job, run, status, outcome, message, error_code, error, files, thread_id
    ) -> None:
        fresh = await asyncio.to_thread(store.get_job_by_id, job["id"]) or job
        entry = None
        header = (
            f"**{job['slug']}** · {jobs._local(store.now_ms(), job['timezone'])[-5:]}\n\n"
            if job["kind"] == "job"
            else ""
        )
        if status == "failed":
            failures = int(fresh.get("consecutiveFailures") or 0) + 1
            await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = failures)
            if failures == 1 and job["deliver"] != "never":
                await self.notify(
                    f"[claw] Job {job['slug']} failed ({error_code}): {(error or '')[:300]}"
                )
            if failures == 5:
                await asyncio.to_thread(store.update_job, job["id"], enabled = False)
                await self.notify(
                    f"[claw] Job {job['slug']} failed 5 times in a row and was paused. /resume {job['slug']} to try again."
                )
        else:
            if int(fresh.get("consecutiveFailures") or 0) > 0:
                await asyncio.to_thread(store.update_job, job["id"], consecutiveFailures = 0)
                if job["deliver"] != "never":
                    await self.notify(f"[claw] Job {job['slug']} is working again.")
            wants = job["deliver"] == "always" or (
                job["deliver"] == "on_finding" and outcome == "finding"
            )
            if wants and (message.strip() or files):
                threshold = 0.85 if job["kind"] == "heartbeat" else 0.97
                last = await asyncio.to_thread(store.last_delivered_message, job["id"])
                if jobs.is_repeat(message, last, threshold) and not files:
                    outcome = f"{outcome}-repeat"
                else:
                    entry = self._outbox_entry(
                        header + message.strip(), files, f"job {job['slug']}"
                    )
        # The result and its message for the owner are recorded together.
        await asyncio.to_thread(
            store.finish_run,
            run["id"],
            status,
            outcome = outcome,
            message = message or None,
            error_code = error_code,
            error = error,
            thread_id = thread_id,
            deliver = entry,
        )
        if entry is not None:
            await self.flush_outbox()
        # Read back: another flush (the poll loop's) may have sent it.
        delivery = await asyncio.to_thread(store.run_delivery, run["id"])
        delivered = delivery == "sent"
        line = f"{time.strftime('%Y-%m-%d %H:%M')} {status} {outcome or error_code} delivered={int(delivered)} {(message or error or '').replace(chr(10), ' ')[:200]}"
        await asyncio.to_thread(workspace.log_job_run, job["slug"], line)
        self.emit(
            "job_run",
            f"{job['slug']}: {status}, {outcome or error_code}, "
            + {"sent": "delivered", "queued": "queued for delivery"}.get(delivery, "not delivered"),
            job = job["slug"],
            phase = "finished",
            status = status,
            outcome = outcome,
            delivered = delivered,
            message = message,
            error = error,
        )

    # --- commands --------------------------------------------------------------------------------

    def status_text_sync(self) -> str:
        info = self.status()
        lines = [
            f"Access: {info['access']}",
            f"Workspace: {info.get('workspace')}",
            f"Time zone: {info.get('timezone')}",
            f"Heartbeat: {'on' if (self.config.get('heartbeat') or {}).get('enabled') else 'off'}",
        ]
        lines.append("Jobs:\n" + jobs.list_text())
        return "\n".join(lines)

    async def _command(self, text: str) -> None:
        head, _, rest = text.partition(" ")
        command = head.split("@", 1)[0].lower()
        arg = rest.strip()
        self.emit("inbound", text, command = True)
        tz = self.timezone
        if command in ("/start", "/help"):
            await self.notify(HELP_TEXT)
        elif command == "/status":
            state = await self.model_state()
            model = state.get("model") or "none loaded"
            extra = " (loading)" if state.get("loading") else ""
            working = ""
            if self._turn_active:
                minutes = int((time.monotonic() - self._turn_started) // 60)
                working = f"Working on a reply for {minutes} min (/stop cancels it).\n"
            await self.notify(
                working
                + f"Model: {model}{extra}\n"
                + await asyncio.to_thread(self.status_text_sync)
            )
        elif command == "/context":
            await self.notify(await self.context_report())
        elif command == "/jobs":
            await self.notify(await asyncio.to_thread(jobs.list_text))
        elif command in ("/run", "/pause", "/resume", "/delete"):
            if not arg:
                await self.notify(f"Usage: {command} NAME")
                return
            result = await asyncio.to_thread(jobs.manage, {"action": command[1:], "name": arg}, tz)
            if command in ("/run", "/resume"):
                self._jobs_wake.set()
            await self.notify(result)
        elif command == "/stop":
            if self._turn_active:
                self._stop_requested = True
                if self._turn_cancel is not None:
                    self._turn_cancel.set()
            else:
                await self.notify("Nothing is running.")
        elif command == "/retry":
            # Failed messages run again; undelivered replies are resent as generated.
            count, skipped = await asyncio.to_thread(
                store.requeue_failed,
                self.bot_id,
                self.owner_chat,
                await asyncio.to_thread(self._ensure_thread),
            )
            if count:
                self._lane_wake.set()
            waiting = await asyncio.to_thread(store.outbox_count)
            outcomes = await self.flush_outbox() if waiting else {}
            still = await asyncio.to_thread(store.outbox_count)
            resent = sum(1 for outcome in outcomes.values() if outcome == "sent")
            parts = []
            if outcomes or still:
                parts.append(
                    f"Resent {resent} undelivered message(s)"
                    + (f"; {still} still waiting." if still else ".")
                )
            if count:
                parts.append(f"Retrying {count} failed message(s).")
            if skipped:
                parts.append(
                    f"{skipped} older failed message(s) belong to an earlier conversation or were "
                    "followed by newer ones, so they were not answered out of order: send them "
                    "again if they still need an answer."
                )
            await self.notify(" ".join(parts) if parts else "Nothing to retry.")
        elif command == "/new":
            old = await asyncio.to_thread(self._ensure_thread)
            await asyncio.to_thread(self._new_thread)
            await self.notify("Started a fresh conversation. The old one stays in Studio.")
            state = await self.model_state()
            if state.get("ready") and state.get("context"):
                self._spawn(self.consolidate(old, int(state["context"])), "claw-consolidate")
        elif command == "/heartbeat":
            settings = self.config.setdefault("heartbeat", {})
            if arg.lower() in ("on", "off"):
                settings["enabled"] = arg.lower() == "on"
                await asyncio.to_thread(self._persist_config)
                await asyncio.to_thread(self._sync_heartbeat_job)
                self._jobs_wake.set()
            tasks = await asyncio.to_thread(workspace.heartbeat_tasks)
            state = "on" if settings.get("enabled") else "off"
            listing = "\n".join(f"- {t}" for t in tasks) or "(no active tasks)"
            await self.notify(
                f"Heartbeat is {state}, every {settings.get('every_minutes', 30)} min.\n{listing}"
            )
        elif command == "/model":
            await self._model_command(arg)
        elif command == "/pair":
            await self.notify("Already paired.")
        else:
            await self.notify(f"Unknown command {command}.\n\n{HELP_TEXT}")

    async def _count_tokens(self, body: dict, context: ClawContext) -> tuple[Optional[int], Any]:
        """Studio's own count route, called in-process with the claw's tools active, so the
        breakdown includes them as the next turn would send them."""
        from fastapi import HTTPException

        from core.claw import tools as claw_tools
        from models.inference import ChatCountTokensRequest
        from routes.inference import chat_count_tokens

        token = claw_tools.activate(context)
        try:
            result = await chat_count_tokens(
                ChatCountTokensRequest.model_validate(body),
                current_subject = self.owner_subject,
                request = self._internal_request("/api/inference/chat/count_tokens"),
                via_api_key = False,
            )
        except HTTPException as exc:
            logger.info("claw: token count refused (%s): %s", exc.status_code, exc.detail)
            return exc.status_code, exc.detail
        except Exception as exc:
            logger.warning("claw: token count failed: %s", exc)
            return None, str(exc)
        finally:
            claw_tools.deactivate(token)
        if hasattr(result, "model_dump"):
            return 200, result.model_dump()
        if hasattr(result, "body") and hasattr(result, "status_code"):
            # The route answers with a JSONResponse; the UI reads the same body.
            try:
                return result.status_code, json.loads(bytes(result.body))
            except ValueError:
                return result.status_code, None
        return 200, result

    async def context_report(self) -> str:
        """The conversation's size as Studio's context meter counts it: the request the next turn
        would send, counted by the loaded model's own template and tokenizer."""
        state = await self.model_state()
        window = state.get("context")
        thread_id = await asyncio.to_thread(self._ensure_thread)
        boundary = await asyncio.to_thread(store.get_state, BOUNDARY_PREFIX + thread_id)
        context = self._context("chat")
        system = await asyncio.to_thread(
            prompt.system_prompt,
            "chat",
            "full" if self.full_access else "sandbox",
            self.timezone,
            context.workspace,
        )
        history = await asyncio.to_thread(prompt.history_messages, thread_id, boundary)
        messages = [{"role": "system", "content": system}, *history]
        if len(messages) == 1:
            messages.append({"role": "user", "content": "."})
        body = {
            "model": state.get("model") or "",
            "messages": messages,
            "thread_id": thread_id,
            "session_id": workspace.session_id(),
            "breakdown": True,
            **self._tool_fields(CHAT_TOOLS, state.get("vision", False)),
            **({"studio_tool_history": True} if prompt.has_tool_history(history) else {}),
        }
        body.pop("run_tools_locally", None)
        body.pop("background_tool_calls", None)
        body.pop("nudge_tool_calls", None)
        counted, code = None, None
        if state.get("ready") and not self._turn_active:
            code, counted = await self._count_tokens(body, context)
        turns = sum(
            1
            for message in history
            if message.get("role") in ("user", "assistant") and not message.get("tool_calls")
        )
        if code == 200 and isinstance(counted, dict) and counted.get("input_tokens"):
            total = int(counted["input_tokens"])
            lines = [f"Context: {_k(total)} of {_k(window)} tokens{_share(total, window)}"]
            parts = (
                counted.get("breakdown") if isinstance(counted.get("breakdown"), dict) else counted
            )
            labels = (
                ("system", "System prompt (persona, memory, rules)"),
                ("tools", "Tool definitions"),
                ("messages", "Conversation"),
            )
            for key, label in labels:
                value = parts.get(key)
                if isinstance(value, (int, float)):
                    suffix = ""
                    if key == "tools" and isinstance(parts.get("tool_names"), list):
                        suffix = f" ({len(parts['tool_names'])} tools)"
                    if key == "messages":
                        suffix = f" ({turns} messages since /new)"
                    lines.append(f"  {label}: {_k(int(value))}{suffix}")
            return "\n".join(lines)
        last = await asyncio.to_thread(store.get_state, USAGE_PREFIX + thread_id)
        if isinstance(last, dict) and last.get("tokens"):
            refusal = str(counted).rstrip(".") if isinstance(counted, str) else ""
            why = (
                "a reply is in progress"
                if self._turn_active
                else f"Studio could not count it now: {refusal}"
                if refusal
                else "it could not be counted right now"
            )
            return (
                f"Context after the last reply: {_k(last['tokens'])} of {_k(window)} tokens"
                f"{_share(last['tokens'], window)} ({why}). {turns} messages since /new."
            )
        return f"No reply in this conversation yet. Model window: {_k(window)} tokens."

    async def _model_command(self, arg: str) -> None:
        state = await self.model_state()
        if not arg:
            await self.notify(
                f"Model: {state.get('model') or 'none loaded'}"
                + (" (loading)" if state.get("loading") else "")
            )
            return
        if _is_connection(arg):
            await self.notify("Connection models are set in claw.json for now.")
            return
        previous = state.get("model")
        await self.notify(f"Loading {arg}. This can take a few minutes.")
        ok, detail = await self._load_model(arg)
        if ok:
            self.config["model"] = arg
            await asyncio.to_thread(self._persist_config)
            await self.notify(f"Loaded {arg}.")
            self.emit("status", f"Model switched to {arg}.")
        else:
            await self.notify(
                f"Could not load {arg}: {detail}\nStill using {previous or 'no model'}."
            )
            self.emit("error", f"Model switch to {arg} failed: {detail}")


class ClawConflict(Exception):
    pass


class ClawNotConfigured(Exception):
    pass


def _detail_text(detail: Any) -> str:
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail") or detail
    return str(detail)[:400]


def _thread_exists(thread_id: str) -> bool:
    from storage import studio_db
    return studio_db.get_chat_thread(thread_id) is not None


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


def _permanent(exc: Any) -> bool:
    """Telegram refused the content itself (a bad request, a file too large): resending it is
    useless. A blocked bot (403) or a missing chat is about the recipient, not the content: that
    waits like an outage and goes out once the owner can be reached again."""
    code = getattr(exc, "code", 0)
    description = str(getattr(exc, "description", "")).lower()
    return code == 413 or (code == 400 and "chat not found" not in description)


def _k(value: Optional[int]) -> str:
    if not value:
        return "?"
    return f"{value / 1000:.1f}k" if value >= 1000 else str(value)


def _share(used: int, window: Optional[int]) -> str:
    return f" ({used * 100 // window}%)" if window else ""


def _is_connection(model: Optional[str]) -> bool:
    if not model:
        return False
    try:
        from routes.inference import _connection_model_ref
        return _connection_model_ref(model) is not None
    except Exception:
        return False


def _final_text(text: str) -> str:
    import re
    text = re.sub(r"<think>.*?</think>", "", text or "", flags = re.DOTALL)
    return prompt.strip_tool_notes(text)


def _describe_file(relative: str, data: bytes, mime: Optional[str]) -> dict:
    """Saved file info and the note the model sees for it, from the bytes that were saved."""
    name = PurePosixPath(relative).name
    size = len(data)
    mime = mime or mimetypes.guess_type(name)[0] or "application/octet-stream"
    info = {"name": name, "path": relative, "mime": mime, "bytes": size, "kind": "file"}
    human = f"{size / 1024:.0f} KB" if size < 1024 * 1024 else f"{size / (1024 * 1024):.1f} MB"
    if mime.startswith("image/"):
        info["kind"] = "image"
        info["note"] = f"[Image received, saved as {relative} ({human}).]"
    elif mime == "application/pdf" or name.lower().endswith(".pdf"):
        info["kind"] = "pdf"
        pages, text_path = _extract_pdf(relative, data)
        extra = f" Its text is in {text_path}." if text_path else ""
        info["note"] = (
            f"[PDF received, saved as {relative} ({pages or '?'} pages, {human}).{extra} It is not "
            "inlined: read the parts you need with terminal or python (for example grep, head, or a "
            "page range).]"
        )
    elif _is_text(name, data, mime) and size <= TEXT_INLINE_BYTES:
        info["kind"] = "text"
        content = data.decode("utf-8", errors = "replace")
        info["note"] = f'<attachment name="{relative}">\n{content}\n</attachment>'
    elif _is_text(name, data, mime):
        info["kind"] = "text"
        info["note"] = (
            f"[Text file received, saved as {relative} ({human}). It is too long to inline: search "
            "or read it in parts with terminal or python.]"
        )
    else:
        info["note"] = f"[File received, saved as {relative} ({mime}, {human}).]"
    return info


def _is_text(name: str, data: bytes, mime: str) -> bool:
    if mime.startswith("text/") or mime in (
        "application/json",
        "application/xml",
        "application/x-yaml",
    ):
        return True
    if PurePosixPath(name).suffix.lower() in (
        ".txt",
        ".md",
        ".csv",
        ".tsv",
        ".json",
        ".py",
        ".log",
        ".yaml",
        ".yml",
        ".tex",
        ".html",
        ".xml",
    ):
        return True
    chunk = data[:4096]
    try:
        chunk.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\x00" not in chunk


def _extract_pdf(relative: str, data: bytes) -> tuple[Optional[int], Optional[str]]:
    """Page count and where the extracted text was saved, beside the PDF under a new name."""
    try:
        import fitz
        with fitz.open(stream = data, filetype = "pdf") as document:
            pages = document.page_count
            text = "".join(
                f"\n\n=== page {index + 1} ===\n{page.get_text()}"
                for index, page in enumerate(document)
            )
        return pages, workspace.write_new_file(f"{relative}.txt", text.encode("utf-8"))
    except Exception:
        logger.exception("claw: PDF extraction failed for %s", PurePosixPath(relative).name)
        return None, None


def _with_images(text: str, images: list[dict], workspace_root: Optional[str]) -> list[dict]:
    parts: list[dict] = [{"type": "text", "text": text}]
    if not workspace_root:
        return parts
    for image in images[:4]:
        try:
            raw = workspace.read_file(image["path"], IMAGE_INLINE_BYTES)
        except OSError:
            continue
        if raw is None:
            continue
        data = base64.b64encode(raw).decode("ascii")
        mime = image.get("mime") or "image/jpeg"
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
    return parts
