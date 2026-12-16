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
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import jobs, memory, prompt, store, workspace
from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
from core.claw.engine import TurnFailed, _task_cancelling, answer_parts, chat_sampling, run_turn
from core.claw.tools import OUTBOX_DIR, ClawContext

logger = get_logger(__name__)

THREAD_STATE_KEY = "thread_id"
THREAD_OWNER_KEY = "thread_owner"
OFFSET_STATE_KEY = "telegram_offset"
USAGE_PREFIX = "usage:"
LAST_INBOUND_KEY = "last_inbound_ms"
# Conversations left with /new whose handoff note is not written yet: {thread id: failed tries}.
PENDING_KEY = "consolidate_pending"

OUTBOX_RETRY_S = 20.0
WATCHDOG_S = 120.0
TYPING_EVERY_S = 4.0
MODEL_WAIT_S = 30 * 60
RETRY_DELAYS_S = (5, 10, 20, 40, 80, 160, 300)
TEXT_INLINE_BYTES = 12 * 1024
IMAGE_INLINE_BYTES = 8 * 1024 * 1024
JOB_POLL_S = 15.0
ACK_AFTER_S = 20.0
# A nudge needs at least this much of its run's time left to be worth starting.
MIN_NUDGE_S = 5.0
# Telegram sends an album as one update per photo, the caption with the first.
ALBUM_WAIT_S = 2.0
# A handoff note reads up to twice this many characters of the conversation's end (fewer when the
# model's window is smaller); also the window assumed for a connection model.
SUMMARY_TOKENS = 32768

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
        self.bot_username = ""
        self.bot_id: Optional[int] = None
        self.owner_subject = ""
        self.full_access = False
        self.last_error: Optional[str] = None
        self._home_lock = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tasks: list[asyncio.Task] = []
        self._job_tasks: dict[str, asyncio.Task] = {}
        self._background: set[asyncio.Task] = set()
        self._stopper: Optional[asyncio.Task] = None
        self._lane_wake: Optional[asyncio.Event] = None
        self._jobs_wake: Optional[asyncio.Event] = None
        self._outbox_wake: Optional[asyncio.Event] = None
        self._turn_cancel: Optional[threading.Event] = None
        self._turn_active = False
        self._turn_started = 0.0
        self._turn_acked = False
        # Texts of this turn sent before its end (see _live_text).
        self._live_count = 0
        self._live_sent = False
        self._live_queue: Optional[asyncio.Future] = None
        self._stop_requested = False
        self._events: collections.deque = collections.deque(maxlen = 500)
        self._event_seq = 0
        self._subscribers: set[asyncio.Queue] = set()
        self._last_subscriber_at = 0.0
        self._model_notice_sent = False
        self._model_loading_task: Optional[asyncio.Task] = None
        # (identity, launch) of the last llama.cpp model the claw answered with, as Studio launched it.
        self._launch: Optional[tuple] = None
        self._lock = asyncio.Lock()
        self._memory_lock = asyncio.Lock()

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
                        "full_access": self.full_access,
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
            from filelock import FileLock, Timeout

            from core.claw.channels.telegram import TelegramClient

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
            client = TelegramClient(token, config["telegram"]["api_base"])
            try:
                try:
                    me = await client.get_me()
                    await client.delete_webhook()
                except Exception as exc:
                    raise ClawNotConfigured(
                        f"Telegram did not accept the bot token: {claw_config.redact(str(exc), token)}"
                    ) from None
                self.config = config
                if model:
                    self.config["model"] = model
                self.token = token
                self.client = client
                self.bot_username = me.get("username") or ""
                self.bot_id = me.get("id")
                self.owner_subject = owner_subject
                self.full_access = bool(full_access) or config.get("access") == "full"
                await asyncio.to_thread(self._prepare)
            except BaseException:
                # A failed start holds nothing: the next one can try again.
                home_lock.release()
                self.client = None
                await client.close()
                raise
            self._home_lock = home_lock
            self.lease_id = lease_id
            self.last_error = None
            self._loop = asyncio.get_running_loop()
            self._lane_wake = asyncio.Event()
            self._jobs_wake = asyncio.Event()
            self._outbox_wake = asyncio.Event()
            self._model_notice_sent = False
            # A hand unload before the first turn leaves Studio no record of this launch.
            self._keep_launch()
            self.running = True
            self._last_subscriber_at = time.monotonic()
            # Each loop starts by doing what is waiting: messages queued before a restart are
            # answered, and answers not sent yet go out.
            self._tasks = [
                self._supervised("telegram", self._poll_loop),
                self._supervised("chat", self._lane_loop),
                self._supervised("jobs", self._jobs_loop),
                self._supervised("delivery", self._sender_loop),
                asyncio.create_task(self._watchdog(), name = "claw-watchdog"),
            ]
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
        workspace.ensure_project()
        workspace.seed_templates()
        self._ensure_thread()
        # Nothing runs yet: a message or job run cut short by the last stop is taken up again.
        messages, runs = store.requeue_running(), store.requeue_running_runs()
        if messages or runs:
            logger.info("claw: resuming %s messages and %s job runs", messages, runs)
        directory = workspace.workspace_dir()
        for sub in ("inbox", "out", "jobs") if directory else ():
            try:
                Path(directory, sub).mkdir(parents = True, exist_ok = True)
            except OSError:
                pass  # a convenience: tools can write the workspace, so it may not be a folder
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
        """Stop the claw once no `unsloth claw` has followed it for WATCHDOG_S."""
        while self.running:
            await asyncio.sleep(10)
            if self._subscribers:
                self._last_subscriber_at = time.monotonic()
            elif time.monotonic() - self._last_subscriber_at > WATCHDOG_S:
                logger.warning("claw: no controller for %ss, stopping", int(WATCHDOG_S))
                self._stopper = asyncio.create_task(
                    self.stop(reason = "stopped (its terminal went away)")
                )
                return

    @property
    def owner_chat(self) -> int:
        return int(self.config["telegram"]["owner_chat_id"])

    @property
    def owner_user(self) -> int:
        return int(self.config["telegram"]["owner_user_id"])

    @property
    def timezone(self) -> str:
        return str(self.config.get("timezone") or "UTC")

    async def notify(
        self,
        text: str,
        durable: bool = False,
        markdown: bool = False,
    ) -> None:
        """A system notice to the owner, never presented as the assistant's reply. A durable one
        (a failure the owner must hear about) goes through the outbox, so the outage that caused
        the failure cannot also lose the notice."""
        if durable:
            entry = {"bot_id": self.bot_id, "chat_id": self.owner_chat, "source": "notice"}
            await asyncio.to_thread(store.queue_outbox, {**entry, "steps": [{"plain": text}]})
            self._outbox_wake.set()
            return
        if self.client is None:
            return
        try:
            if markdown:
                from core.claw.telegram_format import render_chunks
                for chunk in render_chunks(text):
                    await self.client.send_html_chunk(self.owner_chat, chunk)
            else:
                await self.client.send_plain(self.owner_chat, text)
        except Exception as exc:
            self.last_error = claw_config.redact(str(exc), self.token)
            self.emit("error", f"Could not send a notice: {self.last_error}")

    def _outbox_entry(self, text: str, files: list[dict], source: str) -> dict:
        """A message for the owner as the steps Telegram will receive, bound to the bot and chat
        it was written for. It is queued with store.record_answer or store.finish_run."""
        from core.claw.telegram_format import (
            CAPTION_LIMIT,
            markdown_to_telegram_html,
            render_chunks,
            utf16_len,
        )

        steps = [{"html": chunk} for chunk in render_chunks(text)]
        for item in files:
            caption = markdown_to_telegram_html(item.get("caption") or "")
            if utf16_len(caption) > CAPTION_LIMIT:
                # Too long for a caption: it goes out as a message just before the file.
                steps += [{"html": chunk} for chunk in render_chunks(item["caption"])]
                caption = ""
            steps.append({"file": item["path"], "caption": caption})
        return {"bot_id": self.bot_id, "chat_id": self.owner_chat, "source": source, "steps": steps}

    async def _sender_loop(self) -> None:
        """Send queued messages oldest first. While Telegram cannot be reached the rest wait, and
        sending is tried again every OUTBOX_RETRY_S or when something new is queued."""
        next_prune = 0.0
        while self.running:
            self._outbox_wake.clear()
            if time.monotonic() >= next_prune:
                next_prune = time.monotonic() + 3600
                await asyncio.to_thread(_prune_outbox_files)
            waiting = False
            for row in await asyncio.to_thread(store.pending_outbox):
                if not await self._deliver(row):
                    waiting = True
                    break
            try:
                await asyncio.wait_for(
                    self._outbox_wake.wait(), timeout = OUTBOX_RETRY_S if waiting else None
                )
            except asyncio.TimeoutError:
                pass

    async def _deliver(self, row: dict) -> bool:
        """Send one queued message from the step it reached; False when Telegram cannot be
        reached. A step Telegram refuses is reported to the owner and skipped."""
        if row["botId"] != self.bot_id or row["chatId"] != self.owner_chat:
            # Written for an earlier pairing: never sent to whoever is paired now.
            logger.warning("claw: dropped a %s meant for an earlier pairing", row["source"])
            await asyncio.to_thread(store.outbox_done, row["id"])
            return True
        refused = []
        steps = row["steps"]
        for index in range(row["sent"], len(steps)):
            step = steps[index]
            try:
                if "file" in step:
                    await self.client.upload_file(row["chatId"], step["file"], step["caption"])
                elif "plain" in step:
                    await self.client.send_plain(row["chatId"], step["plain"])
                else:
                    await self.client.send_html_chunk(row["chatId"], step["html"])
            except Exception as exc:
                error = claw_config.redact(str(exc), self.token)
                if not _refused(exc):
                    self.last_error = error
                    logger.warning(
                        "claw: Telegram is unreachable, %s waits: %s", row["source"], error
                    )
                    return False
                refused.append(Path(step["file"]).name + f": {error}" if "file" in step else error)
            await asyncio.to_thread(store.outbox_progress, row["id"], steps, index + 1)
        await asyncio.to_thread(store.outbox_done, row["id"])
        if refused:
            self.last_error = refused[-1]
            await self.notify(
                f"[claw] Telegram refused part of a {row['source']}: {'; '.join(refused)}"
            )
        return True

    async def _poll_loop(self) -> None:
        # Per bot: update ids of one bot mean nothing to another, and a stale higher offset would
        # make Telegram return nothing.
        offset_key = f"{OFFSET_STATE_KEY}:{self.bot_id}"
        offset = await asyncio.to_thread(store.get_state, offset_key)
        backoff = 1.0
        while self.running:
            try:
                updates = await self.client.get_updates(offset, timeout = 30)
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
            backoff = 1.0
            for update in updates:
                try:
                    await self._handle_update(update)
                except sqlite3.OperationalError as exc:
                    # Studio's database is busy: keep the offset, so Telegram sends this update
                    # again instead of the message being lost. Its queue key makes that safe.
                    logger.warning("claw: database busy, reading the update again: %s", exc)
                    await asyncio.sleep(2)
                    break
                except Exception:
                    logger.exception("claw: update handling failed")
                    await self.notify("[claw] A message could not be read. Please send it again.")
                offset = int(update.get("update_id", 0)) + 1
                await asyncio.to_thread(store.set_state, offset_key, offset)

    async def _handle_update(self, update: dict) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        if (
            chat.get("type") != "private"
            or sender.get("id") != self.owner_user
            or chat.get("id") != self.owner_chat
        ):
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
            reply_to = {"text": quoted.get("text") or quoted.get("caption") or ""}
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
            int(message.get("date") or time.time()) * 1000,
            # The conversation it was sent in: a follow-up sent before /new belongs to the old one.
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
        if message.get("media_group_id"):
            # The rest of the album lands first, so one turn sees every photo and the caption.
            asyncio.get_running_loop().call_later(ALBUM_WAIT_S, self._lane_wake.set)
        else:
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
                # Durable: an outage that broke the download must not also lose the notice.
                await self.notify(f"[claw] Could not download a file: {error}", durable = True)
                continue
            saved.append(await asyncio.to_thread(_describe_file, relative, data, mime))
        return saved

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

    def _turn_thread(self, thread_id: Optional[str]) -> str:
        """The conversation a message was sent in, or the current one if Studio deleted it."""
        from storage import studio_db

        if thread_id and studio_db.get_chat_thread(thread_id):
            return thread_id
        return self._ensure_thread()

    def _save_user_message(self, inbound: dict, thread_id: str) -> None:
        from storage import studio_db

        # The Studio message takes the inbound message's id: saving it again (a turn that is
        # answered again after a restart or /retry) finds it instead of adding a second copy.
        if studio_db.get_chat_message(thread_id, inbound["id"]) is not None:
            return
        previous = store.get_state(LAST_INBOUND_KEY)
        prefix = prompt.time_prefix(inbound["sentAt"], self.timezone, previous)
        store.set_state(LAST_INBOUND_KEY, inbound["sentAt"])
        body = inbound["text"].strip()
        notes = [f["note"] for f in inbound["files"] if f.get("note")]
        if inbound.get("replyTo") and inbound["replyTo"].get("text"):
            body = f'(Replying to: "{inbound["replyTo"]["text"]}")\n{body}'.strip()
        model_text = "\n\n".join(part for part in [body, *notes] if part)
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": inbound["id"],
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

    @staticmethod
    def _branch_leaf(thread_id: str) -> Optional[str]:
        from core.scheduled_tasks.scheduler import _shown_branch
        from storage import studio_db

        branch = _shown_branch(studio_db.list_chat_messages(thread_id))
        return branch[-1]["id"] if branch else None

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
        """The model turns name, as the Studio slot serving it reports: ready, loading, model,
        context, vision."""
        from routes.inference import inference_status

        configured = self.config.get("model")
        if configured and _is_connection(configured):
            return {
                "ready": True,
                "loading": False,
                "model": configured,
                "context": None,
                "vision": False,
            }
        try:
            # Its own task: the slot routing this sets stays out of the caller's context.
            status = await asyncio.create_task(
                inference_status(
                    current_subject = self.owner_subject,
                    via_api_key = False,
                    model = self._turn_model(),
                )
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
        loading = bool(data.get("loading")) or bool(data.get("load_in_flight"))
        active = data.get("active_model")
        return {
            "ready": bool(active) and not loading,
            "loading": loading,
            "model": active,
            "variant": data.get("gguf_variant"),
            "context": data.get("context_length"),
            "vision": bool(data.get("is_vision")),
        }

    def _turn_model(self, job_model: Optional[str] = None) -> Optional[str]:
        """A connection, or the configured local model while Studio holds it (primary or alongside,
        as scheduled tasks route); None leaves the answer to what is loaded."""
        if _is_connection(job_model):
            return job_model
        configured = self.config.get("model")
        if not configured or _is_connection(configured):
            return configured or None
        from core.scheduled_tasks.scheduler import _model_is_loaded

        try:
            return configured if _model_is_loaded(configured) else None
        except Exception:
            return None

    async def ensure_model(
        self,
        cancel: threading.Event,
        *,
        notify: bool = True,
        wait_s: float = MODEL_WAIT_S,
    ) -> dict:
        """Wait until a model can answer, bringing back the configured one, or the one Studio
        unloaded for being idle, if nothing is loaded; tells the owner once per outage unless
        `notify` is off. Raises TurnFailed."""
        from core.inference.llama_keepwarm import get_last_unloaded_model

        deadline = time.monotonic() + wait_s
        while True:
            state = await self.model_state()
            if state["ready"]:
                if self._model_notice_sent:
                    self._model_notice_sent = False
                self._keep_launch()
                return state
            if cancel.is_set() or not self.running:
                raise TurnFailed("cancelled")
            configured = self.config.get("model")
            wanted = configured or get_last_unloaded_model()
            if (
                not state["loading"]
                and wanted
                and (self._model_loading_task is None or self._model_loading_task.done())
            ):
                self._model_loading_task = asyncio.create_task(self._reload_model(configured))
            if notify and not self._model_notice_sent:
                self._model_notice_sent = True
                name = configured or state.get("model") or "the model"
                if state["loading"] or wanted:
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

    def _keep_launch(self) -> None:
        from core.inference.llama_keepwarm import launch_to_replay, loaded_identity
        try:
            identity, launch = loaded_identity(), launch_to_replay()
        except Exception:
            logger.debug("claw: could not read the model's launch", exc_info = True)
            return
        if identity and launch:
            self._launch = (identity, launch)

    async def _reload_model(self, model: Optional[str]) -> tuple[bool, str]:
        """Bring a model back as Studio launched it, with its context, KV cache and other load
        settings: from Studio's own record after an idle unload, else from the launch the claw
        last answered with. The configured model, when never seen loaded, is loaded by name;
        with none configured, only Studio's record applies."""
        from core.inference.llama_keepwarm import (
            end_in_process_request,
            get_last_unloaded_model,
            stash_for_reload,
        )
        from routes.inference import (
            _RELOAD_ONLY_MODEL,
            _maybe_auto_switch_model,
            _same_launch_target,
            allow_model_switch_for_request,
        )

        from core.inference.model_identity import split_variant

        repo, variant = split_variant(model)

        def configured(identity) -> bool:
            return bool(identity) and (
                not model or _same_launch_target(identity[0], identity[1], repo, variant or None)
            )

        stashed = get_last_unloaded_model()
        if not configured(stashed):
            if not model:
                return False, ""
            if not self._launch or not configured(self._launch[0]):
                return await self._load_model(model)
            # As scheduled tasks put back a model they swapped out.
            stash_for_reload(*self._launch)
        self.emit("status", f"Loading {model or 'the model'} as it was launched.")
        request = self._internal_request("/v1/chat/completions")
        allow_model_switch_for_request(request.scope)
        restored = False
        try:
            await _maybe_auto_switch_model(_RELOAD_ONLY_MODEL, request, self.owner_subject)
            restored = True
        except Exception as exc:
            return False, str(getattr(exc, "detail", None) or exc)[:400]
        finally:
            # No middleware ends this in-process request; its admission would block previews.
            end_in_process_request(request.scope, answered = restored)
        return True, ""

    async def _load_model(self, model: str) -> tuple[bool, str]:
        from core.inference.model_identity import split_variant

        repo, variant = split_variant(model)
        body: dict = {"model_path": repo}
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
        # Studio picks the context as it does for any load.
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

    async def _lane_loop(self) -> None:
        while self.running:
            # Cleared before looking, so a message that lands during a turn wakes the next pass.
            self._lane_wake.clear()
            queued = await asyncio.to_thread(store.queued_inbound, self.bot_id, self.owner_chat)
            if queued:
                await self._chat_turn(queued)
            else:
                await self._lane_wake.wait()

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
            on_disk = claw_config.load_config(apply_env = False)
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

    async def _chat_turn(self, queued: list[dict]) -> None:
        # One turn answers one conversation: the oldest queued message's, with the messages that
        # follow it there. Messages sent after a /new get the next turn.
        sent_in = queued[0].get("threadId")
        batch = []
        for item in queued:
            if item.get("threadId") != sent_in:
                break
            batch.append(item)
        ids = [item["id"] for item in batch]
        await asyncio.to_thread(store.mark_inbound, ids, "running")
        self._stop_requested = False
        self._turn_active = True
        self._turn_started = time.monotonic()
        self._turn_acked = False
        self._live_sent = False
        self._live_queue = None
        typing = asyncio.create_task(self._typing())
        try:
            thread_id = await asyncio.to_thread(self._turn_thread, sent_in)
            context = self._context("chat")
            # Saved now, not on arrival: a message that lands mid-turn follows that turn's reply.
            for item in batch:
                await asyncio.to_thread(self._save_user_message, item, thread_id)
            state, result = await self._answer(thread_id, context, batch)
            if self._live_queue is not None:
                await self._live_queue  # what went out mid-turn is queued ahead of the rest
            # Under the message it answers, even if Studio's UI added one to the thread meanwhile.
            await asyncio.to_thread(self._save_reply, thread_id, result, str(uuid.uuid4()), ids[-1])
            reply = _reply_text(result, self._live_count)
            if not reply.strip() and not context.files and not self._live_sent:
                reply = "(The model returned an empty reply.)"
            if (result.finish_reason or "") == "length":
                reply += "\n\n[claw] The reply hit the length limit and was cut off."
            typing.cancel()
            # From here the answer is durable: a restart sends it instead of answering again.
            entry = self._outbox_entry(reply, context.files, "reply")
            await asyncio.to_thread(store.record_answer, ids, entry)
            self._outbox_wake.set()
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
                prompt_tokens = usage.get("prompt_tokens"),
            )
            if await asyncio.to_thread(store.get_state, PENDING_KEY):
                # A conversation left with /new while the model could not write its note.
                self._spawn(self._fold_pending(), "claw-consolidate")
        except TurnFailed as failure:
            if failure.code == "cancelled" and not self.running:
                # Shutdown, not /stop (a cancelled turn before 3.11): the next start answers.
                raise asyncio.CancelledError from None
            if failure.code == "cancelled":
                await asyncio.to_thread(store.mark_inbound, ids, "done")
                await self.notify("[claw] Stopped.")
                self.emit("notice", "Turn cancelled.")
            else:
                await asyncio.to_thread(store.mark_inbound, ids, "failed")
                await self.notify(
                    f"[claw] Could not answer ({failure.code}): {failure.message[:300]}. Send /retry to try again.",
                    durable = True,
                )
                self.emit("error", f"Turn failed: {failure.code}: {failure.message}")
        except asyncio.CancelledError:
            if not self.running or _task_cancelling():
                # Shutting down: the next start answers what was not answered yet.
                raise
            logger.exception("claw: chat turn was cancelled from below")
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await self.notify(
                "[claw] The reply was interrupted. Send /retry to try again.", durable = True
            )
        except Exception as exc:
            logger.exception("claw: chat turn crashed")
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await self.notify(
                f"[claw] Internal error: {str(exc)[:200]}. Send /retry to try again.", durable = True
            )
            self.emit("error", f"Turn crashed: {exc}")
        finally:
            typing.cancel()
            self._turn_active = False
            self._turn_cancel = None

    async def _answer(self, thread_id: str, context: ClawContext, batch: list[dict]):
        """Run the turn until it answers, waiting for the model and retrying transient failures.
        Returns (model state, result); raises TurnFailed."""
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
                return state, await self._run_chat(
                    thread_id, context, state, cancel, str(uuid.uuid4()), batch, with_tools
                )
            except TurnFailed as failure:
                if failure.code == "cancelled" or not self.running:
                    raise
                context.files.clear()
                if failure.code == "failed" and with_tools:
                    # A replayed tool call the chat template rejects must not break the chat for good.
                    with_tools = False
                    self.emit("notice", "Turn failed; retrying with text-only history.")
                    continue
                if failure.transient and attempt < len(RETRY_DELAYS_S):
                    delay = RETRY_DELAYS_S[attempt]
                    attempt += 1
                    self.emit("notice", f"Turn failed ({failure.code}); retrying in {delay}s.")
                    until = time.monotonic() + delay
                    while time.monotonic() < until and not self._stop_requested:
                        await asyncio.sleep(min(1.0, until - time.monotonic()))
                    continue
                raise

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
        system = await asyncio.to_thread(
            prompt.system_prompt,
            "chat",
            "full" if self.full_access else "sandbox",
            self.timezone,
            context.workspace,
        )
        history = await asyncio.to_thread(
            lambda: prompt.history_messages(thread_id, with_tools = with_tools)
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
        model = self._turn_model()
        self._live_count = 0
        return await run_turn(
            self.app,
            run_id = turn_id,
            owner_subject = self.owner_subject,
            messages = messages,
            tool_fields = self._tool_fields(CHAT_TOOLS, state.get("vision", False)),
            model = model,
            timezone = self.timezone,
            cancel_event = cancel,
            # No wall-clock limit: the owner is there to /stop, and a stalled stream fails anyway.
            timeout_s = None,
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                # With thread_id it keys Studio's file history, so Rewind restores what tools changed.
                "user_message_id": queued[-1]["id"],
                "max_tool_calls_per_message": self._chat_tool_calls(),
                "session_id": workspace.session_id(),
                # Compacted as Chat does with auto-compaction on: the server's policy, at the limit.
                "context_overflow": "truncate_oldest",
                # The replayed calls came from Studio's own tool loop, not a client contract.
                **({"studio_tool_history": True} if prompt.has_tool_history(history) else {}),
            },
            claw_context = context,
            on_text = self._live_text,
        )

    def _chat_tool_calls(self) -> int:
        """chat.max_tool_calls, 1 to 9999 (Studio's "Max"); 0 would turn the claw's tools off."""
        value = (self.config.get("chat") or {}).get("max_tool_calls")
        try:
            return max(1, min(9999, int(value)))
        except (TypeError, ValueError):
            return DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE

    def _live_text(self, text: str) -> None:
        """A text the model wrote before a tool call goes out now as its own message, as Hermes
        agent sends interim messages, and leaves the final reply. Queued in order through the
        outbox, so a restart cannot lose it."""
        self._live_count += 1
        text = _final_text(text).strip()
        if not text:
            return
        self._live_sent = True
        entry = self._outbox_entry(text, [], "reply")
        previous = self._live_queue

        async def queue() -> None:
            if previous is not None:
                await previous
            await asyncio.to_thread(store.queue_outbox, entry)
            self._outbox_wake.set()

        self._live_queue = asyncio.ensure_future(queue())
        self.emit("reply", text)

    def _save_reply(self, thread_id: str, result, turn_id: str, parent_id: str) -> None:
        from storage import studio_db
        parts, metadata = answer_parts(result, {"turnId": turn_id})
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": str(uuid.uuid4()),
                    "threadId": thread_id,
                    "parentId": parent_id,
                    "role": "assistant",
                    "content": parts,
                    "metadata": metadata,
                    "createdAt": max(result.finished_at, store.now_ms()),
                }
            ],
            return_rows = False,
        )

    async def _fold_pending(self) -> None:
        """Write the handoff note of each conversation left with /new. One that cannot be written
        now (no model ready, a failed request) waits for the next answered turn; after three failed
        tries it is dropped: the conversation itself stays in Studio."""
        state = await self.model_state()
        if not state["ready"]:
            return
        budget = 2 * min(int(state.get("context") or SUMMARY_TOKENS), SUMMARY_TOKENS)
        async with self._memory_lock:  # two passes must not write the same note twice
            for thread_id, failures in list(
                (await asyncio.to_thread(store.get_state, PENDING_KEY, {})).items()
            ):
                # Its last messages are still being answered: the note waits for their reply.
                if await asyncio.to_thread(
                    store.thread_busy, self.bot_id, self.owner_chat, thread_id
                ):
                    continue
                done = await self._write_note(thread_id, budget)
                if not done and failures >= 2:
                    self.emit("notice", "Gave up on a history note after three failed tries.")
                left = None if done or failures >= 2 else failures + 1
                await asyncio.to_thread(self._set_pending, thread_id, left)

    def _set_pending(self, thread_id: str, failures: Optional[int]) -> None:
        pending = store.get_state(PENDING_KEY, {})
        if failures is None:
            pending.pop(thread_id, None)
        else:
            pending[thread_id] = failures
        store.set_state(PENDING_KEY, pending)

    async def _write_note(self, thread_id: str, budget_chars: int) -> bool:
        from core.scheduled_tasks.scheduler import _shown_branch
        from storage import studio_db

        branch = await asyncio.to_thread(
            lambda: _shown_branch(studio_db.list_chat_messages(thread_id))
        )
        text = memory.transcript(branch, self.timezone, budget_chars)
        if not text:
            return True
        try:
            result = await run_turn(
                self.app,
                run_id = str(uuid.uuid4()),
                owner_subject = self.owner_subject,
                messages = memory.build_request(text),
                tool_fields = {"tool_choice": "none", "enabled_tools": []},
                model = self._turn_model(),
                timezone = self.timezone,
                cancel_event = threading.Event(),
                timeout_s = 600,
                extra_fields = {"enable_thinking": False, "temperature": 0.3},
            )
        except TurnFailed as failure:
            self.emit("notice", f"History note failed ({failure.code}); it will be tried again.")
            return False
        entry = memory.note_entry(
            result.content, branch[0].get("createdAt"), branch[-1].get("createdAt"), self.timezone
        )
        await asyncio.to_thread(workspace.append_history, entry)
        self.emit("status", "History note written for the previous conversation.")
        return True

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
        if enabled and not job["enabled"]:
            fields["consecutiveFailures"] = 0
        if job["schedule"] != schedule or (enabled and not job["nextRunAt"]):
            from core.claw.schedule_text import next_run_ms
            fields["schedule"] = schedule
            # The cadence counts from here, as a job's schedule update does, not the old anchor.
            fields["nextRunAt"] = fields["anchorAt"] = next_run_ms(
                schedule, self.timezone, store.now_ms()
            )
        store.update_job(job["id"], **fields)

    async def _jobs_loop(self) -> None:
        limit = max(1, int((self.config.get("jobs") or {}).get("max_parallel") or 2))
        while self.running:
            # Cleared before looking, so a wake during this pass (a run finishing, /run) is kept.
            self._jobs_wake.clear()
            # Due schedules become queued runs; manual runs are queued the same way.
            await asyncio.to_thread(store.claim_due_runs, store.now_ms(), _following_run)
            for run in await asyncio.to_thread(store.queued_runs):
                if run["jobId"] in self._job_tasks or len(self._job_tasks) >= limit:
                    continue
                job = await asyncio.to_thread(store.get_job_by_id, run["jobId"])
                if job is None:
                    continue
                if not job["enabled"] and run["source"] == "schedule":
                    # Paused while it waited for a slot; a manual /run of a paused job still runs.
                    await asyncio.to_thread(store.delete_run, run["id"])
                    continue
                task = asyncio.create_task(self._run_job(job, run), name = f"claw-job-{job['slug']}")
                self._job_tasks[job["id"]] = task
                task.add_done_callback(lambda _t, job_id = job["id"]: self._job_done(job_id))
            next_due = await asyncio.to_thread(store.next_due_at)
            delay = JOB_POLL_S
            if next_due is not None:
                delay = max(1.0, min(JOB_POLL_S, (next_due - store.now_ms()) / 1000))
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
        context, cancel = None, threading.Event()
        outcome, message, status, error_code, error = None, "", "succeeded", None, None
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
                    "modelId": job.get("model") or self.config.get("model") or "claw",
                    "createdAt": started,
                    "updatedAt": started,
                    "projectId": await asyncio.to_thread(
                        store.get_state, workspace.PROJECT_STATE_KEY
                    ),
                    "archived": True,
                },
            )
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
                user = await asyncio.to_thread(jobs.run_user_message, job, started, previous)
            state = await self._wait_model_for_job(job, cancel)
            system = await asyncio.to_thread(
                prompt.system_prompt,
                "heartbeat" if kind == "heartbeat" else "job",
                "full" if self.full_access else "sandbox",
                job["timezone"],
                context.workspace,
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            clock: dict = {}
            result = await self._job_turn(
                job, run["id"], messages, context, cancel, state, thread_id, clock
            )
            if context.job_done is None and self.running:
                # The run as it happened, tool results included: its report rests on what it found.
                done = prompt._assistant_messages(
                    [*result.steps, {"type": "text", "text": _final_text(result.content)}],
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
                    nudged = await self._job_turn(
                        job, run["id"] + "-nudge", nudge, context, cancel, state, thread_id, clock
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
                message = _reply_text(result)
        except TurnFailed as failure:
            if failure.code == "cancelled" and not self.running:
                raise asyncio.CancelledError from None  # shutdown, as below
            status, error_code, error = "failed", failure.code, failure.message
        except asyncio.CancelledError:
            # Shutting down: the run stays 'running' and the next start runs it again.
            raise
        except Exception as exc:
            logger.exception("claw: job %s crashed", job["slug"])
            status, error_code, error = "failed", "internal", str(exc)[:400]
        files = context.files if context is not None else []
        await self._settle_job(job, run, status, outcome, message, error_code, error, files)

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
        clock: dict,
    ):
        """One completion of a run. `clock` holds the run's deadline: set when its first completion
        starts, so a nudge gets what is left of the job's limit, not a limit of its own."""
        # Chat first: a job waits while the owner is being answered, up to five minutes.
        waited = 0.0
        while self._turn_active and waited < 300 and self.running:
            await asyncio.sleep(2)
            waited += 2
        deadline = clock.setdefault(
            "deadline", time.monotonic() + float(job.get("timeoutS") or 900)
        )
        left = deadline - time.monotonic()
        if left < MIN_NUDGE_S:
            raise TurnFailed("timeout", "No time left in this run.")
        model = self._turn_model(job.get("model"))
        return await run_turn(
            self.app,
            run_id = run_id,
            owner_subject = self.owner_subject,
            messages = messages,
            tool_fields = self._tool_fields(JOB_TOOLS, state.get("vision", False), nudge = True),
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
        self, job, run, status, outcome, message, error_code, error, files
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
                    f"[claw] Job {job['slug']} failed ({error_code}): {(error or '')[:300]}",
                    durable = True,
                )
            if failures == 5:
                await asyncio.to_thread(store.update_job, job["id"], enabled = False)
                resume = f"/resume {job['slug']}"
                if job["kind"] == "heartbeat":
                    # Off in claw.json too, so a restart keeps it paused.
                    self.config.setdefault("heartbeat", {})["enabled"] = False
                    await asyncio.to_thread(self._persist_config)
                    resume = "/heartbeat on"
                await self.notify(
                    f"[claw] Job {job['slug']} failed 5 times in a row and was paused. {resume} to try again.",
                    durable = True,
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
                # A finding is news once: one that repeats the last one sent is held back. A job
                # that delivers always (a reminder, a daily summary) sends every run.
                repeat = False
                if job["deliver"] == "on_finding" and not files:
                    last = await asyncio.to_thread(store.last_delivered_message, job["id"])
                    repeat = jobs.is_repeat(message, last)
                if repeat:
                    outcome = f"{outcome}-repeat"
                else:
                    entry = self._outbox_entry(
                        header + message.strip(), files, f"job {job['slug']}"
                    )
        await asyncio.to_thread(
            store.finish_run,
            run["id"],
            status,
            outcome = outcome,
            message = message or None,
            error_code = error_code,
            error = error,
            deliver = entry,
        )
        if entry is not None:
            self._outbox_wake.set()
        delivery = "sent to Telegram" if entry is not None else "not delivered"
        line = f"{time.strftime('%Y-%m-%d %H:%M')} {status} {outcome or error_code} delivered={int(entry is not None)} {(message or error or '').replace(chr(10), ' ')[:200]}"
        await asyncio.to_thread(workspace.log_job_run, job["slug"], line)
        self.emit(
            "job_run",
            f"{job['slug']}: {status}, {outcome or error_code}, {delivery}",
            job = job["slug"],
            phase = "finished",
            status = status,
            outcome = outcome,
            delivered = entry is not None,
            message = message,
            error = error,
        )

    def status_text_sync(self) -> str:
        """Settings, jobs, then the workspace, in Markdown; /status puts the model above them."""
        info = self.status()
        heartbeat = self.config.get("heartbeat") or {}
        beat = (
            f"every {int(heartbeat.get('every_minutes') or 30)} min"
            if heartbeat.get("enabled")
            else "off"
        )
        folder = str(info.get("workspace") or "none")
        if folder.startswith(str(Path.home()) + os.sep):
            folder = "~" + folder[len(str(Path.home())) :]
        tools = "full access, no sandbox" if info["access"] == "full" else "sandboxed"
        return (
            f"**Tools** {tools}\n**Heartbeat** {beat}\n**Time zone** {info.get('timezone')}\n\n"
            f"{jobs.list_text()}\n\n**Workspace** `{folder}`"
        )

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
            head = (
                "Loading" if state.get("loading") else "Ready" if state.get("ready") else "No model"
            )
            facts = [state.get("variant")]
            if state.get("context"):
                facts.append(f"{round(state['context'] / 1000)}k context")
            lines = [" · ".join([f"**{head}**", *(fact for fact in facts if fact)])]
            if state.get("model"):
                lines.append(str(state["model"]))
            if self._turn_active:
                minutes = int((time.monotonic() - self._turn_started) // 60)
                took = f"{minutes} min" if minutes else "under a minute"
                lines.append(f"Working on a reply for {took} (/stop cancels it)")
            settings = await asyncio.to_thread(self.status_text_sync)
            await self.notify("\n".join(lines) + "\n\n" + settings, markdown = True)
        elif command == "/context":
            await self.notify(await self.context_report())
        elif command == "/jobs":
            await self.notify(await asyncio.to_thread(jobs.list_text), markdown = True)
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
            # Failed messages are answered again; undelivered replies go out as they were written.
            thread_id = await asyncio.to_thread(self._ensure_thread)
            count = await asyncio.to_thread(
                store.requeue_failed, self.bot_id, self.owner_chat, thread_id
            )
            waiting = await asyncio.to_thread(store.outbox_count)
            parts = []
            if count:
                parts.append(f"Retrying {count} failed message(s).")
            if waiting:
                parts.append(f"Resending {waiting} undelivered message(s).")
            # The notice goes first, so it never lands after the reply it announces.
            await self.notify(" ".join(parts) or "Nothing to retry.")
            if count:
                self._lane_wake.set()
            if waiting:
                self._outbox_wake.set()
        elif command == "/new":
            old = await asyncio.to_thread(self._ensure_thread)
            await asyncio.to_thread(self._new_thread)
            # Before the reply: a stop right after it still leaves the old conversation's note due.
            await asyncio.to_thread(self._set_pending, old, 0)
            await self.notify("Started a fresh conversation. The old one stays in Studio.")
            self._spawn(self._fold_pending(), "claw-consolidate")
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
            # A load takes minutes: polling (new messages, /stop) must not wait for it.
            self._spawn(self._model_command(arg), "claw-model")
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
        context = self._context("chat")
        system = await asyncio.to_thread(
            prompt.system_prompt,
            "chat",
            "full" if self.full_access else "sandbox",
            self.timezone,
            context.workspace,
        )
        history = await asyncio.to_thread(prompt.history_messages, thread_id)
        messages = [{"role": "system", "content": system}, *history]
        if len(messages) == 1:
            messages.append({"role": "user", "content": "."})
        body = {
            "model": state.get("model") or "",
            "messages": messages,
            "thread_id": thread_id,
            "session_id": workspace.session_id(),
            # As the turn sends it, so a compacted conversation counts as the model sees it.
            "context_overflow": "truncate_oldest",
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


def _prune_outbox_files() -> None:
    """Delete the files queued for sending that no waiting message carries, once a day old."""
    import shutil

    root = claw_config.claw_home() / OUTBOX_DIR
    if not root.is_dir():
        return
    needed = {
        Path(step["file"]).parent.name
        for row in store.pending_outbox()
        for step in row["steps"]
        if "file" in step
    }
    cutoff = time.time() - 24 * 3600
    for folder in root.iterdir():
        try:
            if folder.name not in needed and folder.lstat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors = True)
        except OSError:
            continue


def _detail_text(detail: Any) -> str:
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail") or detail
    return str(detail)[:400]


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


def _refused(exc: Exception) -> bool:
    """Whether a send failed for good: Telegram refused the content itself (a bad request, a file
    too large), or the file to send is gone. A blocked bot (403), a missing chat or an outage is
    about reaching the owner: that waits and goes out once Telegram takes it."""
    from core.claw.channels.telegram import TelegramError

    if not isinstance(exc, TelegramError):
        return True
    description = exc.description.lower()
    return exc.code == 413 or (exc.code == 400 and "chat not found" not in description)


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


def _reply_text(result, sent: int = 0) -> str:
    """Every text of the turn in order, as Chat shows it, past the first `sent` that already went
    out mid-turn: an answer written before a last tool call belongs to the reply too."""
    texts = [part.get("text") for part in result.steps if part.get("type") == "text"][sent:]
    segments = (_final_text(text).strip() for text in [*texts, result.content])
    return "\n\n".join(segment for segment in segments if segment)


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
    for image in images:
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
