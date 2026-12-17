# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Telegram channel: long polling for the paired owner's messages and button presses, and
sending through the outbox. Only the paired owner, in their private chat, is answered. The chat
follows the whole conversation: what the owner writes in the Claw window comes back quoted, and
the replies to it follow."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import store, workspace
from core.claw.channels.base import (
    Channel,
    ChannelRefused,
    ChannelUnreachable,
    Inbound,
    Outgoing,
)

if TYPE_CHECKING:
    from core.claw.approvals import ApprovalRequest
    from core.claw.service import ClawService

logger = get_logger(__name__)

OFFSET_STATE_KEY = "telegram_offset"
# The bot id behind the token, as getMe last answered: replies are queued for it while Telegram
# cannot be reached, and go out once it can.
BOT_STATE_KEY = "telegram_bot"
TYPING_EVERY_S = 4.0
# Telegram sends an album as one update per photo, the caption with the first.
ALBUM_WAIT_S = 2.0
# getMe refused or Telegram unreachable at start: tried again after these, the last repeating.
CONNECT_RETRY_S = (5, 15, 30, 60, 120, 300)
# The line above the owner's message from another channel, quoted in the Telegram chat.
OWNER_LABELS = {"studio": "You, in Unsloth Studio:"}
CONFLICT_TEXT = (
    "Another program is reading this bot's updates (Telegram 409). Stop it and restart the claw."
)


class TelegramChannel(Channel):
    name = "telegram"
    pushes = True

    def __init__(self, claw: "ClawService", token: str) -> None:
        self.claw = claw
        self.token = token
        self.client = None
        known = store.get_state(BOT_STATE_KEY) or {}
        same = isinstance(known, dict) and known.get("token") == _token_key(token)
        self.bot_id: Optional[int] = known.get("id") if same else None
        self.bot_username = known.get("username", "") if same else ""
        self.connected = False
        self.last_error: Optional[str] = None
        self._typing: Optional[asyncio.Task] = None
        # Cleared while a pairing session reads the bot's updates (one getUpdates consumer only).
        self.polling = asyncio.Event()
        self.polling.set()

    # The paired owner, from the live config: settings and pairing may change while running.
    @property
    def owner_user(self) -> Optional[int]:
        value = (self.claw.config.get("telegram") or {}).get("owner_user_id")
        return int(value) if value else None

    @property
    def owner_chat(self) -> Optional[int]:
        value = (self.claw.config.get("telegram") or {}).get("owner_chat_id")
        return int(value) if value else None

    def binding(self) -> Optional[tuple[Optional[int], int]]:
        """(bot id, owner chat) once connected and paired; store rows are scoped to it."""
        if self.bot_id is None or self.owner_chat is None:
            return None
        return (self.bot_id, self.owner_chat)

    def redact(self, text: str) -> str:
        from core.claw.channels.telegram import redact_token
        return redact_token(str(text), self.token)

    async def connect(self) -> None:
        """Check the token with getMe and take over polling from any webhook; raises on failure."""
        from core.claw.channels.telegram import TelegramClient

        if self.client is None:
            api_base = (self.claw.config.get("telegram") or {}).get("api_base")
            self.client = TelegramClient(self.token, api_base or claw_config.DEFAULT_API_BASE)
        me = await self.client.get_me()
        await self.client.delete_webhook()
        self.bot_id = me.get("id")
        self.bot_username = me.get("username") or ""
        await asyncio.to_thread(
            store.set_state,
            BOT_STATE_KEY,
            {"token": _token_key(self.token), "id": self.bot_id, "username": self.bot_username},
        )
        self.connected = True
        self.last_error = None

    async def stop(self) -> None:
        if self._typing is not None:
            self._typing.cancel()
            self._typing = None
        if self.client is not None:
            await self.client.close()
        self.client = None
        self.connected = False

    def bound(self) -> bool:
        """Paired with a known bot: what is meant for Telegram is queued, and sent once it can."""
        return self.binding() is not None

    def address(self) -> dict:
        return {"bot_id": self.bot_id, "chat_id": self.owner_chat}

    def owns(self, row: dict) -> bool:
        return row.get("botId") == self.bot_id and row.get("chatId") == self.owner_chat

    def render(self, out: Outgoing) -> list[dict]:
        from core.claw.telegram_format import (
            CAPTION_LIMIT,
            markdown_to_telegram_html,
            quoted_chunks,
            render_chunks,
            utf16_len,
        )

        if out.kind == "notice":
            return [{"plain": out.text}]
        if out.kind == "owner":
            # A bot cannot post as the owner: their words come back labelled and quoted.
            label = OWNER_LABELS.get(out.channel, "You wrote:")
            steps = [{"html": chunk} for chunk in quoted_chunks(label, out.text)]
        else:
            steps = [{"html": chunk} for chunk in render_chunks(out.text)]
        for item in out.files:
            caption = markdown_to_telegram_html(item.get("caption") or "")
            if utf16_len(caption) > CAPTION_LIMIT:
                # Too long for a caption: it goes out as a message just before the file.
                steps += [{"html": chunk} for chunk in render_chunks(item["caption"])]
                caption = ""
            steps.append({"file": item["path"], "caption": caption})
        return steps

    async def send_step(self, row: dict, step: dict) -> None:
        if self.client is None or not self.connected:
            raise ChannelUnreachable("not connected")
        try:
            if "file" in step:
                await self.client.upload_file(row["chatId"], step["file"], step["caption"])
            elif "plain" in step:
                await self.client.send_plain(row["chatId"], step["plain"])
            else:
                await self.client.send_html_chunk(row["chatId"], step["html"])
        except Exception as exc:
            error = self.redact(str(exc))
            if _refused(exc):
                raise ChannelRefused(error) from None
            self.last_error = self.claw.last_error = error
            raise ChannelUnreachable(error) from None

    async def notice(
        self,
        text: str,
        markdown: bool = False,
        kind: str = "info",
        action: Optional[str] = None,
    ) -> None:
        if self.client is None or self.owner_chat is None or not self.connected:
            return
        try:
            if markdown:
                from core.claw.telegram_format import render_chunks
                for chunk in render_chunks(text):
                    await self.client.send_html_chunk(self.owner_chat, chunk)
            else:
                await self.client.send_plain(self.owner_chat, text)
        except Exception as exc:
            self.last_error = self.claw.last_error = self.redact(str(exc))
            self.claw.emit("error", f"Could not send a notice: {self.last_error}")

    async def typing(self, on: bool) -> None:
        if self._typing is not None:
            self._typing.cancel()
            self._typing = None
        if on:
            self._typing = asyncio.create_task(self._typing_loop())

    async def _typing_loop(self) -> None:
        while True:
            if self.client is not None and self.owner_chat is not None:
                await self.client.send_chat_action(self.owner_chat, "typing")
            await asyncio.sleep(TYPING_EVERY_S)

    async def queued_while_busy(self, minutes: int, approval_pending: bool) -> None:
        text = (
            f"[claw] Got it. I'm still on your previous request ({minutes} min so far) and will "
            "read this right after. /stop cancels the current one."
        )
        if approval_pending:
            text += " A tool call is waiting for your approval above."
        await self.notice(text)

    async def ask_approval(self, request: "ApprovalRequest") -> None:
        from core.claw.approvals import telegram_prompt

        if self.client is None or self.owner_chat is None:
            return
        deny = ("Deny", f"ap:{request.key}:d")
        # A call that would reach files outside the sandbox is approved in Studio only.
        row = [deny] if request.host_access else [("Allow", f"ap:{request.key}:a"), deny]
        request.prompts[self.name] = await self.client.send_with_buttons(
            self.owner_chat, telegram_prompt(request), [row]
        )

    async def approval_settled(self, request: "ApprovalRequest") -> None:
        from core.claw.approvals import telegram_outcome

        message_id = request.prompts.get(self.name)
        if self.client is None or self.owner_chat is None or message_id is None:
            return
        await self.client.edit_message_text(self.owner_chat, message_id, telegram_outcome(request))

    def status(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "bot_username": self.bot_username,
            "last_error": self.last_error,
        }

    async def poll_loop(self) -> None:
        """Connect (retrying with backoff while Telegram refuses or cannot be reached), then read
        updates until the claw stops."""
        attempt = 0
        while self.claw.running and not self.connected:
            try:
                await self.connect()
            except Exception as exc:
                self.last_error = self.redact(str(exc))
                self.claw.emit("error", f"Telegram did not accept the bot token: {self.last_error}")
                delay = CONNECT_RETRY_S[min(attempt, len(CONNECT_RETRY_S) - 1)]
                attempt += 1
                await asyncio.sleep(delay)
                continue
            self.claw.emit("status", f"Telegram connected as @{self.bot_username}.")
            # Replies queued while Telegram was away go out now.
            self.claw.delivery.wake(self.name)
            self.claw.lane.wake.set()
        # Per bot: update ids of one bot mean nothing to another, and a stale higher offset would
        # make Telegram return nothing.
        offset_key = f"{OFFSET_STATE_KEY}:{self.bot_id}"
        offset = await asyncio.to_thread(store.get_state, offset_key)
        backoff = 1.0
        while self.claw.running:
            await self.polling.wait()
            try:
                updates = await self.client.get_updates(
                    offset, timeout = 30, allowed_updates = ("message", "callback_query")
                )
            except Exception as exc:
                error = self.redact(str(exc))
                self.last_error = self.claw.last_error = error
                if "409" in error or "Conflict" in error:
                    self.last_error = CONFLICT_TEXT
                    self.claw.emit("error", CONFLICT_TEXT)
                    await asyncio.sleep(30)
                else:
                    self.claw.emit("error", f"Telegram polling failed: {error}")
                    await asyncio.sleep(backoff)
                    backoff = min(60.0, backoff * 2)
                continue
            backoff = 1.0
            if self.last_error:
                self.last_error = None
            for update in updates:
                try:
                    await self.handle_update(update)
                except sqlite3.OperationalError as exc:
                    # Studio's database is busy: keep the offset, so Telegram sends this update
                    # again instead of the message being lost. Its queue key makes that safe.
                    logger.warning("claw: database busy, reading the update again: %s", exc)
                    await asyncio.sleep(2)
                    break
                except Exception:
                    logger.exception("claw: update handling failed")
                    await self.notice("[claw] A message could not be read. Please send it again.")
                offset = int(update.get("update_id", 0)) + 1
                await asyncio.to_thread(store.set_state, offset_key, offset)

    def _from_owner(self, sender: dict, chat: dict) -> bool:
        return (
            chat.get("type") == "private"
            and sender.get("id") == self.owner_user
            and chat.get("id") == self.owner_chat
        )

    async def handle_update(self, update: dict) -> None:
        if isinstance(update.get("callback_query"), dict):
            await self.handle_press(update["callback_query"])
            return
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        if not self._from_owner(sender, chat):
            self.claw.emit(
                "ignored",
                f"Ignored a message from {sender.get('id')} in a {chat.get('type')} chat.",
            )
            return
        text = message.get("text") or message.get("caption") or ""
        if text.startswith("/") and not message.get("document") and not message.get("photo"):
            await self.claw.run_command(self.name, text.strip())
            return
        files = await self._download(message)
        if not text.strip() and not files:
            if message.get("voice") or message.get("audio") or message.get("video_note"):
                await self.notice("[claw] Voice messages are not supported yet. Please type it.")
            elif message.get("sticker"):
                await self.notice("[claw] Stickers are not supported.")
            return
        reply_to = None
        quoted = message.get("reply_to_message")
        if isinstance(quoted, dict):
            reply_to = {"text": quoted.get("text") or quoted.get("caption") or ""}
        await self.claw.receive(
            Inbound(
                channel = self.name,
                # Telegram redelivers an unacknowledged update with the same update_id (per bot).
                key = f"tg:{self.bot_id}:{update.get('update_id')}",
                text = text,
                files = files,
                reply_to = reply_to,
                sent_at = int(message.get("date") or time.time()) * 1000,
                address = {
                    "bot_id": self.bot_id,
                    "chat_id": chat.get("id"),
                    "message_id": message.get("message_id"),
                },
                settle_s = ALBUM_WAIT_S if message.get("media_group_id") else 0.0,
            )
        )

    async def handle_press(self, query: dict) -> None:
        """An inline button press: only the owner's, under a message in the owner's chat."""
        message = query.get("message") or {}
        sender = query.get("from") or {}
        chat = message.get("chat") or {}
        if not self._from_owner(sender, chat):
            self.claw.emit("ignored", f"Ignored a button press from {sender.get('id')}.")
            if self.client is not None and query.get("id"):
                await self.client.answer_callback_query(str(query["id"]))
            return
        answer, expired = await self.claw.answer_press(str(query.get("data") or ""))
        if self.client is None:
            return
        if query.get("id"):
            await self.client.answer_callback_query(str(query["id"]), answer)
        if expired and message.get("message_id") and self.owner_chat is not None:
            # A prompt from before a restart: its call is gone.
            await self.client.edit_message_text(
                self.owner_chat, int(message["message_id"]), "Expired: this request is gone."
            )

    async def _download(self, message: dict) -> list[dict]:
        from core.claw.files import describe_file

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
                error = self.redact(str(exc))
                # Durable: an outage that broke the download must not also lose the notice.
                await self.claw.delivery.notify(
                    f"[claw] Could not download a file: {error}",
                    origins = (self.name,),
                    durable = True,
                )
                continue
            saved.append(await asyncio.to_thread(describe_file, relative, data, mime))
        return saved


def _token_key(token: str) -> str:
    import hashlib
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _refused(exc: Exception) -> bool:
    """Whether a send failed for good: Telegram refused the content itself (a bad request, a file
    too large), or the file to send is gone. A blocked bot (403), a missing chat or an outage is
    about reaching the owner: that waits and goes out once Telegram takes it."""
    from core.claw.channels.telegram import TelegramError

    if not isinstance(exc, TelegramError):
        return True
    description = exc.description.lower()
    return exc.code == 413 or (exc.code == 400 and "chat not found" not in description)
