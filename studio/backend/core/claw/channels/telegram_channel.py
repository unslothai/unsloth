# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sqlite3
import time
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import config as claw_config
from core.claw import store, workspace
from core.claw.commands import is_command
from core.claw.voice import VoiceUnavailable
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
BOT_STATE_KEY = "telegram_bot"
TYPING_EVERY_S = 4.0
ALBUM_WAIT_S = 2.0
CONNECT_RETRY_S = (5, 15, 30, 60, 120, 300)
LEGACY_FORWARD_KEYS = (
    "forward_from",
    "forward_from_chat",
    "forward_from_message_id",
    "forward_sender_name",
    "forward_signature",
    "forward_date",
)
OWNER_LABELS = {"studio": "You, in Unsloth:"}
CONFLICT_TEXT = (
    "Another program is reading this bot's updates (Telegram 409). Stop it and restart the Agent."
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
        # A token starts with its bot's id: known before the first connection, so nothing is lost until then.
        prefix = token.partition(":")[0]
        of_token = int(prefix) if prefix.isdecimal() else None
        self.bot_id: Optional[int] = known.get("id") if same else of_token
        self.bot_username = known.get("username", "") if same else ""
        self.connected = False
        self.last_error: Optional[str] = None
        self._typing: Optional[asyncio.Task] = None
        self.polling = asyncio.Event()
        self.polling.set()

    @property
    def owner_user(self) -> Optional[int]:
        value = (self.claw.config.get("telegram") or {}).get("owner_user_id")
        return int(value) if value else None

    @property
    def owner_chat(self) -> Optional[int]:
        value = (self.claw.config.get("telegram") or {}).get("owner_chat_id")
        return int(value) if value else None

    def binding(self) -> Optional[tuple[Optional[int], int]]:
        if self.bot_id is None or self.owner_chat is None:
            return None
        return (self.bot_id, self.owner_chat)

    def redact(self, text: str) -> str:
        from core.claw.channels.telegram import redact_token
        return redact_token(str(text), self.token)

    async def connect(self) -> None:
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
            label = OWNER_LABELS.get(out.channel, "You wrote:")
            steps = [{"html": chunk} for chunk in quoted_chunks(label, out.text)]
        else:
            steps = [{"html": chunk} for chunk in render_chunks(out.text)]
        for item in out.files:
            caption = markdown_to_telegram_html(item.get("caption") or "")
            if utf16_len(caption) > CAPTION_LIMIT:
                steps += [{"html": chunk} for chunk in render_chunks(item["caption"])]
                caption = ""
            steps.append({"file": item["path"], "caption": caption})
        return steps

    async def send_step(self, row: dict, step: dict) -> None:
        if self.client is None or not self.connected:
            raise ChannelUnreachable("not connected")
        try:
            if "approval" in step:
                request = self.claw.broker.requests.get(step["approval"])
                if request is not None and request.outcome is None:
                    await self.ask_approval(request)
            elif "file" in step:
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
            f"[Agent] Got it. I'm still on your previous request ({minutes} min so far) and will "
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
        row = [deny] if request.host_access else [("Allow", f"ap:{request.key}:a"), deny]
        pairing = self.binding()
        sent = await self.client.send_with_buttons(self.owner_chat, telegram_prompt(request), [row])
        request.prompts[self.name] = (pairing, sent)
        request.asked.append(self.name)
        if request.outcome is not None:
            await self.approval_settled(request)

    async def approval_settled(self, request: "ApprovalRequest") -> None:
        from core.claw.approvals import telegram_outcome

        pairing, message_id = request.prompts.get(self.name) or (None, None)
        # A bot or an account paired since then has no part in this question.
        if self.client is None or pairing is None or pairing != self.binding():
            return
        await self.client.edit_message_text(self.owner_chat, message_id, telegram_outcome(request))

    def status(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "bot_username": self.bot_username,
            "last_error": self.last_error,
        }

    async def poll_loop(self) -> None:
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
            self.claw.delivery.wake(self.name)
            self.claw.lane.wake.set()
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
                # A revoked token: the settings must not go on saying it is connected.
                self.connected = getattr(exc, "code", None) != 401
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
            self.connected = True
            if self.last_error:
                self.last_error = None
            for update in updates:
                try:
                    await self.handle_update(update)
                except sqlite3.OperationalError as exc:
                    # Database busy: keep the offset so Telegram resends the update (its queue key dedupes).
                    logger.warning("claw: database busy, reading the update again: %s", exc)
                    await asyncio.sleep(2)
                    break
                except Exception:
                    logger.exception("claw: update handling failed")
                    await self.notice("[Agent] A message could not be read. Please send it again.")
                offset = int(update.get("update_id", 0)) + 1
                await asyncio.to_thread(store.set_state, offset_key, offset)

    def _from_owner(self, sender: dict, chat: dict) -> bool:
        return (
            chat.get("type") == "private"
            and sender.get("id") == self.owner_user
            and chat.get("id") == self.owner_chat
        )

    async def handle_update(self, update: dict) -> None:
        from core.claw.files import forwarded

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
        sender_name = _forwarded_from(message)
        command = is_command(text) and sender_name is None
        if command and not message.get("document") and not message.get("photo"):
            await self.claw.run_command(self.name, text.strip())
            return
        files = await self._download(message)
        if files and (message.get("voice") or message.get("video_note")):
            try:
                text = await self._written_out(files[-1])
            except VoiceUnavailable as exc:
                await self.claw.delivery.notify(
                    f"[Agent] {exc}", origins = (self.name,), durable = True
                )
                return
        if not text.strip() and not files:
            if message.get("sticker"):
                await self.notice("[Agent] Stickers are not supported.")
            return
        if sender_name is not None:
            text = forwarded(sender_name, text)
        reply_to = None
        quoted = message.get("reply_to_message")
        if isinstance(quoted, dict):
            quote = quoted.get("text") or quoted.get("caption") or ""
            quoted_name = _forwarded_from(quoted)
            if quote and quoted_name is not None:
                quote = forwarded(quoted_name, quote)
            reply_to = {"text": quote}
        await self.claw.receive(
            Inbound(
                channel = self.name,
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
            await self.client.edit_message_text(
                self.owner_chat, int(message["message_id"]), "Expired: this request is gone."
            )

    async def _written_out(self, saved: dict) -> str:
        from core.claw import voice
        from core.claw.channels.telegram import DOWNLOAD_LIMIT

        await self.client.send_chat_action(self.owner_chat, "typing")
        data = await asyncio.to_thread(workspace.read_file, saved["path"], DOWNLOAD_LIMIT)
        text = await voice.transcribe(self.claw, data or b"")
        saved["note"] = voice.NOTE
        return text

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
        for key in ("video", "animation", "audio", "voice", "video_note"):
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
                relative = await asyncio.to_thread(
                    workspace.write_new_file, f"inbox/{day}/{name}", data
                )
            except Exception as exc:
                error = self.redact(str(exc))
                await self.claw.delivery.notify(
                    f"[Agent] Could not download a file: {error}",
                    origins = (self.name,),
                    durable = True,
                )
                continue
            saved.append(await asyncio.to_thread(describe_file, relative, data, mime))
        return saved


def _forwarded_from(message: dict) -> Optional[str]:
    origin = message.get("forward_origin")
    if not origin and not any(message.get(key) for key in LEGACY_FORWARD_KEYS):
        return None
    origin = origin if isinstance(origin, dict) else {}
    name = origin.get("sender_user_name") or message.get("forward_sender_name")
    if name:
        return str(name)
    for who in (
        origin.get("sender_user"),
        origin.get("sender_chat"),
        origin.get("chat"),
        message.get("forward_from"),
        message.get("forward_from_chat"),
    ):
        if isinstance(who, dict):
            names = (who.get("title"), who.get("first_name"), who.get("last_name"))
            return " ".join(str(part) for part in names if part) or str(who.get("username") or "")
    return ""


def _token_key(token: str) -> str:
    import hashlib
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _refused(exc: Exception) -> bool:
    from core.claw.channels.telegram import TelegramError

    if not isinstance(exc, TelegramError):
        return True
    description = exc.description.lower()
    return exc.code == 413 or (exc.code == 400 and "chat not found" not in description)
