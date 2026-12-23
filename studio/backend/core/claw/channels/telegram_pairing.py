# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import secrets
import time
from typing import Any, Optional

PAIR_TTL_S = 600
# Per sender, so a stranger's guesses cannot void the owner's code. All senders together get 100
# guesses at a 6-digit code: a 1 in 10,000 chance.
PAIR_MAX_WRONG = 5
PAIR_MAX_WRONG_ALL = 100
PAIRED_GREETING = "Paired. Talk to me here."
PAIR_LOCKED = "Too many wrong codes from this account. Start pairing again to get a new code."


def new_pairing_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def pairing_attempt(update: dict, code: str, bot_username: str) -> Optional[bool]:
    message = update.get("message") if isinstance(update, dict) else None
    if not isinstance(message, dict):
        return None
    chat = message.get("chat") or {}
    sender = message.get("from") or {}
    if (
        chat.get("type") != "private"
        or sender.get("is_bot")
        or not isinstance(sender.get("id"), int)
    ):
        return None
    parts = str(message.get("text") or "").split()
    if len(parts) != 2:
        return None
    command, _, mention = parts[0].partition("@")
    if command.lower() not in ("/pair", "/start"):
        return None
    if mention and mention.lower() != bot_username.lower():
        return None
    return secrets.compare_digest(parts[1].encode(), code.encode())


class PairingSession:
    def __init__(self, token: str, api_base: str, bot_username: str) -> None:
        self.token = token
        self.api_base = api_base
        self.bot_username = bot_username
        self.code = new_pairing_code()
        self.expires_at = int((time.time() + PAIR_TTL_S) * 1000)
        self.state = "waiting"
        self.error: Optional[str] = None
        self.owner_user_id: Optional[int] = None
        self.owner_chat_id: Optional[int] = None
        self.task: Optional[asyncio.Task] = None

    def view(self) -> dict[str, Any]:
        view: dict[str, Any] = {
            "state": self.state,
            "expires_at": self.expires_at,
            "bot_username": self.bot_username,
        }
        if self.state in ("waiting", "saving"):
            view["code"] = self.code
            view["deep_link"] = f"https://t.me/{self.bot_username}?start={self.code}"
        if self.owner_user_id is not None:
            view["owner_user_id"] = self.owner_user_id
        if self.error:
            view["error"] = self.error
        return view

    async def run(self, on_done) -> None:
        from core.claw.channels.telegram import TelegramClient, redact_token

        client = TelegramClient(self.token, self.api_base)
        offset: Optional[int] = None
        wrong: dict[int, int] = {}
        try:
            try:
                # Telegram refuses getUpdates (409) while a webhook is set, as `unsloth claw pair` knows.
                await client.delete_webhook()
            except Exception:
                pass
            while self.state == "waiting":
                left = self.expires_at / 1000 - time.time()
                if left <= 0:
                    self.state = "expired"
                    break
                try:
                    updates = await client.get_updates(offset, timeout = int(max(1, min(25, left))))
                except Exception as exc:
                    text = redact_token(str(exc), self.token)
                    if "409" in text or "Conflict" in text:
                        self.state, self.error = (
                            "failed",
                            "Another program is reading this bot's updates (Telegram 409). Stop "
                            "it, then pair again.",
                        )
                        break
                    if "401" in text or "Unauthorized" in text:
                        self.state, self.error = "failed", "Telegram rejected the bot token."
                        break
                    await asyncio.sleep(2)
                    continue
                for update in updates or []:
                    update_id = update.get("update_id") if isinstance(update, dict) else None
                    if isinstance(update_id, int):
                        offset = update_id + 1
                    verdict = pairing_attempt(update, self.code, self.bot_username)
                    if verdict is None:
                        continue
                    sender = update["message"]["from"]["id"]
                    if wrong.get(sender, 0) >= PAIR_MAX_WRONG:
                        continue
                    if verdict:
                        message = update["message"]
                        self.owner_user_id = int(message["from"]["id"])
                        self.owner_chat_id = int(message["chat"]["id"])
                        self.state = "saving"
                        break
                    wrong[sender] = wrong.get(sender, 0) + 1
                    if sum(wrong.values()) >= PAIR_MAX_WRONG_ALL:
                        self.state, self.error = (
                            "failed",
                            f"{PAIR_MAX_WRONG_ALL} wrong pairing codes: this code is void.",
                        )
                        break
                    if wrong[sender] == PAIR_MAX_WRONG:
                        try:
                            await client.send_plain(update["message"]["chat"]["id"], PAIR_LOCKED)
                        except Exception:
                            pass
            if offset is not None:
                try:
                    await client.get_updates(offset, timeout = 0)
                except Exception:
                    pass
            if self.state == "saving":
                try:
                    await client.send_plain(self.owner_chat_id, PAIRED_GREETING)
                except Exception:
                    pass
        finally:
            await client.close()
            await on_done(self)


_session: Optional[PairingSession] = None


def current() -> Optional[PairingSession]:
    return _session


def set_current(session: Optional[PairingSession]) -> None:
    global _session
    _session = session


def session_view() -> Optional[dict]:
    if _session is None:
        return None
    view = _session.view()
    if view["state"] == "waiting" and view["expires_at"] < time.time() * 1000:
        view["state"] = "expired"
    return view
