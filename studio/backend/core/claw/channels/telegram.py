# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Async Telegram Bot API client: long polling, formatted replies, file upload and download.

The bot token is part of every request URL, so nothing here lets it reach an exception message or
a log line: errors are built from redacted text, and httpx's own request log is filtered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import os
import re
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import quote

import httpx

from core.claw.config import DEFAULT_API_BASE, redact
from core.claw.telegram_format import CAPTION_LIMIT, plain_from_html, split_plain
from loggers import get_logger

logger = get_logger(__name__)

UPLOAD_LIMIT = 50 * 1024 * 1024
DOWNLOAD_LIMIT = 20 * 1024 * 1024
PHOTO_LIMIT = 10 * 1024 * 1024
PHOTO_SIDE_SUM = 10000
PHOTO_MAX_RATIO = 20

_PHOTO_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
# sendVideo is for MPEG-4; Telegram takes other containers as documents.
_VIDEO_EXTS = {".mp4"}
_FIELD = {
    "sendPhoto": "photo",
    "sendDocument": "document",
    "sendAnimation": "animation",
    "sendVideo": "video",
}

_BACKOFF = (1.0, 2.0, 4.0)
_RATE_LIMIT_RETRIES = 3
_MAX_RETRY_AFTER = 60.0
_UPLOAD_TIMEOUT = 120.0
_MAX_FILENAME = 120
_MAX_FILENAME_BYTES = 200

# Any "/bot<token>" path segment; the token format is not assumed.
_BOT_PATH = re.compile(r"(/(?:file/)?bot)[^/\s\"'<>]+")
# A bare token as BotFather issues it.
_BARE_TOKEN = re.compile(r"\b\d{5,}:[A-Za-z0-9_-]{30,}\b")
_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*]')


def redact_token(text: str, token: Optional[str] = None) -> str:
    text = redact(str(text), token)
    text = _BOT_PATH.sub(r"\1<token>", text)
    return _BARE_TOKEN.sub("<token>", text)


class _RedactBotUrls(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        if "/bot" in message or _BARE_TOKEN.search(message):
            record.msg = redact_token(message)
            record.args = None
        return True


def _install_log_filter() -> None:
    # httpx logs every request URL at INFO, and with it the token.
    for name in ("httpx", "httpcore"):
        target = logging.getLogger(name)
        if not any(isinstance(f, _RedactBotUrls) for f in target.filters):
            target.addFilter(_RedactBotUrls())


_install_log_filter()


class TelegramError(Exception):
    """A Bot API call that failed; code 0 means the request never got an HTTP answer."""

    def __init__(
        self,
        method: str,
        code: int,
        description: str,
        retry_after: Optional[float] = None,
    ):
        self.method = method
        self.code = int(code)
        self.description = redact_token(description)
        self.retry_after = retry_after
        super().__init__(self.method, self.code, self.description, retry_after)

    def __str__(self) -> str:
        return f"Telegram {self.method} failed ({self.code}): {self.description}"

    @property
    def is_parse_error(self) -> bool:
        return self.code == 400 and "can't parse entities" in self.description.lower()


def safe_filename(name: Optional[str], fallback: Optional[str] = None) -> str:
    """A plain file name: basename only, no control characters, at most 120 characters, extension
    kept; falls back to fallback, then to "file"."""
    for candidate in (name, fallback, "file"):
        clean = _clean_filename(candidate)
        if clean:
            return clean
    return "file"


def _clean_filename(raw: Optional[str]) -> str:
    if not raw:
        return ""
    base = str(raw).replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C")
    base = _UNSAFE_NAME_CHARS.sub("_", base).strip().strip(".").strip()
    if not base:
        return ""
    stem, ext = os.path.splitext(base)
    if not re.fullmatch(r"\.[A-Za-z0-9_-]{1,16}", ext or ""):
        stem, ext = base, ""
    stem = stem[: _MAX_FILENAME - len(ext)].rstrip()
    while stem and len((stem + ext).encode("utf-8")) > _MAX_FILENAME_BYTES:
        stem = stem[:-1]
    stem = stem.rstrip(" .")
    return f"{stem}{ext}" if stem else ""


def _form_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _photo_fits(path: Path) -> bool:
    try:
        from PIL import Image
        with Image.open(path) as image:
            width, height = image.size
    except Exception:
        return False
    if width <= 0 or height <= 0 or width + height > PHOTO_SIDE_SUM:
        return False
    return max(width, height) / min(width, height) <= PHOTO_MAX_RATIO


class TelegramClient:
    def __init__(
        self,
        token: str,
        api_base: str = DEFAULT_API_BASE,
        *,
        request_timeout: float = 30.0,
    ):
        self._token = token
        self._base = (api_base or DEFAULT_API_BASE).rstrip("/")
        self._timeout = request_timeout
        self._http = httpx.AsyncClient(timeout = request_timeout)
        # Tests replace this to skip real waiting.
        self._sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep

    def _redact(self, text: str) -> str:
        return redact_token(text, self._token)

    async def close(self) -> None:
        await self._http.aclose()

    async def call(
        self,
        method: str,
        params: Optional[dict] = None,
        files: Optional[dict] = None,
        *,
        timeout: Optional[float] = None,
    ) -> Any:
        """POST a Bot API method and return its result; raises TelegramError.

        files maps a field to (filename, bytes or path, mime type) and switches to multipart. A 429
        is retried after its retry_after (3 times, at most 60 s each); a 5xx or network error after
        1, 2 and 4 s.
        """
        url = f"{self._base}/bot{self._token}/{method}"
        payload = {k: v for k, v in (params or {}).items() if v is not None}
        uploads: Optional[dict] = None
        if files:
            uploads = {}
            for field, (filename, content, mime) in files.items():
                if not isinstance(content, (bytes, bytearray)):
                    content = await asyncio.to_thread(Path(content).read_bytes)
                uploads[field] = (filename, bytes(content), mime or "application/octet-stream")
        if timeout is None and uploads:
            timeout = max(self._timeout, _UPLOAD_TIMEOUT)
        request_timeout = httpx.Timeout(timeout if timeout is not None else self._timeout)

        rate_limited = 0
        failures = 0
        while True:
            try:
                if uploads:
                    form = {k: _form_value(v) for k, v in payload.items()}
                    response = await self._http.post(
                        url, data = form, files = uploads, timeout = request_timeout
                    )
                else:
                    response = await self._http.post(url, json = payload, timeout = request_timeout)
            except httpx.TransportError as exc:
                detail = self._redact(str(exc) or type(exc).__name__)
                if failures < len(_BACKOFF):
                    logger.warning(
                        "claw.telegram.network_retry method=%s attempt=%d: %s",
                        method,
                        failures + 1,
                        detail,
                    )
                    await self._sleep(_BACKOFF[failures])
                    failures += 1
                    continue
                raise TelegramError(method, 0, f"network error: {detail}") from None

            status = response.status_code
            try:
                body = response.json()
            except ValueError:
                body = None
            if not isinstance(body, dict):
                body = None
            description = self._redact(str((body or {}).get("description") or f"HTTP {status}"))
            parameters = (body or {}).get("parameters") or {}
            retry_after = parameters.get("retry_after") if isinstance(parameters, dict) else None

            if status == 429 or (body is not None and body.get("error_code") == 429):
                if isinstance(retry_after, (int, float)) and rate_limited < _RATE_LIMIT_RETRIES:
                    wait = min(max(float(retry_after), 0.0), _MAX_RETRY_AFTER)
                    logger.warning(
                        "claw.telegram.rate_limited method=%s retry_after=%s", method, retry_after
                    )
                    await self._sleep(wait)
                    rate_limited += 1
                    continue
                raise TelegramError(method, 429, description, retry_after)
            if status >= 500:
                if failures < len(_BACKOFF):
                    logger.warning("claw.telegram.server_retry method=%s status=%d", method, status)
                    await self._sleep(_BACKOFF[failures])
                    failures += 1
                    continue
                raise TelegramError(method, status, description)
            if body is None:
                raise TelegramError(method, status, f"unexpected response (HTTP {status})")
            if not body.get("ok"):
                raise TelegramError(
                    method, int(body.get("error_code") or status), description, retry_after
                )
            return body.get("result")

    async def get_me(self) -> dict:
        return await self.call("getMe")

    async def delete_webhook(self) -> None:
        await self.call("deleteWebhook", {"drop_pending_updates": False})

    async def get_updates(
        self,
        offset: Optional[int],
        timeout: int = 50,
        allowed_updates: tuple[str, ...] = ("message",),
    ) -> list[dict]:
        params: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": list(allowed_updates),
        }
        if offset is not None:
            params["offset"] = offset
        result = await self.call("getUpdates", params, timeout = timeout + 15)
        return result if isinstance(result, list) else []

    async def send_html_chunk(self, chat_id: int, chunk: str) -> int:
        """Send one chunk from render_chunks; if Telegram cannot parse its HTML, as plain text."""
        params: dict[str, Any] = {
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "HTML",
            "link_preview_options": {"is_disabled": True},
        }
        try:
            result = await self.call("sendMessage", params)
        except TelegramError as exc:
            if not exc.is_parse_error:
                raise
            logger.warning("claw.telegram.html_rejected: %s", exc.description)
            sent = await self.send_plain(chat_id, plain_from_html(chunk))
            return sent[-1]
        return int(result["message_id"])

    async def send_with_buttons(
        self, chat_id: int, html: str, buttons: list[list[tuple[str, str]]]
    ) -> int:
        """One HTML message with an inline keyboard: rows of (label, callback data); returns its
        message id. Text Telegram cannot parse as HTML goes out plain, with the same buttons."""
        markup = {
            "inline_keyboard": [
                [{"text": label, "callback_data": data} for label, data in row] for row in buttons
            ]
        }
        params: dict[str, Any] = {
            "chat_id": chat_id,
            "text": html,
            "parse_mode": "HTML",
            "link_preview_options": {"is_disabled": True},
            "reply_markup": markup,
        }
        try:
            result = await self.call("sendMessage", params)
        except TelegramError as exc:
            if not exc.is_parse_error:
                raise
            params.pop("parse_mode")
            params["text"] = plain_from_html(html)
            result = await self.call("sendMessage", params)
        return int(result["message_id"])

    async def edit_message_text(self, chat_id: int, message_id: int, html: str) -> None:
        """Replace a message's text and remove its inline keyboard. Best effort: an edit Telegram
        refuses (the message is gone, or already says this) is logged, not raised."""
        try:
            await self.call(
                "editMessageText",
                {
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": html,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                    "reply_markup": {"inline_keyboard": []},
                },
            )
        except TelegramError as exc:
            logger.info("claw.telegram.edit_failed: %s", exc.description)

    async def answer_callback_query(
        self,
        callback_id: str,
        text: str = "",
    ) -> None:
        """Acknowledge a button press, which stops the button's spinner; text shows as a short
        notice (Telegram takes up to 200 characters). Best effort."""
        try:
            await self.call(
                "answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:200]}
            )
        except TelegramError as exc:
            logger.info("claw.telegram.callback_answer_failed: %s", exc.description)

    async def send_plain(self, chat_id: int, text: str) -> list[int]:
        sent: list[int] = []
        for part in split_plain(text or ""):
            result = await self.call(
                "sendMessage",
                {"chat_id": chat_id, "text": part, "link_preview_options": {"is_disabled": True}},
            )
            sent.append(int(result["message_id"]))
        return sent

    async def send_chat_action(
        self,
        chat_id: int,
        action: str = "typing",
    ) -> None:
        try:
            await self.call("sendChatAction", {"chat_id": chat_id, "action": action})
        except Exception as exc:
            logger.debug("claw.telegram.chat_action_failed: %s", self._redact(str(exc)))

    async def upload_file(
        self,
        chat_id: int,
        path: str | Path,
        caption: str = "",
    ) -> int:
        """Upload a file as a photo, animation, video or document by its type and size, with an
        HTML caption that fits Telegram's caption limit; returns the message id."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        size = path.stat().st_size
        if size > UPLOAD_LIMIT:
            raise TelegramError("sendDocument", 413, "file too large for Telegram (50 MB limit)")
        method = await asyncio.to_thread(self._method_for, path, size)
        data = await asyncio.to_thread(path.read_bytes)
        try:
            return await self._upload(method, chat_id, path.name, data, caption)
        except TelegramError as exc:
            # A photo, animation or video Telegram will not take as one still goes out as a file.
            if method == "sendDocument" or exc.code != 400:
                raise
            logger.warning(
                "claw.telegram.%s_rejected, sending as a document: %s", method, exc.description
            )
            return await self._upload("sendDocument", chat_id, path.name, data, caption)

    @staticmethod
    def _method_for(path: Path, size: int) -> str:
        ext = path.suffix.lower()
        if ext in _PHOTO_EXTS and size <= PHOTO_LIMIT and _photo_fits(path):
            return "sendPhoto"
        if ext == ".gif":
            return "sendAnimation"
        if ext in _VIDEO_EXTS:
            return "sendVideo"
        return "sendDocument"

    async def _upload(
        self, method: str, chat_id: int, filename: str, data: bytes, caption: str
    ) -> int:
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        params: dict[str, Any] = {"chat_id": chat_id}
        if method == "sendVideo":
            params["supports_streaming"] = True
        if caption:
            params.update({"caption": caption, "parse_mode": "HTML"})
        files = {_FIELD[method]: (filename, data, mime)}
        try:
            result = await self.call(method, params, files)
        except TelegramError as exc:
            if not (caption and exc.is_parse_error):
                raise
            plain = split_plain(plain_from_html(caption), CAPTION_LIMIT)
            params.pop("parse_mode", None)
            params["caption"] = plain[0] if plain else None
            result = await self.call(method, params, files)
        return int(result["message_id"])

    async def download_bytes(
        self,
        file_id: str,
        filename: Optional[str] = None,
    ) -> tuple[bytes, str]:
        """An inbound file's bytes and a sanitized name, for the caller to store where it decides."""
        info = await self.call("getFile", {"file_id": file_id})
        if not isinstance(info, dict):
            raise TelegramError("getFile", 0, "unexpected getFile result")
        size = info.get("file_size")
        if isinstance(size, int) and size > DOWNLOAD_LIMIT:
            raise TelegramError(
                "getFile", 413, "file too large to download from Telegram (20 MB limit)"
            )
        file_path = info.get("file_path")
        if not file_path:
            raise TelegramError(
                "getFile", 400, "Telegram returned no file_path (the file may be too large)"
            )
        name = safe_filename(filename, PurePosixPath(str(file_path)).name)
        return await self._fetch(str(file_path)), name

    async def _fetch(self, file_path: str) -> bytes:
        url = f"{self._base}/file/bot{self._token}/{quote(file_path, safe = '/')}"
        failures = 0
        while True:
            try:
                async with self._http.stream(
                    "GET", url, timeout = httpx.Timeout(max(self._timeout, 60.0))
                ) as response:
                    status = response.status_code
                    if status == 200:
                        buffer = bytearray()
                        async for piece in response.aiter_bytes():
                            buffer.extend(piece)
                            if len(buffer) > DOWNLOAD_LIMIT:
                                raise TelegramError(
                                    "getFile",
                                    413,
                                    "file too large to download from Telegram (20 MB limit)",
                                )
                        return bytes(buffer)
            except httpx.TransportError as exc:
                if failures < len(_BACKOFF):
                    await self._sleep(_BACKOFF[failures])
                    failures += 1
                    continue
                raise TelegramError(
                    "getFile", 0, f"download failed: {self._redact(str(exc) or type(exc).__name__)}"
                ) from None
            if status >= 500 and failures < len(_BACKOFF):
                await self._sleep(_BACKOFF[failures])
                failures += 1
                continue
            raise TelegramError("getFile", status, f"download failed (HTTP {status})")
