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
from core.claw.telegram_format import (
    CAPTION_LIMIT,
    caption_html,
    plain_from_html,
    render_chunks,
    split_plain,
)
from loggers import get_logger

logger = get_logger(__name__)

UPLOAD_LIMIT = 50 * 1024 * 1024
DOWNLOAD_LIMIT = 20 * 1024 * 1024
PHOTO_LIMIT = 10 * 1024 * 1024
PHOTO_SIDE_SUM = 10000
PHOTO_MAX_RATIO = 20

_PHOTO_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm"}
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
    """Text with the bot token removed, whether it appears in a URL or on its own."""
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


def _write_unique(dest_dir: Path, name: str, data: bytes) -> Path:
    stem, ext = os.path.splitext(name)
    for attempt in range(10000):
        candidate = dest_dir / (name if attempt == 0 else f"{stem}-{attempt}{ext}")
        try:
            fd = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            continue
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        return candidate
    raise TelegramError("getFile", 0, f"no free file name for {name}")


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

    async def __aenter__(self) -> "TelegramClient":
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    # --- transport ------------------------------------------------------------------------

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

    # --- updates --------------------------------------------------------------------------

    async def get_me(self) -> dict:
        return await self.call("getMe")

    async def delete_webhook(self) -> None:
        await self.call("deleteWebhook", {"drop_pending_updates": False})

    async def get_updates(
        self,
        offset: Optional[int],
        timeout: int = 50,
    ) -> list[dict]:
        params: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        if offset is not None:
            params["offset"] = offset
        result = await self.call("getUpdates", params, timeout = timeout + 15)
        return result if isinstance(result, list) else []

    # --- sending --------------------------------------------------------------------------

    async def send_text(
        self,
        chat_id: int,
        markdown: str,
        *,
        reply_to: Optional[int] = None,
    ) -> list[int]:
        """Send a Markdown reply as HTML messages; a chunk Telegram cannot parse goes out as plain text."""
        sent: list[int] = []
        for chunk in render_chunks(markdown or ""):
            params: dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "link_preview_options": {"is_disabled": True},
            }
            if reply_to is not None and not sent:
                params["reply_parameters"] = {
                    "message_id": reply_to,
                    "allow_sending_without_reply": True,
                }
            try:
                result = await self.call("sendMessage", params)
            except TelegramError as exc:
                if not exc.is_parse_error:
                    raise
                logger.warning("claw.telegram.html_rejected: %s", exc.description)
                sent.extend(
                    await self._send_plain_parts(
                        chat_id, split_plain(plain_from_html(chunk)), reply_to if not sent else None
                    )
                )
                continue
            sent.append(int(result["message_id"]))
        return sent

    async def send_plain(self, chat_id: int, text: str) -> list[int]:
        return await self._send_plain_parts(chat_id, split_plain(text or ""), None)

    async def _send_plain_parts(
        self, chat_id: int, parts: list[str], reply_to: Optional[int]
    ) -> list[int]:
        sent: list[int] = []
        for part in parts:
            params: dict[str, Any] = {
                "chat_id": chat_id,
                "text": part,
                "link_preview_options": {"is_disabled": True},
            }
            if reply_to is not None and not sent:
                params["reply_parameters"] = {
                    "message_id": reply_to,
                    "allow_sending_without_reply": True,
                }
            result = await self.call("sendMessage", params)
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

    async def send_file(
        self,
        chat_id: int,
        path: str | Path,
        caption: Optional[str] = None,
    ) -> int:
        """Upload a file as a photo, animation, video or document by its type and size; returns the
        message id. A caption that does not fit follows as a separate message."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        size = path.stat().st_size
        if size > UPLOAD_LIMIT:
            raise TelegramError("sendDocument", 413, "file too large for Telegram (50 MB limit)")
        method = await asyncio.to_thread(self._method_for, path, size)
        caption_text, overflow = caption_html(caption) if caption else ("", "")
        data = await asyncio.to_thread(path.read_bytes)
        try:
            message_id = await self._upload(method, chat_id, path.name, data, caption_text)
        except TelegramError as exc:
            description = exc.description.upper()
            if (
                method != "sendPhoto"
                or exc.code != 400
                or not ("PHOTO" in description or "IMAGE" in description)
            ):
                raise
            logger.warning(
                "claw.telegram.photo_rejected, sending as a document: %s", exc.description
            )
            message_id = await self._upload("sendDocument", chat_id, path.name, data, caption_text)
        if overflow:
            await self.send_text(chat_id, overflow)
        return message_id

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

    # --- downloads ------------------------------------------------------------------------

    async def download_file(
        self,
        file_id: str,
        dest_dir: Path,
        filename: Optional[str] = None,
    ) -> Path:
        """Download an inbound file into dest_dir under a sanitized, non-clashing name."""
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
        data = await self._fetch(str(file_path))
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents = True, exist_ok = True)
        return await asyncio.to_thread(_write_unique, dest_dir, name, data)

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
