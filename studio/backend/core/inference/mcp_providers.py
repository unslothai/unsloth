# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
import threading

from core.inference import mcp_provider_auth as auth
from core.inference.mcp_connectors import DISCORD_URL, DROPBOX_URL, TELEGRAM_URL
from utils.account_context import current_account_id

_DOWNLOAD = "https://content.dropboxapi.com/2/files/download"
_MAX_BYTES = 8 * 1024 * 1024


def _discord_id(value: str) -> str:
    if not re.fullmatch(r"[0-9]{1,20}", value):
        raise ValueError("Use a numeric Discord ID.")
    return value


_TELEGRAM_TOKEN_IN_URL = re.compile(r"(api\.telegram\.org/bot)[^/\s'\"]+")


class _HideTelegramToken(logging.Filter):
    """Telegram puts the bot token in the request path, which HTTP clients log."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        if "api.telegram.org/bot" in message:
            record.msg, record.args = _TELEGRAM_TOKEN_IN_URL.sub(r"\1***", message), None
        return True


for _name in ("httpx", "httpx2", "httpcore", "httpcore2"):
    logging.getLogger(_name).addFilter(_HideTelegramToken())


def _telegram_chat(value: str) -> str:
    value = str(value).strip()
    if not re.fullmatch(r"-?[0-9]{1,20}|@[A-Za-z0-9_]{4,32}", value):
        raise ValueError("Use a numeric Telegram chat ID or a public @username.")
    return value


def _limit(n: int) -> int:
    return max(1, min(n, 50))


def _pick(row, keys):
    return {k: row[k] for k in keys.split() if k in row}


async def _read(method, url, **kwargs):
    async with auth.http_client() as client:
        async with client.stream(method, url, follow_redirects = False, **kwargs) as response:
            data = bytearray()
            async for chunk in response.aiter_bytes(chunk_size = 65536):
                if len(data) + len(chunk) > _MAX_BYTES:
                    raise ValueError(
                        "File or result exceeds 8 MiB. Choose a smaller file or fewer results."
                    )
                data.extend(chunk)
            return response.status_code, response.headers, bytes(data)


def _check(status):
    if status == 401:
        raise ValueError("Authentication failed. Reconnect in Settings > Connected apps.")
    if status == 403:
        raise ValueError("Access denied. Check the app permissions and access to this item.")
    if status in (404, 409):
        raise ValueError("This item was not found or is no longer accessible.")
    if status == 429:
        raise ValueError("The provider is rate limiting requests. Try again later.")
    if status != 200:
        raise ValueError(f"Provider returned HTTP {status}. Check the request and app permissions.")


async def _oauth_request(
    connection,
    oauth,
    method,
    url,
    *,
    headers = None,
    **kwargs,
):
    token = await auth.bearer(connection, oauth)
    for attempt in range(2):
        response = await _read(
            method, url, headers = {**(headers or {}), "Authorization": "Bearer " + token}, **kwargs
        )
        if response[0] != 401:
            return response
        if attempt:
            await auth.bearer(connection, oauth, refused = token, final_refusal = True)
            return response
        token = await auth.bearer(connection, oauth, refused = token)


class _Bot:
    def __init__(self, headers):
        self.authorization = next(
            (v for k, v in (headers or {}).items() if k.lower() == "authorization"), ""
        )

    async def refused(self, url):
        from core.inference.mcp_client import (
            BotTokenRefused,
            commit_tool_refresh,
            parse_server_headers,
        )
        from storage import mcp_servers_db

        error = BotTokenRefused(401, f"Replace the {self.name} bot token in Connected apps.")

        # FastMCP flattens provider exceptions into tool results, so evict here too.
        def invalidate():
            for row in mcp_servers_db.list_servers():
                if row["url"] != url or row.get("use_oauth"):
                    continue
                headers = parse_server_headers(row) or {}
                if any(
                    k.lower() == "authorization" and v == self.authorization
                    for k, v in headers.items()
                ):
                    commit_tool_refresh(row, error)

        await asyncio.to_thread(invalidate)
        raise error


class _Discord(_Bot):
    name = "Discord"

    def __init__(self, headers):
        super().__init__(headers)
        token = self.authorization
        if not re.fullmatch(r"Bot [!-~]+", token):
            raise ValueError("Enter a Discord bot token from the Developer Portal.")
        self.headers = {
            "Authorization": token,
            "User-Agent": "DiscordBot (https://unsloth.ai, 1.0)",
        }

    async def request(
        self,
        path,
        *,
        params = None,
    ):
        status, _, raw = await _read("GET", DISCORD_URL + path, headers = self.headers, params = params)
        if status == 401:
            await self.refused(DISCORD_URL)
        _check(status)
        return json.loads(raw)

    async def verify(self):
        app = await self.request("/applications/@me")
        # GATEWAY_MESSAGE_CONTENT and GATEWAY_MESSAGE_CONTENT_LIMITED.
        return {
            "application_id": _discord_id(app["id"]),
            "message_content": bool(app.get("flags", 0) & ((1 << 18) | (1 << 19))),
        }


# Tool calls can run on different event loops. Overlapping getUpdates calls
# for the same bot can return only the first message to one of the readers.
_telegram_polls: dict[tuple[str, str], concurrent.futures.Future] = {}
_telegram_polls_lock = threading.Lock()
_RETRY_POLL = object()


class _Telegram(_Bot):
    name = "Telegram"

    def __init__(self, headers):
        super().__init__(headers)
        token = self.authorization
        token = token.removeprefix("Bot ").strip()
        if not re.fullmatch(r"[0-9]{3,20}:[A-Za-z0-9_-]{20,80}", token):
            raise ValueError("Enter the bot token from @BotFather.")
        self.base = f"{TELEGRAM_URL}/bot{token}/"

    async def request(self, method, **params):
        try:
            status, _, raw = await _read("POST", self.base + method, json = params)
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 - the client's own text carries the token in the URL
            raise ValueError("Could not reach Telegram. Try again.") from None
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = {}
        if status == 200 and reply.get("ok"):
            return reply["result"]
        if status == 401:
            await self.refused(TELEGRAM_URL)
        if status == 409:
            raise ValueError(
                "This bot delivers its messages to a webhook, so they cannot be read here. "
                "Remove the webhook or use another bot."
            )
        if status == 429:
            raise ValueError("Telegram is rate limiting this bot. Try again later.")
        detail = str(reply.get("description") or f"HTTP {status}")[:200]
        raise ValueError(f"Telegram refused the request: {detail}")

    async def verify(self):
        bot = await self.request("getMe")
        self.webhook = bool((await self.request("getWebhookInfo")).get("url"))
        return f"@{bot['username']}" if bot.get("username") else None

    async def _updates(self):
        key = (current_account_id(), self.base)
        while True:
            with _telegram_polls_lock:
                poll = _telegram_polls.get(key)
                if poll is None:
                    poll = _telegram_polls[key] = concurrent.futures.Future()
                    break
            # A waiting chat may stop without cancelling the shared request.
            updates = await asyncio.shield(asyncio.wrap_future(poll))
            if updates is not _RETRY_POLL:
                return updates
        try:
            updates = await self.request("getUpdates", limit = 100)
            poll.set_result(updates)
            return updates
        except asyncio.CancelledError:
            # The requesting chat stopped. Remaining readers elect a new caller.
            poll.set_result(_RETRY_POLL)
            raise
        except BaseException as exc:
            poll.set_exception(exc)
            raise
        finally:
            with _telegram_polls_lock:
                del _telegram_polls[key]

    async def messages(self):
        """Recent messages, newest first. No offset: any offset confirms, so Telegram would delete
        earlier updates, while without one it returns only the oldest 100 still waiting. No
        allowed_updates either: Telegram keeps it as the bot's subscription for later calls."""
        updates = await self._updates()
        self.queue_full = len(updates) >= 100
        found = [u.get("message") or u.get("channel_post") for u in updates]
        return [
            m for m in reversed(found) if isinstance(m, dict) and isinstance(m.get("chat"), dict)
        ]


class _Dropbox:
    name = "Dropbox"

    def __init__(self, oauth):
        self.oauth = oauth

    async def request(
        self,
        path,
        *,
        body = None,
    ):
        status, _, raw = await _oauth_request(
            DROPBOX_URL, self.oauth, "POST", DROPBOX_URL + path, json = body
        )
        _check(status)
        return json.loads(raw)

    async def download(self, path):
        # The content endpoint takes JSON in a header, unlike Dropbox RPC calls.
        status, _, raw = await _oauth_request(
            DROPBOX_URL,
            self.oauth,
            "POST",
            _DOWNLOAD,
            headers = {"Dropbox-API-Arg": json.dumps({"path": path}, ensure_ascii = True)},
        )
        _check(status)
        return raw

    async def verify(self):
        account = await self.request("/users/get_current_account")
        if not account.get("account_id"):
            raise ValueError("Dropbox account verification failed.")
        name = (account.get("name") or {}).get("display_name")
        label = account.get("email") or name
        return label[:120] if isinstance(label, str) and label.strip() else None


def provider_api(url, headers, use_oauth, oauth):
    if url == DISCORD_URL and not use_oauth:
        return _Discord(headers)
    if url == TELEGRAM_URL and not use_oauth:
        return _Telegram(headers)
    if url == DROPBOX_URL and use_oauth and oauth.get("oauth_scopes"):
        return _Dropbox(oauth)
    raise ValueError("Add this service from Settings > Connected apps.")


def provider_server(url, headers, use_oauth, oauth):
    from fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    api = provider_api(url, headers, use_oauth, oauth)
    server = FastMCP(api.name)

    def read(fn):
        server.tool(annotations = ToolAnnotations(readOnlyHint = True, destructiveHint = False))(fn)
        return fn

    if url == DISCORD_URL:
        _discord_tools(api, read)
    elif url == TELEGRAM_URL:
        _telegram_tools(api, read, server.tool(annotations = ToolAnnotations(readOnlyHint = False)))
    elif url == DROPBOX_URL:
        _dropbox_tools(api, read)
    return server


_DISCORD_MEDIA = {"attachments", "embeds", "stickers", "poll"}
_DISCORD_LINK_PREVIEWS = ("link", "article", "image", "video", "gifv")


def _discord_embed(embed):
    shown = _pick(embed, "title description url")
    # Alert and status bots often send only fields.
    shown["fields"] = "; ".join(f"{f['name']}: {f['value']}" for f in embed.get("fields") or [])
    return {k: v if k == "url" else str(v)[:300] for k, v in shown.items() if v}


def _discord_media(row):
    embeds = [
        _discord_embed(e)
        for e in row.get("embeds") or []
        if e.get("type") not in _DISCORD_LINK_PREVIEWS
    ]
    # A forward is blank itself: its text and files are in the snapshot.
    forwards = [
        {**_pick(s["message"], "timestamp content"), **_discord_media(s["message"])}
        for s in row.get("message_snapshots") or []
    ]
    media = {
        "attachments": [
            _pick(a, "filename content_type size") for a in row.get("attachments") or []
        ],
        "embeds": [e for e in embeds if e],
        "stickers": [s["name"] for s in row.get("sticker_items") or row.get("stickers") or []],
        "poll": ((row.get("poll") or {}).get("question") or {}).get("text"),
        "forwarded": [f for f in forwards if f.get("content") or _DISCORD_MEDIA & f.keys()],
    }
    return {k: v for k, v in media.items() if v}


def _discord_tools(api, read):
    @read
    async def list_servers(after: str = ""):
        """List Discord servers the bot has joined. Use the last ID as after for another page."""
        params = {"limit": 50}
        if after:
            params["after"] = _discord_id(after)
        return [_pick(g, "id name") for g in await api.request("/users/@me/guilds", params = params)]

    @read
    async def list_channels(server_id: str):
        """List text, announcement and forum channels in a Discord server."""
        channels = await api.request(f"/guilds/{_discord_id(server_id)}/channels")
        return [_pick(c, "id name topic type") for c in channels if c.get("type") in (0, 5, 15, 16)]

    @read
    async def list_active_threads(server_id: str, after: str = ""):
        """List active threads and forum posts by ID. Pass next_after as after for more."""
        start = int(_discord_id(after)) if after else -1
        data = await api.request(f"/guilds/{_discord_id(server_id)}/threads/active")
        threads = sorted(
            (row for row in data["threads"] if int(row["id"]) > start),
            key = lambda row: int(row["id"]),
        )
        page = [_pick(t, "id name parent_id") for t in threads[:50]]
        return {
            "threads": page,
            "next_after": page[-1]["id"] if len(threads) > len(page) else None,
        }

    @read
    async def read_messages(
        channel_id: str,
        limit: int = 20,
        before: str = "",
    ):
        """Read recent Discord messages, newest first. For older messages, pass the oldest
        message ID or the before value from a page without text as before."""
        channel = _discord_id(channel_id)
        info = await api.request(f"/channels/{channel}")
        if not info.get("guild_id"):
            raise ValueError("Only server channels and threads are supported.")
        params = {"limit": _limit(limit)}
        if before:
            params["before"] = _discord_id(before)
        rows = await api.request(f"/channels/{channel}/messages", params = params)
        messages = [
            {
                **_pick(m, "id timestamp content"),
                "author": m["author"]["username"],
                **_discord_media(m),
            }
            for m in rows
        ]
        if rows and not any(m.get("content") or "forwarded" in m for m in messages):
            # Attachment-only and content-restricted pages still have usable message IDs.
            attachments = sum(len(m.get("attachments") or []) for m in rows)
            media = [m for m in messages if _DISCORD_MEDIA & m.keys()]
            notice = "No text available."
            if not attachments and not any({"embeds", "poll"} & m.keys() for m in media):
                notice += " Check Message Content Intent and Read Message History."
            return {
                "notice": notice,
                "message_count": len(rows),
                "visible_attachments": attachments,
                # A long page is cut, so the oldest message still shown is the cursor.
                **({"messages": media} if media else {"before": rows[-1]["id"]}),
            }
        return messages


_TELEGRAM_EMPTY = (
    "No recent messages. Telegram keeps a bot's messages for 24 hours, and in a group the bot only "
    "sees commands and replies to it unless privacy mode is off or it is an admin."
)
_TELEGRAM_FULL = (
    "Telegram returned only the oldest 100 waiting updates; newer messages are not shown. "
    "Studio does not clear them, since that would delete them for this bot."
)


# First match wins: animations also carry a document, and venues a location.
_TELEGRAM_MEDIA = {
    "animation": "file_name duration",
    "document": "file_name",
    "audio": "file_name title performer duration",
    "video": "file_name duration",
    "photo": "",
    "voice": "duration",
    "video_note": "duration",
    "sticker": "emoji",
    "contact": "first_name last_name phone_number",
    "venue": "title address",
    "location": "latitude longitude",
    "poll": "question",
    "dice": "emoji value",
    "checklist": "title",
    "game": "title",
    "paid_media": "",
    "story": "",
}


def _telegram_media(row):
    for kind, keys in _TELEGRAM_MEDIA.items():
        if kind in row:
            detail = row[kind] if isinstance(row[kind], dict) else {}
            return {"attachments": [{"type": kind, **_pick(detail, keys)}]}
    return {}


def _telegram_result(api, rows):
    if not getattr(api, "queue_full", False):
        return rows or {"notice": _TELEGRAM_EMPTY}
    return {"notice": _TELEGRAM_FULL, "results": rows}


def _telegram_tools(api, read, write):
    def chat(row):
        return _pick(row, "id type title username first_name")

    @read
    async def list_chats():
        """List Telegram chats and groups that messaged this bot in the last 24 hours."""
        chats = {m["chat"]["id"]: chat(m["chat"]) for m in await api.messages()}
        return _telegram_result(api, list(chats.values()))

    @read
    async def read_messages(chat_id: str = "", limit: int = 20):
        """Read recent Telegram messages sent to this bot, newest first. Pass chat_id for one chat."""
        wanted = _telegram_chat(chat_id).lstrip("@").lower() if chat_id else ""
        rows = [
            m
            for m in await api.messages()
            if not wanted
            or wanted in (str(m["chat"].get("id")), str(m["chat"].get("username", "")).lower())
        ][: _limit(limit)]
        return _telegram_result(
            api,
            [
                {
                    **_pick(m, "message_id date"),
                    # Non-forum replies carry a reply-thread id that sendMessage may reject.
                    **(_pick(m, "message_thread_id") if m.get("is_topic_message") else {}),
                    "chat": chat(m["chat"]),
                    "from": (m.get("from") or {}).get("username")
                    or (m.get("from") or {}).get("first_name"),
                    "text": m.get("text") or m.get("caption") or "",
                    **_telegram_media(m),
                }
                for m in rows
            ],
        )

    @write
    async def send_message(
        chat_id: str,
        text: str,
        message_thread_id: int | None = None,
    ):
        """Send to a Telegram chat. For forum topics pass message_thread_id from read_messages."""
        text = text.strip()
        if not text or len(text) > 4096:
            raise ValueError("A Telegram message needs 1 to 4096 characters.")
        topic = {}
        if message_thread_id is not None:
            if message_thread_id <= 0:
                raise ValueError("Use a positive Telegram topic ID.")
            topic["message_thread_id"] = message_thread_id
        sent = await api.request("sendMessage", chat_id = _telegram_chat(chat_id), text = text, **topic)
        return {"sent": True, **_pick(sent, "message_id date message_thread_id")}


def fit_page(
    tool_name,
    arguments,
    result,
    fallback,
    fit,
    *,
    oauth_session = None,
):
    """Fit a complete native page, accounting for JSON escaping and the actual chat budget."""
    if tool_name not in ("read_file", "search_files", "list_files", "list_active_threads"):
        return fallback
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    if tool_name == "read_file":
        key = "text"
    elif tool_name == "list_active_threads":
        key = "threads"
    else:
        key = "files"
    if tool_name == "list_files" and "folder_totals" in data:
        # Optional metadata must never crowd the last entry out of a tight context.
        totals = data.pop("folder_totals")
        compact = json.dumps(data, ensure_ascii = False, separators = (",", ":"))
        if fit(compact) == compact:
            return compact
        data["folder_totals"] = totals
    rows = data.get(key)
    if not isinstance(rows, str if key == "text" else list):
        return fallback
    # A partial provider page must be resumed before passing on its cursor.
    if key == "files":
        from . import mcp_dropbox_pages
        cursor = mcp_dropbox_pages.new_cursor()
    # Files may all go out: the remainder then holds only Dropbox's own cursor.
    lo, hi = 1, len(rows) - (key != "files")
    best = None
    while lo <= hi:
        count = (lo + hi) // 2
        page = {key: rows[:count]}
        if key == "text":
            page["next_offset"] = int(arguments.get("offset") or 0) + count
        elif key == "threads":
            page["next_after"] = rows[count - 1]["id"]
        else:
            page["cursor"] = cursor
        encoded = json.dumps(page, ensure_ascii = False, separators = (",", ":"))
        if fit(encoded) == encoded:
            best = encoded
            consumed = count
            lo = count + 1
        else:
            hi = count - 1
    if best and key == "files":
        # A fresh listing or search may be reordered, even for the same provider cursor.
        # Release Dropbox's own cursor only after the remaining entries are delivered.
        if tool_name == "list_files" and not arguments.get("cursor") and not data.get("cursor"):
            tags = [row.get(".tag") for row in rows]
            if all(tag in ("file", "folder") for tag in tags):
                data["folder_totals"] = {
                    "items": len(tags),
                    "files": tags.count("file"),
                    "folders": tags.count("folder"),
                }
        data["files"] = rows[consumed:]
        if not mcp_dropbox_pages.remember(cursor, oauth_session, tool_name, data):
            return fit("Error: Cannot retain the remaining Dropbox results. Retry with more space.")
    return best or fit("Error: Not enough context for one complete result. Free space and retry.")


def _dropbox_tools(api, read):
    def item(row):
        return _pick(row, ".tag id name path_display size server_modified")

    def page(result, rows):
        return {
            "files": [item(row) for row in rows],
            "cursor": result.get("cursor") if result.get("has_more") else None,
        }

    @read
    async def list_files(path: str = "", cursor: str = ""):
        """Browse a Dropbox folder, starting at root. Pass the returned cursor for the next page."""
        if cursor:
            from . import mcp_dropbox_pages

            saved = mcp_dropbox_pages.resume(cursor, api.oauth.get("oauth_session"), "list_files")
            if saved is not None:
                return saved
            result = await api.request("/files/list_folder/continue", body = {"cursor": cursor})
        else:
            result = await api.request(
                "/files/list_folder", body = {"path": path.rstrip("/"), "limit": 50}
            )
        return page(result, result["entries"])

    @read
    async def search_files(
        query: str,
        limit: int = 20,
        cursor: str = "",
    ):
        """Search Dropbox by keyword. Repeat the query with the returned cursor for more files."""
        if cursor:
            from . import mcp_dropbox_pages

            saved = mcp_dropbox_pages.resume(cursor, api.oauth.get("oauth_session"), "search_files")
            if saved is not None:
                return saved
            result = await api.request("/files/search/continue_v2", body = {"cursor": cursor})
        else:
            result = await api.request(
                "/files/search_v2", body = {"query": query, "options": {"max_results": _limit(limit)}}
            )
        return page(result, (m["metadata"]["metadata"] for m in result["matches"]))

    @read
    async def read_file(path: str, offset: int = 0):
        """Read text, CSV, PDF, DOCX or XLSX in Dropbox (up to 8 MiB). Offset is in characters."""
        from core.inference.mcp_provider_files import extract
        return await extract(await api.download(path), offset)
