# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read-only, in-process MCP adapters for providers with REST APIs."""

from __future__ import annotations

import json
import re

from core.inference import mcp_provider_auth as auth
from core.inference.mcp_connectors import DISCORD_URL, DROPBOX_URL

_DOWNLOAD = "https://content.dropboxapi.com/2/files/download"
_MAX_BYTES = 8 * 1024 * 1024


def _discord_id(value: str) -> str:
    if not re.fullmatch(r"[0-9]{1,20}", value):
        raise ValueError("Use a numeric Discord ID.")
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
        raise ValueError("Authentication failed. Reconnect in Settings > Connectors.")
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
        if response[0] != 401 or attempt:
            return response
        token = await auth.bearer(connection, oauth, refused = token)


class _Discord:
    name = "Discord"

    def __init__(self, headers):
        token = next((v for k, v in (headers or {}).items() if k.lower() == "authorization"), "")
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
        _check(status)
        return json.loads(raw)

    async def verify(self):
        # Fetch the public application ID with bot auth so setup never has to parse a token.
        app = await self.request("/applications/@me")
        # GATEWAY_MESSAGE_CONTENT and GATEWAY_MESSAGE_CONTENT_LIMITED.
        return {
            "application_id": _discord_id(app["id"]),
            "message_content": bool(app.get("flags", 0) & ((1 << 18) | (1 << 19))),
        }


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
    if url == DROPBOX_URL and use_oauth and oauth.get("oauth_scopes"):
        return _Dropbox(oauth)
    raise ValueError("Add this service from Settings > Connectors.")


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
    elif url == DROPBOX_URL:
        _dropbox_tools(api, read)
    return server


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
    async def list_active_threads(server_id: str):
        """Find active Discord discussion threads and forum posts."""
        data = await api.request(f"/guilds/{_discord_id(server_id)}/threads/active")
        return [_pick(t, "id name parent_id") for t in data["threads"][:100]]

    @read
    async def read_messages(
        channel_id: str,
        limit: int = 20,
        before: str = "",
    ):
        """Read recent Discord messages, newest first. Pass the oldest message ID as before for older messages."""
        channel = _discord_id(channel_id)
        info = await api.request(f"/channels/{channel}")
        if not info.get("guild_id"):
            raise ValueError("Only server channels and threads are supported.")
        params = {"limit": _limit(limit)}
        if before:
            params["before"] = _discord_id(before)
        rows = await api.request(f"/channels/{channel}/messages", params = params)
        if rows and not any(m.get("content") for m in rows):
            return {
                "notice": "No text available. Check Message Content Intent and Read Message History."
            }
        return [
            {**_pick(m, "id timestamp content"), "author": m["author"]["username"]} for m in rows
        ]


def _dropbox_tools(api, read):
    def item(row):
        return _pick(row, ".tag id name path_display size server_modified")

    @read
    async def list_files(path: str = "", cursor: str = ""):
        """Browse a Dropbox folder, starting at root. Pass the returned cursor for the next page."""
        if cursor:
            result = await api.request("/files/list_folder/continue", body = {"cursor": cursor})
        else:
            result = await api.request(
                "/files/list_folder", body = {"path": path.rstrip("/"), "limit": 50}
            )
        return {
            "files": [item(r) for r in result["entries"]],
            "cursor": result["cursor"] if result["has_more"] else None,
        }

    @read
    async def search_files(
        query: str,
        limit: int = 20,
        cursor: str = "",
    ):
        """Search Dropbox for files by keyword. Use the result path to read a file."""
        if cursor:
            result = await api.request("/files/search/continue_v2", body = {"cursor": cursor})
        else:
            result = await api.request(
                "/files/search_v2", body = {"query": query, "options": {"max_results": _limit(limit)}}
            )
        return {
            "files": [item(m["metadata"]["metadata"]) for m in result["matches"]],
            "cursor": result.get("cursor") if result.get("has_more") else None,
        }

    @read
    async def read_file(path: str, offset: int = 0):
        """Read text, CSV, PDF, DOCX or XLSX in Dropbox (up to 8 MiB). Offset is in characters."""
        from core.inference.mcp_provider_files import extract
        return await extract(await api.download(path), offset)
