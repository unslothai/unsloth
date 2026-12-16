# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read-only, in-process MCP adapters for providers with REST APIs."""

from __future__ import annotations

import json
import re
from datetime import datetime
from urllib.parse import quote, urlsplit

from core.inference import mcp_provider_auth as auth
from core.inference.mcp_connectors import DISCORD_URL, DROPBOX_URL, MICROSOFT_URL

_DOWNLOAD = "https://content.dropboxapi.com/2/files/download"
_MAX_BYTES = 8 * 1024 * 1024


def _segment(value: str) -> str:
    if not value or len(value) > 1024 or value in (".", "..") or any(c in value for c in "/\\%?#"):
        raise ValueError("Use the ID returned by the listing tool.")
    return quote(value, safe = "!,:@-")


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
                    raise ValueError("File or result exceeds 8 MiB. Choose a smaller file or fewer results.")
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


class _Provider:
    def __init__(self, url, headers, use_oauth, oauth):
        self.url = url
        self.oauth = oauth
        self.bot = None
        if url == DISCORD_URL:
            self.bot = next((v for k, v in (headers or {}).items() if k.lower() == "authorization"), "")
            if use_oauth or not re.fullmatch(r"Bot [!-~]+", self.bot):
                raise ValueError("Enter a Discord bot token from the Developer Portal.")
        elif url not in (DROPBOX_URL, MICROSOFT_URL) or not use_oauth or not oauth.get("oauth_scopes"):
            raise ValueError("Add this service from Settings > Connectors.")

    async def request(self, path, *, params = None, body = None, download = False, text = False):
        dropbox = self.url == DROPBOX_URL
        url = _DOWNLOAD if download and dropbox else self.url + path
        headers = {}
        if self.bot:
            headers["User-Agent"] = "DiscordBot (https://unsloth.ai, 1.0)"
        if dropbox and download:
            headers["Dropbox-API-Arg"] = json.dumps(body, ensure_ascii = True)
            body = None
        if text:
            headers["Prefer"] = 'outlook.body-content-type="text"'
        token = None
        for attempt in range(2):
            if self.bot:
                headers["Authorization"] = self.bot
            else:
                token = await auth.bearer(self.url, self.oauth, refused = token)
                headers["Authorization"] = "Bearer " + token
            status, received, raw = await _read(
                "POST" if dropbox else "GET", url, headers = headers, params = params, json = body
            )
            if status != 401 or self.bot:
                break
        if download and self.url == MICROSOFT_URL and status == 302:
            # Graph returns a short-lived URL. Never forward the bearer token to storage.
            location = received.get("location", "")
            parsed = urlsplit(location)
            if (parsed.scheme != "https" or parsed.username or parsed.port not in (443, None)
                or not (parsed.hostname or "").endswith((".sharepoint.com", ".1drv.com", ".onedrive.com", ".live.com"))):
                raise ValueError("Unsupported OneDrive storage host.")
            try:
                status, _, raw = await _read("GET", location)
            except Exception:
                raise ValueError("OneDrive file download failed.") from None
        _check(status)
        return raw if download else json.loads(raw)


async def verify_provider(url, headers, use_oauth, oauth):
    """Probe the real account before reporting a successful connection or replacing a token."""
    api = _Provider(url, headers, use_oauth, oauth)
    if url == DISCORD_URL:
        if not (await api.request("/users/@me")).get("bot"):
            raise ValueError("Use a Discord bot token.")
    elif url == MICROSOFT_URL:
        if not (await api.request("/me", params = {"$select": "id"})).get("id"):
            raise ValueError("Microsoft account verification failed.")
    else:
        if not (await api.request("/users/get_current_account")).get("account_id"):
            raise ValueError("Dropbox account verification failed.")


def provider_server(url, headers, use_oauth, oauth):
    from fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    api = _Provider(url, headers, use_oauth, oauth)
    server = FastMCP("Studio connectors")

    def read(fn):
        server.tool(annotations = ToolAnnotations(readOnlyHint = True, destructiveHint = False))(fn)
        return fn

    if url == DISCORD_URL:
        _discord_tools(api, read)
    elif url == DROPBOX_URL:
        _dropbox_tools(api, read)
    else:
        _microsoft_tools(api, read, set(oauth["oauth_scopes"]))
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
    async def read_messages(channel_id: str, limit: int = 20, before: str = ""):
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
            return {"notice": "No text available. Check Message Content Intent and Read Message History."}
        return [{**_pick(m, "id timestamp content"), "author": m["author"]["username"]} for m in rows]


def _dropbox_tools(api, read):
    def item(row):
        return _pick(row, ".tag id name path_display size server_modified")

    @read
    async def list_files(path: str = "", cursor: str = ""):
        """Browse a Dropbox folder, starting at root. Pass the returned cursor for the next page."""
        if cursor:
            result = await api.request("/files/list_folder/continue", body = {"cursor": cursor})
        else:
            result = await api.request("/files/list_folder", body = {"path": path.rstrip("/"), "limit": 50})
        return {"files": [item(r) for r in result["entries"]], "cursor": result["cursor"] if result["has_more"] else None}

    @read
    async def search_files(query: str, limit: int = 20, cursor: str = ""):
        """Search Dropbox for files by keyword. Use the result path to read a file."""
        if cursor:
            result = await api.request("/files/search/continue_v2", body = {"cursor": cursor})
        else:
            result = await api.request("/files/search_v2", body = {"query": query, "options": {"max_results": _limit(limit)}})
        return {
            "files": [item(m["metadata"]["metadata"]) for m in result["matches"]],
            "cursor": result.get("cursor") if result.get("has_more") else None,
        }

    @read
    async def read_file(path: str, offset: int = 0):
        """Read text, CSV, PDF, DOCX or XLSX in Dropbox (up to 8 MiB). Offset is in characters."""
        from core.inference.mcp_provider_files import extract
        return await extract(await api.request("/files/download", body = {"path": path}, download = True), offset)


def _microsoft_tools(api, read, scopes):
    async def listing(path, fields, limit = 20, **params):
        if fields:
            params["$select"] = fields
        if limit:
            params["$top"] = _limit(limit)
        data = await api.request(path, params = params)
        return data["value"]

    if "Mail.Read" in scopes:
        @read
        async def list_mail(query: str = "", unread_only: bool = False, limit: int = 20):
            """Read recent Outlook messages or search by sender, subject or keywords. Returns IDs and previews."""
            params = {}
            if query:
                params["$search"] = json.dumps(query, ensure_ascii = False)
            elif unread_only:
                params["$filter"] = "isRead eq false"
            else:
                params["$orderby"] = "receivedDateTime desc"
            rows = await listing("/me/messages", "id,subject,from,receivedDateTime,isRead,bodyPreview,webLink", limit, **params)
            return [r for r in rows if not unread_only or not r["isRead"]]

        @read
        async def read_mail(message_id: str):
            """Read one Outlook email as plain text using a message ID."""
            result = await api.request(
                "/me/messages/" + _segment(message_id), text = True,
                params = {"$select": "subject,from,toRecipients,receivedDateTime,body,webLink"},
            )
            result["body"] = result["body"]["content"][:32000]
            return result

    if "Calendars.Read" in scopes:
        @read
        async def list_events(start: str, end: str, limit: int = 30):
            """Read Outlook calendar events in an ISO 8601 time range with timezone offsets."""
            dates = [datetime.fromisoformat(d.replace("Z", "+00:00")) for d in (start, end)]
            if any(d.tzinfo is None for d in dates) or dates[0] >= dates[1]:
                raise ValueError("Use a start before end and include a timezone.")
            return await listing(
                "/me/calendar/calendarView", "subject,start,end,organizer,location,webLink", limit,
                startDateTime = start, endDateTime = end, **{"$orderby": "start/dateTime"},
            )

    if "Sites.Read.All" in scopes:
        @read
        async def search_sites(query: str):
            """Search SharePoint sites visible to the signed-in user."""
            rows = await listing("/sites", "", None, search = query)
            return [_pick(s, "id displayName webUrl") for s in rows[:50]]

        @read
        async def list_libraries(site_id: str):
            """List a SharePoint site's document libraries and drive IDs."""
            return await listing(f"/sites/{_segment(site_id)}/drives", "id,name,webUrl", None)

    if "Files.Read" in scopes or "Sites.Read.All" in scopes:
        def drive(drive_id):
            if drive_id and "Sites.Read.All" in scopes:
                return "/drives/" + _segment(drive_id)
            if not drive_id and "Files.Read" in scopes:
                return "/me/drive"
            raise ValueError("Use a SharePoint library ID or enable OneDrive for personal files.")

        @read
        async def list_files(folder_id: str = "", drive_id: str = "", limit: int = 30):
            """Browse OneDrive or a SharePoint library by drive ID. Leave folder_id empty for the root."""
            parent = "/items/" + _segment(folder_id) if folder_id else "/root"
            return await listing(drive(drive_id) + parent + "/children", "id,name,folder,size,webUrl,lastModifiedDateTime", limit)

        @read
        async def search_files(query: str, drive_id: str = "", limit: int = 20):
            """Search OneDrive or a SharePoint library by drive ID. Returns file IDs and links."""
            term = quote(query.replace("'", "''"), safe = "")
            return await listing(drive(drive_id) + f"/root/search(q='{term}')", "id,name,webUrl,size", limit)

        @read
        async def read_file(item_id: str, drive_id: str = "", offset: int = 0):
            """Read text, CSV, PDF, DOCX or Excel XLSX by ID (up to 8 MiB). Offset is in characters."""
            from core.inference.mcp_provider_files import extract
            raw = await api.request(drive(drive_id) + f"/items/{_segment(item_id)}/content", download = True)
            return await extract(raw, offset)

    if "Chat.Read" in scopes:
        @read
        async def list_chats(limit: int = 20):
            """List recent Microsoft Teams chats, including members and chat IDs."""
            rows = await listing("/me/chats", "", limit, **{"$expand": "members"})
            return [{**_pick(r, "id topic chatType"), "members": [m.get("displayName") for m in r.get("members", [])]} for r in rows]

        @read
        async def list_teams():
            """List the Microsoft Teams teams you have joined."""
            return await listing("/me/joinedTeams", "id,displayName", None)

        @read
        async def list_channels(team_id: str):
            """List Microsoft Teams channels in a team."""
            return await listing(f"/teams/{_segment(team_id)}/channels", "id,displayName", None)

        @read
        async def read_messages(chat_id: str = "", team_id: str = "", channel_id: str = "", limit: int = 20):
            """Read recent Teams messages. Supply either a chat ID or both team and channel IDs."""
            if chat_id:
                path = "/chats/" + _segment(chat_id)
            else:
                path = f"/teams/{_segment(team_id)}/channels/{_segment(channel_id)}"
            rows = await listing(path + "/messages", "", limit)
            return [_pick(r, "id createdDateTime from body webUrl") for r in rows]
