# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from urllib.parse import parse_qs

from mcp.client.auth import oauth2

http = getattr(oauth2, "httpx2", None) or oauth2.httpx
TELEGRAM_TOKEN = "123456:" + "A" * 35


class ProviderAPI:
    def __init__(self):
        self.requests = []
        self.scopes = {}
        self.reject_once = False
        self.reject_refresh = False
        self.status = 200
        self.missing_scope = False
        self.discord_flags = 1 << 19
        self.telegram_webhook = False
        self.telegram_sent = []
        self.telegram_backlog = 0

    def client(self):
        return http.AsyncClient(transport = http.MockTransport(self.handle))

    def handle(self, request):
        self.requests.append(request)
        host = request.url.host
        path = request.url.path
        if path.endswith("/authorize"):
            self.scopes[host] = request.url.params["scope"]
            return http.Response(200, text = "Approve")
        if path.endswith("/token"):
            fields = parse_qs(request.content.decode())
            assert host == "api.dropboxapi.com"
            if fields.get("client_id") == ["dropbox-public"]:
                assert "client_secret" not in fields and "authorization" not in request.headers
                if fields.get("code") == ["invalid-code"]:
                    return http.Response(400, json = {"error": "invalid_grant"})
            else:
                assert fields["client_secret"] == ["test-secret"]
            if fields["grant_type"] == ["refresh_token"]:
                if self.reject_refresh:
                    return http.Response(400, json = {"error": "invalid_grant"})
                return http.Response(
                    200,
                    json = {"access_token": "rotated", "token_type": "Bearer", "expires_in": 3600},
                )
            scope = self.scopes["www.dropbox.com"]
            return http.Response(
                200,
                json = {
                    "access_token": "granted",
                    "refresh_token": "refresh",
                    "expires_in": 3600,
                    "token_type": "bearer",
                    "scope": "account_info.read" if self.missing_scope else scope,
                },
            )
        if host == "api.telegram.org":
            token, _, method = path.removeprefix("/bot").partition("/")
            if token != TELEGRAM_TOKEN:
                return http.Response(401, json = {"ok": False, "description": "Unauthorized"})
            if method == "getWebhookInfo":
                url = "https://example.invalid/webhook" if self.telegram_webhook else ""
                return http.Response(200, json = {"ok": True, "result": {"url": url}})
            if self.telegram_webhook and method == "getUpdates":
                return http.Response(409, json = {"ok": False, "description": "Conflict"})
            if method == "sendMessage":
                self.telegram_sent.append(json.loads(request.content))
                return http.Response(200, json = {"ok": True, "result": {"message_id": 9}})
            chat = {"id": -100123, "type": "group", "title": "Launch"}
            updates = [
                {"update_id": 1, "message": {"message_id": 1, "chat": chat, "text": "older note"}},
                {
                    "update_id": 2,
                    "message": {
                        "message_id": 2,
                        "chat": {"id": 77, "type": "private", "username": "Ada_L"},
                        "from": {"username": "Ada_L"},
                        "text": "ship it",
                    },
                },
            ]
            backlog = [
                {"update_id": -n, "message": {"message_id": -n, "chat": chat, "text": "backlog"}}
                for n in range(self.telegram_backlog, 0, -1)
            ]
            updates = backlog + updates
            if method == "getUpdates":
                params = json.loads(request.content or b"{}")
                offset, limit = params.get("offset"), params.get("limit", 100)
                updates = updates[offset:] if isinstance(offset, int) and offset < 0 else updates
                updates = updates[:limit]
            result = {"getMe": {"username": "studio_bot"}, "getUpdates": updates}[method]
            return http.Response(200, json = {"ok": True, "result": result})
        if host == "discord.com":
            if request.headers.get("authorization") != "Bot test-bot":
                return http.Response(401)
            return http.Response(
                200,
                json = {
                    "/api/v10/applications/@me": {
                        "id": "123456789012345678",
                        "flags": self.discord_flags,
                    },
                    "/api/v10/users/@me/guilds": [{"id": "123", "name": "Studio"}],
                    "/api/v10/guilds/123/channels": [{"id": "456", "name": "general", "type": 0}],
                    "/api/v10/guilds/123/threads/active": {
                        "threads": [{"name": "plans", "id": "222"}]
                    },
                    "/api/v10/channels/456": {"guild_id": "123"},
                    "/api/v10/channels/789": {"type": 1},
                    "/api/v10/channels/456/messages": [
                        {"author": {"username": "Alex"}, "content": "Team update"}
                    ],
                }[path],
            )
        assert request.headers.get("authorization") in ("Bearer granted", "Bearer rotated")
        if self.reject_once:
            self.reject_once = False
            return http.Response(401)
        if self.status != 200:
            return http.Response(self.status, text = "private provider error")
        assert request.method == "POST"
        if host == "content.dropboxapi.com":
            assert path == "/2/files/download"
            return http.Response(200, content = b"Notes from Dropbox")
        assert host == "api.dropboxapi.com"
        item = {"name": "report.txt", "path_display": "/report.txt", ".tag": "file"}
        return http.Response(
            200,
            json = {
                "/2/users/get_current_account": {"account_id": "test"},
                "/2/files/list_folder": {"entries": [item], "has_more": False},
                "/2/files/search_v2": {"matches": [{"metadata": {"metadata": item}}]},
            }[path],
        )
