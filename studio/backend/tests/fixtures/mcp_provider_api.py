# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Provider HTTP transport for integration tests. No real accounts or network requests."""

from urllib.parse import parse_qs

from mcp.client.auth import oauth2

http = getattr(oauth2, "httpx2", None) or oauth2.httpx


class ProviderAPI:
    def __init__(self):
        self.requests = []
        self.scopes = {}
        self.reject_once = False
        self.reject_refresh = False
        self.status = 200
        self.missing_scope = False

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
            assert fields["client_secret"] == ["test-secret"]
            if fields["grant_type"] == ["refresh_token"]:
                if self.reject_refresh:
                    return http.Response(400, json = {"error": "invalid_grant"})
                return http.Response(200, json = {"access_token": "rotated", "token_type": "Bearer", "expires_in": 3600})
            scope = self.scopes["www.dropbox.com" if host == "api.dropboxapi.com" else host]
            return http.Response(200, json = {
                "access_token": "granted", "refresh_token": "refresh", "expires_in": 3600,
                "token_type": "bearer", "scope": "User.Read" if self.missing_scope else scope.replace("offline_access ", ""),
            })
        if host == "tenant.sharepoint.com":
            assert "authorization" not in request.headers
            return http.Response(200, content = b"Budget: 123")
        if host == "discord.com":
            if request.headers.get("authorization") != "Bot test-bot":
                return http.Response(401)
            return http.Response(200, json = {
                "/api/v10/users/@me": {"bot": True},
                "/api/v10/users/@me/guilds": [{"id": "123", "name": "Studio"}],
                "/api/v10/guilds/123/channels": [{"id": "456", "name": "general", "type": 0}],
                "/api/v10/guilds/123/threads/active": {"threads": [{"name": "plans", "id": "222"}]},
                "/api/v10/channels/456": {"guild_id": "123"},
                "/api/v10/channels/789": {"type": 1},
                "/api/v10/channels/456/messages": [{"author": {"username": "Alex"}, "content": "Team update"}],
            }[path])
        assert request.headers.get("authorization") in ("Bearer granted", "Bearer rotated")
        if self.reject_once:
            self.reject_once = False
            return http.Response(401)
        if self.status != 200:
            return http.Response(self.status, text = "private provider error")
        if host == "graph.microsoft.com":
            assert request.method == "GET"
            if path == "/v1.0/me":
                return http.Response(200, json = {"id": "me"})
            if path.endswith("/content"):
                return http.Response(302, headers = {"Location": "https://tenant.sharepoint.com/signed"})
            if path.endswith("/messages/abc"):
                return http.Response(200, json = {"body": {"content": "Quarterly report"}})
            return http.Response(200, json = {"value": [{"id": "abc", "subject": "Agenda", "isRead": False,
                                                          "body": {"content": "Planning"}, "displayName": "Research"}]})
        assert request.method == "POST"
        if host == "content.dropboxapi.com":
            assert path == "/2/files/download"
            return http.Response(200, content = b"Notes from Dropbox")
        assert host == "api.dropboxapi.com"
        item = {"name": "report.txt", "path_display": "/report.txt", ".tag": "file"}
        return http.Response(200, json = {
            "/2/users/get_current_account": {"account_id": "test"},
            "/2/files/list_folder": {"entries": [item], "has_more": False},
            "/2/files/search_v2": {"matches": [{"metadata": {"metadata": item}}]},
        }[path])
