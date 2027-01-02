# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Optional
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

import structlog

logger = structlog.get_logger(__name__)

OAUTH_CALLBACK_PATH = "/api/mcp/servers/oauth/callback"

_GOOGLE_CLIENT_HINT = (
    'Use a Google OAuth client with "Use this client for an AI-powered agent" enabled.'
)
_GOOGLE_ENV = ("UNSLOTH_GOOGLE_MCP_CLIENT_ID", "UNSLOTH_GOOGLE_MCP_CLIENT_SECRET")
_HUBSPOT_CLIENT_HINT = (
    "In HubSpot, create an MCP connector under Development, add Studio's redirect URL, "
    "then paste its client ID and secret."
)
DROPBOX_URL = "https://api.dropboxapi.com/2"
DISCORD_URL = "https://discord.com/api/v10"
TELEGRAM_URL = "https://api.telegram.org"
_SLACK_ENV = ("UNSLOTH_SLACK_MCP_CLIENT_ID", "UNSLOTH_SLACK_MCP_CLIENT_SECRET")
_SLACK_OAUTH = {
    "issuer": "https://mcp.slack.com",
    "authorization_endpoint": "https://slack.com/oauth/v2_user/authorize",
    "token_endpoint": "https://slack.com/api/oauth.v2.user.access",
    "token_endpoint_auth_methods_supported": ["client_secret_post"],
}
SLACK_SCOPES = {
    "public": ["channels:read", "channels:history", "search:read.public"],
    "private": ["groups:read", "groups:history", "search:read.private"],
    "messages": [
        "im:read",
        "im:history",
        "search:read.im",
        "mpim:read",
        "mpim:history",
        "search:read.mpim",
    ],
    "send": ["chat:write"],
    "upload": ["files:write"],
}


def slack_scopes(row: dict) -> list[str]:
    selected = set((row.get("slack_permissions") or "").split())
    selected.add("public")
    return [
        scope for group, scopes in SLACK_SCOPES.items() if group in selected for scope in scopes
    ]


def slack_tools(scopes) -> frozenset[str]:
    names = {
        "slack_search_public",
        "slack_search_channels",
        "slack_read_channel",
        "slack_read_thread",
    }
    if "search:read.private" in scopes or "search:read.im" in scopes:
        names.add("slack_search_public_and_private")
    if "chat:write" in scopes:
        names.update({"slack_send_message", "slack_schedule_message"})
    if "files:write" in scopes:
        names.update({"slack_get_file_upload_url", "slack_complete_file_upload"})
    return frozenset(names)


def slack_grant_matches(scope: Optional[str], requested: list[str]) -> bool:
    # A broader grant would let read_channel reach conversations the user excluded.
    return set((scope or "").replace(",", " ").split()) == set(requested)


@dataclass(frozen = True)
class Connector:
    id: str
    name: str
    description: str
    url: str
    docs_url: str
    category: str
    auth: str = "oauth"
    token_header: Optional[str] = None
    token_prefix: Optional[str] = None
    token_hint: Optional[str] = None
    token_url: Optional[str] = None
    needs_client: bool = False
    client_hint: Optional[str] = None
    client_env: Optional[tuple[str, str]] = None
    scopes: tuple[str, ...] = ()
    # Google lists write tools even for read-only grants.
    allowed_tools: Optional[frozenset[str]] = None


_popular = partial(Connector, category = "popular")
_work = partial(Connector, category = "work")


def _google(
    id: str,
    name: str,
    description: str,
    scopes: tuple,
    tools: str = "",
) -> Connector:
    service = id.removeprefix("google-")
    return Connector(
        id,
        name,
        description,
        f"https://{service}mcp.googleapis.com/mcp/v1",
        f"https://developers.google.com/workspace/{service}/api/guides/configure-mcp-server",
        "google",
        needs_client = True,
        client_hint = _GOOGLE_CLIENT_HINT,
        client_env = _GOOGLE_ENV,
        scopes = tuple(f"https://www.googleapis.com/auth/{scope}" for scope in scopes),
        allowed_tools = frozenset(tools.split()) or None,
    )


CONNECTORS: tuple[Connector, ...] = (
    _popular(
        "discord",
        "Discord",
        "Read channel messages with a bot.",
        DISCORD_URL,
        "https://docs.discord.com/developers/quick-start/getting-started",
        auth = "token",
        token_header = "Authorization",
        token_prefix = "Bot ",
        token_hint = (
            "Open or create an application. Under Bot, enable Message Content Intent and copy "
            "the bot token. You can add the bot to a server after connecting."
        ),
        token_url = "https://discord.com/developers/applications",
    ),
    _popular(
        "telegram",
        "Telegram",
        "Read recent messages sent to a Telegram bot and reply.",
        TELEGRAM_URL,
        "https://core.telegram.org/bots/features#botfather",
        auth = "token",
        token_header = "Authorization",
        token_prefix = "Bot ",
        token_hint = (
            "Message @BotFather, send /newbot and copy the token it gives you. Then message "
            "your bot or add it to a group: it only sees messages sent after that."
        ),
        token_url = "https://t.me/BotFather",
    ),
    _popular(
        "slack",
        "Slack",
        "Search and read public channels.",
        "https://mcp.slack.com/mcp",
        "https://docs.slack.dev/ai/slack-mcp-server",
        needs_client = True,
        client_env = _SLACK_ENV,
    ),
    _popular(
        "notion",
        "Notion",
        "Search and edit pages and databases.",
        "https://mcp.notion.com/mcp",
        "https://developers.notion.com/docs/mcp",
    ),
    _popular(
        "hubspot",
        "HubSpot",
        "Work with contacts, companies and deals.",
        "https://mcp.hubspot.com",
        "https://developers.hubspot.com/docs/build-with-ai/remote-mcp-server",
        needs_client = True,
        client_hint = _HUBSPOT_CLIENT_HINT,
    ),
    _popular(
        "zapier",
        "Zapier",
        "Run actions across thousands of apps.",
        "https://mcp.zapier.com/api/v1/connect",
        "https://zapier.com/mcp",
    ),
    _popular(
        "github",
        "GitHub",
        "Work with code, issues and pull requests.",
        "https://api.githubcopilot.com/mcp/",
        "https://github.com/github/github-mcp-server",
        auth = "token",
        token_header = "Authorization",
        token_prefix = "Bearer ",
        token_hint = (
            "Choose an owner and repositories. Review the prefilled read access for code, "
            "issues and pull requests, then generate a token."
        ),
        token_url = (
            "https://github.com/settings/personal-access-tokens/new?name=Unsloth+Studio"
            "&description=Read+repository+code%2C+issues+and+pull+requests+in+Unsloth+Studio"
            "&contents=read&issues=read&pull_requests=read&metadata=read"
        ),
    ),
    _popular(
        "huggingface",
        "Hugging Face",
        "Find models, datasets, spaces and papers.",
        "https://huggingface.co/mcp?login",
        "https://huggingface.co/docs/hub/en/hf-mcp-server",
    ),
    _popular(
        "canva",
        "Canva",
        "Create and edit designs.",
        "https://mcp.canva.com/mcp",
        "https://www.canva.dev/docs/connect/canva-mcp-server-setup/",
    ),
    _popular(
        "magic-hour",
        "Magic Hour",
        "Create and edit videos, images and audio.",
        "https://mcp.magichour.ai/",
        "https://docs.magichour.ai/integration/model-context-protocol",
        auth = "token",
        token_header = "Authorization",
        token_prefix = "Bearer ",
        token_hint = "Create an API key in Magic Hour. Creating or editing media uses your Magic Hour credits.",
        token_url = "https://magichour.ai/developer?tab=api-keys",
    ),
    _popular(
        "dropbox",
        "Dropbox",
        "Find, browse and read files in Dropbox.",
        DROPBOX_URL,
        "https://developers.dropbox.com/oauth-guide",
        needs_client = True,
        client_env = ("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "UNSLOTH_DROPBOX_MCP_CLIENT_SECRET"),
        client_hint = (
            "Choose Scoped access, then Full Dropbox for existing files or App folder for a dedicated folder. "
            "In Permissions, enable account_info.read, files.metadata.read and files.content.read. "
            "Submit changes and copy the app key from Settings."
        ),
        scopes = ("account_info.read", "files.metadata.read", "files.content.read"),
    ),
    _google(
        "gmail",
        "Gmail",
        "Read mail and draft replies.",
        ("gmail.readonly", "gmail.drafts"),
        "create_draft update_draft list_drafts get_draft get_thread get_message search_threads"
        " list_labels list_filters",
    ),
    _google(
        "google-drive",
        "Google Drive",
        "Find and read files.",
        ("drive.readonly",),
        "download_file_content get_file_metadata get_file_permissions get_shared_drive_metadata"
        " list_file_revisions list_recent_files list_shared_drives read_file_content search_files",
    ),
    _google(
        "google-calendar",
        "Google Calendar",
        "Check events and availability.",
        ("calendar.readonly",),
        "list_events get_event list_calendars suggest_time search_events",
    ),
    _google("google-sheets", "Google Sheets", "Read and update spreadsheets.", ("spreadsheets",)),
    _google("google-docs", "Google Docs", "Read and edit documents.", ("documents",)),
    _google("google-slides", "Google Slides", "Read and edit presentations.", ("presentations",)),
    _work(
        "atlassian",
        "Atlassian",
        "Find Jira issues and Confluence pages.",
        "https://mcp.atlassian.com/v2/mcp",
        "https://support.atlassian.com/atlassian-rovo-mcp-server/",
    ),
    _work(
        "airtable",
        "Airtable",
        "View and update records.",
        "https://mcp.airtable.com/mcp",
        "https://support.airtable.com/docs/using-the-airtable-mcp-server",
    ),
    _work(
        "intercom",
        "Intercom",
        "Find conversations and contacts.",
        "https://mcp.intercom.com/mcp",
        "https://developers.intercom.com/docs/guides/mcp",
    ),
    _work(
        "webflow",
        "Webflow",
        "Manage sites and CMS collections.",
        "https://mcp.webflow.com/mcp",
        "https://developers.webflow.com/mcp/reference/overview",
    ),
    _work(
        "stripe",
        "Stripe",
        "Look up payments, customers and invoices.",
        "https://mcp.stripe.com",
        "https://docs.stripe.com/mcp",
    ),
    _work(
        "sentry",
        "Sentry",
        "Look into errors, traces and releases.",
        "https://mcp.sentry.dev/mcp",
        "https://docs.sentry.io/product/sentry-mcp/",
    ),
    _work(
        "cloudflare",
        "Cloudflare",
        "Manage Workers, storage and DNS.",
        "https://mcp.cloudflare.com/mcp",
        "https://developers.cloudflare.com/agents/model-context-protocol/mcp-servers-for-cloudflare/",
    ),
    _work(
        "supabase",
        "Supabase",
        "Query and manage databases.",
        "https://mcp.supabase.com/mcp",
        "https://supabase.com/docs/guides/getting-started/mcp",
    ),
    _work(
        "posthog",
        "PostHog",
        "Query analytics, feature flags and errors.",
        "https://mcp.posthog.com/mcp",
        "https://posthog.com/docs/model-context-protocol",
    ),
    _work(
        "linear",
        "Linear",
        "Find and update issues, projects and cycles.",
        "https://mcp.linear.app/mcp",
        "https://linear.app/docs/mcp",
    ),
    _work(
        "monday",
        "monday.com",
        "Work with boards and items.",
        "https://mcp.monday.com/mcp",
        "https://support.monday.com/hc/en-us/articles/28588158981266",
    ),
    _work(
        "clickup",
        "ClickUp",
        "Manage tasks, docs and comments.",
        "https://mcp.clickup.com/mcp",
        "https://developer.clickup.com/docs/connect-an-ai-assistant-to-clickups-mcp-server",
    ),
)

_BY_ID = {connector.id: connector for connector in CONNECTORS}
NATIVE_URLS = frozenset({DROPBOX_URL, DISCORD_URL, TELEGRAM_URL})
_GOOGLE_BY_URL = {entry.url: entry for entry in CONNECTORS if entry.client_env == _GOOGLE_ENV}
_DRAFT_WRITES = frozenset({"create_draft", "update_draft"})
_DRAFT_TOOLS = _DRAFT_WRITES | {"list_drafts", "get_draft"}


# Long Drive tokens get short in-memory refs, scoped to chat, user, grant and listing.
_drive_pages = deque(maxlen = 128)
_drive_pages_lock = threading.Lock()
_DRIVE_PAGE_PREFIX = "studio-page-"


def drive_page_scope(url, tool, args, scope, oauth):
    if (
        url == _BY_ID["google-drive"].url
        and tool in ("search_files", "list_recent_files")
        and scope
        and oauth.get("oauth_session")
        and oauth.get("oauth_scopes")
    ):
        return (
            _account(),
            scope,
            oauth["oauth_session"],
            tool,
            args.get("query"),
            args.get("orderBy"),
        )
    return None


def _remember_drive_page(scope, token: str, file_ids: tuple) -> str:
    ref = _DRIVE_PAGE_PREFIX + secrets.token_hex(5)
    with _drive_pages_lock:
        _drive_pages.append((scope, ref, token, file_ids, time.monotonic() + 900))
    return ref


def resolve_drive_page(scope, args: dict) -> tuple[Optional[dict], tuple]:
    ref = args.get("pageToken")
    if not isinstance(ref, str) or not ref.startswith(_DRIVE_PAGE_PREFIX):
        return args, ()
    with _drive_pages_lock:
        for owner, key, token, file_ids, expiry in reversed(_drive_pages):
            if key == ref and owner == scope and time.monotonic() < expiry:
                return {**args, "pageToken": token}, file_ids
    return None, ()


def _drive_id(row) -> Optional[str]:
    value = row.get("id") if isinstance(row, dict) else None
    return value if isinstance(value, str) and value else None


def drive_search_ids(result) -> tuple[tuple, bool]:
    """File IDs and whether a next page exists, from structured or text-only JSON results."""
    if result is None or getattr(result, "is_error", False):
        return (), False
    data = getattr(result, "structured_content", None)
    if data is None:
        texts = [
            block.text
            for block in getattr(result, "content", None) or ()
            if getattr(block, "type", None) == "text" and isinstance(block.text, str)
        ]
        try:
            data = json.loads(texts[0]) if len(texts) == 1 else None
        except (ValueError, RecursionError):
            data = None
    rows = data.get("files") if isinstance(data, dict) and "error" not in data else None
    if not isinstance(rows, list):
        return (), False
    ids = tuple(_drive_id(row) for row in rows)
    token = data.get("nextPageToken")
    return (ids if all(ids) else ()), isinstance(token, str) and bool(token)


def describe_search_page(
    url: str,
    tool: str,
    structured: Any,
    body: str,
    page_scope = None,
    seen: tuple = (),
) -> str:
    """Keep page counts and Drive continuation tokens ahead of long file metadata."""
    if url == _BY_ID["google-drive"].url and tool in ("search_files", "list_recent_files"):
        provider, key, noun = "Google Drive", "files", "file"
    elif url == _BY_ID["notion"].url and tool == "notion-search":
        provider, key, noun = "Notion", "results", "result"
    else:
        return body

    parsed = None
    if structured is None or key == "files":
        try:
            parsed = json.loads(body)
        except (ValueError, RecursionError):
            pass
        if structured is None:
            structured = parsed
    if not isinstance(structured, dict) or "error" in structured:
        return body
    items = structured.get(key)
    # Drive omits the files field on an empty page; do not infer zero from any other body.
    if key == "files" and not structured and body.strip() == "{}":
        items = []
    if not isinstance(items, list):
        return body
    # Drive puts the token after the files, where a clipped result loses it.
    hint = ""
    if key == "files" and isinstance(parsed, dict) and "error" not in parsed:
        token = parsed.get("nextPageToken")
        if seen and parsed.get("files") == items:
            fresh = [row for row in items if _drive_id(row) not in seen]
            if items and not fresh and token:
                return "Error: Drive repeated this page. Retry the search with a larger pageSize."
            if len(fresh) != len(items):
                items = fresh
                parsed = {**parsed, "files": fresh}
                body = json.dumps(parsed, ensure_ascii = False, separators = (",", ":"))
        if isinstance(token, str) and token:
            page = {"nextPageToken": token, **parsed}
            if page_scope and 32 < len(token) <= 8192:
                ids = ()
                if tool == "search_files":
                    recent = tuple(filter(None, map(_drive_id, items[-128:])))
                    ids = (seen + recent)[-128:]
                page["nextPageToken"] = _remember_drive_page(page_scope, token, ids)
            body = json.dumps(page, ensure_ascii = False, separators = (",", ":"))
            hint = (
                " More files are available. If this page is cut off, retry it with a smaller "
                "pageSize before using nextPageToken as pageToken."
            )
    count = len(items)
    return (
        f"{provider} returned {count} {noun}{'' if count == 1 else 's'} on this page.{hint}\n{body}"
    )


def google_connector(url: str) -> Optional[Connector]:
    return _GOOGLE_BY_URL.get(url)


def scoped_tools(url: str, scope: Optional[str] = None) -> Optional[frozenset[str]]:
    entry = google_connector(url)
    if entry is None or scope is None:
        return entry.allowed_tools if entry else None
    granted = set(scope.split()).intersection(entry.scopes)
    if not granted:
        return frozenset()
    if entry.id == "gmail":
        read, drafts = entry.scopes
        if read not in granted:
            return entry.allowed_tools & _DRAFT_TOOLS
        if drafts not in granted:
            return entry.allowed_tools - _DRAFT_WRITES
    return entry.allowed_tools


def google_approval_handler(entry, tool, session_id, output_callback, cancel_event, config_check):
    from fastmcp.client.elicitation import ElicitResult
    from state import tool_approvals
    from utils.account_context import via_api_key_context

    def active():
        return (cancel_event is None or not cancel_event.is_set()) and (
            config_check is None or config_check()
        )

    async def handle(message, response_type, params, context):
        decline = ElicitResult(action = "decline")
        if (
            getattr(params, "mode", None) != "form"
            or not output_callback
            or via_api_key_context()
            or not active()
            or not message
        ):
            return decline
        schema = params.requested_schema
        properties = schema.get("properties")
        if (
            schema.get("type") != "object"
            or schema.get("required") != ["approval_choice"]
            or not isinstance(properties, dict)
            or set(properties) != {"approval_choice"}
        ):
            return decline
        choice = properties["approval_choice"]
        if not isinstance(choice, dict) or choice.get("type") != "string":
            return decline
        options = choice.get("enum")
        question = choice.get("title", "")
        if (
            not isinstance(options, list)
            or "ALLOW_ONCE" not in options
            or "DENY_ONCE" not in options
            or not isinstance(question, str)
            or len(message) + len(question) > 65536
        ):
            return decline

        approval_id = tool_approvals.new_approval_id()
        preview = {"app": entry.name, "tool": tool, "question": question, "message": message}
        slot = tool_approvals.begin_tool_decision(session_id, approval_id, google_preview = preview)
        try:
            output_callback({"google_approval": approval_id})
            decision = await asyncio.to_thread(
                tool_approvals.wait_tool_decision, slot, approval_id, cancel_event
            )
            if (
                tool_approvals.decision_reason(slot) != tool_approvals.DECISION_ANSWERED
                or decision not in ("allow", "deny")
                or not active()
            ):
                return decline
            choice = "ALLOW_ONCE" if decision == "allow" else "DENY_ONCE"
            return ElicitResult(action = "accept", content = {"approval_choice": choice})
        finally:
            tool_approvals.abort_tool_decision(slot, approval_id)
            slot["event"].set()

    return handle


def get_connector(connector_id: Optional[str]) -> Optional[Connector]:
    return _BY_ID.get(connector_id or "")


def connector_for_row(row: dict) -> Optional[Connector]:
    entry = get_connector(row.get("connector_id"))
    if (
        entry
        and row.get("url") == entry.url
        and bool(row.get("use_oauth")) == (entry.auth == "oauth")
    ):
        return entry
    return None


def env_client(connector: Connector) -> tuple[Optional[str], Optional[str]]:
    if connector.client_env is None:
        return None, None
    client_id_var, secret_var = connector.client_env
    return (
        (os.environ.get(client_id_var) or "").strip() or None,
        (os.environ.get(secret_var) or "").strip() or None,
    )


def is_google(connector_id: Optional[str]) -> bool:
    connector = get_connector(connector_id)
    return connector is not None and connector.client_env == _GOOGLE_ENV


def google_rows(client_id: str, rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if is_google(row.get("connector_id"))
        and connector_for_row(row)
        and row.get("oauth_client_id") == client_id
    ]


def saved_google_secret(client_id: str, rows: list[dict]) -> Optional[str]:
    saved = (row.get("oauth_client_secret") for row in google_rows(client_id, rows))
    return next(filter(None, saved), None)


def saved_client_secret(connector_id: str, client_id: str, rows: list[dict]) -> Optional[str]:
    if is_google(connector_id):
        return saved_google_secret(client_id, rows)
    return next(
        (
            row["oauth_client_secret"]
            for row in rows
            if row.get("oauth_client_secret")
            and row.get("connector_id") == connector_id
            and row.get("oauth_client_id") == client_id
            and connector_for_row(row)
        ),
        None,
    )


def _configured_client(entry: Connector) -> bool:
    key, secret = env_client(entry)
    return bool(key and (secret or entry.id == "dropbox"))


def connector_oauth_kwargs(row: dict) -> dict:
    connector = connector_for_row(row)
    if connector is None or not row.get("use_oauth"):
        return {}
    kwargs: dict[str, Any] = {}
    if connector.id == "slack":
        kwargs["oauth_scopes"] = slack_scopes(row)
    elif connector.scopes:
        kwargs["oauth_scopes"] = list(connector.scopes)
    if not row.get("oauth_client_id") and _configured_client(connector):
        kwargs["oauth_client_id"], kwargs["oauth_client_secret"] = env_client(connector)
    return kwargs


def catalog() -> list[dict]:
    private = ("client_env", "scopes", "allowed_tools")
    return [
        {
            **{key: value for key, value in vars(entry).items() if key not in private},
            "needs_client": entry.needs_client and not _configured_client(entry),
            **({"slack_scopes": SLACK_SCOPES} if entry.id == "slack" else {}),
        }
        for entry in CONNECTORS
    ]


def validate_callback_url(value: str) -> str:
    value = (value or "").strip()
    try:
        parts = urlsplit(value)
    except ValueError:
        raise ValueError("The sign-in return address is not a valid URL.")
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("The sign-in return address must be an http(s) URL.")
    if parts.query or parts.fragment or parts.username or parts.password:
        raise ValueError("The sign-in return address must not carry a query or credentials.")
    if not parts.path.endswith(OAUTH_CALLBACK_PATH):
        raise ValueError(f"The sign-in return address must end with {OAUTH_CALLBACK_PATH}.")
    return value


SIGN_IN_WINDOW_SECONDS = 15 * 60.0
_DISCOVERY_SECONDS = 45.0
_FLOW_KEEP_SECONDS = 15 * 60.0


@dataclass
class SignInFlow:
    server_id: str
    redirect_uri: str
    server_name: str
    id: str = field(default_factory = lambda: secrets.token_urlsafe(16))
    account_id: Optional[str] = field(default_factory = lambda: _account())
    status: str = "starting"
    authorization_url: Optional[str] = None
    error: Optional[str] = None
    tool_count: Optional[int] = None
    state: Optional[str] = None
    created_at: float = field(default_factory = time.monotonic)
    finished_at: Optional[float] = None
    task: Optional[asyncio.Task] = None
    url_ready: asyncio.Event = field(default_factory = asyncio.Event)
    callback: Optional[asyncio.Future] = None
    attempts: int = 0
    fresh: bool = False
    dropbox_code_required: bool = False
    needs_client: bool = False
    signed_in: bool = True
    loading_tools: bool = False

    def public(self) -> dict:
        return {
            "flow_id": self.id,
            "dropbox_code_required": self.dropbox_code_required and self.status == "waiting",
            "server_id": self.server_id,
            "status": self.status,
            "authorization_url": self.authorization_url if self.status == "waiting" else None,
            "error": self.error,
            "needs_client": self.needs_client,
            "tool_count": self.tool_count,
        }

    async def authorize(self, auth, authorization_url: str) -> None:
        from fastmcp.client.auth.oauth import ClientNotFoundError

        self.attempts += 1
        async with auth.httpx_client_factory() as client:
            picker = (
                _with_prompt(authorization_url, "select_account")
                if self.fresh and not self.dropbox_code_required
                else authorization_url
            )
            response = await client.get(picker, follow_redirects = False)
            if picker != authorization_url and _refused(response, self.redirect_uri):
                response = await client.get(authorization_url, follow_redirects = False)
            else:
                authorization_url = picker
        if response.status_code == 400:
            if self.attempts == 1 and getattr(auth, "_static_client_info", None) is None:
                raise ClientNotFoundError(
                    "OAuth client not found - cached credentials may be stale"
                )
            raise RuntimeError(_refusal_text(response, self.server_name))
        if response.status_code >= 500:
            raise RuntimeError(
                f"{self.server_name}'s sign-in page is having problems ({response.status_code}). "
                "Try again in a minute."
            )
        query = parse_qs(urlsplit(authorization_url).query)
        self.state = (query.get("state") or [None])[0]
        self.callback = asyncio.get_running_loop().create_future()
        self.authorization_url = authorization_url
        self.status = "waiting"
        self.url_ready.set()

    async def wait_for_callback(self):
        try:
            return await asyncio.wait_for(asyncio.shield(self.callback), SIGN_IN_WINDOW_SECONDS)
        except asyncio.TimeoutError:
            raise RuntimeError(
                "The sign-in window closed after 15 minutes without an answer. Try again."
            ) from None
        finally:
            if self.status == "waiting":
                self.status = "finishing"


def _refusal_text(response, server_name: str) -> str:
    body = " ".join((response.text or "").split())
    if len(body) > 240:
        body = body[:240] + "..."
    if "redirect" in body.lower():
        return (
            f"{server_name} did not accept Unsloth's return address. If you use your own OAuth "
            f"client, add the redirect URL shown in Unsloth to it. {body}"
        ).strip()
    return f"{server_name} refused the sign-in request. {body}".strip()


def _with_prompt(url: str, value: str) -> str:
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values = True)
    prompts = " ".join(v for k, v in query if k == "prompt").split()
    if value in prompts:
        return url
    query = [(k, v) for k, v in query if k != "prompt"] + [("prompt", " ".join([*prompts, value]))]
    return urlunsplit(parts._replace(query = urlencode(query)))


def _refused(response, redirect_uri: str) -> bool:
    location = response.headers.get("location") or ""
    return response.status_code == 400 or (
        location.startswith(redirect_uri) and "error" in parse_qs(urlsplit(location).query)
    )


class SignInError(Exception):
    pass


_flows: dict[str, SignInFlow] = {}


def _prune() -> None:
    now = time.monotonic()
    for flow_id, flow in list(_flows.items()):
        ended = flow.finished_at is not None and now - flow.finished_at > _FLOW_KEEP_SECONDS
        if ended or now - flow.created_at > SIGN_IN_WINDOW_SECONDS + _FLOW_KEEP_SECONDS:
            _flows.pop(flow_id, None)


def _account() -> Optional[str]:
    from utils.account_context import current_account_id
    return current_account_id()


def get_flow(flow_id: str) -> Optional[SignInFlow]:
    _prune()
    flow = _flows.get(flow_id)
    return flow if flow is not None and flow.account_id == _account() else None


def flow_for_state(state: Optional[str]) -> Optional[SignInFlow]:
    if not state:
        return None
    for flow in _flows.values():
        if flow.state and state.isascii() and secrets.compare_digest(flow.state, state):
            return flow
    return None


def cancel_flow(flow: SignInFlow, reason: str = "cancelled") -> None:
    if flow.status in ("connected", "failed", "cancelled"):
        return
    flow.status = reason
    flow.finished_at = time.monotonic()
    if flow.callback is not None and not flow.callback.done():
        flow.callback.cancel()
    if flow.task is not None and not flow.task.done():
        flow.task.cancel()


def cancel_server_flows(server_id: str) -> None:
    account = _account()
    for flow in list(_flows.values()):
        if flow.server_id == server_id and flow.account_id == account:
            cancel_flow(flow)


def complete_callback(flow: SignInFlow, params: dict[str, str]) -> None:
    from mcp.shared.auth import AuthorizationCodeResult

    if flow.callback is None or flow.callback.done():
        raise SignInError("This sign-in already finished.")
    error = params.get("error")
    if error:
        description = params.get("error_description") or ""
        if error == "access_denied":
            message = f"You declined access to {flow.server_name}."
        elif error == "invalid_scope" and (flow.authorization_url or "").startswith(
            "https://slack.com/"
        ):
            message = (
                "Add the selected user token scopes in the Slack app’s OAuth & Permissions "
                "settings or choose fewer permissions in Studio."
            )
        elif error == "client_user_mismatch" and (flow.authorization_url or "").startswith(
            "https://accounts.google.com/"
        ):
            message = (
                "This Google app is in Personal mode. Sign in with the account that created "
                "the app or set up a personal client with the account you want to connect."
            )
        else:
            message = f"{flow.server_name} returned an error: {error}"
            if description:
                message += f" ({description})"
        flow.callback.set_exception(SignInError(message))
        return
    code = params.get("code")
    if not code:
        flow.callback.set_exception(
            SignInError("The sign-in returned without an authorization code.")
        )
        return
    flow.callback.set_result(
        AuthorizationCodeResult(code = code, state = params.get("state"), iss = params.get("iss"))
    )


async def start_sign_in(
    server: dict, redirect_uri: str, *, fresh: bool, on_connected, retire_grant
) -> SignInFlow:
    from core.inference.mcp_client import (
        clear_oauth_tokens_async,
        connection_error_detail,
        find_error,
        oauth_client_kwargs,
        registration_refused,
        server_unreachable,
        sign_in_required,
    )

    _prune()
    cancel_server_flows(server["id"])
    oauth = {
        k: v
        for k, v in oauth_client_kwargs(server).items()
        if k not in ("oauth_flow", "oauth_callback_host")
    }
    oauth["oauth_session"] = secrets.token_hex(16)

    flow = SignInFlow(
        server_id = server["id"],
        redirect_uri = redirect_uri,
        server_name = server.get("display_name") or "This connector",
        fresh = fresh,
    )
    _flows[flow.id] = flow

    async def run() -> None:
        try:
            tools = await _list_signed_in(server, flow, oauth)
            if flow.status == "cancelled":
                return
            await on_connected(server, tools, oauth["oauth_session"] if flow.signed_in else None)
            flow.tool_count = len(tools)
            flow.status = "connected"
        except asyncio.CancelledError:
            if flow.status not in ("failed", "connected"):
                flow.status = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            if flow.status == "cancelled":
                return
            if cause := find_error(exc, SignInError):
                flow.error = str(cause)
            elif sign_in_required(exc):
                flow.error = "The sign-in did not finish. Try again."
            else:
                logger.warning(
                    "mcp_connectors.sign_in_failed", server_id = server["id"], error = str(exc)
                )
                flow.needs_client = registration_refused(exc)
                if is_google(server.get("connector_id")) and server_unreachable(exc):
                    if flow.loading_tools:
                        reason = (
                            f"Sign-in succeeded, but Studio could not reach {flow.server_name} "
                            "to load its tools."
                        )
                    elif flow.authorization_url:
                        reason = "Studio could not reach Google to finish signing in."
                    else:
                        reason = "Studio could not reach the Google sign-in page."
                    flow.error = f"{reason} Check the network connection and try again."
                else:
                    flow.error = connection_error_detail(
                        exc, server["url"], "Sign-in failed. Try again."
                    )
            flow.status = "failed"
        finally:
            flow.finished_at = time.monotonic()
            flow.url_ready.set()
            if flow.status != "connected":
                await clear_oauth_tokens_async(server["url"], oauth_session = oauth["oauth_session"])
            else:
                await retire_grant(server)

    flow.task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(flow.url_ready.wait(), _DISCOVERY_SECONDS)
    except asyncio.TimeoutError:
        cancel_flow(flow, "failed")
        flow.error = f"{flow.server_name} did not answer in time. Check the address and try again."
    return flow


async def _scoped_sign_in(url: str, flow: SignInFlow, oauth: dict) -> None:
    """Authorize explicitly: SDK discovery on a 401 replaces our scopes with the provider's full list."""

    from mcp.shared.auth import OAuthMetadata
    from core.inference.mcp_client import (
        _managed_mcp_restricted,
        _oauth,
        _public_http_client_factory,
    )

    if not oauth.get("oauth_client_id") or not oauth.get("oauth_client_secret"):
        raise SignInError(f"Set up your {flow.server_name} OAuth client before signing in.")
    auth = _oauth(url, oauth_web = flow, **oauth)
    if _managed_mcp_restricted():
        auth.httpx_client_factory = _public_http_client_factory
    await auth._initialize()
    slack = url == _BY_ID["slack"].url
    if slack:
        auth.context.oauth_metadata = OAuthMetadata(**_SLACK_OAUTH)
    else:
        auth.context.oauth_metadata = OAuthMetadata(
            issuer = "https://accounts.google.com",
            authorization_endpoint = "https://accounts.google.com/o/oauth2/v2/auth",
            token_endpoint = "https://oauth2.googleapis.com/token",
        )

        async def authorize(authorization_url: str):
            await flow.authorize(
                auth, authorization_url + "&access_type=offline&prompt=select_account%20consent"
            )

        auth.context.redirect_handler = authorize
    request = await auth._perform_authorization()
    async with auth.httpx_client_factory() as client:
        response = await client.send(request, follow_redirects = False)
        if slack:
            # Slack can report OAuth errors in an HTTP 200 response.
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict) and payload.get("ok") is False:
                raise SignInError(
                    "Slack could not complete sign-in. Check the client ID, secret, "
                    "user scopes and redirect URL in the Slack app."
                )
        await auth._handle_token_response(response)
    tokens = await auth.token_storage_adapter.get_tokens()
    if slack:
        if tokens is None or not slack_grant_matches(tokens.scope, oauth["oauth_scopes"]):
            raise SignInError(
                "Slack granted different permissions. Check the app’s user scopes, revoke any "
                "previous grant in Slack and sign in again."
            )
    elif tokens is None or scoped_tools(url, tokens.scope) == frozenset():
        raise SignInError("Google did not grant access to this app. Sign in again to allow access.")


async def _list_signed_in(server: dict, flow: SignInFlow, oauth: dict):
    from core.inference.mcp_client import (
        OAUTH_FLOW_WEB,
        list_tools_async,
        oauth_client_kwargs,
        oauth_sign_in_state,
        connection_headers,
        probe_timeout,
    )

    url = server["url"]
    native = url in NATIVE_URLS and connector_for_row(server) is not None
    scoped = is_google(server.get("connector_id")) or server.get("connector_id") == "slack"
    if native:
        from core.inference.mcp_provider_auth import sign_in
        await sign_in(url, flow, oauth)
    elif scoped:
        if not connector_for_row(server):
            raise SignInError("The connector address has changed.")
        await _scoped_sign_in(url, flow, oauth)
    elif (entry := connector_for_row(server)) and entry.needs_client:
        if not oauth.get("oauth_client_id") or not oauth.get("oauth_client_secret"):
            raise SignInError(f"Add your {entry.name} OAuth client before signing in.")
    flow.loading_tools = True
    tools = await list_tools_async(
        url = url,
        headers = connection_headers(server),
        # Consent already happened for scoped and native sign-ins: discovery is a plain probe.
        timeout = probe_timeout(url, True, OAUTH_FLOW_WEB)
        if scoped or native
        else SIGN_IN_WINDOW_SECONDS + _DISCOVERY_SECONDS,
        use_oauth = True,
        **({"oauth_flow": "web"} if scoped or native else {"oauth_web": flow}),
        **oauth,
    )
    if await oauth_sign_in_state(url, **oauth) != "signed_in":
        # Custom servers without sign-in still connect; an existing sign-in is never traded for that.
        if (
            server.get("connector_id")
            or await oauth_sign_in_state(url, **oauth_client_kwargs(server)) == "signed_in"
        ):
            raise SignInError(f"{flow.server_name} answered without asking for a sign-in.")
        flow.signed_in = False
    return tools


async def shutdown_flows() -> None:
    pending = []
    for flow in list(_flows.values()):
        cancel_flow(flow)
        if (
            flow.task
            and not flow.task.done()
            and flow.task.get_loop() is asyncio.get_running_loop()
        ):
            pending.append(flow.task)
    _flows.clear()
    await asyncio.gather(*pending, return_exceptions = True)


def callback_page(title: str, message: str, ok: bool, flow_id: Optional[str], nonce: str) -> str:
    import html
    import json

    payload = json.dumps({"type": "unsloth-mcp-oauth", "flowId": flow_id, "ok": ok})
    color = "#16a34a" if ok else "#dc2626"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{color-scheme:light dark}}
body{{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;background:#fafafa;color:#18181b}}
@media (prefers-color-scheme:dark){{body{{background:#18181b;color:#fafafa}}p{{color:#a1a1aa!important}}}}
main{{max-width:360px;padding:32px;text-align:center}}
.dot{{width:40px;height:40px;border-radius:50%;margin:0 auto 16px;background:{color};opacity:.9}}
h1{{font-size:18px;margin:0 0 6px}}
p{{margin:0;color:#52525b}}
</style></head>
<body><main><div class="dot"></div><h1>{html.escape(title)}</h1><p>{html.escape(message)}</p></main>
<script nonce="{nonce}">
(function(){{var m={payload};
try{{var c=new BroadcastChannel("unsloth-mcp-oauth");c.postMessage(m);c.close();}}catch(e){{}}
try{{if(window.opener)window.opener.postMessage(m,window.location.origin);}}catch(e){{}}
{"setTimeout(function(){window.close();},600);" if ok else ""}
}})();
</script></body></html>"""
