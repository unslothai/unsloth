# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import hashlib
import json
import os
import secrets
import sys
import uuid
from typing import Annotated, Optional
from urllib.parse import urlparse

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from integrations import editors
from integrations import unreal as unreal_tools
from integrations.blender import service as blender
from models.mcp_servers import (
    BlenderSettings,
    BlenderSetup,
    EditorSetup,
    EditorTest,
    McpBuiltinResponse,
    McpPasteRequest,
    McpPasteResult,
    McpPasteServer,
    UnrealToolsInstall,
    UnrealToolsInstallResult,
)

from auth import policy
from auth.authentication import (
    authenticated_via_api_key,
    get_current_subject,
    request_admitted_without_credential,
    require_ui_session_for_local_commands,
)
from core.inference.mcp_client import (
    DEFAULT_OAUTH_CALLBACK_HOST,
    MCP_RESOURCE_TOOL,
    TOOL_CACHE_INVALIDATING_FIELDS,
    restore_tools,
    save_tools,
    UI_RESOURCE_SCHEME,
    McpAccessRefused,
    StdioStderr,
    cache_tools,
    call_tool_structured_sync,
    capture_stdio_stderr,
    get_cached_tools,
    in_failure_cooloff,
    clear_oauth_tokens_async,
    close_mcp_sessions,
    complete_oauth_signin,
    connection_error_detail,
    connection_headers,
    may_be_local,
    allowed_tool_names,
    mcp_server_snapshot_guard,
    disabled_tool_names,
    tool_enabled,
    oauth_account_label,
    oauth_sign_in_state,
    oauth_storage_kwargs,
    sign_in_required,
    OAUTH_FLOW_WEB,
    invalidate_tool_cache,
    is_stdio,
    is_studio_tools,
    join_stdio_command,
    list_tools_async,
    offers_sign_in,
    oauth_client_kwargs,
    oauth_probe_error,
    parse_server_headers,
    parse_stdio_command,
    pending_oauth_signins,
    probe_problem,
    probe_timeout,
    read_resource_sync,
    record_probe_failure,
    serialize_mcp_server_mutation,
    stdio_mcp_disabled_reason,
    stdio_mcp_enabled,
    stdio_probe_error,
    tool_visible_to,
    until_signin,
)
from core.inference import (
    mcp_connectors,
    mcp_local_configs,
    mcp_paste,
    mcp_project_page,
    mcp_start_help,
)
from core.inference.mcp_permissions import (
    ALLOW,
    EVERY_TOOL,
    asks_by_default,
    permissions_json,
    saved_permissions,
)
from core.inference.mcp_config_import import (
    is_oauth_resource,
    parse_mcp_config,
    split_saved_command,
)
from core.inference.mcp_image import image_input_mappings, image_mapping
from models.mcp_servers import (
    BlenderTest,
    McpOauthComplete,
    McpOauthSignin,
    McpServerCreate,
    McpServerImportRequest,
    McpServerImportResult,
    McpServerProbeResult,
    McpServerResponse,
    McpServerTestRequest,
    McpServerUpdate,
    McpStdioCommand,
    McpAuthState,
    McpGoogleApproval,
    McpGoogleClientUpdate,
    McpLocalImportRequest,
    McpLocalTokenUpdate,
    McpLocalScan,
    McpLocalServer,
    McpConnectorResponse,
    McpOAuthFlowResponse,
    McpDropboxCode,
    McpOAuthStart,
    McpStdioDecodeRequest,
    McpStdioEncodeResponse,
    McpUiResourceResponse,
    McpUiToolCallRequest,
    McpUiToolCallResult,
)
from routes.mcp_agent_apps import can_share
from storage import mcp_servers_db
from utils.account_context import current_account_id, is_owner_context
from utils.utils import log_and_http_error

logger = structlog.get_logger(__name__)


def _refuse_writes_without_mcp_permission(
    request: Request, _subject: str = Depends(get_current_subject)
) -> None:
    if request.method not in ("GET", "HEAD", "OPTIONS", "DELETE"):
        policy.refuse_unless_permitted("mcp")


router = APIRouter(dependencies = [Depends(_refuse_writes_without_mcp_permission)])
# Reached without the bearer token; the unguessable state is the secret.
public_router = APIRouter()

# Local commands need a UI session; API keys keep http(s). Not a default: tests call it directly
ViaApiKey = Annotated[bool, Depends(authenticated_via_api_key)]
WithoutCredential = Annotated[bool, Depends(request_admitted_without_credential)]


def _looks_like_command(value: str) -> bool:
    """Whitespace proves a command (a URL cannot hold an unencoded space); no whitespace proves nothing."""
    return any(ch.isspace() for ch in value)


def _normalize_stdio_command(url: str) -> str:
    raw = url or ""
    trimmed = raw.strip()
    if not trimmed:
        raise HTTPException(status_code = 400, detail = "command must not be empty")
    # Trailing whitespace is stripped only on Windows; POSIX quoting protects whitespace
    normalized = raw.lstrip().rstrip(" \t") if sys.platform == "win32" else trimmed
    try:
        parts = parse_stdio_command(normalized)
    except ValueError as exc:
        raise log_and_http_error(
            exc,
            400,
            "Invalid command. Check quoting and try again.",
            event = "mcp_servers.invalid_command",
            log = logger,
        )
    if not parts or not parts[0].strip():
        raise HTTPException(status_code = 400, detail = "command must not be empty")
    if any("\x00" in part for part in parts):
        raise HTTPException(
            status_code = 400,
            detail = "command and arguments must not contain NUL characters",
        )
    if "://" in parts[0]:
        raise HTTPException(
            status_code = 400,
            detail = "Enter an http(s):// URL, or a local command whose "
            "first token is an executable (not a URL).",
        )
    return normalized


def _validate_url(url: str) -> str:
    raw = url or ""
    trimmed = raw.strip()
    if not trimmed:
        raise HTTPException(status_code = 400, detail = "url must not be empty")
    # Syntax only: persisting and running a command stay behind the stdio gate.
    if stdio_mcp_enabled() and is_stdio(trimmed):
        return _normalize_stdio_command(raw)
    parsed = urlparse(trimmed)
    if parsed.scheme not in ("http", "https"):
        if _looks_like_command(trimmed):
            detail = stdio_mcp_disabled_reason()
        else:
            detail = (
                "MCP server address must start with http:// or https:// "
                "(for example https://example.com/mcp)."
            )
        raise HTTPException(status_code = 400, detail = detail)
    if not parsed.netloc:
        raise HTTPException(status_code = 400, detail = "url is missing a host")
    return trimmed


def _http_origin(url: str) -> tuple:
    try:
        parsed = urlparse((url or "").strip())
        scheme = parsed.scheme.lower()
        return (
            scheme,
            (parsed.hostname or "").lower(),
            parsed.port or {"http": 80, "https": 443}.get(scheme),
        )
    except ValueError:
        return (url,)


def _normalize_headers(headers: dict[str, str] | None) -> dict[str, str] | None:
    """Trim header names, drop empties, coerce values to str; None if empty."""
    if not headers:
        return None
    out: dict[str, str] = {}
    for raw_key, value in headers.items():
        key = str(raw_key).strip()
        if key:
            normalized_value = str(value)
            if "\x00" in key or "\x00" in normalized_value:
                raise HTTPException(
                    status_code = 400,
                    detail = "headers and environment variables must not contain NUL characters",
                )
            if "=" in key:
                raise HTTPException(
                    status_code = 400,
                    detail = "header and environment variable names must not contain '='",
                )
            out[key] = normalized_value
    return out or None


def _credential(url: str, headers: dict | None, use_oauth: bool) -> str | list[tuple[str, str]]:
    if use_oauth:
        return "oauth"
    # HTTP header names are case-insensitive; env names and all values stay exact.
    fold = str if is_stdio(url) else str.casefold
    return sorted((fold(str(k)), str(v)) for k, v in (headers or {}).items())


def _image_mappings_active(row: dict) -> bool:
    from core.inference.tools import _enabled_mcp_servers

    # Same servers the model's MCP catalog keeps; a mapping elsewhere could never receive the image.
    if not image_input_mappings(row) or not _enabled_mcp_servers([row]):
        return False
    if is_stdio(row["url"]) and not stdio_mcp_enabled():
        return False
    if not any(tool_enabled(row, mapping.get("tool")) for mapping in image_input_mappings(row)):
        return False
    tools = get_cached_tools(row["id"])
    return tools is None or any(
        image_mapping(row, tool)
        for tool in tools
        if tool_enabled(row, tool.get("name")) and tool_visible_to(tool, "model")
    )


def _oauth_client(
    client_id: str | None, client_secret: str | None
) -> tuple[str | None, str | None]:
    client_id = (client_id or "").strip() or None
    if client_secret and not client_id:
        raise HTTPException(status_code = 400, detail = "oauth_client_secret requires oauth_client_id")
    return client_id, client_secret or None


_MASKED_TOKEN_CONNECTORS = ("discord", "github", "telegram")


def _masked_token(row: dict) -> bool:
    if row.get("connector_id") in _MASKED_TOKEN_CONNECTORS:
        return True
    return bool(
        not row.get("use_oauth")
        and _auth_header(parse_server_headers(row))
        and any(
            mcp_local_configs.same_endpoint(row["url"], entry.url)
            for entry in mcp_connectors.CONNECTORS
            if entry.id in _MASKED_TOKEN_CONNECTORS
        )
    )


def _restore_masked_token(
    row: dict, url: str, use_oauth: bool, headers: dict | None
) -> dict | None:
    # Clients get these rows' Authorization blanked and echo it back on Test and Save.
    if (
        not _masked_token(row)
        or url != row["url"]
        or use_oauth
        or not headers
        or _auth_header(headers) != ""
    ):
        return None
    token = _auth_header(parse_server_headers(row))
    return {**_without_auth(headers), "Authorization": token} if token else None


# Header names are case-insensitive, so a saved "authorization" is the token too.
def _auth_header(headers: dict | None) -> str | None:
    return next((v for k, v in (headers or {}).items() if k.lower() == "authorization"), None)


def _without_auth(headers: dict | None) -> dict:
    return {k: v for k, v in (headers or {}).items() if k.lower() != "authorization"}


def _visible_headers(row: dict, include_headers: bool) -> dict | None:
    if _masked_token(row):
        return (
            {**_without_auth(parse_server_headers(row)), "Authorization": ""}
            if include_headers
            else None
        )
    # A managed editor row's headers carry the editor's capability token, which no client needs.
    if include_headers and row.get("builtin_id") not in editors.EDITORS:
        return parse_server_headers(row) or {}
    return None


def _all_chat_tools_off(row: dict) -> bool:
    # Only a complete catalog can confirm that disabling tools left none for chat.
    disabled = disabled_tool_names(row)
    if not disabled:
        return False
    tools = get_cached_tools(row["id"])
    if tools is None or not getattr(tools, "complete", True):
        return False
    names = {
        tool["name"]
        for tool in tools
        if isinstance(tool, dict) and tool.get("name") and tool_visible_to(tool, "model")
    }
    if getattr(tools, "resources", None):
        names.add(MCP_RESOURCE_TOOL)
    return bool(names & disabled) and not any(tool_enabled(row, name) for name in names)


def _address_without_keys(url: str) -> str:
    if is_stdio(url) or not mcp_local_configs.url_has_credential(url):
        return url
    parts = urlparse(url)
    query = "&".join(
        f"{name}=hidden" if mcp_local_configs.is_credential_header(name) else pair
        for pair in parts.query.split("&")
        for name in (pair.partition("=")[0],)
    )
    host = parts.netloc.rpartition("@")
    netloc = f"hidden@{host[2]}" if host[1] else parts.netloc
    return parts._replace(netloc = netloc, query = query).geturl()


def _row_to_response(row: dict, *, include_headers: bool = True) -> McpServerResponse:
    return McpServerResponse(
        id = row["id"],
        builtin_id = row.get("builtin_id"),
        display_name = row["display_name"],
        url = row["url"] if include_headers else _address_without_keys(row["url"]),
        headers = _visible_headers(row, include_headers) or {},
        is_enabled = bool(row["is_enabled"]),
        use_oauth = bool(row.get("use_oauth")),
        oauth_client_id = row.get("oauth_client_id"),
        has_oauth_client_secret = bool(row.get("oauth_client_secret")),
        oauth_callback_host = row.get("oauth_callback_host"),
        image_input_mappings = image_input_mappings(row),
        image_mappings_active = _image_mappings_active(row),
        connector_id = row.get("connector_id"),
        oauth_flow = row.get("oauth_flow") if row.get("use_oauth") else None,
        slack_permissions = (
            (row.get("slack_permissions") or "").split()
            if row.get("connector_id") == "slack"
            else None
        ),
        disabled_tools = sorted(disabled_tool_names(row)),
        program = mcp_paste.program(row["url"], True) if is_stdio(row["url"]) else None,
        tool_permissions = saved_permissions(row),
        all_chat_tools_off = _all_chat_tools_off(row),
        shared_with_agents = bool(row.get("shared_with_agents")),
        probe_error = probe_problem(row["id"]),
        created_at = row["created_at"],
        updated_at = row["updated_at"],
    )


def _builtin_row(builtin_id: str = "blender"):
    return next(
        (row for row in mcp_servers_db.list_servers() if row.get("builtin_id") == builtin_id), None
    )


def _require_ui_for_studio_tools(via_api_key, no_credential = False) -> None:
    # The row runs Unsloth Studio's own tools as the account, so like a stdio command only a UI session adds it.
    if via_api_key or no_credential:
        raise HTTPException(
            status_code = 403,
            detail = "The Unsloth Studio tools server can only be added from the Unsloth Studio UI, "
            "not with an API key.",
        )


def _require_managed_access(
    via_api_key,
    no_credential,
    *,
    executes = False,
):
    require_ui_session_for_local_commands(via_api_key or no_credential)
    if executes and not stdio_mcp_enabled():
        raise HTTPException(status_code = 400, detail = stdio_mcp_disabled_reason())


def _require_blender_access(via_api_key, no_credential, *, executes: bool) -> None:
    hosted = blender.hosted.configured()
    _require_managed_access(via_api_key, no_credential, executes = executes and not hosted)
    if executes and hosted and not blender.hosted.authorized():
        raise HTTPException(status_code = 403, detail = blender.unavailable_reason())


@router.get("/builtins", response_model = list[McpBuiltinResponse])
def list_builtins(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
    detect: Optional[str] = None,
):
    # Install detection reads the disk (and the registry on Windows): only for the app being set up when asked.
    def wanted(builtin_id: str) -> bool:
        return detect is None or detect == builtin_id

    if via_api_key or no_credential:
        items = [
            blender.catalog_item(detect = wanted("blender")),
            *(editors.catalog_item(key, detect = wanted(key)) for key in editors.EDITORS),
        ]
        for item in items:
            item.available = False
            item.unavailable_reason = f"An authenticated Unsloth Studio UI session is required for {item.display_name} MCP."
        return items
    return [
        blender.catalog_item(_builtin_row(), detect = wanted("blender")),
        *(
            editors.catalog_item(key, _builtin_row(key), detect = wanted(key))
            for key in editors.EDITORS
        ),
    ]


@router.post("/builtins/blender/test", response_model = McpServerProbeResult)
@serialize_mcp_server_mutation
async def test_blender(
    payload: BlenderTest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    _require_blender_access(via_api_key, no_credential, executes = True)
    row = _builtin_row()
    config = blender.config_for(row)
    hosted = blender.hosted.configured()
    consented = bool(config.get("hosted")) == hosted and config.get("consent")
    if not (consented or payload.consent):
        raise HTTPException(
            status_code = 400, detail = "Explicit consent is required before testing Blender MCP."
        )
    settings = (
        blender.settings_for(row)
        if hosted
        else BlenderSettings(port = payload.port, blender_path = payload.blender_path)
    )
    on_tools = None
    saved = bool(row) and blender.settings_for(row) == settings
    if saved:
        on_tools = lambda tools: cache_tools(row["id"], tools)
    result = await blender.probe(settings, on_tools = on_tools)
    if saved and result.blender_path:
        mcp_servers_db.update_server(
            row["id"],
            {"builtin_config_json": json.dumps({**config, "blender_path": result.blender_path})},
        )
        await asyncio.to_thread(close_mcp_sessions, row["url"], parse_server_headers(row))
    return result


@router.put("/builtins/blender", response_model = McpBuiltinResponse)
@serialize_mcp_server_mutation
async def setup_blender(
    payload: BlenderSetup,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    _require_blender_access(via_api_key, no_credential, executes = payload.is_enabled)
    old = _builtin_row()
    config = blender.config_for(old)
    hosted = blender.hosted.configured()
    consented = bool(config.get("hosted")) == hosted and config.get("consent")
    if payload.is_enabled and not (consented or payload.consent):
        raise HTTPException(
            status_code = 400, detail = "Explicit consent is required before enabling Blender MCP."
        )
    settings = (
        blender.settings_for(old)
        if hosted
        else BlenderSettings(port = payload.port, blender_path = payload.blender_path)
    )
    config = {
        **settings.model_dump(),
        "hosted": hosted,
        "consent": bool(consented or payload.consent),
    }
    server_id = old["id"] if old else uuid.uuid4().hex[:16]
    if old:
        mcp_servers_db.update_server(
            server_id, {"builtin_config_json": json.dumps(config), "is_enabled": False}
        )
    else:
        mcp_servers_db.create_server(
            server_id,
            "Blender",
            "",
            is_enabled = False,
            builtin_id = "blender",
            builtin_config_json = json.dumps(config),
        )
    invalidate_tool_cache(server_id)
    if old:
        await asyncio.to_thread(close_mcp_sessions, old["url"], parse_server_headers(old))
    if payload.is_enabled:
        result = await blender.probe(
            settings, check_bridge = False, on_tools = lambda tools: cache_tools(server_id, tools)
        )
        if not result.ok or (hosted and not result.blender_ready):
            raise HTTPException(status_code = 400, detail = result.error or result.blender_error)
        mcp_servers_db.update_server(server_id, {"is_enabled": True})
    return blender.catalog_item(mcp_servers_db.get_server(server_id))


def _editor_or_404(builtin_id: str) -> None:
    if builtin_id not in editors.EDITORS:
        raise HTTPException(status_code = 404, detail = "Unknown managed MCP integration")


def _consented(row, *, hosted: bool) -> bool:
    config = json.loads(row.get("builtin_config_json") or "{}") if row else {}
    return bool(config.get("hosted")) == hosted and bool(config.get("consent"))


def _require_editor_access(builtin_id, via_api_key, no_credential, *, executes: bool) -> None:
    hosted = editors.hosted(builtin_id)
    _require_managed_access(via_api_key, no_credential, executes = executes and not hosted)
    if executes and hosted and (reason := editors.unavailable_reason(builtin_id)):
        raise HTTPException(status_code = 403, detail = reason)


# {editor}, not {builtin_id}: these are owner-only integration slots, not per-account objects.
@router.post("/builtins/{editor}/test", response_model = McpServerProbeResult)
@serialize_mcp_server_mutation
async def test_editor(
    editor: str,
    payload: EditorTest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    builtin_id = editor
    _editor_or_404(builtin_id)
    _require_editor_access(builtin_id, via_api_key, no_credential, executes = True)
    row = _builtin_row(builtin_id)
    name = editors.EDITORS[builtin_id].display_name
    if not (_consented(row, hosted = editors.hosted(builtin_id)) or payload.consent):
        raise HTTPException(
            status_code = 400, detail = f"Explicit consent is required before testing {name} MCP."
        )
    settings = editors.normalize(builtin_id, payload)
    on_tools = None
    if row and editors.settings_for(builtin_id, row) == settings:
        on_tools = lambda tools: cache_tools(row["id"], tools)
    return await editors.probe(builtin_id, settings, on_tools = on_tools)


@router.post("/builtins/unreal/install-tools", response_model = UnrealToolsInstallResult)
def install_unreal_tools(
    payload: UnrealToolsInstall,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    # The editor runs what lands in Content/Python, so this follows the editor-tools gate.
    _require_managed_access(via_api_key, no_credential, executes = True)
    try:
        files = unreal_tools.install(payload.project_path)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code = 400, detail = f"Could not write to the project: {exc}"
        ) from exc
    return UnrealToolsInstallResult(files = files)


@router.put("/builtins/{editor}", response_model = McpBuiltinResponse)
@serialize_mcp_server_mutation
async def setup_editor(
    editor: str,
    payload: EditorSetup,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    builtin_id = editor
    _editor_or_404(builtin_id)
    _require_editor_access(builtin_id, via_api_key, no_credential, executes = payload.is_enabled)
    old = _builtin_row(builtin_id)
    name = editors.EDITORS[builtin_id].display_name
    hosted = editors.hosted(builtin_id)
    consent = _consented(old, hosted = hosted) or payload.consent
    if payload.is_enabled and not consent:
        raise HTTPException(
            status_code = 400, detail = f"Explicit consent is required before enabling {name} MCP."
        )
    settings = editors.normalize(builtin_id, payload)
    config = json.dumps({**settings.model_dump(), "hosted": hosted, "consent": bool(consent)})
    server_id = old["id"] if old else uuid.uuid4().hex[:16]
    if old:
        mcp_servers_db.update_server(
            server_id, {"builtin_config_json": config, "is_enabled": False}
        )
    else:
        mcp_servers_db.create_server(
            server_id, name, "", is_enabled = False, builtin_id = builtin_id, builtin_config_json = config
        )
    invalidate_tool_cache(server_id)
    if old:
        await asyncio.to_thread(close_mcp_sessions, old["url"], parse_server_headers(old))
    if payload.is_enabled:
        result = await editors.probe(
            builtin_id,
            settings,
            check_editor = False,
            on_tools = lambda tools: cache_tools(server_id, tools),
        )
        if not result.ok:
            raise HTTPException(status_code = 400, detail = result.error)
        mcp_servers_db.update_server(server_id, {"is_enabled": True})
    return editors.catalog_item(builtin_id, mcp_servers_db.get_server(server_id))


@router.post("/stdio/decode", response_model = McpStdioCommand)
def decode_stdio_command(
    payload: McpStdioDecodeRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    require_ui_session_for_local_commands(via_api_key)
    if not is_stdio(payload.url.strip()):
        raise HTTPException(status_code = 400, detail = "HTTP(S) MCP servers do not have arguments")
    url = _normalize_stdio_command(payload.url)
    parts = parse_stdio_command(url)
    return McpStdioCommand(command = parts[0], arguments = parts[1:])


@router.post("/stdio/encode", response_model = McpStdioEncodeResponse)
def encode_stdio_command(
    payload: McpStdioCommand,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    require_ui_session_for_local_commands(via_api_key)
    command = payload.command.strip()
    if not command:
        raise HTTPException(status_code = 400, detail = "command must not be empty")
    if "://" in command:
        raise HTTPException(
            status_code = 400,
            detail = "command must be a local executable, not a URL",
        )
    url = join_stdio_command([command, *payload.arguments])
    _normalize_stdio_command(url)
    return McpStdioEncodeResponse(url = url)


# FastAPI offloads sync reads; mutations stay on-loop to preserve atomic sequences.
@router.get("/", response_model = list[McpServerResponse])
def list_mcp_servers(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    rows = mcp_servers_db.list_servers()
    if via_api_key or no_credential:
        # url/headers hold argv/env secrets; blanking url allows bogus commands on update.
        rows = [row for row in rows if not may_be_local(row)]
    return [
        _row_to_response(row, include_headers = not (via_api_key or no_credential)) for row in rows
    ]


@router.get("/research-tools")
async def list_research_search_tools(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    from core.inference.tools import mcp_search_tools
    tools = await mcp_search_tools(include_stdio = not (via_api_key or no_credential))
    return [
        {key: tool[key] for key in ("serverId", "serverName", "tool", "description")}
        for tool in tools
    ]


def _replace_pending(name: str, url: str, connector_id: str | None) -> None:
    for row in mcp_servers_db.list_servers():
        if (
            row.get("pending_setup")
            and not row.get("oauth_session")
            and row["created_at"] == row["updated_at"]
            and (row["display_name"], row["url"], row.get("connector_id"))
            == (name, url, connector_id)
        ):
            mcp_connectors.cancel_server_flows(row["id"])
            mcp_servers_db.delete_server(row["id"])
            invalidate_tool_cache(row["id"])


@router.post("/", response_model = McpServerResponse, status_code = 201)
@serialize_mcp_server_mutation
async def create_mcp_server(
    payload: McpServerCreate,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    display_name = (payload.display_name or "").strip()
    if not display_name:
        raise HTTPException(status_code = 400, detail = "display_name must not be empty")
    url = _validate_url(payload.url)
    if is_stdio(url):
        require_ui_session_for_local_commands(via_api_key)
    if is_studio_tools(url):
        _require_ui_for_studio_tools(via_api_key, no_credential)
    headers = _normalize_headers(payload.headers)
    # OAuth is HTTP-only; a stale flag would push stdio probes onto the 305s OAuth timeout.
    use_oauth = payload.use_oauth and not is_stdio(url)
    client_id, client_secret = (
        _oauth_client(payload.oauth_client_id, payload.oauth_client_secret)
        if use_oauth
        else (None, None)
    )
    connector_id = payload.connector_id or None
    if connector_id is not None and mcp_connectors.get_connector(connector_id) is None:
        raise HTTPException(status_code = 400, detail = f"Unknown connector {connector_id!r}")
    if connector_id and not mcp_connectors.connector_for_row(
        {"connector_id": connector_id, "url": url, "use_oauth": use_oauth}
    ):
        raise HTTPException(status_code = 400, detail = "Connector URL or authentication mismatch")
    if connector_id and use_oauth and payload.oauth_flow != OAUTH_FLOW_WEB:
        raise HTTPException(status_code = 400, detail = "Use web sign-in for catalog connectors")
    if payload.slack_permissions is not None and connector_id != "slack":
        raise HTTPException(status_code = 400, detail = "Slack permissions require a Slack connector")
    custom_oauth = use_oauth and connector_id is None
    if payload.oauth_resource is not None and not is_oauth_resource(payload.oauth_resource):
        raise HTTPException(status_code = 400, detail = "Invalid OAuth resource")
    if use_oauth and client_id and not client_secret and connector_id:
        client_secret = mcp_connectors.saved_client_secret(
            connector_id, client_id, mcp_servers_db.list_servers()
        )

    if payload.pending_setup:
        if not use_oauth or payload.oauth_flow != OAUTH_FLOW_WEB:
            raise HTTPException(status_code = 400, detail = "Only web sign-in can be pending.")
        _replace_pending(display_name, url, connector_id)
    server_id = uuid.uuid4().hex[:16]
    mcp_servers_db.create_server(
        id = server_id,
        display_name = display_name,
        pending_setup = ("on" if payload.is_enabled else "off") if payload.pending_setup else None,
        disabled_tools_json = _disabled_tools_json(payload.disabled_tools),
        allowed_tools_json = json.dumps(payload.allowed_tools)
        if payload.allowed_tools is not None
        else None,
        url = url,
        headers_json = json.dumps(headers) if headers else None,
        is_enabled = payload.is_enabled and not payload.pending_setup,
        use_oauth = use_oauth,
        image_input_mappings_json = _mappings_json(payload.image_input_mappings),
        oauth_client_id = client_id,
        oauth_client_secret = client_secret,
        oauth_callback_host = payload.oauth_callback_host if use_oauth else None,
        connector_id = connector_id,
        slack_permissions = _slack_permissions(payload.slack_permissions),
        oauth_flow = payload.oauth_flow if use_oauth else None,
        oauth_scopes_json = json.dumps(payload.oauth_scopes)
        if custom_oauth and payload.oauth_scopes
        else None,
        oauth_resource = payload.oauth_resource if custom_oauth else None,
    )
    return _row_to_response(mcp_servers_db.get_server(server_id))


def _slack_permissions(names) -> str | None:
    # Empty and pre-permission rows both mean public channel reads only.
    return " ".join(sorted(set(names))) if names else None


def _disabled_tools_json(names) -> str | None:
    names = sorted(set(names or ()))
    return json.dumps(names) if names else None


def _mappings_json(mappings) -> str:
    return json.dumps([mapping.model_dump() for mapping in mappings or []])


def _changes_from_payload(payload: McpServerUpdate) -> dict:
    sent = payload.model_fields_set
    changes: dict = {}

    if "display_name" in sent:
        name = (payload.display_name or "").strip()
        if not name:
            raise HTTPException(status_code = 400, detail = "display_name must not be empty")
        changes["display_name"] = name
    if "url" in sent:
        changes["url"] = _validate_url(payload.url or "")
    if "headers" in sent:
        headers = _normalize_headers(payload.headers)
        changes["headers_json"] = json.dumps(headers) if headers else None
    if "is_enabled" in sent:
        if payload.is_enabled is None:
            raise HTTPException(status_code = 400, detail = "is_enabled must be true or false")
        changes["is_enabled"] = payload.is_enabled
    if "use_oauth" in sent:
        if payload.use_oauth is None:
            raise HTTPException(status_code = 400, detail = "use_oauth must be true or false")
        changes["use_oauth"] = payload.use_oauth
    if "image_input_mappings" in sent:
        changes["image_input_mappings_json"] = _mappings_json(payload.image_input_mappings)
    if "oauth_client_id" in sent:
        changes["oauth_client_id"] = (payload.oauth_client_id or "").strip() or None
    if "oauth_client_secret" in sent:
        changes["oauth_client_secret"] = payload.oauth_client_secret or None
    if "oauth_callback_host" in sent:
        changes["oauth_callback_host"] = payload.oauth_callback_host or DEFAULT_OAUTH_CALLBACK_HOST
    if "oauth_flow" in sent:
        changes["oauth_flow"] = payload.oauth_flow
    if "disabled_tools" in sent:
        changes["disabled_tools_json"] = _disabled_tools_json(payload.disabled_tools)
    # stdio is OAuth-less: drop a stale OAuth flag when switching to a command.
    if "url" in changes and is_stdio(changes["url"]):
        changes["use_oauth"] = False
    if changes.get("use_oauth") is False:
        changes["oauth_client_id"] = changes["oauth_client_secret"] = None
        changes["oauth_callback_host"] = None
        changes["oauth_flow"] = None
    return changes


def _has_legacy_grant_user(server_id: str, url: str) -> bool:
    return any(
        row["id"] != server_id
        and row.get("use_oauth")
        and not oauth_storage_kwargs(row)
        and row["url"].rstrip("/") == url.rstrip("/")
        for row in mcp_servers_db.list_servers()
    )


async def _close_server_sessions(server: dict) -> None:
    # Distinct web grants can share the same endpoint, headers and chat scope.
    await asyncio.to_thread(
        close_mcp_sessions,
        server["url"],
        parse_server_headers(server),
        **oauth_storage_kwargs(server),
    )


async def _retire_oauth_grant(server: dict) -> None:
    storage = oauth_storage_kwargs(server)
    if not storage and _has_legacy_grant_user(server["id"], server["url"]):
        return
    await clear_oauth_tokens_async(server["url"], **storage)


def _validated_edits(
    old: dict, payload: McpServerUpdate, via_api_key: bool, no_credential: bool
) -> dict:
    if (via_api_key or no_credential) and payload.url == _address_without_keys(old["url"]):
        payload.url = old["url"]
    changes = _changes_from_payload(payload)
    if payload.tool_permissions is not None:
        if via_api_key or no_credential:
            raise HTTPException(
                status_code = 403, detail = "Choose what an app may do in the Unsloth app itself."
            )
        changes["tool_permissions_json"] = permissions_json(
            {**saved_permissions(old), **payload.tool_permissions}
        )
    if payload.shared_with_agents is not None:
        if via_api_key or no_credential:
            raise HTTPException(
                status_code = 403, detail = "Share an app with agents in the Unsloth app itself."
            )
        changes["shared_with_agents"] = "1" if payload.shared_with_agents else None
    if payload.disable_tools or payload.enable_tools:
        if "disabled_tools" in payload.model_fields_set:
            raise HTTPException(status_code = 400, detail = "Use either a tool list or tool changes.")
        disabled = (disabled_tool_names(old) - set(payload.enable_tools)) | set(
            payload.disable_tools
        )
        changes["disabled_tools_json"] = _disabled_tools_json(disabled)
    restored = _restore_masked_token(
        old,
        changes.get("url", old["url"]),
        changes.get("use_oauth", old["use_oauth"]),
        _normalize_headers(payload.headers),
    )
    if restored is not None:
        changes["headers_json"] = json.dumps(restored)
    if old.get("builtin_id"):
        _require_managed_access(via_api_key, no_credential)
        turned_off = payload.model_fields_set == {"is_enabled"} and payload.is_enabled is False
        if not turned_off and payload.model_fields_set != {"tool_permissions"}:
            raise HTTPException(
                status_code = 400,
                detail = "Use the managed integration setup to configure or enable this server.",
            )
    if old.get("connector_id") and not mcp_connectors.connector_for_row({**old, **changes}):
        changes["connector_id"] = None
        changes.setdefault("oauth_client_id", None)
        changes.setdefault("oauth_client_secret", None)
        if old.get("connector_id") in _MASKED_TOKEN_CONNECTORS:
            changes.setdefault("headers_json", None)
        if old.get("connector_id") == "slack":
            changes["slack_permissions"] = None
    if "slack_permissions" in payload.model_fields_set:
        if changes.get("connector_id", old.get("connector_id")) != "slack":
            raise HTTPException(
                status_code = 400, detail = "Slack permissions require a Slack connector"
            )
        changes["slack_permissions"] = _slack_permissions(payload.slack_permissions)
    if old.get("oauth_flow") == OAUTH_FLOW_WEB and changes.get("use_oauth", old.get("use_oauth")):
        if "oauth_flow" in changes and not changes["oauth_flow"]:
            raise HTTPException(
                status_code = 400, detail = "Disable OAuth before changing sign-in mode."
            )
    # Only OAuth rows hold a host.
    if not changes.get("use_oauth", old.get("use_oauth")):
        if "oauth_callback_host" in changes:
            changes["oauth_callback_host"] = None
    elif not changes.get("oauth_callback_host", old.get("oauth_callback_host")):
        changes["oauth_callback_host"] = DEFAULT_OAUTH_CALLBACK_HOST
    # All Settings sends use_oauth on every save, a rename too.
    switched_off = old.get("use_oauth") and changes.get("use_oauth") is False
    if changes.get("url", old["url"]) != old["url"] or switched_off:
        changes["oauth_scopes_json"] = None
        changes["oauth_resource"] = None
    client_id = changes.get("oauth_client_id", old.get("oauth_client_id"))
    # A secret belongs to one client at one origin: a new client ID or URL drops it unless replaced.
    if "oauth_client_secret" not in changes and (
        client_id != old.get("oauth_client_id") or changes.get("url", old["url"]) != old["url"]
    ):
        changes["oauth_client_secret"] = None
    _oauth_client(client_id, changes.get("oauth_client_secret", old.get("oauth_client_secret")))
    if not changes:
        raise HTTPException(status_code = 400, detail = "No fields to update")
    # Check both directions before any side effect; API keys must not repoint http rows or edit stdio env
    if may_be_local(old) or is_stdio(changes.get("url", old["url"])):
        require_ui_session_for_local_commands(via_api_key)
    # Repointing either way; plain edits such as is_enabled stay open to API keys, as for any http row.
    if "url" in changes and (is_studio_tools(old["url"]) or is_studio_tools(changes["url"])):
        _require_ui_for_studio_tools(via_api_key, no_credential)
    # On transport switch with no new headers, drop old ones so env secrets are not sent as HTTP headers
    if (
        "url" in changes
        and is_stdio(changes["url"]) != is_stdio(old["url"])
        and "headers_json" not in changes
    ):
        changes["headers_json"] = None
    # Saved headers belong to one origin: repointing an http row elsewhere drops them unless resent.
    if (
        "url" in changes
        and "headers_json" not in changes
        and not is_stdio(old["url"])
        and not is_stdio(changes["url"])
        and _http_origin(changes["url"]) != _http_origin(old["url"])
    ):
        changes["headers_json"] = None
    moved = changes.get("url", old["url"]) != old["url"]
    if (
        moved
        and (is_stdio(changes["url"]) or _http_origin(changes["url"]) != _http_origin(old["url"]))
        and payload.tool_permissions is None
    ):
        changes["tool_permissions_json"] = permissions_json(
            {name: c for name, c in saved_permissions(old).items() if c != ALLOW}
        )
    turned_on = (changes.get("is_enabled") and not old["is_enabled"]) or (
        disabled_tool_names(old) - disabled_tool_names({**old, **changes})
    )
    if moved or (turned_on and (via_api_key or no_credential)):
        changes.setdefault("shared_with_agents", None)
    if changes.keys() & set(mcp_servers_db.SECRET_COLUMNS):
        mcp_servers_db.require_readable(old)
    return changes


@router.put("/{server_id}", response_model = McpServerResponse)
@serialize_mcp_server_mutation
async def update_mcp_server(
    server_id: str,
    payload: McpServerUpdate,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
    request: Request = None,
):
    old = mcp_servers_db.get_server(server_id)
    if not old:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if payload.shared_with_agents and not can_share(payload.url or old["url"], request):
        raise HTTPException(status_code = 400, detail = "Agents can only use web-based apps.")
    return await _apply_server_update(old, payload, via_api_key, no_credential)


async def _apply_server_update(old, payload, via_api_key, no_credential):
    server_id = old["id"]
    changes = _validated_edits(old, payload, via_api_key, no_credential)
    changed = {
        k for k in changes.keys() & TOOL_CACHE_INVALIDATING_FIELDS if changes[k] != old.get(k)
    }
    if changed & {"url", "headers_json", "use_oauth"}:
        changes["sign_in_unchecked"] = None
    if changed - {"is_enabled"}:
        mcp_connectors.cancel_server_flows(server_id)
    # Clear persisted OAuth tokens when the URL, the OAuth flag or the client changes
    if bool(old.get("use_oauth")) and (
        ("url" in changes and changes["url"] != old["url"])
        or changes.get("use_oauth") is False
        or "slack_permissions" in changed
        or any(
            changes.get(k, old.get(k)) != old.get(k)
            for k in ("oauth_client_id", "oauth_client_secret", "oauth_callback_host", "oauth_flow")
        )
    ):
        await _retire_oauth_grant(old)
        changes["oauth_session"] = None
        # Keep the local callback, but don't pick up another legacy row's URL grant.
        if (
            changes.get("use_oauth", True)
            and changes.get("oauth_flow", old.get("oauth_flow")) != OAUTH_FLOW_WEB
            and _has_legacy_grant_user(server_id, changes.get("url", old["url"]))
        ):
            changes["oauth_session"] = secrets.token_hex(16)
        # That await hands the loop to other requests.
        current = mcp_servers_db.get_server(server_id)
        if current is not None and (
            may_be_local(current) or is_stdio(changes.get("url", current["url"]))
        ):
            require_ui_session_for_local_commands(via_api_key)
    if old.get("pending_setup"):
        mcp_connectors.cancel_server_flows(server_id)
        changes["pending_setup"] = None
    mcp_servers_db.update_server(server_id, changes)
    if changed - {"is_enabled"}:
        invalidate_tool_cache(server_id)
    if changed:
        # Narrowed by env: another row sharing the command with a different env keeps its sessions.
        await _close_server_sessions(old)
    return _row_to_response(
        mcp_servers_db.get_server(server_id), include_headers = not (via_api_key or no_credential)
    )


@router.delete("/{server_id}", status_code = 204)
@serialize_mcp_server_mutation
async def delete_mcp_server(
    server_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    if_updated_at: str | None = None,
):
    old = mcp_servers_db.get_server(server_id)
    if not old:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if if_updated_at is not None and if_updated_at != old["updated_at"]:
        raise HTTPException(status_code = 412, detail = "The MCP server changed during sign-in.")
    if old.get("builtin_id"):
        raise HTTPException(
            status_code = 400, detail = "Managed integrations cannot be deleted; disable them instead."
        )
    # Same rule as update: an API key cannot touch a stdio row.
    if may_be_local(old):
        require_ui_session_for_local_commands(via_api_key)
    mcp_connectors.cancel_server_flows(server_id)
    if old.get("use_oauth"):
        await _retire_oauth_grant(old)
    mcp_servers_db.delete_server(server_id)
    invalidate_tool_cache(server_id)
    await _close_server_sessions(old)


async def _forget_app_data(server: dict) -> None:
    saved = saved_permissions(server)
    # An approval card's "Always allow" is saved as that tool's permission.
    kept = {tool: choice for tool, choice in saved.items() if choice != ALLOW or tool == EVERY_TOOL}
    if kept != saved:
        mcp_servers_db.update_server(
            server["id"], {"tool_permissions_json": permissions_json(kept)}
        )
    mcp_servers_db.save_tools(server, None)
    invalidate_tool_cache(server["id"])
    await _close_server_sessions(server)


def _only_from_the_app(via_api_key: bool) -> None:
    if via_api_key:
        raise HTTPException(status_code = 403, detail = "Clear app data in the Unsloth app itself.")


@router.post("/clear-data", status_code = 204)
@serialize_mcp_server_mutation
async def clear_all_mcp_data(
    current_subject: str = Depends(get_current_subject), via_api_key: ViaApiKey = False
):
    _only_from_the_app(via_api_key)
    for server in mcp_servers_db.list_servers():
        await _forget_app_data(server)


@router.post("/{server_id}/clear-data", status_code = 204)
@serialize_mcp_server_mutation
async def clear_mcp_server_data(
    server_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    _only_from_the_app(via_api_key)
    server = mcp_servers_db.get_server(server_id)
    if not server:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    await _forget_app_data(server)


def _tool_summary(tool: dict) -> dict:
    notes = tool.get("annotations")
    notes = notes if isinstance(notes, dict) else {}

    def hint(*names):
        return next((notes[name] for name in names if notes.get(name) is not None), None)

    return {
        "title": tool.get("title") or hint("title"),
        "description": tool.get("description") or "",
        "readOnly": bool(hint("readOnlyHint", "read_only_hint")),
        "destructive": bool(hint("destructiveHint", "destructive_hint")),
    }


def _asks_by_default(server_id: str, tool_name: str, tool: Optional[dict]) -> bool:
    from core.inference.tools import is_high_risk_tool_call
    name = f"mcp__{server_id}__{tool_name}"
    return asks_by_default(name, tool_name, tool, {}, lambda: is_high_risk_tool_call(name, {}))


@router.get("/{server_id}/tools")
def list_mcp_server_tools(
    server_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    permissions: bool = False,
):
    server = mcp_servers_db.get_server(server_id)
    if not server:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if may_be_local(server):
        require_ui_session_for_local_commands(via_api_key)
    restore_tools(server)
    tools = get_cached_tools(server_id)
    if tools is None:
        raise HTTPException(status_code = 409, detail = "Refresh this server's tools first")
    allowed = allowed_tool_names(server)
    listed = [
        {
            "name": tool["name"],
            "inputSchema": tool.get("inputSchema") or tool.get("input_schema"),
            **_tool_summary(tool),
            "changes": _asks_by_default(server_id, tool["name"], tool),
        }
        for tool in tools
        if isinstance(tool, dict)
        and isinstance(tool.get("name"), str)
        and (allowed is None or tool["name"] in allowed)
        and (tool_visible_to(tool, "model") or (permissions and tool_visible_to(tool, "app")))
    ]
    if (
        permissions
        and getattr(tools, "resources", None)
        and (allowed is None or MCP_RESOURCE_TOOL in allowed)
    ):
        if not any(tool["name"] == MCP_RESOURCE_TOOL for tool in listed):
            asks = _asks_by_default(server_id, MCP_RESOURCE_TOOL, None)
            listed.append({"name": MCP_RESOURCE_TOOL, "readOnly": True, "changes": asks})
    return listed


@router.post("/{server_id}/refresh", response_model = McpServerProbeResult)
async def refresh_mcp_server_tools(
    server_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    server = mcp_servers_db.get_server(server_id)
    if not server:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if server.get("builtin_id"):
        raise HTTPException(
            status_code = 400,
            detail = f"Use the managed integration Test action to check {server['display_name']} readiness.",
        )
    # Refresh uses the stored address.
    if may_be_local(server):
        require_ui_session_for_local_commands(via_api_key)
        if not stdio_mcp_enabled():
            raise HTTPException(status_code = 400, detail = stdio_mcp_disabled_reason())

    return await _answer_before_signin(_refresh_tools(server_id, server))


async def _switched_to_sign_in(server: dict, refusal: McpAccessRefused) -> bool:
    if not server.get("sign_in_unchecked"):
        return False
    if not await offers_sign_in(server["url"], refusal, probe_timeout(server["url"], False)):
        return False
    # An edit or another check may have settled it meanwhile.
    current = mcp_servers_db.get_server(server["id"])
    if current is None or not current["sign_in_unchecked"]:
        return False
    mcp_servers_db.update_server(
        server["id"],
        {"use_oauth": True, "oauth_flow": OAUTH_FLOW_WEB, "sign_in_unchecked": None},
    )
    invalidate_tool_cache(server["id"])
    return True


async def _refresh_tools(server_id: str, server: dict) -> McpServerProbeResult:
    use_oauth = bool(server.get("use_oauth"))
    stderr = StdioStderr()
    try:
        with capture_stdio_stderr(server["url"], stderr):
            tools = await list_tools_async(
                url = server["url"],
                headers = connection_headers(server),
                timeout = probe_timeout(server["url"], use_oauth, server.get("oauth_flow")),
                use_oauth = use_oauth,
                **oauth_client_kwargs(server),
            )
    except Exception as exc:  # noqa: BLE001 - surface transport+timeout errors to UI
        if (needs_sign_in := sign_in_required(exc)) is not None:
            logger.info("mcp_servers.refresh_needs_sign_in", server_id = server_id)
            return McpServerProbeResult(ok = False, error = str(needs_sign_in), sign_in_required = True)
        if isinstance(exc, McpAccessRefused) and await _switched_to_sign_in(server, exc):
            return McpServerProbeResult(
                ok = False,
                access_refused = True,
                error = "This app needs you to sign in.",
                sign_in_required = True,
            )
        logger.error(
            "mcp_servers.refresh_failed",
            server_id = server_id,
            error = str(exc),
            stderr = stderr.tail or None,
            exc_info = True,
        )
        detail = stdio_probe_error(
            server["url"], connection_error_detail(exc, server["url"]), stderr
        )
        current = mcp_servers_db.get_server(server_id)
        if current is not None and not any(
            current.get(k) != server.get(k) for k in TOOL_CACHE_INVALIDATING_FIELDS
        ):
            # Start the cool-off so the next send does not re-hang; a row changed mid-probe must not be parked
            record_probe_failure(server_id, use_oauth, exc, detail)
        local_callback = use_oauth and server.get("oauth_flow") != OAUTH_FLOW_WEB
        return McpServerProbeResult(
            ok = False,
            access_refused = isinstance(exc, McpAccessRefused),
            error = oauth_probe_error(detail, exc, local_callback),
        )

    current = mcp_servers_db.get_server(server_id)
    if current is not None and not any(
        current.get(k) != server.get(k) for k in TOOL_CACHE_INVALIDATING_FIELDS
    ):
        cache_tools(server_id, tools)
        save_tools(server, tools)
    allowed = allowed_tool_names(server)
    return McpServerProbeResult(
        ok = True,
        tool_count = sum(1 for tool in tools if allowed is None or tool.get("name") in allowed),
        discord_app = getattr(tools, "discord_app", None),
        telegram_webhook = getattr(tools, "telegram_webhook", False),
    )


@router.post("/import", response_model = McpServerImportResult)
async def import_mcp_servers(
    payload: McpServerImportRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    """Bulk-register servers from a standard mcpServers JSON config (issue
    #5936). Entries ride the create path's validation and stdio gate. An entry
    is skipped when a server on its url has its name or its credential (headers,
    env for stdio, or OAuth), or hides its headers from this caller, so
    re-importing adds nothing while separate accounts on one endpoint import.
    One bad entry never 400s the whole batch -- failures are reported per
    entry."""
    env = os.environ if _may_read_this_computer(via_api_key, no_credential) else None
    entries, errors = parse_mcp_config(payload.config, env)
    asked = await asyncio.gather(*map(_asks_for_sign_in, entries))
    return _import_config(
        payload.config,
        via_api_key,
        no_credential,
        env,
        resolved = (entries, errors),
        sign_in = [entry for entry, asks in zip(entries, asked) if asks],
        replace = payload.replace,
    )


async def _asks_for_sign_in(entry) -> bool:
    url = entry.url
    if entry.use_oauth or not mcp_local_configs.uses_oauth(entry):
        return False
    # A "url" that is really a command must never run here.
    if is_stdio(url) or is_studio_tools(url) or mcp_local_configs.url_has_credential(url):
        return False
    # GitHub answers 401 but has no client registration, so its sign-in cannot succeed.
    if mcp_local_configs.is_token_app(url):
        return False
    # Google lists its tools without a login, so a probe cannot tell.
    if mcp_local_configs.connector(entry):
        return True
    # Nobody has seen the address yet: a value from this computer waits for Refresh or the switch.
    if entry.from_env or not entry.is_enabled:
        entry.sign_in_unchecked = True
        return False
    timeout = probe_timeout(url, False)
    try:
        headers = _normalize_headers(entry.headers)
        await list_tools_async(url = url, headers = headers, timeout = timeout)
    except McpAccessRefused as exc:
        return await offers_sign_in(url, exc, timeout)
    except Exception:  # noqa: BLE001
        return False
    return False


def _may_read_this_computer(via_api_key: bool, no_credential: bool) -> bool:
    return not (via_api_key or no_credential) and is_owner_context() and stdio_mcp_enabled()


def _saved_identities(
    no_credential: bool,
    *,
    via_api_key: bool = False,
    rows = None,
):
    seen = []
    for row in rows if rows is not None else mcp_servers_db.list_servers():
        if row.get("pending_setup"):
            continue
        visible = _visible_headers(row, include_headers = not no_credential)
        if _masked_token(row):
            visible = None
            if not (no_credential or via_api_key) and is_owner_context():
                visible = parse_server_headers(row) or {}
        oauth = bool(row.get("use_oauth")) and not is_stdio(row["url"])
        credential = None if visible is None else _credential(row["url"], visible, oauth)
        seen.append((row["display_name"], row["url"], credential))
        if split := split_saved_command(row["url"]):
            seen.append((row["display_name"], split, credential))
    return seen


def _import_name(name, project):
    return f"{name} · {project}" if project else name


def _matches_import_url(saved: str, url: str, provider) -> bool:
    return saved == url or (
        provider is not None and mcp_local_configs.same_endpoint(saved, provider.url)
    )


def _already_saved(seen, name, url, credential, *, local: bool, provider):
    named_grant = local and credential == "oauth"
    return any(
        _matches_import_url(seen_url, url, provider)
        and (
            seen_name == name or seen_cred is None or (not named_grant and seen_cred == credential)
        )
        for seen_name, seen_url, seen_cred in seen
    )


def _same_server(name: str, url: str, credential) -> dict | None:
    rows = [
        r for r in mcp_servers_db.list_servers() if (r["display_name"], r["url"]) == (name, url)
    ]
    if len(rows) != 1 or credential == "oauth" or rows[0].get("use_oauth"):
        return None
    saved = _credential(url, parse_server_headers(rows[0]) or {}, False)
    return rows[0] if saved != credential else None


def _import_config(
    config: dict,
    via_api_key: bool,
    no_credential: bool,
    env,
    web_sign_in: bool = False,
    selection: McpLocalImportRequest | None = None,
    resolved = None,
    sign_in = (),
    replace: bool = False,
) -> McpServerImportResult:
    entries, errors = resolved if resolved is not None else parse_mcp_config(config, env)
    created: list[McpServerResponse] = []
    skipped: list[str] = []
    changed: list[str] = []
    updated: list[str] = []
    notes: list[str] = []
    seen = _saved_identities(no_credential, via_api_key = via_api_key)
    project = config.get("project") if web_sign_in else None

    for entry in entries:
        try:
            url = _validate_url(entry.url)
            # Checked per entry: an API-key import of a mixed config still creates http entries, reports stdio.
            if is_stdio(url):
                require_ui_session_for_local_commands(via_api_key)
            if is_studio_tools(url):
                _require_ui_for_studio_tools(via_api_key, no_credential)
            headers = _normalize_headers(entry.headers)
        except HTTPException as exc:
            errors.append(f"{entry.display_name}: {exc.detail}")
            continue
        asks_sign_in = web_sign_in or entry in sign_in
        use_oauth = mcp_local_configs.uses_oauth(entry) if asks_sign_in else entry.use_oauth
        provider = mcp_local_configs.connector(entry) if asks_sign_in else None
        if provider:
            url = provider.url
        # A server that turns out to need a sign-in later still asks for these.
        keeps_options = (use_oauth or entry.sign_in_unchecked) and not provider
        credential = _credential(url, headers, use_oauth)
        name = _import_name(entry.display_name, project)
        if _already_saved(seen, name, url, credential, local = web_sign_in, provider = provider):
            skipped.append(entry.display_name)
            row = None if no_credential or via_api_key else _same_server(name, url, credential)
            if row is not None:
                if replace:
                    mcp_servers_db.update_server(
                        row["id"],
                        {
                            "headers_json": json.dumps(headers) if headers else None,
                            "sign_in_unchecked": None,
                        },
                    )
                    invalidate_tool_cache(row["id"])
                    updated.append(entry.display_name)
                else:
                    changed.append(entry.display_name)
            continue
        if entry.missing:
            notes.append(
                f"{entry.display_name}: fill in {', '.join(entry.missing)}, then turn it on."
            )
        if entry.requires_secret and not (selection and selection.client_secret):
            notes.append(f"{entry.display_name}: enter its OAuth client secret before signing in.")
        connector_id = provider.id if provider else None
        client_id = entry.client_id if use_oauth else None
        secret = None
        pending = None
        enabled = entry.is_enabled and not project
        if selection and use_oauth:
            client_id, secret = _oauth_client(
                selection.client_id or client_id, selection.client_secret
            )
            _replace_pending(name, url, connector_id)
            pending = "on" if enabled else "off"
        server_id = uuid.uuid4().hex[:16]
        mcp_servers_db.create_server(
            id = server_id,
            display_name = name,
            url = url,
            headers_json = json.dumps(headers) if headers else None,
            is_enabled = enabled and pending is None,
            pending_setup = pending,
            use_oauth = use_oauth,
            connector_id = connector_id,
            oauth_client_id = client_id,
            oauth_client_secret = secret,
            oauth_resource = entry.oauth_resource if keeps_options else None,
            oauth_scopes_json = json.dumps(entry.scopes) if keeps_options and entry.scopes else None,
            disabled_tools_json = _disabled_tools_json(entry.disabled_tools),
            allowed_tools_json = json.dumps(entry.allowed_tools)
            if entry.allowed_tools is not None
            else None,
            oauth_flow = OAUTH_FLOW_WEB if asks_sign_in and use_oauth else None,
            sign_in_unchecked = entry.sign_in_unchecked,
        )
        seen.append((name, url, None if no_credential else credential))
        created.append(_row_to_response(mcp_servers_db.get_server(server_id)))

    return McpServerImportResult(
        created = created,
        skipped = skipped,
        errors = errors,
        changed = changed,
        updated = updated,
        notes = notes,
    )


@router.get("/import/local", response_model = list[McpLocalServer])
def list_local_mcp_servers(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    """Servers set up in Claude, Cursor or Codex on this computer that Studio does not have yet."""
    if not _may_read_this_computer(via_api_key, no_credential):
        return []
    return _local_scan()["servers"]


_last_local_scan = None


def _token_target(rows, name, url, entry, provider):
    if entry.is_stdio or mcp_local_configs.uses_oauth(entry):
        return None
    matches = [
        r
        for r in rows
        if r["display_name"] == name and _matches_import_url(r["url"], url, provider)
    ]
    if len(matches) != 1:
        return None
    row = matches[0]
    if row.get("pending_setup") or row.get("builtin_id") or row.get("use_oauth"):
        return None
    allowed = allowed_tool_names(row)
    if entry.allowed_tools is not None and (
        allowed is None or not allowed.issubset(entry.allowed_tools)
    ):
        return None
    if not disabled_tool_names(row).issuperset(entry.disabled_tools or []):
        return None
    before = _credential(url, parse_server_headers(row), False)
    after = _credential(url, entry.headers, False)
    if [k for k, _ in before] != [k for k, _ in after] or len(dict(after)) != len(after):
        return None
    if any(
        not mcp_local_configs.is_credential_header(k) and v != new
        for (k, v), (_, new) in zip(before, after)
    ):
        return None
    if any(
        _matches_import_url(r["url"], url, provider)
        and not r.get("use_oauth")
        and _credential(url, parse_server_headers(r), False) == after
        for r in rows
    ):
        return None
    return row


def _local_scan():
    global _last_local_scan
    rows = mcp_servers_db.list_servers()
    seen = _saved_identities(False, rows = rows)
    versions = [(r["id"], r["updated_at"]) for r in rows]
    warnings = []
    sources = mcp_local_configs.read_sources(warnings)
    env = os.environ.copy()
    # Read the bytes even on a hit: an editor can preserve both mtime and size.
    key = hashlib.sha256(
        json.dumps([current_account_id(), seen, versions, env, warnings], sort_keys = True).encode()
    )
    for source, text in sources.items():
        key.update(source.encode())
        key.update(hashlib.sha256(text.encode()).digest())
    digest = key.digest()
    cached = _last_local_scan
    if cached is not None and cached[0] == digest:
        return cached[1]

    servers = []
    for info, entry in mcp_local_configs.discover(env, warnings, sources):
        provider = mcp_connectors.get_connector(info.get("connector_id"))
        url = provider.url if provider else entry.url
        credential = _credential(url, entry.headers, mcp_local_configs.uses_oauth(entry))
        name = _import_name(entry.display_name, info.get("project"))
        if not _already_saved(seen, name, url, credential, local = True, provider = provider):
            servers.append(info)
        elif target := _token_target(rows, name, url, entry, provider):
            info["replacement"] = mcp_local_configs.replacement_revision(info["revision"], target)
            servers.append(info)
    result = {"servers": servers, "warnings": warnings}
    _last_local_scan = (digest, result)
    return result


@router.get("/import/local/scan", response_model = McpLocalScan, response_model_exclude_unset = True)
def scan_local_servers(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if not _may_read_this_computer(via_api_key, no_credential):
        return {"servers": [], "warnings": []}
    return _local_scan()


def _resolve_local_import(payload: McpLocalImportRequest):
    config = mcp_local_configs.load(payload.source)
    if config is None:
        raise HTTPException(status_code = 404, detail = "That app has no MCP servers to import.")
    wanted = {
        name: spec for name, spec in config["mcpServers"].items() if name.strip() in payload.names
    }
    if not wanted:
        raise HTTPException(status_code = 404, detail = "Those servers are no longer in that app.")
    entries, errors = mcp_local_configs.parse_local(wanted, os.environ)
    revisions = payload.revisions or {}
    if payload.revision is not None:
        if payload.revisions is not None or len(payload.names) != 1:
            raise HTTPException(status_code = 400, detail = "Select one revision per server.")
        revisions = {payload.names[0]: payload.revision}
    elif payload.client_id or payload.client_secret:
        raise HTTPException(status_code = 400, detail = "Connect one server to enter client details.")
    current = {
        entry.display_name: mcp_local_configs.revision(payload.source, entry) for entry in entries
    }
    if (
        errors
        or len(entries) != len(current)
        or len(current) != len(payload.names)
        or current != revisions
    ):
        raise HTTPException(
            status_code = 409,
            detail = "Scan again and review the current server settings before importing.",
        )
    return config, (entries, errors)


def _resolve_token_update(payload: McpLocalTokenUpdate):
    config, (entries, _) = _resolve_local_import(payload)
    entry = entries[0]
    provider = mcp_local_configs.connector(entry)
    url = _validate_url(provider.url if provider else entry.url)
    name = _import_name(entry.display_name, config.get("project"))
    target = _token_target(mcp_servers_db.list_servers(), name, url, entry, provider)
    if (
        not target
        or mcp_local_configs.replacement_revision(payload.revision, target) != payload.replacement
    ):
        raise HTTPException(status_code = 409, detail = "The saved connection changed. Scan again.")
    return target, _normalize_headers(entry.headers)


@router.put("/import/local", response_model = McpServerResponse)
async def replace_local_token(
    payload: McpLocalTokenUpdate,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if not _may_read_this_computer(via_api_key, no_credential):
        raise HTTPException(status_code = 403, detail = "Open Studio on this computer.")
    target, headers = _resolve_token_update(payload)
    probe = await _test_server(target["url"], headers, False, {})
    if not probe.ok:
        raise HTTPException(status_code = 400, detail = probe.error or "Connection failed")
    async with mcp_server_snapshot_guard():
        target, headers = _resolve_token_update(payload)
        return await _apply_server_update(
            target, McpServerUpdate(headers = headers), via_api_key, no_credential
        )


@router.post("/import/local", response_model = McpServerImportResult)
async def import_local_mcp_servers(
    payload: McpLocalImportRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if not _may_read_this_computer(via_api_key, no_credential):
        raise HTTPException(
            status_code = 403,
            detail = "Open Unsloth Studio on this computer to import from other apps.",
        )
    _, (entries, _) = _resolve_local_import(payload)
    for entry in entries:
        if not entry.is_stdio and not mcp_local_configs.uses_oauth(entry):
            provider = mcp_local_configs.connector(entry)
            url = _validate_url(provider.url if provider else entry.url)
            probe = await _test_server(url, _normalize_headers(entry.headers), False, {})
            if not probe.ok:
                return McpServerImportResult(errors = [probe.error or "Connection failed"])
    async with mcp_server_snapshot_guard():
        # Probe runs outside the lock, so re-read the config and env here.
        config, resolved = _resolve_local_import(payload)
        return _import_config(
            config,
            via_api_key,
            no_credential,
            os.environ,
            web_sign_in = True,
            selection = payload if payload.revision is not None else None,
            resolved = resolved,
        )


@router.post("/parse", response_model = McpPasteResult)
def parse_pasted_text(
    payload: McpPasteRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    trusted = not payload.suggested and _may_read_this_computer(via_api_key, no_credential)
    from_the_app = not (via_api_key or no_credential)
    env = os.environ if trusted else {}
    text, found = payload.text, None
    if from_the_app and not payload.suggested and (link := mcp_project_page.project(text)):
        found, problem = mcp_project_page.read(link)
        if found is None:
            return McpPasteResult(errors = [problem])
        text, env = found, {}
    drafts, errors = mcp_paste.parse_paste(text, env)
    drafts = [mcp_paste.fill_blanks(draft, payload.fill) for draft in drafts]
    taken = {(row["display_name"], row["url"]) for row in mcp_servers_db.list_servers()}
    return McpPasteResult(
        servers = [
            McpPasteServer(
                name = draft.display_name,
                url = draft.url,
                local = draft.is_stdio,
                program = mcp_paste.program(draft.url, draft.is_stdio),
                **(
                    dict(zip(("package", "registry"), mcp_paste.package(draft.url)))
                    if draft.is_stdio
                    else {}
                ),
                headers = draft.headers or {},
                missing = draft.missing or [],
                blanks = [blank._asdict() for blank in mcp_paste.blanks(draft)],
                use_oauth = draft.use_oauth,
                client_id = draft.client_id,
                client_secret = draft.client_secret,
                needs_secret = draft.requires_secret,
                oauth_scopes = draft.scopes,
                oauth_resource = draft.oauth_resource,
                disabled_tools = draft.disabled_tools or [],
                allowed_tools = draft.allowed_tools,
                turned_off = draft.turned_off,
                from_env = draft.from_env,
                exists = (draft.display_name, draft.url) in taken,
                **(
                    dict(
                        zip(
                            ("cannot_start", "install_url"),
                            mcp_start_help.cannot_start(draft.url, draft.headers),
                        )
                    )
                    if draft.is_stdio and from_the_app
                    else {}
                ),
            )
            for draft in drafts
        ],
        text = found,
        errors = errors,
    )


@router.post("/test", response_model = McpServerProbeResult)
async def test_mcp_server(
    payload: McpServerTestRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    # Validation must surface as 400, like save; only transport and timeout errors are caught below
    url = _validate_url(payload.url)
    # Gate before list_tools_async: after it the process has already started.
    if is_stdio(url):
        require_ui_session_for_local_commands(via_api_key)
    headers = _normalize_headers(payload.headers)
    use_oauth = payload.use_oauth and not is_stdio(url)
    client_id, client_secret = _oauth_client(payload.oauth_client_id, payload.oauth_client_secret)
    saved = mcp_servers_db.get_server(payload.server_id) if payload.server_id else None
    if saved:
        mcp_servers_db.require_readable(saved)
    restored = _restore_masked_token(saved, url, use_oauth, headers) if saved else None
    if restored is not None:
        headers = restored
    if not use_oauth or not saved or saved.get("url") != url:
        saved = {}
    if client_id and not client_secret and saved.get("oauth_client_id") == client_id:
        client_secret = saved.get("oauth_client_secret")
    saved_host = saved.get("oauth_callback_host")
    callback_host = payload.oauth_callback_host or saved_host
    client_changed = (client_id, client_secret) != (
        saved.get("oauth_client_id"),
        saved.get("oauth_client_secret"),
    )
    if saved.get("oauth_flow") == OAUTH_FLOW_WEB and saved.get("use_oauth"):
        oauth = oauth_client_kwargs(saved)
        if client_changed:
            oauth.update(
                oauth_isolated = True, oauth_client_id = client_id, oauth_client_secret = client_secret
            )
    elif use_oauth:
        oauth = oauth_client_kwargs(
            {
                "oauth_client_id": client_id,
                "oauth_client_secret": client_secret,
                "oauth_callback_host": callback_host,
            }
        )
        if saved.get("use_oauth"):
            oauth.update(oauth_storage_kwargs(saved))
            if client_changed or callback_host != saved_host:
                oauth["oauth_isolated"] = True
    else:
        oauth = {}
    return await _answer_before_signin(_test_server(url, headers, use_oauth, oauth))


async def _test_server(url: str, headers, use_oauth: bool, oauth: dict) -> McpServerProbeResult:
    stderr = StdioStderr()
    try:
        with capture_stdio_stderr(url, stderr):
            tools = await list_tools_async(
                url = url,
                headers = headers,
                timeout = probe_timeout(url, use_oauth, oauth.get("oauth_flow")),
                use_oauth = use_oauth,
                **oauth,
            )
    except Exception as exc:  # noqa: BLE001
        if (needs_sign_in := sign_in_required(exc)) is not None:
            return McpServerProbeResult(ok = False, error = str(needs_sign_in), sign_in_required = True)
        if not use_oauth and not headers and isinstance(exc, McpAccessRefused):
            if await offers_sign_in(url, exc, probe_timeout(url, False)):
                return McpServerProbeResult(
                    ok = False, error = "This app needs you to sign in.", offers_sign_in = True
                )
            if exc.status == 401:
                return McpServerProbeResult(
                    ok = False, error = "This app needs an access token.", needs_token = True
                )
        logger.error(
            "mcp_servers.test_failed",
            error = str(exc),
            stderr = stderr.tail or None,
            exc_info = True,
        )
        detail = stdio_probe_error(url, connection_error_detail(exc, url), stderr)
        local_callback = use_oauth and oauth.get("oauth_flow") != OAUTH_FLOW_WEB
        help_fields = {}
        if is_stdio(url):
            reason, keys = mcp_start_help.start_failure(
                url, connection_error_detail(exc, url), stderr.log, headers
            )
            help_fields = {"reason": reason, "log": stderr.log or None, "missing_keys": keys}
        return McpServerProbeResult(
            ok = False, error = oauth_probe_error(detail, exc, local_callback), **help_fields
        )

    return McpServerProbeResult(ok = True, tool_count = len(tools))


_signin_probes: dict[str, tuple[str, asyncio.Task]] = {}


async def _answer_before_signin(probe) -> McpServerProbeResult:
    # Behind a proxy (Cloudflare drops requests after ~100 s) the sign-in must not hold the request open.
    task = await until_signin(probe)
    if task.done():
        return task.result()
    probe_id = uuid.uuid4().hex
    _signin_probes[probe_id] = (current_account_id(), task)
    task.add_done_callback(
        lambda _: asyncio.get_running_loop().call_later(600, _signin_probes.pop, probe_id, None)
    )
    return McpServerProbeResult(ok = False, probe_id = probe_id)


@router.get("/probes/{probe_id}", response_model = McpServerProbeResult)
async def get_signin_probe(probe_id: str):
    account_id, task = _signin_probes.get(probe_id, (None, None))
    if task is None or account_id != current_account_id():
        raise HTTPException(status_code = 404, detail = "Connection check not found")
    if not task.done():
        return McpServerProbeResult(ok = False, probe_id = probe_id)
    # Kept until the scheduled expiry: a client retrying a GET whose reply was lost must not get a 404.
    return task.result()


@router.get("/oauth/pending", response_model = list[McpOauthSignin])
async def list_pending_oauth_signins():
    return pending_oauth_signins()


@router.post("/oauth/complete", status_code = 204)
async def complete_pending_oauth_signin(payload: McpOauthComplete):
    try:
        await complete_oauth_signin(payload.callback_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc)) from exc


_UI_TIMEOUT = 60.0
UI_TOOL_APPROVAL_REQUIRED = "approval_required"
# An Ask rule is answered on every call, so the app must not offer "Always allow" for it.
UI_TOOL_RULE_APPROVAL_REQUIRED = "approval_required_by_rule"


def _ui_server_or_404(server_id: str, via_api_key: bool) -> dict:
    """Re-read per request: a stale widget must not keep a removed server reachable."""
    server = mcp_servers_db.get_server(server_id)
    if not server:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if not server.get("is_enabled"):
        raise HTTPException(status_code = 400, detail = "MCP server is disabled")
    # Managed editors run code here over loopback HTTP, so they take the stdio gate too.
    if may_be_local(server) or server.get("builtin_id") in editors.EDITORS:
        require_ui_session_for_local_commands(via_api_key)
        if not stdio_mcp_enabled():
            raise HTTPException(status_code = 400, detail = stdio_mcp_disabled_reason())
    return server


async def _ui_project_gate(server_id: str, session_id: Optional[str]) -> None:
    from core.inference.tools import mcp_project_excludes
    if await asyncio.to_thread(mcp_project_excludes, server_id, session_id):
        raise HTTPException(status_code = 400, detail = "MCP server is not enabled for this project")


def _row_still_matches(
    server_id: str,
    server: dict,
    tool_name: Optional[str] = None,
    ignore: frozenset = frozenset(),
) -> bool:
    current = mcp_servers_db.get_server(server_id)
    if current is None or (tool_name and not tool_enabled(current, tool_name)):
        return False
    return all(current.get(k) == server.get(k) for k in TOOL_CACHE_INVALIDATING_FIELDS - ignore)


# One discovery per server at a time: reopening a chat mounts every widget at once, each probing a cold cache.
_discovery_locks: dict = {}


async def _warm_tool_cache(server: dict) -> None:
    """Rediscover once on a cold cache: a chat reopened after a restart never ran the chat path, and widget calls read the cache."""
    server_id = server["id"]
    async with _discovery_locks.setdefault(server_id, asyncio.Lock()):
        restore_tools(server)
        tools = get_cached_tools(server_id)
        if tools is None and not in_failure_cooloff(server_id):
            use_oauth = bool(server.get("use_oauth"))
            url = server["url"]
            error = None
            try:
                tools = await list_tools_async(
                    url = url,
                    headers = connection_headers(server),
                    timeout = probe_timeout(url, use_oauth, server.get("oauth_flow")),
                    use_oauth = use_oauth,
                    **oauth_client_kwargs(server),
                )
            except Exception as exc:  # noqa: BLE001
                tools, error = None, exc
            # A row edited mid-probe: the old endpoint's answer must neither authorize a read nor be cached.
            if not _row_still_matches(server_id, server):
                tools = None
            elif tools is None:
                record_probe_failure(server_id, use_oauth, error)
            else:
                cache_tools(server_id, tools)
                save_tools(server, tools)


def _refusal_or(message: str, error: Exception) -> str:
    return str(error) if isinstance(error, McpAccessRefused) else message


def _ui_call_kwargs(
    server_id: str,
    server: dict,
    thread_id,
    session_id,
    tool_name = None,
) -> dict:
    from core.inference.tools import mcp_project_excludes, mcp_session_scope
    return {
        "url": server["url"],
        "headers": connection_headers(server),
        "timeout": _UI_TIMEOUT,
        "use_oauth": bool(server.get("use_oauth")),
        **oauth_client_kwargs(server),
        # execute_tool's key, so a widget reaches the chat's own stdio subprocess.
        "scope": mcp_session_scope(session_id, thread_id),
        "config_check": lambda: (
            policy.permission_granted("mcp")
            and _row_still_matches(server_id, server, tool_name)
            and not mcp_project_excludes(server_id, session_id)
        ),
    }


@router.get(
    "/{server_id}/ui-resource",
    response_model = McpUiResourceResponse,
    dependencies = [Depends(policy.require_permission("mcp"))],
)
async def read_mcp_ui_resource(
    server_id: str,
    uri: str,
    thread_id: Optional[str] = None,
    session_id: Optional[str] = None,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    server = _ui_server_or_404(server_id, via_api_key)
    await _ui_project_gate(server_id, session_id)
    uri = (uri or "").strip()
    # Any ui:// resource (widgets read their own assets), no other scheme: a filesystem server maps file:// onto the host.
    if not uri.startswith(UI_RESOURCE_SCHEME):
        raise HTTPException(status_code = 400, detail = "uri must be a ui:// resource")
    from core.inference.tools import (
        _STUDIO_CREDENTIAL_BLOCKED,
        _mcp_arguments_reference_studio_credential,
    )

    if _mcp_arguments_reference_studio_credential({"uri": uri}):
        raise HTTPException(status_code = 403, detail = _STUDIO_CREDENTIAL_BLOCKED)
    await _warm_tool_cache(server)
    try:
        contents = await asyncio.to_thread(
            read_resource_sync, uri = uri, **_ui_call_kwargs(server_id, server, thread_id, session_id)
        )
    except Exception as exc:  # noqa: BLE001
        raise log_and_http_error(
            exc,
            502,
            _refusal_or("Could not load this MCP app's interface.", exc),
            event = "mcp_servers.ui_resource_failed",
            log = logger,
        )
    return McpUiResourceResponse(**contents)


@router.post("/{server_id}/ui-tool-call", response_model = McpUiToolCallResult)
async def call_mcp_ui_tool(
    server_id: str,
    payload: McpUiToolCallRequest,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
):
    """Widget is untrusted: server_id comes from the host frame, the tool must be discovered with "app" visibility, and it passes the confirm gate."""
    from core.inference.tools import (
        _STUDIO_CREDENTIAL_BLOCKED,
        MCP_TOOL_PREFIX,
        _mcp_arguments_reference_studio_credential,
        is_potentially_unsafe_tool_call,
        mcp_catalog_name,
        mcp_tool_definition,
    )
    from state.tool_approvals import connection_token
    from state.tool_hooks import denied_message, evaluate as evaluate_tool_hooks
    from state.tool_policy import get_tool_policy, tools_off_message

    if get_tool_policy() is False:
        raise HTTPException(status_code = 403, detail = tools_off_message())
    server = _ui_server_or_404(server_id, via_api_key)
    await _ui_project_gate(server_id, payload.session_id)
    tool_name = (payload.tool_name or "").strip()
    if not tool_name:
        raise HTTPException(status_code = 400, detail = "tool_name must not be empty")
    # A mounted widget outlives the cache: an edit or off/on toggle of the server empties it.
    await _warm_tool_cache(server)
    if not tool_enabled(mcp_servers_db.get_server(server_id), tool_name):
        raise HTTPException(status_code = 403, detail = "This MCP tool is turned off")
    tool = mcp_tool_definition(server_id, tool_name)
    if tool is None:
        raise HTTPException(
            status_code = 404, detail = f"MCP server has no discovered tool named '{tool_name}'"
        )
    if not tool_visible_to(tool, "app"):
        raise HTTPException(
            status_code = 403, detail = f"Tool '{tool_name}' is not callable by an MCP app"
        )
    arguments = payload.arguments or {}
    if _mcp_arguments_reference_studio_credential(arguments):
        raise HTTPException(status_code = 403, detail = _STUDIO_CREDENTIAL_BLOCKED)
    hook = await asyncio.to_thread(
        evaluate_tool_hooks,
        mcp_catalog_name(server, tool_name),
        arguments,
        session_id = payload.session_id,
    )
    if hook is not None and hook.action == "deny":
        raise HTTPException(status_code = 403, detail = denied_message(hook))
    mode = payload.permission_mode
    # An unstated or unknown mode asks; "auto" asks only for what the model's call would be asked for.
    needs_approval = mode not in ("off", "full") and (
        mode != "auto"
        or is_potentially_unsafe_tool_call(f"{MCP_TOOL_PREFIX}{server_id}__{tool_name}", arguments)
    )
    connection = connection_token(mcp_servers_db.approval_identity(server))
    approved = payload.approved and payload.connection in (None, connection)
    if hook is not None:
        needs_approval = True
        # A remembered approval names its connection, and an ask rule is answered by hand each time.
        approved = payload.approved and payload.connection is None
    if needs_approval and not approved:
        raise HTTPException(
            status_code = 409,
            detail = UI_TOOL_RULE_APPROVAL_REQUIRED
            if hook is not None
            else UI_TOOL_APPROVAL_REQUIRED,
        )
    try:
        result = await asyncio.to_thread(
            call_tool_structured_sync,
            name = tool_name,
            args = arguments,
            **_ui_call_kwargs(server_id, server, payload.thread_id, payload.session_id, tool_name),
        )
    except Exception as exc:  # noqa: BLE001
        raise log_and_http_error(
            exc,
            502,
            _refusal_or("The MCP app's tool call failed.", exc),
            event = "mcp_servers.ui_tool_call_failed",
            log = logger,
        )
    return McpUiToolCallResult(**result, connection = connection)


@router.get("/connectors", response_model = list[McpConnectorResponse])
def list_connectors(current_subject: str = Depends(get_current_subject)):
    return mcp_connectors.catalog()


@router.get("/connectors/google-approval/{approval_id}")
def get_google_approval(
    approval_id: str,
    session_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    from state.tool_approvals import google_approval_preview

    if via_api_key or no_credential:
        raise HTTPException(status_code = 403, detail = "Review Google actions in Studio.")
    preview = google_approval_preview(approval_id, session_id)
    if preview is None:
        raise HTTPException(status_code = 404, detail = "No pending Google action.")
    return JSONResponse(preview, headers = {"Cache-Control": "no-store"})


@router.post("/connectors/google-approval/{approval_id}", status_code = 204)
def answer_google_approval(
    approval_id: str,
    payload: McpGoogleApproval,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    from state.tool_approvals import resolve_tool_decision
    if via_api_key or no_credential:
        raise HTTPException(status_code = 403, detail = "Review Google actions in Studio.")
    if not resolve_tool_decision(
        approval_id, payload.decision, session_id = payload.session_id, google_approval = True
    ):
        raise HTTPException(status_code = 404, detail = "No pending Google action.")


@router.put("/connectors/google-client", status_code = 204)
@serialize_mcp_server_mutation
async def replace_google_client(
    payload: McpGoogleClientUpdate,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if via_api_key or no_credential:
        raise HTTPException(status_code = 403, detail = "Change the Google app in Studio settings.")
    client_id = payload.client_id.strip()
    if not client_id or not payload.client_secret.strip():
        raise HTTPException(status_code = 400, detail = "Enter the Google client ID and secret.")
    rows = mcp_connectors.google_rows(payload.previous_client_id, mcp_servers_db.list_servers())
    if not rows:
        raise HTTPException(status_code = 409, detail = "The saved Google app has changed.")
    mcp_servers_db.replace_google_client(
        [row["id"] for row in rows], client_id, payload.client_secret.strip()
    )
    for row in rows:
        mcp_connectors.cancel_server_flows(row["id"])
        invalidate_tool_cache(row["id"])
    for row in rows:
        await _retire_oauth_grant(row)


@router.get("/auth-state", response_model = list[McpAuthState])
async def list_auth_state(
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    rows = await asyncio.to_thread(mcp_servers_db.list_servers)
    out = []
    for row in rows:
        if not row.get("use_oauth") or is_stdio(row["url"]):
            continue
        oauth = oauth_client_kwargs(row)
        state = await oauth_sign_in_state(row["url"], **oauth)
        account = None
        if state == "signed_in":
            account = await oauth_account_label(row["url"], **oauth) or getattr(
                get_cached_tools(row["id"]), "account", None
            )
        out.append(McpAuthState(server_id = row["id"], state = state, account = account))
    return out


def _oauth_row_or_404(server_id: str, *, converting: bool = False) -> dict:
    server = mcp_servers_db.get_server(server_id)
    if not server:
        raise HTTPException(status_code = 404, detail = "MCP server not found")
    if (
        server.get("builtin_id")
        or is_stdio(server["url"])
        or not (server.get("use_oauth") or converting)
    ):
        raise HTTPException(status_code = 400, detail = "This server does not use OAuth sign-in")
    return server


@serialize_mcp_server_mutation
async def _on_signed_in(
    server: dict,
    tools,
    session: Optional[str],
    staged: Optional[dict] = None,
) -> None:
    if not _row_still_matches(server["id"], server, ignore = frozenset({"is_enabled"})):
        raise mcp_connectors.SignInError("Connector settings changed. Please sign in again.")
    if session is None:
        if staged:
            raise mcp_connectors.SignInError("The replacement did not complete sign-in.")
        changes = dict.fromkeys(
            ("oauth_flow", "oauth_session", "oauth_client_id", "oauth_client_secret"), None
        )
        changes.update(use_oauth = False, oauth_callback_host = None)
        tools.use_oauth, tools.oauth_session = False, None
    else:
        changes = {"oauth_flow": OAUTH_FLOW_WEB, "oauth_session": session}
    if server.get("pending_setup"):
        changes.update(is_enabled = server["pending_setup"] == "on", pending_setup = None)
    changes.update(staged or {})
    mcp_servers_db.update_server(server["id"], changes)
    invalidate_tool_cache(server["id"])
    cache_tools(server["id"], tools)


@router.post("/{server_id}/oauth/start", response_model = McpOAuthFlowResponse)
async def start_oauth_sign_in(
    server_id: str,
    payload: McpOAuthStart,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if via_api_key or no_credential:
        raise HTTPException(
            status_code = 403, detail = "Sign in to connected apps from the Unsloth UI."
        )
    converting = bool(payload.edits and payload.edits.use_oauth is True)
    server = _oauth_row_or_404(server_id, converting = converting)
    mcp_servers_db.require_readable(server)
    original = server
    staged = None
    if payload.edits:
        if not payload.edits.model_fields_set <= {
            "use_oauth",
            "display_name",
            "url",
            "oauth_client_id",
            "oauth_client_secret",
            "slack_permissions",
        }:
            raise HTTPException(status_code = 400, detail = "Unsupported sign-in edit.")
        edits = payload.edits
        if converting and not original.get("use_oauth"):
            # Never send the previous token to the candidate. Only commit after consent.
            edits = edits.model_copy(update = {"headers": None, "oauth_flow": OAUTH_FLOW_WEB})
        staged = _validated_edits(original, edits, False, False)
        if is_stdio(staged.get("url", original["url"])) or not staged.get("use_oauth", True):
            raise HTTPException(status_code = 400, detail = "Expected a remote OAuth server.")
        server = {**original, **staged}

    async def commit(candidate, tools, session):
        await _on_signed_in(original, tools, session, staged)

    async def retire_previous(candidate):
        # No awaits from grant publish to marking connected.
        try:
            await _close_server_sessions(original)
        finally:
            if original.get("use_oauth"):
                await _retire_oauth_grant(original)

    try:
        redirect_uri = mcp_connectors.validate_callback_url(payload.callback_url)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    flow = await mcp_connectors.start_sign_in(
        server,
        redirect_uri,
        fresh = payload.fresh,
        on_connected = commit,
        retire_grant = retire_previous,
    )
    return flow.public()


@router.get("/oauth/flows/{flow_id}", response_model = McpOAuthFlowResponse)
async def get_oauth_flow(flow_id: str, current_subject: str = Depends(get_current_subject)):
    flow = mcp_connectors.get_flow(flow_id)
    if flow is None:
        raise HTTPException(status_code = 404, detail = "This sign-in is no longer running.")
    return flow.public()


@router.post("/oauth/flows/{flow_id}/dropbox-code", status_code = 204)
async def submit_dropbox_code(
    flow_id: str,
    payload: McpDropboxCode,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    if via_api_key or no_credential:
        raise HTTPException(status_code = 403, detail = "Finish Dropbox sign-in from the Unsloth UI.")
    flow = mcp_connectors.get_flow(flow_id)
    if flow is None:
        raise HTTPException(status_code = 404, detail = "This sign-in is no longer running.")
    if not flow.dropbox_code_required or flow.status != "waiting":
        raise HTTPException(
            status_code = 409, detail = "This sign-in is not waiting for a Dropbox code."
        )
    code = payload.code.strip()
    if not code or not code.isascii() or not code.isprintable() or " " in code or "://" in code:
        raise HTTPException(status_code = 400, detail = "Paste only the code shown by Dropbox.")
    try:
        mcp_connectors.complete_callback(flow, {"code": code})
    except mcp_connectors.SignInError as exc:
        raise HTTPException(status_code = 409, detail = str(exc))


@router.delete("/oauth/flows/{flow_id}", status_code = 204)
async def cancel_oauth_flow(flow_id: str, current_subject: str = Depends(get_current_subject)):
    flow = mcp_connectors.get_flow(flow_id)
    if flow is not None:
        mcp_connectors.cancel_flow(flow)


@router.post("/{server_id}/oauth/sign-out", response_model = McpServerResponse)
@serialize_mcp_server_mutation
async def sign_out_mcp_server(
    server_id: str,
    current_subject: str = Depends(get_current_subject),
    via_api_key: ViaApiKey = False,
    no_credential: WithoutCredential = False,
):
    server = _oauth_row_or_404(server_id)
    mcp_connectors.cancel_server_flows(server_id)
    mcp_servers_db.update_server(server_id, {"oauth_session": None, "oauth_flow": OAUTH_FLOW_WEB})
    await _retire_oauth_grant(server)
    invalidate_tool_cache(server_id)
    await _close_server_sessions(server)
    return _row_to_response(
        mcp_servers_db.get_server(server_id), include_headers = not (via_api_key or no_credential)
    )


@public_router.get("/oauth/callback", include_in_schema = False)
async def oauth_callback(request: Request):
    params = dict(request.query_params)
    flow = mcp_connectors.flow_for_state(params.get("state"))
    nonce = secrets.token_urlsafe(16)
    ok = False
    if flow is None:
        title, message = "This sign-in has expired", "Go back to Unsloth and choose Connect again."
    else:
        try:
            mcp_connectors.complete_callback(flow, params)
        except mcp_connectors.SignInError as exc:
            title, message = "Sign-in already finished", str(exc)
        else:
            if params.get("error") or not params.get("code"):
                title = "Sign-in was not completed"
                message = "Nothing was saved. Go back to Unsloth to try again."
            else:
                title = f"Finishing sign-in to {flow.server_name}"
                message = "Return to Unsloth to check the connection."
                ok = True
    body = mcp_connectors.callback_page(title, message, ok, flow and flow.id, nonce)
    csp = (
        "default-src 'none'; style-src 'unsafe-inline'; "
        f"script-src 'nonce-{nonce}'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    return HTMLResponse(body, headers = {"Content-Security-Policy": csp, "Cache-Control": "no-store"})
