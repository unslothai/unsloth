# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Annotated, Any, Literal, Optional

from pydantic import AfterValidator, BaseModel, Field, JsonValue, StrictStr

from core.inference.mcp_client import OAUTH_CALLBACK_HOSTS


class McpImageInputMapping(BaseModel):
    """A top-level string field of ``tool`` that receives the user's approved image."""

    tool: StrictStr = Field(min_length = 1, max_length = 256)
    field: StrictStr = Field(min_length = 1, max_length = 256)
    encoding: Literal["base64", "data_url"] = "base64"


def _one_field_per_tool(mappings: list[McpImageInputMapping]) -> list[McpImageInputMapping]:
    # image_mapping sends the image to one field per tool; a second one could only be a fallback the UI never offered.
    tools = [mapping.tool for mapping in mappings]
    if len(tools) != len(set(tools)):
        raise ValueError("each tool can map only one image field")
    return mappings


OAuthCallbackHost = Optional[Literal[OAUTH_CALLBACK_HOSTS]]

McpImageInputMappings = Annotated[list[McpImageInputMapping], AfterValidator(_one_field_per_tool)]

OAuthFlow = Optional[Literal["web"]]

DisabledTools = Annotated[
    list[Annotated[StrictStr, Field(min_length = 1, max_length = 256)]],
    Field(max_length = 1024),
]


SlackPermissions = Annotated[
    list[Literal["private", "messages", "send", "upload"]], Field(max_length = 4)
]


class McpServerCreate(BaseModel):
    pending_setup: bool = False
    display_name: str
    url: str
    headers: Optional[dict[str, str]] = None
    is_enabled: bool = True
    use_oauth: bool = False
    oauth_client_id: Optional[str] = None
    oauth_client_secret: Optional[str] = None
    oauth_callback_host: OAuthCallbackHost = None
    image_input_mappings: McpImageInputMappings = Field(default_factory = list, max_length = 64)
    connector_id: Optional[StrictStr] = Field(None, max_length = 64)
    oauth_flow: OAuthFlow = None
    slack_permissions: Optional[SlackPermissions] = None
    disabled_tools: DisabledTools = Field(default_factory = list)
    allowed_tools: Optional[DisabledTools] = None
    oauth_scopes: Optional[DisabledTools] = None
    oauth_resource: Optional[StrictStr] = Field(None, max_length = 2048)


class McpServerUpdate(BaseModel):
    disable_tools: DisabledTools = Field(default_factory = list)
    enable_tools: DisabledTools = Field(default_factory = list)
    display_name: Optional[str] = None
    url: Optional[str] = None
    # Absent in request body = leave as-is; null = drop all headers; dict = set.
    headers: Optional[dict[str, str]] = None
    is_enabled: Optional[bool] = None
    use_oauth: Optional[bool] = None
    oauth_client_id: Optional[str] = None
    oauth_client_secret: Optional[str] = None
    oauth_callback_host: OAuthCallbackHost = None
    image_input_mappings: Optional[McpImageInputMappings] = Field(None, max_length = 64)
    oauth_flow: OAuthFlow = None
    slack_permissions: Optional[SlackPermissions] = None
    disabled_tools: Optional[DisabledTools] = None
    # Merged into the saved choices; "changes" puts a tool back to the default.
    tool_permissions: Optional[dict[str, Literal["allow", "ask", "changes"]]] = Field(
        None, max_length = 1024
    )
    shared_with_agents: Optional[bool] = None


class McpServerResponse(BaseModel):
    id: str
    builtin_id: Optional[str] = None
    display_name: str
    url: str
    headers: dict[str, str] = Field(default_factory = dict)
    is_enabled: bool = True
    use_oauth: bool = False
    oauth_client_id: Optional[str] = None
    has_oauth_client_secret: bool = False
    oauth_callback_host: OAuthCallbackHost = None
    image_input_mappings: list[McpImageInputMapping] = Field(default_factory = list)
    # False when no mapping matches a cached tool schema any more; true while the tools are unknown.
    image_mappings_active: bool = False
    connector_id: Optional[str] = None
    oauth_flow: OAuthFlow = None
    slack_permissions: Optional[SlackPermissions] = None
    disabled_tools: list[str] = Field(default_factory = list)
    program: Optional[str] = None
    tool_permissions: dict[str, Literal["allow", "ask", "changes"]] = Field(default_factory = dict)
    all_chat_tools_off: bool = False
    shared_with_agents: bool = False
    probe_error: Optional[str] = None
    created_at: str
    updated_at: str


class AgentApp(BaseModel):
    app_id: str
    app: str
    tools: list[str] = Field(default_factory = list)
    problem: Optional[str] = None


class AgentAppTool(BaseModel):
    app_id: str
    app: str
    tool: str
    description: str
    input_schema: dict[str, Any]
    needs_permission: bool


class AgentApps(BaseModel):
    apps: list[AgentApp]
    tools: list[AgentAppTool] = Field(default_factory = list)


class AgentAppCall(BaseModel):
    app_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory = dict)


class AgentAppResult(BaseModel):
    text: str
    images: list[dict[str, Any]] = Field(default_factory = list)
    is_error: bool = False
    from_app: bool = True


class McpServerTestRequest(BaseModel):
    url: str
    headers: Optional[dict[str, str]] = None
    use_oauth: bool = False
    oauth_client_id: Optional[str] = None
    oauth_client_secret: Optional[str] = None
    oauth_callback_host: OAuthCallbackHost = None
    # Edit form: reuse this server's stored secret when the secret field is left blank.
    server_id: Optional[str] = None


class BlenderSettings(BaseModel):
    model_config = {"extra": "forbid"}

    port: int = Field(default = 9876, ge = 1, le = 65535, strict = True)
    blender_path: StrictStr = Field(default = "", pattern = r"^[^\x00]*$")


class BlenderTest(BlenderSettings):
    consent: bool = Field(default = False, strict = True)


class BlenderSetup(BlenderSettings):
    is_enabled: bool
    consent: bool = False


class EditorSettings(BaseModel):
    model_config = {"extra": "forbid"}

    port: Optional[int] = Field(default = None, ge = 1, le = 65535, strict = True)
    project_path: StrictStr = Field(default = "", max_length = 4096, pattern = r"^[^\x00]*$")


class EditorTest(EditorSettings):
    consent: bool = Field(default = False, strict = True)


class UnrealToolsInstall(BaseModel):
    model_config = {"extra": "forbid"}

    project_path: StrictStr = Field(..., min_length = 1, max_length = 4096, pattern = r"^[^\x00]*$")


class UnrealToolsInstallResult(BaseModel):
    files: list[str]
    restart_required: bool = True


class EditorSetup(EditorSettings):
    is_enabled: bool
    consent: bool = False


class McpBuiltinResponse(BaseModel):
    builtin_id: str = "blender"
    display_name: str = "Blender"
    server_id: Optional[str] = None
    is_enabled: bool = False
    available: bool
    unavailable_reason: Optional[str] = None
    port: int = 9876
    blender_path: str = ""
    min_blender_version: Optional[str] = None
    project_path: str = ""
    installed: Optional[bool] = None
    hosted: bool = False


class McpStdioDecodeRequest(BaseModel):
    url: StrictStr


class McpStdioCommand(BaseModel):
    command: StrictStr
    arguments: list[StrictStr] = Field(default_factory = list)


class McpStdioEncodeResponse(BaseModel):
    url: str


class DiscordApp(BaseModel):
    application_id: str
    message_content: bool


class McpServerProbeResult(BaseModel):
    telegram_webhook: bool = False
    access_refused: bool = False
    discord_app: Optional[DiscordApp] = None
    sign_in_required: bool = False
    offers_sign_in: bool = False
    needs_token: bool = False
    ok: bool
    tool_count: int = 0
    error: Optional[str] = None
    reason: Optional[str] = None
    log: Optional[str] = None
    missing_keys: list[str] = Field(default_factory = list)
    blender_ready: Optional[bool] = None
    blender_error: Optional[str] = None
    blender_path: Optional[str] = None
    editor_ready: Optional[bool] = None
    editor_error: Optional[str] = None
    probe_id: Optional[str] = None


class McpOauthSignin(BaseModel):
    url: str
    authorization_url: str


class McpOauthComplete(BaseModel):
    callback_url: str = Field(..., min_length = 1, max_length = 8192)


class McpPasteRequest(BaseModel):
    text: StrictStr = Field(max_length = 200_000)
    # Written by the model: never filled in from this computer's environment.
    suggested: bool = False
    fill: dict[str, StrictStr] = Field(default_factory = dict)


class McpOwnServerRequest(BaseModel):
    name: StrictStr = Field(default = "", max_length = 100)


class McpPasteBlank(BaseModel):
    text: str
    kind: Literal["folder", "path", "value"]


class McpPasteServer(BaseModel):
    name: str
    url: str
    local: bool
    program: str
    package: Optional[str] = None
    registry: Optional[str] = None
    headers: dict[str, str] = Field(default_factory = dict)
    missing: list[str] = Field(default_factory = list)
    blanks: list[McpPasteBlank] = Field(default_factory = list)
    use_oauth: bool = False
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    needs_secret: bool = False
    oauth_scopes: Optional[list[str]] = None
    oauth_resource: Optional[str] = None
    disabled_tools: list[str] = Field(default_factory = list)
    allowed_tools: Optional[list[str]] = None
    turned_off: bool = False
    from_env: bool = False
    exists: bool = False
    cannot_start: Optional[str] = None
    install_url: Optional[str] = None


class McpPasteResult(BaseModel):
    servers: list[McpPasteServer] = Field(default_factory = list)
    text: Optional[str] = None
    errors: list[str] = Field(default_factory = list)


class McpServerImportRequest(BaseModel):
    # A standard mcpServers JSON config (Claude Desktop / Cursor / Cline / VS Code).
    config: dict
    replace: bool = False


class McpServerImportResult(BaseModel):
    created: list[McpServerResponse] = Field(default_factory = list)
    skipped: list[str] = Field(default_factory = list)
    errors: list[str] = Field(default_factory = list)
    changed: list[str] = Field(default_factory = list)
    updated: list[str] = Field(default_factory = list)
    notes: list[str] = Field(default_factory = list)


class McpLocalServer(BaseModel):
    """A server found in another app's config; never its address, arguments or credentials."""

    source: str
    app: str
    name: str
    kind: Literal["remote", "command"]
    target: str
    auth: Literal["oauth", "token"]
    revision: Optional[str] = None
    replacement: Optional[str] = None
    provider_name: Optional[str] = None
    disabled: bool = False
    project: Optional[str] = None
    connector_id: Optional[str] = None
    client_id: Optional[str] = None
    needs_client: bool = False
    needs_secret: bool = False


class McpLocalScan(BaseModel):
    servers: list[McpLocalServer]
    warnings: list[str]


class McpLocalImportRequest(BaseModel):
    revision: Optional[StrictStr] = None
    revisions: Optional[dict[StrictStr, StrictStr]] = Field(None, max_length = 100)
    client_id: Optional[StrictStr] = None
    client_secret: Optional[StrictStr] = Field(None, repr = False)
    source: StrictStr
    names: list[StrictStr] = Field(min_length = 1, max_length = 100)


class McpLocalTokenUpdate(McpLocalImportRequest):
    revision: StrictStr
    replacement: StrictStr


class McpUiResourceResponse(BaseModel):
    uri: str
    mime_type: str
    text: str
    # Base64, only for a resource that is not UTF-8 text.
    blob: Optional[str] = None
    ui: dict = Field(default_factory = dict)
    contents: list[dict] = Field(default_factory = list)


class McpUiToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict = Field(default_factory = dict)
    thread_id: Optional[str] = None
    session_id: Optional[str] = None
    permission_mode: Optional[str] = None
    approved: bool = False
    connection: Optional[str] = None


class McpUiToolCallResult(BaseModel):
    content: list[dict] = Field(default_factory = list)
    structured_content: JsonValue = None
    is_error: bool = False
    meta: Optional[dict] = None
    connection: str = ""


class McpConnectorResponse(BaseModel):
    id: str
    name: str
    description: str
    category: str
    url: str
    auth: Literal["oauth", "token", "none"]
    docs_url: Optional[str] = None
    token_header: Optional[str] = None
    token_prefix: Optional[str] = None
    token_hint: Optional[str] = None
    token_url: Optional[str] = None
    needs_client: bool = False
    client_hint: Optional[str] = None
    slack_scopes: Optional[dict[str, list[str]]] = None


class McpGoogleApproval(BaseModel):
    session_id: StrictStr
    decision: Literal["allow", "deny", "dismiss"]


class McpGoogleClientUpdate(BaseModel):
    previous_client_id: StrictStr = Field(min_length = 1)
    client_id: StrictStr = Field(min_length = 1)
    client_secret: StrictStr


class McpOAuthStart(BaseModel):
    edits: Optional[McpServerUpdate] = None
    callback_url: StrictStr = Field(min_length = 1, max_length = 2048)
    fresh: bool = False


class McpDropboxCode(BaseModel):
    code: StrictStr = Field(min_length = 1, max_length = 1024, repr = False)


class McpOAuthFlowResponse(BaseModel):
    dropbox_code_required: bool = False
    flow_id: str
    server_id: str
    status: Literal["starting", "waiting", "finishing", "connected", "failed", "cancelled"]
    authorization_url: Optional[str] = None
    error: Optional[str] = None
    needs_client: bool = False
    tool_count: Optional[int] = None


class McpAuthState(BaseModel):
    server_id: str
    state: Literal["signed_in", "signed_out", "expired", "not_applicable"]
    account: Optional[str] = None
