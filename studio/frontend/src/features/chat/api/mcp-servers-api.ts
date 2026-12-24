// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";

import {
  announceMcpDataCleared,
  getMcpServerMutationEpoch,
  readAfterPendingMcpServerMutations,
  readMcpServerMutationSnapshot,
  trackMcpServerMutation,
} from "./mcp-server-mutation-tracker";

export type McpImageInputMapping = {
  tool: string;
  field: string;
  encoding: "base64" | "data_url";
};

export type McpOauthCallbackHost = "127.0.0.1" | "localhost";
export const DEFAULT_MCP_OAUTH_CALLBACK_HOST: McpOauthCallbackHost = "127.0.0.1";

export type SlackPermission = "private" | "messages" | "send" | "upload";

export type McpPermission = "allow" | "ask" | "changes";
export const EVERY_MCP_TOOL = "*";

export interface McpServerConfig {
  program?: string | null;
  tool_permissions?: Record<string, McpPermission>;
  shared_with_agents?: boolean;
  id: string;
  builtin_id: string | null;
  display_name: string;
  url: string;
  headers: Record<string, string>;
  is_enabled: boolean;
  use_oauth: boolean;
  oauth_client_id?: string | null;
  has_oauth_client_secret?: boolean;
  oauth_callback_host?: McpOauthCallbackHost | null;
  image_input_mappings?: McpImageInputMapping[];
  image_mappings_active?: boolean;
  connector_id?: string | null;
  oauth_flow?: "web" | null;
  slack_permissions?: SlackPermission[] | null;
  disabled_tools?: string[];
  all_chat_tools_off?: boolean;
  probe_error?: string | null;
  created_at: string;
  updated_at: string;
}

export interface McpServerProbeResult {
  telegram_webhook?: boolean;
  access_refused?: boolean;
  discord_app?: { application_id: string; message_content: boolean } | null;
  sign_in_required?: boolean;
  offers_sign_in?: boolean;
  needs_token?: boolean;
  ok: boolean;
  tool_count: number;
  error: string | null;
  probe_id?: string | null;
}

async function settleMcpProbe(
  result: McpServerProbeResult,
): Promise<McpServerProbeResult> {
  while (result.probe_id) {
    await new Promise((resolve) => window.setTimeout(resolve, 1500));
    result = await mcpRequest<McpServerProbeResult>(
      `/probes/${result.probe_id}`,
    );
  }
  return result;
}

export type EditorMcpId = "unity" | "unreal" | "godot" | "figma" | "roblox";

export interface McpBuiltinConfig {
  builtin_id: "blender" | EditorMcpId;
  display_name: string;
  server_id: string | null;
  is_enabled: boolean;
  available: boolean;
  unavailable_reason: string | null;
  port: number;
  blender_path: string;
  min_blender_version: string | null;
  project_path?: string;
  installed?: boolean | null;
  hosted?: boolean;
}

export interface BlenderMcpSettings {
  port: number;
  blender_path: string;
}

// detect: the one app to look up (a disk read); the rest report installed: null.
export function listMcpBuiltins(
  waitForPendingMutations = true,
  detect?: string,
): Promise<McpBuiltinConfig[]> {
  const path = detect === undefined ? "/builtins" : `/builtins?detect=${encodeURIComponent(detect)}`;
  const read = () => mcpRequest<McpBuiltinConfig[]>(path);
  return waitForPendingMutations
    ? readAfterPendingMcpServerMutations(read)
    : readMcpServerMutationSnapshot(read);
}

export function updateBlenderMcp(
  payload: BlenderMcpSettings & { is_enabled: boolean; consent: boolean },
): Promise<McpBuiltinConfig> {
  return trackMcpServerMutation(
    mcpRequest("/builtins/blender", { method: "PUT", body: payload }),
  );
}

export function testBlenderMcp(
  payload: BlenderMcpSettings & { consent: boolean },
): Promise<
  McpServerProbeResult & {
    blender_ready?: boolean;
    blender_path?: string | null;
    blender_error?: string | null;
  }
> {
  return mcpRequest("/builtins/blender/test", {
    method: "POST",
    body: payload,
  });
}

export interface EditorMcpSettings {
  port: number | null;
  project_path: string;
}

export function updateEditorMcp(
  id: EditorMcpId,
  payload: EditorMcpSettings & { is_enabled: boolean; consent: boolean },
): Promise<McpBuiltinConfig> {
  return trackMcpServerMutation(
    mcpRequest(`/builtins/${id}`, { method: "PUT", body: payload }),
  );
}

export function testEditorMcp(
  id: EditorMcpId,
  payload: EditorMcpSettings & { consent: boolean },
): Promise<
  McpServerProbeResult & {
    editor_ready?: boolean | null;
    editor_error?: string | null;
  }
> {
  return mcpRequest(`/builtins/${id}/test`, { method: "POST", body: payload });
}

/** Copies Unsloth's level-save toolset into an Unreal project; loads on the next editor start. */
export function installUnrealTools(
  projectPath: string,
): Promise<{ files: string[]; restart_required: boolean }> {
  return mcpRequest("/builtins/unreal/install-tools", {
    method: "POST",
    body: { project_path: projectPath },
  });
}

export interface McpServerImportResult {
  created: McpServerConfig[];
  skipped: string[];
  errors: string[];
  changed: string[];
  updated: string[];
  notes: string[];
}

export interface McpPasteServer {
  name: string;
  url: string;
  local: boolean;
  program: string;
  headers: Record<string, string>;
  missing: string[];
  use_oauth: boolean;
  client_id: string | null;
  client_secret: string | null;
  needs_secret: boolean;
  oauth_scopes: string[] | null;
  oauth_resource: string | null;
  disabled_tools: string[];
  allowed_tools: string[] | null;
  turned_off: boolean;
  from_env: boolean;
  exists: boolean;
}

export function parseMcpPaste(
  text: string,
  suggested = false,
): Promise<{ servers: McpPasteServer[]; errors: string[] }> {
  return mcpRequest("/parse", { method: "POST", body: { text, suggested } });
}

export interface McpStdioCommand {
  command: string;
  arguments: string[];
}

let mcpServerListRequest: Promise<McpServerConfig[]> | null = null;
let mcpServerSettlementListRequest: {
  minimumEpoch: number;
  promise: Promise<McpServerConfig[]>;
} | null = null;

export async function mcpRequest<T>(
  path: string,
  init?: { method?: string; body?: object },
): Promise<T> {
  const response = await authFetch(`/api/mcp/servers${path}`, {
    method: init?.method,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    body: init?.body ? JSON.stringify(init.body) : undefined,
  });
  // 204 No Content (DELETE) has no body — calling .json() would throw.
  if (response.status === 204) return undefined as T;
  const json = await response.json().catch(() => null);
  if (!response.ok) {
    throw Object.assign(
      new Error(formatApiErrorBody(json) ?? `Request failed (${response.status})`),
      { status: response.status },
    );
  }
  return json as T;
}

export function mcpErrorStatus(error: unknown): number | undefined {
  const status = (error as { status?: unknown } | null)?.status;
  return typeof status === "number" ? status : undefined;
}

export function listMcpServers({
  waitForPendingMutations = true,
  minimumMutationEpoch,
}: {
  waitForPendingMutations?: boolean;
  minimumMutationEpoch?: number;
} = {}): Promise<McpServerConfig[]> {
  if (!waitForPendingMutations) {
    const requestedEpoch = minimumMutationEpoch ?? getMcpServerMutationEpoch();
    if (
      mcpServerSettlementListRequest &&
      mcpServerSettlementListRequest.minimumEpoch >= requestedEpoch
    ) {
      return mcpServerSettlementListRequest.promise;
    }
    const request = readMcpServerMutationSnapshot(() =>
      mcpRequest<McpServerConfig[]>("/"),
    );
    const slot = { minimumEpoch: requestedEpoch, promise: request };
    mcpServerSettlementListRequest = slot;
    void request.then(
      () => {
        if (mcpServerSettlementListRequest === slot) {
          mcpServerSettlementListRequest = null;
        }
      },
      () => {
        if (mcpServerSettlementListRequest === slot) {
          mcpServerSettlementListRequest = null;
        }
      },
    );
    return request;
  }

  if (mcpServerListRequest) return mcpServerListRequest;

  const request = readAfterPendingMcpServerMutations(() =>
    mcpRequest<McpServerConfig[]>("/"),
  );
  mcpServerListRequest = request;
  void request.then(
    () => {
      if (mcpServerListRequest === request) mcpServerListRequest = null;
    },
    () => {
      if (mcpServerListRequest === request) mcpServerListRequest = null;
    },
  );
  return request;
}

export function createMcpServer(payload: {
  pendingSetup?: boolean;
  displayName: string;
  url: string;
  headers?: Record<string, string>;
  isEnabled?: boolean;
  useOauth?: boolean;
  oauthClientId?: string | null;
  oauthClientSecret?: string;
  oauthCallbackHost?: McpOauthCallbackHost | null;
  imageInputMappings?: McpImageInputMapping[];
  connectorId?: string | null;
  slackPermissions?: SlackPermission[];
  oauthFlow?: "web" | null;
  disabledTools?: string[];
  allowedTools?: string[] | null;
  oauthScopes?: string[] | null;
  oauthResource?: string | null;
}): Promise<McpServerConfig> {
  return trackMcpServerMutation(
    mcpRequest("/", {
      method: "POST",
      body: {
        pending_setup: payload.pendingSetup,
        display_name: payload.displayName,
        url: payload.url,
        headers: payload.headers ?? null,
        is_enabled: payload.isEnabled ?? true,
        use_oauth: payload.useOauth ?? false,
        oauth_client_id: payload.oauthClientId ?? null,
        oauth_client_secret: payload.oauthClientSecret ?? null,
        oauth_callback_host: payload.oauthCallbackHost ?? null,
        image_input_mappings: payload.imageInputMappings ?? [],
        connector_id: payload.connectorId ?? null,
        slack_permissions: payload.slackPermissions,
        oauth_flow: payload.oauthFlow ?? null,
        disabled_tools: payload.disabledTools ?? [],
        allowed_tools: payload.allowedTools ?? null,
        oauth_scopes: payload.oauthScopes ?? null,
        oauth_resource: payload.oauthResource ?? null,
      },
    }),
  );
}

export function updateMcpServer(
  serverId: string,
  payload: {
    displayName?: string;
    url?: string;
    /** null = drop stored headers; omit to leave as-is */
    headers?: Record<string, string> | null;
    isEnabled?: boolean;
    useOauth?: boolean;
    oauthClientId?: string | null;
    /** omit to keep the stored secret */
    oauthClientSecret?: string;
    oauthCallbackHost?: McpOauthCallbackHost | null;
    imageInputMappings?: McpImageInputMapping[];
    oauthFlow?: "web" | null;
    slackPermissions?: SlackPermission[];
    disabledTools?: string[];
    enableTools?: string[];
    disableTools?: string[];
    toolPermissions?: Record<string, McpPermission>;
    sharedWithAgents?: boolean;
  },
): Promise<McpServerConfig> {
  const body: Record<string, unknown> = {};
  if (payload.displayName !== undefined)
    body.display_name = payload.displayName;
  if (payload.url !== undefined) body.url = payload.url;
  if (payload.headers !== undefined) body.headers = payload.headers;
  if (payload.isEnabled !== undefined) body.is_enabled = payload.isEnabled;
  if (payload.useOauth !== undefined) body.use_oauth = payload.useOauth;
  if (payload.oauthClientId !== undefined)
    body.oauth_client_id = payload.oauthClientId;
  if (payload.oauthClientSecret !== undefined)
    body.oauth_client_secret = payload.oauthClientSecret;
  if (payload.oauthCallbackHost !== undefined)
    body.oauth_callback_host = payload.oauthCallbackHost;
  if (payload.imageInputMappings !== undefined)
    body.image_input_mappings = payload.imageInputMappings;
  if (payload.oauthFlow !== undefined) body.oauth_flow = payload.oauthFlow;
  if (payload.slackPermissions !== undefined) body.slack_permissions = payload.slackPermissions;
  if (payload.enableTools) body.enable_tools = payload.enableTools;
  if (payload.disableTools) body.disable_tools = payload.disableTools;
  if (payload.toolPermissions) body.tool_permissions = payload.toolPermissions;
  if (payload.sharedWithAgents !== undefined) body.shared_with_agents = payload.sharedWithAgents;
  if (payload.disabledTools !== undefined)
    body.disabled_tools = payload.disabledTools;
  const stricter = Object.values(payload.toolPermissions ?? {}).some((choice) => choice !== "allow");
  return trackMcpServerMutation(
    mcpRequest<McpServerConfig>(`/${serverId}`, { method: "PUT", body }).then((server) => {
      // A chat's remembered "Always allow" would answer the prompt this choice asks for.
      if (stricter) announceMcpDataCleared(`mcp__${server.builtin_id ?? serverId}__`);
      return server;
    }),
  );
}

export function deleteMcpServer(serverId: string, ifUpdatedAt?: string): Promise<void> {
  const condition = ifUpdatedAt ? `?if_updated_at=${encodeURIComponent(ifUpdatedAt)}` : "";
  return trackMcpServerMutation(
    mcpRequest(`/${serverId}${condition}`, { method: "DELETE" }),
  );
}

export async function clearMcpData(server: McpServerConfig | null): Promise<void> {
  await trackMcpServerMutation(
    mcpRequest(server ? `/${server.id}/clear-data` : "/clear-data", { method: "POST" }),
  );
  announceMcpDataCleared(server ? `mcp__${server.builtin_id ?? server.id}__` : "mcp__");
}

export function refreshMcpServerTools(
  serverId: string,
): Promise<McpServerProbeResult> {
  return mcpRequest<McpServerProbeResult>(`/${serverId}/refresh`, {
    method: "POST",
  }).then(settleMcpProbe);
}

export interface McpServerToolInfo {
  name: string;
  inputSchema?: unknown;
  title?: string | null;
  description?: string;
  readOnly?: boolean;
  destructive?: boolean;
  changes?: boolean;
}

export function listMcpServerTools(
  serverId: string,
  options: { permissions?: boolean } = {},
): Promise<McpServerToolInfo[]> {
  return mcpRequest(`/${serverId}/tools${options.permissions ? "?permissions=true" : ""}`);
}

export interface ResearchMcpTool {
  serverId: string;
  serverName: string;
  tool: string;
  description: string;
}

export function listResearchMcpTools(): Promise<ResearchMcpTool[]> {
  return mcpRequest("/research-tools");
}

export interface McpOauthSignin {
  url: string;
  authorization_url: string;
}

export function listMcpOauthSignins(): Promise<McpOauthSignin[]> {
  return mcpRequest("/oauth/pending");
}

export function completeMcpOauthSignin(callbackUrl: string): Promise<void> {
  return mcpRequest("/oauth/complete", {
    method: "POST",
    body: { callback_url: callbackUrl },
  });
}

export function testMcpServer(payload: {
  url: string;
  headers?: Record<string, string>;
  useOauth?: boolean;
  oauthClientId?: string | null;
  oauthClientSecret?: string;
  oauthCallbackHost?: McpOauthCallbackHost | null;
  serverId?: string;
}): Promise<McpServerProbeResult> {
  return mcpRequest<McpServerProbeResult>("/test", {
    method: "POST",
    body: {
      url: payload.url,
      headers: payload.headers ?? null,
      use_oauth: payload.useOauth ?? false,
      oauth_client_id: payload.oauthClientId ?? null,
      oauth_client_secret: payload.oauthClientSecret ?? null,
      oauth_callback_host: payload.oauthCallbackHost ?? null,
      server_id: payload.serverId ?? null,
    },
  }).then(settleMcpProbe);
}

export function decodeMcpStdioCommand(url: string): Promise<McpStdioCommand> {
  return mcpRequest("/stdio/decode", {
    method: "POST",
    body: { url },
  });
}

export function encodeMcpStdioCommand(payload: McpStdioCommand): Promise<{
  url: string;
}> {
  return mcpRequest("/stdio/encode", {
    method: "POST",
    body: payload,
  });
}

// Backend skips duplicates and reports per-entry errors instead of failing the batch.
export function importMcpServers(
  config: unknown,
  replace = false,
): Promise<McpServerImportResult> {
  return trackMcpServerMutation(
    mcpRequest("/import", { method: "POST", body: { config, replace } }),
  );
}

export type McpUiCspField =
  "connectDomains" | "resourceDomains" | "frameDomains" | "baseUriDomains";

export interface McpUiResource {
  uri: string;
  mime_type: string;
  text: string;
  blob?: string | null;
  ui: { csp?: Partial<Record<McpUiCspField, string[]>> };
  contents?: { uri: string; mimeType?: string; text?: string; blob?: string }[];
}

export interface McpUiToolCallResult {
  content: Record<string, unknown>[];
  structured_content: unknown;
  is_error: boolean;
  meta: Record<string, unknown> | null;
  connection: string;
}

export function readMcpUiResource(
  serverId: string,
  uri: string,
  scope: { threadId?: string; sessionId?: string },
): Promise<McpUiResource> {
  const query = new URLSearchParams({ uri });
  if (scope.threadId) query.set("thread_id", scope.threadId);
  if (scope.sessionId) query.set("session_id", scope.sessionId);
  return mcpRequest(`/${serverId}/ui-resource?${query}`);
}

/** `serverId` comes from the tool part that drew the frame, never the widget. A 409 rejects with
 *  Error("approval_required"). */
export function callMcpUiTool(
  serverId: string,
  body: {
    tool_name: string;
    arguments: Record<string, unknown>;
    thread_id: string | null;
    session_id: string | null;
    permission_mode: string;
    approved: boolean;
    connection?: string | null;
  },
): Promise<McpUiToolCallResult> {
  return mcpRequest(`/${serverId}/ui-tool-call`, { method: "POST", body });
}
