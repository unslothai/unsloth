// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { mcpRequest, trackMcpServerMutation, type McpServerConfig } from "@/features/chat";
import type { SlackPermission } from "../chat/api/mcp-servers-api";

export type ConnectorAuth = "oauth" | "token" | "none";
export type ConnectorCategory = "popular" | "google" | "work";

export interface ConnectorEntry {
  id: string;
  name: string;
  description: string;
  category: ConnectorCategory;
  url: string;
  auth: ConnectorAuth;
  docs_url: string | null;
  token_header: string | null;
  token_prefix: string | null;
  token_hint: string | null;
  token_url: string | null;
  needs_client: boolean;
  client_hint: string | null;
  slack_scopes?: Record<SlackPermission | "public", string[]> | null;
}

export type ConnectorAuthState = "signed_in" | "signed_out" | "expired" | "not_applicable";

export interface SignInFlow {
  flow_id: string;
  dropbox_code_required?: boolean;
  server_id: string;
  status: "starting" | "waiting" | "finishing" | "connected" | "failed" | "cancelled";
  authorization_url: string | null;
  error: string | null;
  needs_client?: boolean;
  tool_count: number | null;
}

export function listConnectorCatalog(): Promise<ConnectorEntry[]> {
  return mcpRequest("/connectors");
}

export interface ConnectorSignIns {
  states: Record<string, ConnectorAuthState>;
  accounts: Record<string, string>;
}

export async function listConnectorAuth(): Promise<ConnectorSignIns> {
  const rows = await mcpRequest<{ server_id: string; state: ConnectorAuthState; account?: string | null }[]>(
    "/auth-state",
  );
  return {
    states: Object.fromEntries(rows.map((row) => [row.server_id, row.state])),
    accounts: Object.fromEntries(rows.flatMap((row) => (row.account ? [[row.server_id, row.account]] : []))),
  };
}

export async function listConnectorAuthState(): Promise<Record<string, ConnectorAuthState>> {
  return (await listConnectorAuth()).states;
}

export function startConnectorSignIn(
  serverId: string,
  callbackUrl: string,
  fresh = false,
  edits?: Record<string, unknown>,
): Promise<SignInFlow> {
  return mcpRequest(`/${serverId}/oauth/start`, {
    method: "POST",
    body: { callback_url: callbackUrl, fresh, edits },
  });
}

export function getConnectorSignIn(flowId: string): Promise<SignInFlow> {
  return mcpRequest(`/oauth/flows/${encodeURIComponent(flowId)}`);
}

export function submitDropboxCode(flowId: string, code: string): Promise<void> {
  return mcpRequest(`/oauth/flows/${encodeURIComponent(flowId)}/dropbox-code`, {
    method: "POST",
    body: { code },
  });
}

export function cancelConnectorSignIn(flowId: string): Promise<void> {
  return mcpRequest(`/oauth/flows/${encodeURIComponent(flowId)}`, { method: "DELETE" });
}

export function signOutConnector(serverId: string): Promise<McpServerConfig> {
  return trackMcpServerMutation(mcpRequest(`/${serverId}/oauth/sign-out`, { method: "POST" }));
}

export interface LocalServer {
  revision: string;
  replacement?: string;
  disabled?: boolean;
  provider_name?: string;
  project?: string;
  connector_id?: string;
  client_id?: string;
  needs_client?: boolean;
  needs_secret?: boolean;
  source: string;
  app: string;
  name: string;
  kind: "remote" | "command";
  target: string;
  auth: "oauth" | "token";
}

export function listLocalServers(): Promise<{ servers: LocalServer[]; warnings: string[] }> {
  return mcpRequest("/import/local/scan");
}

export async function importLocalServer(item: LocalServer, clientId?: string, secret?: string): Promise<McpServerConfig> {
  if (item.replacement) {
    return trackMcpServerMutation(
      mcpRequest<McpServerConfig>("/import/local", {
        method: "PUT",
        body: { source: item.source, names: [item.name], revision: item.revision, replacement: item.replacement },
      }),
    );
  }
  const result = await trackMcpServerMutation(
    mcpRequest<{ created: McpServerConfig[]; skipped: string[]; errors: string[] }>("/import/local", {
      method: "POST",
      body: { source: item.source, names: [item.name], revision: item.revision, client_id: clientId, client_secret: secret },
    }),
  );
  const created = result.created[0];
  if (!created) throw new Error(result.errors[0] ?? `${item.name} · ${item.app}`);
  return created;
}

export function replaceGoogleClient(previous: string, clientId: string, secret: string): Promise<void> {
  return trackMcpServerMutation(
    mcpRequest("/connectors/google-client", {
      method: "PUT",
      body: { previous_client_id: previous, client_id: clientId, client_secret: secret },
    }),
  );
}
