// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { mcpRequest, trackMcpServerMutation, type McpServerConfig } from "@/features/chat";
import type { SlackPermission } from "../chat/api/mcp-servers-api";

export type ConnectorAuth = "oauth" | "token" | "none";
export type WorkspaceProvider = "google" | "microsoft";
export type ConnectorCategory = "popular" | WorkspaceProvider | "work";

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
  microsoft_user_code?: string | null;
  server_id: string;
  status: "starting" | "waiting" | "finishing" | "connected" | "failed" | "cancelled";
  authorization_url: string | null;
  error: string | null;
  tool_count: number | null;
}

export function listConnectorCatalog(): Promise<ConnectorEntry[]> {
  return mcpRequest("/connectors");
}

export async function listConnectorAuthState(): Promise<Record<string, ConnectorAuthState>> {
  const rows = await mcpRequest<{ server_id: string; state: ConnectorAuthState }[]>("/auth-state");
  return Object.fromEntries(rows.map((row) => [row.server_id, row.state]));
}

export function startConnectorSignIn(
  serverId: string,
  callbackUrl: string,
  fresh = false,
): Promise<SignInFlow> {
  return mcpRequest(`/${serverId}/oauth/start`, {
    method: "POST",
    body: { callback_url: callbackUrl, fresh },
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

export function replaceWorkspaceClient(provider: WorkspaceProvider, previous: string, clientId: string, secret: string): Promise<void> {
  return trackMcpServerMutation(
    mcpRequest(`/connectors/${provider}-client`, {
      method: "PUT",
      body: { previous_client_id: previous, client_id: clientId, client_secret: secret },
    }),
  );
}
