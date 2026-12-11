// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { McpServerConfig } from "../chat/api/mcp-servers-api.ts";
import { normalizeMcpUrl } from "../chat/mcp-server-url.ts";
import type {
  ConnectorAuthState,
  ConnectorCategory,
  ConnectorEntry,
} from "./api.ts";

export const CONNECTOR_CALLBACK_PATH = "/api/mcp/servers/oauth/callback";

export const CONNECTOR_CATEGORY_LABELS: Record<ConnectorCategory, string> = {
  popular: "Popular",
  google: "Google",
  developer: "Developer tools",
  work: "Work and business",
};

const CATEGORY_ORDER: ConnectorCategory[] = ["popular", "developer", "work"];

export function isRemoteServer(server: McpServerConfig): boolean {
  if (server.builtin_id) return false;
  const normalized = normalizeMcpUrl(server.url);
  if (normalized.startsWith("studio:")) return false;
  return /^https?:\/\//i.test(server.url.trim());
}

export function connectorForServer(
  server: McpServerConfig,
  catalog: readonly ConnectorEntry[],
): ConnectorEntry | undefined {
  if (server.connector_id) {
    const byId = catalog.find((entry) => entry.id === server.connector_id);
    if (byId) return byId;
  }
  const url = normalizeMcpUrl(server.url);
  return catalog.find((entry) => normalizeMcpUrl(entry.url) === url);
}

export function serverHost(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

export function isSafeAuthorizationUrl(url: string | null | undefined): url is string {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export interface ConnectorGalleryGroup {
  id: ConnectorCategory;
  label: string;
  items: ConnectorEntry[];
}

function searchable(entry: ConnectorEntry): string {
  return `${entry.name} ${entry.description} ${entry.id} ${serverHost(entry.url)}`.toLowerCase();
}

export function googleWorkspaceMatches(
  catalog: readonly ConnectorEntry[],
  query = "",
): boolean {
  const google = catalog.filter((entry) => entry.category === "google");
  if (google.length === 0) return false;
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const haystack = `google workspace ${google.map(searchable).join(" ")}`;
  return terms.every((term) => haystack.includes(term));
}

export function buildConnectorGallery(
  catalog: readonly ConnectorEntry[],
  query = "",
): ConnectorGalleryGroup[] {
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = (entry: ConnectorEntry) => {
    const haystack = searchable(entry);
    return terms.every((term) => haystack.includes(term));
  };
  return CATEGORY_ORDER.map((id) => ({
    id,
    label: CONNECTOR_CATEGORY_LABELS[id],
    items: catalog.filter((entry) => entry.category === id && matches(entry)),
  })).filter((group) => group.items.length > 0);
}

export interface ConnectorProbe {
  ok: boolean;
  toolCount: number;
  error: string | null;
  checkedAt: number;
}

export type ConnectorStatusTone = "ok" | "warn" | "error" | "muted";

export interface ConnectorStatus {
  tone: ConnectorStatusTone;
  label: string;
  detail?: string;
  full?: string;
  action?: "sign-in" | "reconnect" | "check";
}

const SIGN_IN_REQUIRED = /sign in to this connector/i;

export function connectorStatus(
  server: McpServerConfig,
  options: {
    authState?: ConnectorAuthState;
    probe?: ConnectorProbe;
    checking?: boolean;
    signingIn?: boolean;
  },
): ConnectorStatus {
  if (options.signingIn) return { tone: "muted", label: "Signing in" };
  if (!server.is_enabled) return { tone: "muted", label: "Off" };
  if (options.checking) return { tone: "muted", label: "Checking" };
  const probe = options.probe;
  if (server.use_oauth) {
    if (options.authState === "expired") {
      return {
        tone: "warn",
        label: "Sign in again",
        detail: "The sign-in expired.",
        action: "reconnect",
      };
    }
    if (
      options.authState === "signed_out" ||
      (probe && !probe.ok && SIGN_IN_REQUIRED.test(probe.error ?? ""))
    ) {
      return {
        tone: "warn",
        label: "Needs sign-in",
        detail: "Sign in to use it in chat.",
        action: "sign-in",
      };
    }
  }
  if (probe && !probe.ok) {
    const message = (probe.error ?? "").trim() || "The server did not answer.";
    return {
      tone: "error",
      label: "Can't connect",
      detail: message,
      full: message,
      action: "check",
    };
  }
  if (probe) {
    return {
      tone: "ok",
      label: "Connected",
      detail: toolsSummary(probe.toolCount, offToolCount(server, probe.toolCount)),
    };
  }
  return {
    tone: "muted",
    label: server.use_oauth ? "Signed in" : "Ready",
  };
}

function offToolCount(server: McpServerConfig, total: number): number {
  return Math.min(total, server.disabled_tools?.length ?? 0);
}

export function toolsSummary(total: number, disabled: number): string {
  const on = Math.max(0, total - disabled);
  if (disabled === 0) return `${total} ${total === 1 ? "tool" : "tools"}`;
  return `${on} of ${total} tools on`;
}

export function signInErrorText(error: string | null | undefined): string {
  return (error ?? "").trim() || "Sign-in failed. Try again.";
}

export function tokenHeaders(
  entry: Pick<ConnectorEntry, "token_header" | "token_prefix">,
  token: string,
): Record<string, string> {
  const value = token.trim();
  const header = entry.token_header || "Authorization";
  const prefix = entry.token_prefix ?? "";
  return { [header]: value.startsWith(prefix.trim()) && prefix ? value : `${prefix}${value}` };
}
