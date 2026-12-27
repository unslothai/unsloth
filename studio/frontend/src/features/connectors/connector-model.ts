// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useT } from "@/i18n";
import type { McpServerConfig, McpServerToolInfo } from "@/features/chat";
import type { McpServerProbeResult, SlackPermission } from "../chat/api/mcp-servers-api";
import type { ConnectionStatus } from "../chat/connection-status.ts";
import { normalizeMcpUrl } from "../chat/mcp-server-url.ts";
import { alsoCalled } from "./search-words.ts";
import type {
  ConnectorAuth,
  ConnectorAuthState,
  ConnectorCategory,
  ConnectorEntry,
} from "./api.ts";

export const CONNECTOR_CALLBACK_PATH = "/api/mcp/servers/oauth/callback";

const CATEGORY_ORDER: ConnectorCategory[] = ["popular", "work"];

function parseUrl(value: string): URL | null {
  try {
    return new URL(value);
  } catch {
    return null;
  }
}

export function isRemoteServer(server: McpServerConfig): boolean {
  if (server.builtin_id) return false;
  const normalized = normalizeMcpUrl(server.url);
  if (normalized.startsWith("studio:")) return false;
  return /^https?:\/\//i.test(server.url.trim());
}

export function isLocalServer(server: McpServerConfig): boolean {
  return !server.builtin_id && !isRemoteServer(server) && !normalizeMcpUrl(server.url).startsWith("studio:");
}

export function isAddedServer(server: McpServerConfig): boolean {
  return isRemoteServer(server) || isLocalServer(server);
}

export function serverLabel(server: McpServerConfig): string {
  return isLocalServer(server) ? server.program ?? "" : serverHost(server.url);
}

export function serverTab(
  server: McpServerConfig,
  catalog: readonly ConnectorEntry[],
): "apps" | "servers" {
  const isApp = catalog.length === 0 ? Boolean(server.connector_id) : Boolean(connectorForServer(server, catalog));
  return isApp ? "apps" : "servers";
}

export function anotherAccountName(name: string, servers: readonly McpServerConfig[]): string {
  const taken = new Set(servers.map((server) => server.display_name));
  let count = 2;
  while (taken.has(`${name} ${count}`)) count += 1;
  return `${name} ${count}`;
}

export type ToolChoice = "allow" | "ask" | "off";

export function toolChoice(server: McpServerConfig, tool: Pick<McpServerToolInfo, "name" | "changes">): ToolChoice {
  if (server.disabled_tools?.includes(tool.name)) return "off";
  const saved = server.tool_permissions ?? {};
  const choice = saved[tool.name] ?? saved["*"] ?? "changes";
  return choice === "changes" ? (tool.changes === false ? "allow" : "ask") : choice;
}

export function connectorForServer(
  server: McpServerConfig,
  catalog: readonly ConnectorEntry[],
): ConnectorEntry | undefined {
  // Never give a repointed row the provider's identity.
  const address = (value: string) => parseUrl(value)?.href.replace(/\/+$/, "") ?? "";
  return catalog.find((entry) =>
    (!server.connector_id || server.connector_id === entry.id) &&
    ((entry.category !== "google" && !["slack", "dropbox", "discord", "telegram"].includes(entry.id)) || server.connector_id === entry.id) &&
    (entry.auth === "oauth") === server.use_oauth &&
    (entry.auth !== "token" || Object.keys(server.headers).some(
      (key) => key.toLowerCase() === entry.token_header?.toLowerCase(),
    )) &&
    (server.connector_id ? server.url === entry.url : address(server.url) === address(entry.url))
  );
}

export function signInKeyFor(
  states: Record<string, { status: string; target?: string }>,
  serverId: string,
): string {
  if (states[serverId]) return serverId;
  const provisional = Object.entries(states).find(
    ([, state]) => state.target === serverId && state.status !== "failed",
  );
  return provisional ? provisional[0] : serverId;
}

export type ConnectorView =
  | { kind: "list" }
  | { kind: "connect"; entryId: string | null; editId?: string; anotherOf?: string; local?: boolean }
  | { kind: "settings"; serverId: string }
  | { kind: "detail"; serverId: string; fromGoogle?: boolean }
  | { kind: "google" };

export function sameConnectorView(a: ConnectorView, b: ConnectorView): boolean {
  if ((a.kind === "detail" || a.kind === "settings") && a.kind === b.kind) return a.serverId === b.serverId;
  if (a.kind === "connect" && b.kind === "connect") {
    return a.entryId === b.entryId && (a.editId ?? null) === (b.editId ?? null) && (a.anotherOf ?? null) === (b.anotherOf ?? null);
  }
  return a.kind === b.kind;
}

// "mcp.example.com/mcp" is what people paste; only a bare host gets a scheme, never a command or another scheme.
export function completeConnectorUrl(value: string): string {
  const trimmed = value.trim();
  if (!trimmed || /\s/.test(trimmed) || /^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed)) return trimmed;
  const host = trimmed.split(/[/?#]/, 1)[0].replace(/:\d+$/, "");
  const local = host === "localhost" || host === "[::1]" || /^127(\.\d{1,3}){3}$/.test(host);
  if (!local && !/^[a-z0-9-]+(\.[a-z0-9-]+)+$/i.test(host)) return trimmed;
  return `${local ? "http" : "https"}://${trimmed}`;
}

// Keeps enough to recognise the account in a screenshot or over a shoulder, not enough to read it.
export function maskAccount(account: string): string {
  const at = account.lastIndexOf("@");
  const [name, domain] = at > 0 ? [account.slice(0, at), account.slice(at)] : [account, ""];
  const lead = name.startsWith("@") ? 2 : 1;
  return `${name.slice(0, lead)}${"•".repeat(Math.min(6, Math.max(2, name.length - lead)))}${domain}`;
}

export function canParseUrl(value: string): boolean {
  return parseUrl(value) !== null;
}

export function serverHost(url: string): string {
  return parseUrl(url)?.host ?? url;
}

export function isSafeAuthorizationUrl(url: string | null | undefined): url is string {
  const protocol = url ? parseUrl(url)?.protocol : undefined;
  return protocol === "https:" || protocol === "http:";
}

export function searchable(entry: ConnectorEntry): string {
  return `${entry.name} ${entry.description} ${entry.id} ${serverHost(entry.url)} ${alsoCalled(entry.id)}`.toLowerCase();
}

/** Words to look for, or a test of its own. */
export type Wanted = string | ((text: string) => boolean);

function hasTerms(haystack: string, query: Wanted): boolean {
  if (typeof query === "function") return query(haystack);
  return query.toLowerCase().split(/\s+/).filter(Boolean).every((term) => haystack.includes(term));
}

export function matchesConnector(
  server: McpServerConfig,
  entry: ConnectorEntry | undefined,
  query: string,
): boolean {
  const haystack = [
    server.display_name,
    serverLabel(server),
    entry && searchable(entry),
    entry?.category === "google" && "google workspace",
  ].filter(Boolean).join(" ").toLowerCase();
  return hasTerms(haystack, query);
}

export function connectorNeedsSignIn(server: McpServerConfig, state?: ConnectorAuthState): boolean {
  return server.use_oauth && (state === "signed_out" || state === "expired");
}

export function menuConnectors(
  servers: readonly McpServerConfig[],
  catalog: readonly ConnectorEntry[],
  query = "",
): { server: McpServerConfig; entry?: ConnectorEntry; description: string }[] {
  return servers.filter(isRemoteServer).flatMap((server) => {
    const entry = connectorForServer(server, catalog);
    const description = entry ? entry.description.split(". ")[0].replace(/\.$/, "") : serverHost(server.url);
    return matchesConnector(server, entry, query) ? [{ server, entry, description }] : [];
  });
}

const MENU_SUGGEST_UNTIL = 2;
export const MENU_CONNECTOR_ROWS = 5;

export function rankMenuConnectors<T extends { server: McpServerConfig }>(
  rows: readonly T[],
  recent: readonly string[],
  query = "",
): T[] {
  if (query) return [...rows];
  const rank = (row: T) => {
    const at = recent.indexOf(row.server.id);
    return at >= 0 ? at : recent.length;
  };
  return rows
    .map((row, index) => ({ row, index, rank: rank(row) }))
    .sort((a, b) => a.rank - b.rank || a.index - b.index)
    .slice(0, MENU_CONNECTOR_ROWS)
    .map(({ row }) => row);
}

export function hiddenActiveConnectors<T extends { server: McpServerConfig }>(
  rows: readonly T[],
  shown: readonly T[],
  isActive: (server: McpServerConfig) => boolean,
  revealed: readonly string[] = [],
): T[] {
  return rows.filter((row) => !shown.includes(row) && (revealed.includes(row.server.id) || isActive(row.server)));
}

const MENU_DEFAULT_IDS = ["gmail", "google-drive", "telegram", "google-calendar", "google-docs", "slack", "discord"];

export function menuSuggestedConnectors(
  servers: readonly McpServerConfig[],
  catalog: readonly ConnectorEntry[],
  query = "",
): ConnectorEntry[] {
  if (!query && servers.filter(isRemoteServer).length >= MENU_SUGGEST_UNTIL) return [];
  const added = new Set(servers.flatMap((server) => connectorForServer(server, catalog)?.id ?? []));
  const candidates = query.trim() ? catalog : MENU_DEFAULT_IDS.flatMap((id) => catalog.filter((entry) => entry.id === id));
  return candidates.filter(
    (entry) => !added.has(entry.id) && hasTerms(`${entry.name} ${entry.description}`.toLowerCase(), query),
  );
}

export function googleWorkspaceMatches(
  catalog: readonly ConnectorEntry[],
  query: Wanted = "",
): boolean {
  const google = catalog.filter((entry) => entry.category === "google");
  return google.length > 0 && hasTerms(`google workspace ${google.map(searchable).join(" ")}`, query);
}

const GOOGLE_TILE_IDS = ["gmail", "google-drive", "google-calendar"];

export function googleAppTiles(
  catalog: readonly ConnectorEntry[],
  query: Wanted = "",
): ConnectorEntry[] {
  return GOOGLE_TILE_IDS.flatMap((id) => catalog.filter((entry) => entry.id === id)).filter((entry) =>
    hasTerms(`google workspace ${searchable(entry)}`, query),
  );
}

export function buildConnectorGallery(
  catalog: readonly ConnectorEntry[],
  query: Wanted = "",
): { id: ConnectorCategory; items: ConnectorEntry[] }[] {
  return CATEGORY_ORDER.map((id) => ({
    id,
    items: catalog.filter((entry) => entry.category === id && hasTerms(searchable(entry), query)),
  })).filter((group) => group.items.length > 0);
}

export interface ConnectorProbe {
  telegramWebhook?: boolean;
  discordApp?: McpServerProbeResult["discord_app"];
  ok: boolean;
  toolCount: number;
  toolNames?: string[];
  signInRequired?: boolean;
  error: string | null;
  checkedAt: number;
}

export interface ConnectorStatus extends ConnectionStatus {
  action?: "sign-in" | "reconnect" | "check";
}

const SIGN_IN_REQUIRED = /sign in to this app/i;

export function probeRequiresSignIn(probe: ConnectorProbe): boolean {
  return !probe.ok && (probe.signInRequired ?? SIGN_IN_REQUIRED.test(probe.error ?? ""));
}

export function connectorStatus(
  t: ReturnType<typeof useT>,
  server: McpServerConfig,
  options: {
    authState?: ConnectorAuthState;
    probe?: ConnectorProbe;
    checking?: boolean;
    signingIn?: boolean;
  },
): ConnectorStatus {
  if (options.signingIn) return { tone: "muted", label: t("settings.connectors.signingIn") };
  if (options.checking) return { tone: "muted", label: t("settings.apiKeys.decisionApi.checking") };
  const probe = options.probe;
  const refusal = server.probe_error
    ? { detail: server.probe_error, full: server.probe_error }
    : {};
  if (server.use_oauth) {
    if (options.authState === "expired") {
      return { tone: "warn", label: t("settings.connectors.expired"), action: "reconnect", ...refusal };
    }
    if (options.authState === "signed_out" || (probe && probeRequiresSignIn(probe))) {
      return { tone: "warn", label: t("settings.connectors.signedOut"), action: "sign-in", ...refusal };
    }
  }
  if (server.probe_error) {
    return { tone: "error", label: t("settings.connectors.failed"), action: "check", ...refusal };
  }
  if (server.use_oauth && !options.authState && server.is_enabled) {
    return { tone: "warn", label: t("settings.resources.environment.unknown"), action: "check" };
  }
  if (!server.is_enabled && !probe) return { tone: "muted", label: t("settings.mcp.status.off") };
  if (probe && !probe.ok) {
    const message = (probe.error ?? "").trim() || t("settings.connectors.failed");
    return { tone: "error", label: t("settings.connectors.failed"), detail: message, full: message, action: "check" };
  }
  if (probe?.telegramWebhook) {
    return { tone: "warn", label: "Send only", detail: "Telegram webhook active", action: "check" };
  }
  if (probe) {
    return {
      tone: "ok",
      label: t("settings.connectors.connected"),
      detail: toolsSummary(t, probe.toolCount, offToolCount(server, probe)),
    };
  }
  return {
    tone: "muted",
    label: server.use_oauth ? t("settings.connectors.signedIn") : t("studio.preview.ready"),
  };
}

// Connectors that need the user (sign-in, a failed check) lead the list; the rest keep their order.
export function attentionFirst<T>(rows: readonly T[], statusOf: (row: T) => ConnectorStatus): T[] {
  const needs = (row: T) => (statusOf(row).action ? 0 : 1);
  return rows.map((row, index) => ({ row, index })).sort(
    (a, b) => needs(a.row) - needs(b.row) || a.index - b.index,
  ).map(({ row }) => row);
}

function offToolCount(server: McpServerConfig, probe: ConnectorProbe): number {
  const disabled = new Set(server.disabled_tools);
  return probe.toolNames
    ? probe.toolNames.filter((name) => disabled.has(name)).length
    : Math.min(probe.toolCount, disabled.size);
}

export function filterTools(tools: McpServerToolInfo[], query: string): McpServerToolInfo[] {
  const terms = query.toLowerCase().split(/[\s_-]+/).filter(Boolean);
  if (!terms.length) return tools;
  return tools.filter((tool) => {
    const text = [tool.name, tool.title, tool.description].join(" ").toLowerCase();
    return terms.every((term) => text.includes(term));
  });
}

export function setToolsEnabled(
  disabled: ReadonlySet<string>,
  tools: readonly { name: string }[],
  enabled: boolean,
): string[] {
  const next = new Set(disabled);
  for (const { name } of tools) {
    if (enabled) next.delete(name);
    else next.add(name);
  }
  return [...next];
}

export function toolsSummary(t: ReturnType<typeof useT>, total: number, disabled: number): string {
  return t("settings.mcp.tools.count", { on: Math.max(0, total - disabled), total });
}

export function tokenHeaders(
  entry: Pick<ConnectorEntry, "token_header" | "token_prefix">,
  token: string,
): Record<string, string> {
  const value = token.trim();
  const header = entry.token_header || "Authorization";
  const prefix = entry.token_prefix ?? "";
  return { [header]: value.startsWith(prefix) ? value : `${prefix}${value}` };
}

export function connectorClientReady(
  values: { auth: ConnectorAuth; clientId: string; clientSecret: string },
  needsClient: boolean,
  entry: ConnectorEntry | null,
  editing: McpServerConfig | null,
): boolean {
  if (values.auth !== "oauth") return true;
  const id = values.clientId.trim();
  if (!id) return !needsClient && !values.clientSecret;
  const needsSecret = needsClient && entry?.id !== "dropbox" && (entry?.needs_client || entry?.slack_scopes);
  return !needsSecret || Boolean(values.clientSecret ||
    (editing?.has_oauth_client_secret && id === editing.oauth_client_id));
}

export function connectorEdits(
  server: McpServerConfig,
  input: {
    name: string;
    url: string;
    auth: ConnectorAuth;
    headers?: Record<string, string>;
    clientId: string | null;
    clientSecret?: string;
    catalog: boolean;
    slackPermissions?: SlackPermission[];
  },
) {
  const previous = Object.keys(server.headers);
  const oauth = input.auth === "oauth";
  const patch: {
    displayName?: string;
    url?: string;
    useOauth?: boolean;
    oauthFlow?: "web";
    oauthClientId?: string | null;
    oauthClientSecret?: string;
    slackPermissions?: SlackPermission[];
    headers?: Record<string, string> | null;
  } = {};
  if (input.slackPermissions && slackPermissionsChanged(server, input.slackPermissions)) {
    patch.slackPermissions = input.slackPermissions;
  }
  if (input.name && server.display_name !== input.name) patch.displayName = input.name;
  if (!input.catalog) {
    if (server.url !== input.url) patch.url = input.url;
  }
  if (oauth !== server.use_oauth) {
    patch.useOauth = oauth;
    if (oauth) patch.oauthFlow = "web";
  }
  if (oauth) {
    if ((server.oauth_client_id ?? null) !== input.clientId) patch.oauthClientId = input.clientId;
    if (input.clientSecret) patch.oauthClientSecret = input.clientSecret;
  }
  if (input.headers) {
    const name = Object.keys(input.headers)[0];
    const replaced = input.catalog
      ? previous.find((key) => key.toLowerCase() === name.toLowerCase())
      : previous[0];
    const sameOrigin = new URL(input.url).origin === new URL(server.url).origin;
    const headers = sameOrigin ? { ...server.headers } : {};
    if (replaced) delete headers[replaced];
    patch.headers = { ...headers, ...input.headers };
  } else if (previous.length && (input.auth === "none" || (oauth && !server.use_oauth))) {
    patch.headers = null;
  }
  return patch;
}

export function slackPermissionsChanged(server: McpServerConfig, selected: SlackPermission[]) {
  const saved = server.slack_permissions ?? [];
  return saved.length !== selected.length || selected.some((item) => !saved.includes(item));
}

export function slackAppSetup(
  callback: string,
  groups: NonNullable<ConnectorEntry["slack_scopes"]>,
  selected: SlackPermission[],
) {
  const user = [...groups.public, ...selected.flatMap((group) => groups[group])];
  const manifest = {
    display_information: { name: "Unsloth", description: "Search and read Slack channels in Unsloth" },
    oauth_config: { redirect_urls: [callback], scopes: { user } },
    settings: { is_mcp_enabled: true },
  };
  const url = new URL("https://api.slack.com/apps");
  url.searchParams.set("new_app", "1");
  url.searchParams.set("manifest_json", JSON.stringify(manifest));
  return { url: url.href, scopes: user };
}

export function discordInstallUrl(applicationId: string): string | null {
  if (!/^[0-9]{1,20}$/.test(applicationId)) return null;
  const url = new URL("https://discord.com/oauth2/authorize");
  url.searchParams.set("client_id", applicationId);
  url.searchParams.set("scope", "bot");
  // View Channels and Read Message History only.
  url.searchParams.set("permissions", String((1 << 10) | (1 << 16)));
  return url.href;
}

export function parseSlackCredentials(text: string) {
  // Accept a labelled pair copied from Basic Information, never the signing secret.
  const pair = text.trim().match(/^Client ID\s*:?\s*(\d+\.\d+)\s+Client Secret\s*:?\s*([a-f0-9]{32})$/i);
  return pair ? { clientId: pair[1], clientSecret: pair[2] } : null;
}

export function googleDesktopCallback(callbackUrl: string): boolean {
  const url = parseUrl(callbackUrl);
  return Boolean(url && url.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname));
}

export function googlePersonalSetup(desktop: boolean): string {
  const type = desktop ? "desktop" : "web";
  return `https://console.cloud.google.com/auth/overview/personal?apis=ws%2Cwsmcp%2Ctasksmcp&clientType=${type}&isAgent=true`;
}

export function parseGoogleClient(text: string, desktop: boolean, callbackUrl: string) {
  if (text.length > 64 * 1024) return null;
  try {
    const { installed, web } = JSON.parse(text);
    if (installed && (!desktop || web)) return null;
    const client = installed ?? web;
    if (web && (!Array.isArray(web.redirect_uris) || !web.redirect_uris.includes(callbackUrl))) return null;
    const id = client?.client_id;
    const secret = client?.client_secret;
    if (
      typeof id !== "string" ||
      !/^[\w-]+\.apps\.googleusercontent\.com$/.test(id) ||
      typeof secret !== "string" || !secret.trim()
    ) return null;
    return { id, secret };
  } catch {
    return null;
  }
}
