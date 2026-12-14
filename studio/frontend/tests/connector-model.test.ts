// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { en } from "../src/i18n/locales/en.ts";
import type { McpServerConfig } from "../src/features/chat/api/mcp-servers-api.ts";
import type { ConnectorEntry } from "../src/features/connectors/api.ts";
import {
  buildConnectorGallery,
  canParseUrl,
  connectorEdits,
  connectorForServer,
  connectorStatus,
  filterTools,
  matchesConnector,
  googleWorkspaceMatches,
  isRemoteServer,
  isSafeAuthorizationUrl,
  probeRequiresSignIn,
  sameConnectorView,
  setToolsEnabled,
  signInKeyFor,
  tokenHeaders,
  toolsSummary,
} from "../src/features/connectors/connector-model.ts";

const t: Parameters<typeof connectorStatus>[0] = (key, values) => {
  const message = key.split(".").reduce<unknown>((obj, part) => (obj as Record<string, unknown>)[part], en);
  assert.equal(typeof message, "string");
  return String(message).replace(/\{(\w+)\}/g, (_, name) => String(values?.[name]));
};

function server(patch: Partial<McpServerConfig> = {}): McpServerConfig {
  return {
    id: "s1",
    builtin_id: null,
    display_name: "Linear",
    url: "https://mcp.linear.app/mcp",
    headers: {},
    is_enabled: true,
    use_oauth: true,
    oauth_flow: "web",
    created_at: "",
    updated_at: "",
    ...patch,
  };
}

function entry(patch: Partial<ConnectorEntry> = {}): ConnectorEntry {
  return {
    id: "linear",
    name: "Linear",
    description: "Issues and projects.",
    category: "popular",
    url: "https://mcp.linear.app/mcp",
    auth: "oauth",
    docs_url: null,
    token_header: null,
    token_prefix: null,
    token_hint: null,
    token_url: null,
    needs_client: false,
    client_hint: null,
    ...patch,
  };
}

test("only remote, user-added servers are connectors", () => {
  assert.equal(isRemoteServer(server()), true);
  assert.equal(isRemoteServer(server({ builtin_id: "blender" })), false);
  assert.equal(isRemoteServer(server({ url: "npx -y some-server" })), false);
  assert.equal(isRemoteServer(server({ url: "http://127.0.0.1/mcp/studio-tools" })), false);
});

test("a server matches its catalog entry by id, else by address", () => {
  const catalog = [entry(), entry({ id: "context7", url: "https://mcp.context7.com/mcp" })];
  assert.equal(connectorForServer(server({ connector_id: "linear" }), catalog)?.id, "linear");
  assert.equal(
    connectorForServer(server({ url: "https://MCP.context7.com/mcp/" }), catalog)?.id,
    "context7",
  );
  assert.equal(connectorForServer(server({ url: "https://other.example/mcp" }), catalog), undefined);
});

test("status walks off, sign-in, failure and connected", () => {
  assert.equal(connectorStatus(t, server({ is_enabled: false }), {}).label, "Off");
  assert.equal(connectorStatus(t, server(), { signingIn: true }).label, "Signing in");
  const signIn = connectorStatus(t, server(), { authState: "signed_out" });
  assert.deepEqual([signIn.tone, signIn.action], ["warn", "sign-in"]);
  assert.equal(connectorStatus(t, server(), { authState: "expired" }).action, "reconnect");
  const dead = connectorStatus(t, server(), {
    authState: "signed_in",
    probe: {
      ok: false,
      toolCount: 0,
      error: "Sign in to this connector first: open Settings > Connectors and choose Sign in.",
      checkedAt: 1,
    },
  });
  assert.equal(dead.action, "sign-in");
  const down = connectorStatus(t, server({ use_oauth: false }), {
    probe: { ok: false, toolCount: 0, error: "Connection refused", checkedAt: 1 },
  });
  assert.deepEqual([down.tone, down.label, down.detail], ["error", "Connection failed", "Connection refused"]);
  const ok = connectorStatus(t, server({ disabled_tools: ["a"] }), {
    authState: "signed_in",
    probe: { ok: true, toolCount: 3, error: null, checkedAt: 1 },
  });
  assert.deepEqual([ok.tone, ok.detail], ["ok", "2 of 3 on"]);
});

test("tool summaries read naturally", () => {
  assert.equal(toolsSummary(t, 1, 0), "1 of 1 on");
  assert.equal(toolsSummary(t, 4, 0), "4 of 4 on");
  assert.equal(toolsSummary(t, 4, 4), "0 of 4 on");
});

test("only http(s) sign-in pages are opened", () => {
  assert.equal(isSafeAuthorizationUrl("https://linear.app/oauth/authorize?x=1"), true);
  assert.equal(isSafeAuthorizationUrl("javascript:alert(1)"), false);
  assert.equal(isSafeAuthorizationUrl("data:text/html,hi"), false);
  assert.equal(isSafeAuthorizationUrl(null), false);
});

test("tokens get the connector's prefix once", () => {
  const github = { token_header: "Authorization", token_prefix: "Bearer " };
  assert.deepEqual(tokenHeaders(github, " ghp_abc "), { Authorization: "Bearer ghp_abc" });
  assert.deepEqual(tokenHeaders(github, "Bearer ghp_abc"), { Authorization: "Bearer ghp_abc" });
  assert.deepEqual(tokenHeaders({ token_header: "X-Api-Key", token_prefix: null }, "k"), {
    "X-Api-Key": "k",
  });
});

test("gallery groups by category and searches names and descriptions", () => {
  const catalog = [
    entry(),
    entry({ id: "vercel", name: "Vercel", category: "developer", description: "Deployments." }),
    entry({ id: "gmail", name: "Gmail", category: "google", description: "Mail." }),
  ];
  assert.deepEqual(
    buildConnectorGallery(catalog).map((group) => group.id),
    ["popular", "developer"],
  );
  assert.deepEqual(
    buildConnectorGallery(catalog, "deploy").flatMap((group) => group.items.map((i) => i.id)),
    ["vercel"],
  );
  assert.deepEqual(buildConnectorGallery(catalog, "nothing-here"), []);
  assert.equal(googleWorkspaceMatches(catalog), true);
  assert.equal(googleWorkspaceMatches(catalog, "mail"), true);
  assert.equal(googleWorkspaceMatches(catalog, "workspace"), true);
  assert.equal(googleWorkspaceMatches(catalog, "deploy"), false);
  assert.equal(googleWorkspaceMatches(catalog.filter((e) => e.category !== "google")), false);
});

test("a stale catalog id cannot badge a different endpoint or auth mode", () => {
  assert.equal(connectorForServer(server(), [entry({ category: "google" })]), undefined);
  for (const patch of [{ url: "https://other.example/mcp" }, { use_oauth: false }]) {
    assert.equal(connectorForServer(server({ connector_id: "linear", ...patch }), [entry()]), undefined);
  }
});

test("replacing a catalog token only patches the matching header", () => {
  const old = server({
    use_oauth: false,
    display_name: "Work GitHub",
    is_enabled: false,
    headers: { "X-Org": "work", authorization: "Bearer old" },
    disabled_tools: ["write"],
  });
  assert.deepEqual(connectorEdits(old, {
    catalog: true, name: "GitHub", url: old.url, auth: "token", clientId: null,
    headers: { Authorization: "Bearer new" },
  }), { headers: { "X-Org": "work", Authorization: "Bearer new" } });
});

test("renaming a legacy server leaves headers and the OAuth callback untouched", () => {
  const old = server({ oauth_flow: null, headers: { "X-Team": "a", "X-Org": "b" } });
  assert.deepEqual(connectorEdits(old, {
    catalog: false, name: "Renamed", url: old.url, auth: "oauth", clientId: null,
  }), { displayName: "Renamed" });
});

test("moving to another origin never copies old credentials", () => {
  const old = server({ use_oauth: false, headers: { "X-Team": "a", "X-Org": "b" } });
  const url = "https://elsewhere.test/mcp";
  const headers = { Authorization: "new" };
  assert.deepEqual(connectorEdits(old, {
    catalog: false, name: old.display_name, url, auth: "token", clientId: null, headers,
  }), { url, headers });
});

test("a finished sign-in only steers the view it was started from", () => {
  assert.equal(sameConnectorView({ kind: "google" }, { kind: "google" }), true);
  assert.equal(sameConnectorView({ kind: "google" }, { kind: "list" }), false);
  assert.equal(sameConnectorView({ kind: "google" }, { kind: "detail", serverId: "gmail" }), false);
  assert.equal(sameConnectorView({ kind: "detail", serverId: "a" }, { kind: "detail", serverId: "a" }), true);
  assert.equal(sameConnectorView({ kind: "detail", serverId: "a" }, { kind: "detail", serverId: "b" }), false);
  assert.equal(
    sameConnectorView({ kind: "connect", entryId: "linear" }, { kind: "connect", entryId: "linear", editId: undefined }),
    true,
  );
  assert.equal(
    sameConnectorView({ kind: "connect", entryId: "linear" }, { kind: "connect", entryId: "linear", editId: "s1" }),
    false,
  );
});

test("URL checks do not need URL.canParse, which WebKit before 17 lacks", (context) => {
  const original = Object.getOwnPropertyDescriptor(URL, "canParse");
  Reflect.deleteProperty(URL, "canParse");
  context.after(() => {
    if (original) Object.defineProperty(URL, "canParse", original);
  });
  assert.equal(canParseUrl("https://example.com/mcp"), true);
  assert.equal(canParseUrl("https://exa mple.com/mcp"), false);
  assert.equal(canParseUrl("not a url"), false);
});

test("bulk tool changes preserve choices outside the current listing", () => {
  const hidden = new Set(["delete_project"]);
  const visible = [{ name: "whoami" }, { name: "list_issues" }];
  const off = setToolsEnabled(hidden, visible, false);
  assert.deepEqual(off, ["delete_project", "whoami", "list_issues"]);
  assert.deepEqual(setToolsEnabled(new Set(off), visible, true), ["delete_project"]);
  assert.deepEqual([...hidden], ["delete_project"]);
  const status = connectorStatus(t, server({ disabled_tools: ["delete_project"] }), {
    authState: "signed_in",
    probe: {
      ok: true, toolCount: 2, toolNames: visible.map((tool) => tool.name), error: null, checkedAt: 1,
    },
  });
  assert.equal(status.detail, "2 of 2 on");
});

test("explicit sign-in state takes precedence over provider error text", () => {
  const probe = { ok: false, toolCount: 0, error: "Access revoked", checkedAt: 1 };
  assert.equal(probeRequiresSignIn({ ...probe, signInRequired: true }), true);
  assert.equal(probeRequiresSignIn({
    ...probe, error: "Sign in to this connector", signInRequired: false,
  }), false);
  assert.equal(probeRequiresSignIn({ ...probe, error: "Rate limited" }), false);
});

test("choosing None clears a custom OAuth header while a rename keeps it", () => {
  const old = server({ headers: { "X-Api-Key": "old" } });
  const input = { catalog: false, name: old.display_name, url: old.url, clientId: null };
  assert.deepEqual(connectorEdits(old, { ...input, auth: "none" }), { useOauth: false, headers: null });
  assert.deepEqual(connectorEdits(old, { ...input, name: "Other", auth: "oauth" }), { displayName: "Other" });
});

test("search includes saved aliases and provider metadata without indexing credentials", () => {
  const saved = server({
    display_name: "Dev tasks",
    headers: { Authorization: "private-token" },
    url: "https://mcp.linear.app/mcp?token=hidden",
  });
  assert.equal(matchesConnector(saved, entry(), "linear TASKS"), true);
  assert.equal(matchesConnector(saved, undefined, "mcp.linear.app dev"), true);
  for (const term of ["hidden", "private-token", "missing"]) {
    assert.equal(matchesConnector(saved, entry(), term), false);
  }
});

test("tool search matches title, identifier and description and limits both bulk actions", () => {
  const tools = [
    { name: "get_projects", title: "Workspaces" },
    { name: "list_projects", description: "Includes archived items" },
    { name: "delete_project" },
  ];
  assert.deepEqual(filterTools(tools, "WORKSPACES"), [tools[0]]);
  assert.deepEqual(filterTools(tools, "list projects archived"), [tools[1]]);
  const found = filterTools(tools, "projects");
  const disabled = setToolsEnabled(new Set(["delete_project"]), found, false);
  assert.deepEqual(disabled, ["delete_project", "get_projects", "list_projects"]);
  assert.deepEqual(setToolsEnabled(new Set(disabled), found, true), ["delete_project"]);
});

test("manual checks report their result even when chat access is off", () => {
  const off = server({ is_enabled: false });
  const probe = { ok: true, toolCount: 2, checkedAt: 1, error: null };
  assert.equal(connectorStatus(t, off, { probe }).label, "Connected");
  assert.equal(connectorStatus(t, off, { probe: { ...probe, ok: false, error: "Offline" } }).detail, "Offline");
  assert.equal(off.is_enabled, false);
});

test("a server's sign-in key follows its provisional attempt while that attempt runs", () => {
  const waiting = { status: "waiting", target: "srv" };
  assert.equal(signInKeyFor({ "new:gmail": waiting }, "srv"), "new:gmail");
  assert.equal(signInKeyFor({ "new:gmail": waiting, srv: { status: "waiting" } }, "srv"), "srv");
  assert.equal(signInKeyFor({ "new:gmail": { status: "failed", target: "srv" } }, "srv"), "srv");
  assert.equal(signInKeyFor({ "new:gmail": waiting }, "other"), "other");
});
