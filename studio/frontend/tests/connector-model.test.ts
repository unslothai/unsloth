// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

import { en } from "../src/i18n/locales/en.ts";
import type { McpServerConfig } from "../src/features/chat/api/mcp-servers-api.ts";
import type { ConnectorEntry } from "../src/features/connectors/api.ts";
import {
  attentionFirst,
  canParseUrl,
  completeConnectorUrl,
  discordInstallUrl,
  parseSlackCredentials,
  connectorClientReady,
  connectorEdits,
  connectorNeedsSignIn,
  connectorForServer,
  connectorStatus,
  isSafeAuthorizationUrl,
  maskAccount,
  menuConnectors,
  menuSuggestedConnectors,
  tokenHeaders,
  googleWorkspaceMatches,
  buildConnectorGallery,
  probeRequiresSignIn,
  sameConnectorView,
  signInKeyFor,
  slackAppSetup,
  slackPermissionsChanged,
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
    display_name: "Notion",
    url: "https://mcp.notion.com/mcp",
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
    id: "notion",
    name: "Notion",
    description: "Pages and databases.",
    category: "popular",
    url: "https://mcp.notion.com/mcp",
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

test("a server matches its catalog entry by id, else by address", () => {
  const catalog = [entry(), entry({ id: "zapier", url: "https://mcp.zapier.com/api/v1/connect" })];
  assert.equal(connectorForServer(server({ connector_id: "notion" }), catalog)?.id, "notion");
  assert.equal(
    connectorForServer(server({ url: "https://MCP.zapier.com/api/v1/connect/" }), catalog)?.id,
    "zapier",
  );
  assert.equal(connectorForServer(server({ url: "https://other.example/mcp" }), catalog), undefined);
  assert.equal(connectorForServer(server({ connector_id: "notion", use_oauth: false }), catalog), undefined);
});

test("the + menu lists remote connectors in order with a short description, or the host", () => {
  const catalog = [entry({ description: "Search pages. Edit databases." })];
  const servers = [
    server({ id: "c", display_name: "Mine", url: "https://mcp.example.com/mcp", use_oauth: false }),
    server({ id: "b", builtin_id: "blender", url: "http://127.0.0.1:9876/mcp" }),
    server({ id: "l", connector_id: "notion", display_name: "Work" }),
    server({ id: "t", url: "studio:tools" }),
  ];
  const rows = menuConnectors(servers, catalog);
  assert.deepEqual(rows.map((row) => [row.server.id, row.description]), [
    ["c", "mcp.example.com"],
    ["l", "Search pages"],
  ]);
  assert.equal(menuConnectors(servers, catalog, "Notion")[0]?.server.display_name, "Work");
  assert.deepEqual(menuConnectors(servers, catalog, "SEARCH not").map((row) => row.server.id), ["l"]);
  assert.deepEqual(menuConnectors(servers, catalog, "example").map((row) => row.server.id), ["c"]);
  assert.deepEqual(menuConnectors(servers, catalog, "blender"), []);
});

test("an auth outage has a retry action", () => {
  const unknown = connectorStatus(t, server(), {});
  assert.equal(unknown.label, "Unknown");
  assert.equal(unknown.action, "check");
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
      error: "Sign in to this app first: open Settings > Apps, MCP & Skills and choose Sign in.",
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
  const off = server({ is_enabled: false });
  assert.equal(connectorStatus(t, off, { probe: { ok: true, toolCount: 2, error: null, checkedAt: 1 } }).label, "Connected");
});

test("webhook delivery shows limited capabilities", () => {
  const limited = connectorStatus(t, server({ use_oauth: false }), {
    probe: { telegramWebhook: true, ok: true, toolCount: 1, checkedAt: 1, error: null },
  });
  assert.equal(limited.tone, "warn");
  assert.match(limited.detail ?? "", /webhook/);
});

test("only http(s) sign-in pages are opened", () => {
  assert.equal(isSafeAuthorizationUrl("https://www.notion.so/install-integration?x=1"), true);
  assert.equal(isSafeAuthorizationUrl("javascript:alert(1)"), false);
  assert.equal(isSafeAuthorizationUrl(null), false);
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
  assert.equal(sameConnectorView({ kind: "google" }, { kind: "list" }), false);
  assert.equal(sameConnectorView({ kind: "detail", serverId: "a" }, { kind: "detail", serverId: "a" }), true);
  assert.equal(sameConnectorView({ kind: "detail", serverId: "a" }, { kind: "detail", serverId: "b" }), false);
  const page = readSrc("features/connectors/connectors-page.tsx");
  const finished = page.slice(page.indexOf("const onSignInFinished"), page.indexOf("const signIn = useConnectorSignIn"));
  assert.match(finished, /sameConnectorView\(origin, viewRef\.current\)/);
  assert.doesNotMatch(page, /signIn\.start\(/, "every sign-in records the view it started from");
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
  const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory() ? files(join(dir, entry.name)) : /\.tsx?$/.test(entry.name) ? [join(dir, entry.name)] : []);
  for (const file of files(fileURLToPath(new URL("../src/", import.meta.url)))) {
    assert.doesNotMatch(readFileSync(file, "utf8"), /URL\.canParse/, file);
  }
});

test("a pasted host gets a scheme; commands and other schemes are left for validation", () => {
  assert.equal(completeConnectorUrl(" mcp.example.com/mcp "), "https://mcp.example.com/mcp");
  assert.equal(completeConnectorUrl("localhost:8000/mcp"), "http://localhost:8000/mcp");
  assert.equal(completeConnectorUrl("127.0.0.1:8765/mcp"), "http://127.0.0.1:8765/mcp");
  assert.equal(completeConnectorUrl("http://example.com/mcp"), "http://example.com/mcp");
  for (const kept of ["", "npx -y some-server", "ftp://example.com/mcp", "example", "javascript:alert(1)"]) {
    assert.equal(completeConnectorUrl(kept), kept);
  }
});

test("connectors that need the user lead the list and the rest keep their order", () => {
  const status = { ok: {}, signIn: { action: "sign-in" }, failed: { action: "check" } } as const;
  const rows: (keyof typeof status)[] = ["ok", "signIn", "ok", "failed"];
  const sorted = attentionFirst(
    rows.map((kind, index) => ({ kind, index })),
    (row) => ({ tone: "muted", label: "", ...status[row.kind] }),
  );
  assert.deepEqual(sorted.map((row) => row.index), [1, 3, 0, 2]);
});

test("the signed-in account is masked until the user asks to see it", () => {
  assert.equal(maskAccount("ada.lovelace@example.com"), "a••••••@example.com");
  assert.equal(maskAccount("@studio_bot"), "@s••••••");
  assert.equal(maskAccount("Al"), "A••");
});

test("explicit sign-in state takes precedence over provider error text", () => {
  const probe = { ok: false, toolCount: 0, error: "Access revoked", checkedAt: 1 };
  assert.equal(probeRequiresSignIn({ ...probe, signInRequired: true }), true);
  assert.equal(probeRequiresSignIn({ ...probe, error: "Sign in to this app", signInRequired: false }), false);
});

test("a server's sign-in key follows its provisional attempt while that attempt runs", () => {
  const waiting = { status: "waiting", target: "srv" };
  assert.equal(signInKeyFor({ "new:gmail": waiting }, "srv"), "new:gmail");
  assert.equal(signInKeyFor({ "new:gmail": { status: "failed", target: "srv" } }, "srv"), "srv");
  assert.equal(signInKeyFor({ "new:gmail": waiting }, "other"), "other");
});

test("Slack app creation includes only the selected user scopes and current Studio callback", () => {
  const groups = {
    public: ["channels:read", "channels:history", "search:read.public"],
    private: ["groups:history"],
    messages: ["im:history"],
    send: ["chat:write"],
    upload: ["files:write"],
  };
  for (const host of ["http://localhost:8888", "https://studio.example.com/path", "https://sample.trycloudflare.com"]) {
    const callback = host + "/api/mcp/servers/oauth/callback";
    const setup = slackAppSetup(callback, groups, []);
    const link = new URL(setup.url);
    assert.equal(link.origin, "https://api.slack.com");
    assert.equal(link.searchParams.get("new_app"), "1");
    assert.deepEqual(JSON.parse(link.searchParams.get("manifest_json")!), {
      display_information: { name: "Unsloth", description: "Search and read Slack channels in Unsloth" },
      oauth_config: { redirect_urls: [callback], scopes: { user: groups.public } },
      settings: { is_mcp_enabled: true },
    });
    const extra = slackAppSetup(callback, groups, ["send", "messages"]);
    assert.deepEqual(extra.scopes, [...groups.public, "chat:write", "im:history"]);
  }
});

test("Slack permissions survive unrelated edits and clearing them requests new consent", () => {
  const saved = server({ connector_id: "slack", slack_permissions: ["private", "send"] });
  const input = { name: saved.display_name, url: saved.url, catalog: true, clientId: null, auth: "oauth" } as const;
  assert.equal(slackPermissionsChanged(saved, ["send", "private"]), false);
  assert.deepEqual(connectorEdits(saved, input), {});
  assert.deepEqual(connectorEdits(saved, { ...input, slackPermissions: [] }), { slackPermissions: [] });
  assert.equal(slackPermissionsChanged(server(), []), false);
});

test("native connectors require their catalog ID and Discord accepts raw or prefixed tokens", () => {
  for (const id of ["dropbox", "discord"]) {
    const catalog = [entry({ id, category: "popular" })];
    assert.equal(connectorForServer(server(), catalog), undefined);
    assert.equal(connectorForServer(server({ connector_id: id }), catalog)?.id, id);
  }
  const discord = entry({ token_header: "Authorization", token_prefix: "Bot " });
  for (const value of ["Bot abc", "abc", " abc "]) {
    assert.deepEqual(tokenHeaders(discord, value), { Authorization: "Bot abc" });
  }
  assert.deepEqual(tokenHeaders(discord, "BotXYZ"), { Authorization: "Bot BotXYZ" });
});

test("Google Workspace groups individual apps and matches searches for their services", () => {
  const apps = [
    entry({ id: "gmail", name: "Gmail", category: "google" }),
    entry({ id: "google-drive", name: "Google Drive", category: "google" }),
  ];
  assert.equal(googleWorkspaceMatches(apps, "gmail"), true);
  assert.equal(googleWorkspaceMatches(apps, "workspace drive"), true);
  assert.equal(googleWorkspaceMatches(apps, "unrelated"), false);
  assert.deepEqual(buildConnectorGallery(apps), []);
  assert.equal(connectorForServer(server(), apps), undefined);
});

test("Discord requests only bot installation, View Channels and Read Message History", () => {
  const invite = new URL(discordInstallUrl("123456789012345678")!);
  assert.equal(invite.origin + invite.pathname, "https://discord.com/oauth2/authorize");
  assert.deepEqual(Object.fromEntries(invite.searchParams), {
    client_id: "123456789012345678", scope: "bot", permissions: "66560",
  });
  assert.equal(discordInstallUrl("123&scope=identify"), null);
});

test("Slack imports only a labelled client pair", () => {
  const secret = "a".repeat(32);
  assert.deepEqual(parseSlackCredentials("Client ID\n123.456\nClient Secret\n" + secret), {
    clientId: "123.456", clientSecret: secret,
  });
  assert.equal(parseSlackCredentials("Client ID: 123.456\nSigning Secret: " + secret), null);
  assert.equal(parseSlackCredentials("Client ID: 123.456\nClient Secret: " + secret + "\nOther"), null);
});

test("the + menu suggests Gmail, Drive, Calendar, Docs, Slack and Discord until each is added", async () => {
  const { menuSuggestedConnectors } = await import("../src/features/connectors/connector-model.ts");
  const entry = (id: string, category = "popular") => ({
    id, name: id, description: `${id} things. More.`, category, url: `https://${id}.example/mcp`, auth: "oauth",
    docs_url: null, token_header: null, token_prefix: null, token_hint: null, token_url: null, needs_client: false, client_hint: null,
  });
  const catalog = [entry("notion"), entry("discord"), entry("slack"), entry("gmail", "google"), entry("google-drive", "google")] as never[];
  assert.deepEqual(menuSuggestedConnectors([], catalog).map((e: { id: string }) => e.id), ["gmail", "google-drive", "slack", "discord"]);
  const slack = { id: "s", display_name: "Slack", url: "https://slack.example/mcp", headers: {}, is_enabled: true, use_oauth: true, connector_id: "slack" } as never;
  assert.deepEqual(menuSuggestedConnectors([slack], catalog).map((e: { id: string }) => e.id), ["gmail", "google-drive", "discord"]);
  assert.deepEqual(menuSuggestedConnectors([], catalog, "disc").map((e: { id: string }) => e.id), ["discord"]);
});

test("an app not yet added says Add, in the + menu, its add page and the Google page", () => {
  assert.equal(en.settings.connectors.add, "Add");
  assert.match(readSrc("features/connectors/connector-connect.tsx"), /: !editing\s*\? t\("settings\.connectors\.add"\)/);
  assert.match(readSrc("features/connectors/google-workspace.tsx"), /data-google-connect=\{entry\.id\}\s*>\s*\{t\("settings\.connectors\.add"\)\}/);
  assert.match(readSrc("features/chat/mcp-composer-button.tsx"), /data-mcp-suggested=\{entry\.id\}[\s\S]{0,400}t\("settings\.connectors\.add"\)/);
});

test("the + menu shows the 5 most recently used apps, and drops the suggestions once 2 apps are added", async () => {
  const { rankMenuConnectors, menuSuggestedConnectors } = await import("../src/features/connectors/connector-model.ts");
  const server = (id: string) => ({ id, display_name: id, url: `https://${id}.example/mcp`, headers: {}, is_enabled: true, use_oauth: true }) as never;
  const rows = ["a", "b", "c", "d", "e", "f", "g"].map((id) => ({ server: server(id) as { id: string } }));
  assert.deepEqual(rankMenuConnectors(rows as never[], ["f", "c"]).map((r: { server: { id: string } }) => r.server.id), ["f", "c", "a", "b", "d"]);
  assert.equal(rankMenuConnectors(rows as never[], [], "x").length, 7);
  const entry = (id: string) => ({ id, name: id, description: "x", category: "popular", url: `https://${id}.example/mcp`, auth: "oauth" }) as never;
  const catalog = [entry("slack"), entry("discord")];
  assert.equal(menuSuggestedConnectors([server("a")], catalog).length, 2);
  assert.equal(menuSuggestedConnectors([server("a"), server("b")], catalog).length, 0);
  assert.equal(menuSuggestedConnectors([server("a"), server("b")], catalog, "slack").length, 1);
});

test("the + menu keeps 5 app rows with every app on, and a More apps on row reveals the rest", async () => {
  const { hiddenActiveConnectors, rankMenuConnectors } = await import("../src/features/connectors/connector-model.ts");
  const rows = ["a", "b", "c", "d", "e", "f", "g"].map((id) => ({ server: { id } as McpServerConfig }));
  const ids = (picked: { server: { id: string } }[]) => picked.map((r) => r.server.id);
  const shown = rankMenuConnectors(rows, ["c"]);
  assert.deepEqual(ids(shown), ["c", "a", "b", "d", "e"]);
  assert.deepEqual(ids(hiddenActiveConnectors(rows, shown, () => true)), ["f", "g"]);
  assert.deepEqual(ids(hiddenActiveConnectors(rows, shown, (s) => s.id === "g" || s.id === "a")), ["g"]);
  assert.deepEqual(hiddenActiveConnectors(rows, shown, () => false), []);
  assert.deepEqual(hiddenActiveConnectors(rows, rankMenuConnectors(rows, [], "x"), () => true), []);
  // Unticking a revealed app keeps its row, or the next app would slide under the pointer.
  assert.deepEqual(ids(hiddenActiveConnectors(rows, shown, (s) => s.id === "g", ["f"])), ["f", "g"]);
  const src = readSrc("features/chat/mcp-composer-button.tsx");
  assert.match(src, /\(server\) => checked\(server\) && !server\.all_chat_tools_off,\n\s*held\?\.revealed,/);
  assert.equal(src.match(/\?\.recent \?\? recentConnectorIds/g)?.length, 2);
  assert.match(src, /\(held \? \[\.\.\.shown, \.\.\.hidden\] : shown\)\.map\(renderApp\)/);
  // The open expander renders nothing, so it must not count as a search result.
  assert.match(src, /if \(query \|\| \(hidden\.length === 0 && !held\)\) return rows;/);
  assert.match(src, /<span className="min-w-0">\{t\("settings\.connectors\.moreAppsOn", \{ count \}\)/);
  // The first revealed app takes over the focus or keyboard highlight of the row it replaces.
  assert.match(src, /if \(open\) handoff\.current\?\.\(\);/);
  assert.equal(en.settings.connectors.moreAppsOn, "More apps on ({count})");
});

test("a tool call or a menu pick marks a connected app as used", async () => {
  const { mcpToolServerId } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  assert.equal(mcpToolServerId("mcp__abc123__search"), "abc123");
  assert.equal(mcpToolServerId("web_search"), null);
  assert.match(readSrc("features/chat/api/chat-adapter.ts"), /if \(toolEvent\.type === "tool_start"\) noteMcpToolUse\(toolEvent\.tool_name\);/);
  assert.match(readSrc("features/chat/mcp-composer-button.tsx"), /if \(opts\.existing\) noteConnectorUse\(opts\.existing\.id\);/);
});

test("MCP submenu: Unsloth always; then what is on, the 3 most recently used, and suggestions until another server is on", async () => {
  const src = readSrc("features/chat/mcp-composer-button.tsx");
  assert.match(src, /const MCP_SUGGESTED_EXAMPLES = \["unsloth-docs", "huggingface", "blender", "unreal"\];/);
  assert.match(src, /const MCP_RECENT_EXAMPLES = 3;/);
  assert.match(src, /const MCP_MORE_EDITOR_ORDER: readonly EditorMcpId\[\] = \["godot", "unity", "figma", "roblox", "unreal"\];/);
  assert.match(src, /const MCP_SUGGEST_UNTIL = 1;/);
  assert.match(src, /\.filter\(\(id\) => exampleIds\.includes\(id\) && id !== MCP_PINNED_PRESET && !exampleOn\(id\)\)\s*\.slice\(0, MCP_RECENT_EXAMPLES\);/);
  assert.match(src, /const mainExamples = \[MCP_PINNED_PRESET, \.\.\.examplesOn, \.\.\.recentExamples, \.\.\.suggestedExamples\]/);
  const { usePlusMenuPrefsStore, noteMcpExamples } = await import("../src/features/chat/stores/plus-menu-prefs-store.ts");
  usePlusMenuPrefsStore.setState({ usedMcpExamples: [] });
  noteMcpExamples(["context7"]);
  noteMcpExamples(["blender"]);
  noteMcpExamples(["unreal", "context7"]);
  assert.deepEqual(usePlusMenuPrefsStore.getState().usedMcpExamples, ["unreal", "context7", "blender"]);
  const before = usePlusMenuPrefsStore.getState().usedMcpExamples;
  noteMcpExamples(["unreal", "context7"]);
  assert.equal(usePlusMenuPrefsStore.getState().usedMcpExamples, before);
});

test("only an example turned on counts as a use: not the whole enabled set, not turning one off, not a reload", async () => {
  const { newlyEnabledExamples, noteMcpExamples, usePlusMenuPrefsStore } = await import(
    "../src/features/chat/stores/plus-menu-prefs-store.ts"
  );
  usePlusMenuPrefsStore.setState({ usedMcpExamples: [] });
  let seen: string[] | null = null;
  const observe = (now: string[]) => {
    const added = newlyEnabledExamples(seen, now, usePlusMenuPrefsStore.getState().usedMcpExamples);
    seen = now;
    if (added.length > 0) noteMcpExamples(added);
  };
  observe([]);
  observe(["context7"]);
  observe(["context7", "huggingface"]);
  observe(["huggingface"]);
  observe([]);
  assert.deepEqual(usePlusMenuPrefsStore.getState().usedMcpExamples, ["huggingface", "context7"]);
  seen = null;
  observe(["context7", "huggingface"]);
  assert.deepEqual(usePlusMenuPrefsStore.getState().usedMcpExamples, ["huggingface", "context7"]);
  assert.match(readSrc("features/chat/mcp-composer-button.tsx"), /newlyEnabledExamples\(before, now,/);
});

test("every app page's header tile has the same 10px corners, Google Workspace included", () => {
  for (const file of ["features/connectors/google-workspace.tsx", "features/connectors/connector-connect.tsx", "features/connectors/connector-detail.tsx"]) {
    assert.match(readSrc(file), /flex size-(?:12 shrink-0|full) items-center justify-center rounded-\[10px\] border/, file);
  }
});

test("typed searches include apps outside the default suggestions", () => {
  const catalog = [entry(), entry({ id: "github", name: "GitHub" })];
  assert.deepEqual(menuSuggestedConnectors([], catalog), []);
  assert.deepEqual(menuSuggestedConnectors([], catalog, "github").map((row) => row.id), ["github"]);
});

test("a failed OAuth registration only requires an ID in OAuth mode", () => {
  const values = { auth: "oauth", clientId: "", clientSecret: "" } as const;
  assert.equal(connectorClientReady(values, true, null, null), false);
  for (const auth of ["token", "none"] as const) {
    assert.equal(connectorClientReady({ ...values, auth }, true, null, null), true);
  }
  const client = { ...values, clientId: "public" };
  assert.equal(connectorClientReady(client, true, null, null), true);
  assert.equal(connectorClientReady(client, true, entry({ id: "dropbox", needs_client: true }), null), true);
  const confidential = entry({ id: "hubspot", needs_client: true });
  assert.equal(connectorClientReady(client, true, confidential, null), false);
  const saved = server({ oauth_client_id: "public", has_oauth_client_secret: true });
  assert.equal(connectorClientReady(client, true, confidential, saved), true);
  assert.equal(connectorClientReady({ ...client, clientId: "new" }, true, confidential, saved), false);
});

test("a current refusal supersedes a previous successful connector probe", () => {
  const probe = { ok: true, toolCount: 3, error: null, checkedAt: Date.now() };
  const row = server({ use_oauth: false, probe_error: "Token refused" });
  const status = connectorStatus(t, row, { probe });
  assert.equal(status.tone, "error");
  assert.equal(status.full, "Token refused");
  assert.equal(status.action, "check");
  assert.equal(connectorStatus(t, { ...row, probe_error: null }, { probe }).tone, "ok");
});

test("a signed-out or expired OAuth app cannot count as active for chat", () => {
  assert.equal(connectorNeedsSignIn(server(), "signed_out"), true);
  assert.equal(connectorNeedsSignIn(server(), "expired"), true);
  assert.equal(connectorNeedsSignIn(server(), "signed_in"), false);
  assert.equal(connectorNeedsSignIn(server({ use_oauth: false }), "signed_out"), false);
});

test("a stored refusal keeps the OAuth action needed to restore access", () => {
  const row = server({ probe_error: "Forbidden" });
  for (const [authState, action] of [
    ["expired", "reconnect"], ["signed_out", "sign-in"], ["signed_in", "check"],
  ] as const) {
    const status = connectorStatus(t, row, { authState });
    assert.equal(status.full, "Forbidden");
    assert.equal(status.action, action);
  }
});

test("a catalog app sits in the Apps tab, any other server in MCP servers", async () => {
  const { serverTab } = await import("../src/features/connectors/connector-model.ts");
  const entry = { id: "notion", category: "popular", auth: "none", url: "https://mcp.notion.com/mcp" } as never;
  const row = (url: string, connector_id: string | null = null) =>
    ({ url, connector_id, headers: {}, use_oauth: false, builtin_id: null }) as never;
  assert.equal(serverTab(row("https://mcp.notion.com/mcp", "notion"), [entry]), "apps");
  assert.equal(serverTab(row("https://other.example/mcp", "notion"), [entry]), "servers");
  assert.equal(serverTab(row("npx -y notes"), [entry]), "servers");
  assert.equal(serverTab(row("https://mcp.notion.com/mcp", "notion"), []), "apps");
});

test("a second account gets its own free name, and a catalog app can be renamed", async () => {
  const { anotherAccountName, connectorEdits } = await import("../src/features/connectors/connector-model.ts");
  const rows = ["Notion", "Notion 2"].map((display_name) => ({ display_name })) as never;
  assert.equal(anotherAccountName("Notion", rows), "Notion 3");
  const saved = { display_name: "Notion", url: "https://mcp.notion.com/mcp", headers: {}, use_oauth: true } as never;
  const input = { url: "https://mcp.notion.com/mcp", auth: "oauth", clientId: null, catalog: true } as const;
  assert.deepEqual(connectorEdits(saved, { ...input, name: "Work" }), { displayName: "Work" });
  assert.deepEqual(connectorEdits(saved, { ...input, name: "Notion" }), {});
});

test("Kling AI Global and China catalog entries match by id and address", () => {
  const globalKling = entry({
    id: "kling-ai",
    name: "Kling AI",
    url: "https://kling.ai/mcp/plugin",
  });
  const chinaKling = entry({
    id: "kling-ai-cn",
    name: "Kling AI (China)",
    url: "https://klingai.com/mcp/plugin",
  });
  const catalog = [globalKling, chinaKling];
  assert.equal(connectorForServer(server({ connector_id: "kling-ai", url: globalKling.url }), catalog)?.id, "kling-ai");
  assert.equal(connectorForServer(server({ url: "https://klingai.com/mcp/plugin/" }), catalog)?.id, "kling-ai-cn");
});
