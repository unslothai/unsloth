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
  canParseUrl,
  discordInstallUrl,
  microsoftClientId,
  parseSlackCredentials,
  connectorEdits,
  connectorForServer,
  connectorStatus,
  isSafeAuthorizationUrl,
  menuConnectors,
  tokenHeaders,
  workspaceTiles,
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
    server({ id: "l", connector_id: "notion" }),
    server({ id: "t", url: "studio:tools" }),
  ];
  const rows = menuConnectors(servers, catalog);
  assert.deepEqual(rows.map((row) => [row.server.id, row.description]), [
    ["c", "mcp.example.com"],
    ["l", "Search pages"],
  ]);
  assert.deepEqual(menuConnectors(servers, catalog, "SEARCH not").map((row) => row.server.id), ["l"]);
  assert.deepEqual(menuConnectors(servers, catalog, "example").map((row) => row.server.id), ["c"]);
  assert.deepEqual(menuConnectors(servers, catalog, "blender"), []);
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
  const off = server({ is_enabled: false });
  assert.equal(connectorStatus(t, off, { probe: { ok: true, toolCount: 2, error: null, checkedAt: 1 } }).label, "Connected");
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

test("explicit sign-in state takes precedence over provider error text", () => {
  const probe = { ok: false, toolCount: 0, error: "Access revoked", checkedAt: 1 };
  assert.equal(probeRequiresSignIn({ ...probe, signInRequired: true }), true);
  assert.equal(probeRequiresSignIn({ ...probe, error: "Sign in to this connector", signInRequired: false }), false);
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
      display_information: { name: "Unsloth Studio", description: "Search and read Slack channels in Unsloth Studio" },
      oauth_config: { redirect_urls: [callback], scopes: { user: groups.public } },
      settings: { is_mcp_enabled: true },
    });
    const extra = slackAppSetup(callback, groups, ["send", "messages"]);
    assert.deepEqual(extra.scopes, [...groups.public, "chat:write", "im:history"]);
  }
});

test("Slack permissions survive unrelated edits and clearing them requests new consent", () => {
  const saved = server({ connector_id: "slack", slack_permissions: ["private", "send"] });
  const input = { name: "Slack", url: saved.url, catalog: true, clientId: null, auth: "oauth" } as const;
  assert.equal(slackPermissionsChanged(saved, ["send", "private"]), false);
  assert.deepEqual(connectorEdits(saved, input), {});
  assert.deepEqual(connectorEdits(saved, { ...input, slackPermissions: [] }), { slackPermissions: [] });
  assert.equal(slackPermissionsChanged(server(), []), false);
});

test("native connectors require their catalog ID and Discord accepts raw or prefixed tokens", () => {
  for (const id of ["microsoft-mail", "dropbox", "discord"]) {
    const catalog = [entry({ id, category: id === "microsoft-mail" ? "microsoft" : "popular" })];
    assert.equal(connectorForServer(server(), catalog), undefined);
    assert.equal(connectorForServer(server({ connector_id: id }), catalog)?.id, id);
  }
  const discord = entry({ token_header: "Authorization", token_prefix: "Bot " });
  for (const value of ["Bot abc", "abc", " abc "]) {
    assert.deepEqual(tokenHeaders(discord, value), { Authorization: "Bot abc" });
  }
  assert.deepEqual(tokenHeaders(discord, "BotXYZ"), { Authorization: "Bot BotXYZ" });
});

test("the two workspace cards group individual apps and match searches for their services", () => {
  const apps = [
    entry({ id: "gmail", name: "Gmail", category: "google" }),
    entry({ id: "microsoft-mail", name: "Outlook Mail", category: "microsoft" }),
    entry({ id: "microsoft-excel", name: "Excel", category: "microsoft" }),
  ];
  assert.deepEqual(workspaceTiles(apps).map((w) => w.id), ["google-workspace", "microsoft-365"]);
  assert.deepEqual(workspaceTiles(apps, "gmail").map((w) => w.provider), ["google"]);
  assert.deepEqual(workspaceTiles(apps, "Microsoft 365 Excel").map((w) => w.provider), ["microsoft"]);
  assert.deepEqual(workspaceTiles(apps, "outlook").map((w) => w.description), ["Outlook Mail · Excel"]);
  assert.deepEqual(buildConnectorGallery(apps), []);
  assert.equal(connectorForServer(server(), apps), undefined);
  assert.equal(sameConnectorView({ kind: "google" }, { kind: "microsoft" }), false);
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

test("Microsoft accepts pasted application IDs or extracts only appId from a manifest", () => {
  const appId = "11111111-2222-3333-4444-555555555555";
  assert.equal(microsoftClientId(" " + appId + " "), appId);
  assert.equal(microsoftClientId(JSON.stringify({ appId, id: "object id" })), appId);
  assert.equal(microsoftClientId(JSON.stringify({ id: appId })), "");
  assert.equal(microsoftClientId('{"appId":'), "");
});
