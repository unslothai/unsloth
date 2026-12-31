// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");

const globals = globalThis as Record<string, unknown>;
useBrowserStore.subscribe(({ tabs }) => {
  for (const tab of tabs) if (tab.loading) queueMicrotask(() => useBrowserStore.getState().updateTab(tab.id, { loading: false }));
});

type Posted = { result: { ok: boolean; approved_lan_origin?: string; url?: string; text?: string; error?: string } };

async function navigate(id: string, url: string, context: { fullAccess?: boolean; blocked?: string[] } = {}) {
  const posted: Posted[] = [];
  globals.__authFetch = async (_url: string, init: { body: string }) => {
    posted.push(JSON.parse(init.body));
    return new Response(null, { status: 200 });
  };
  globals.__frameAgent = async (_tabId: string, op: Record<string, unknown>) => {
    if (op.op === "status") return { installed: true, result: { ok: true, requests: 0, quietMs: 1000 } };
    return { installed: true, result: { ok: true, text: "Local dev app", links: [] } };
  };
  await runBrowserAction(
    { id, sessionId: "s", op: "navigate", url, policy: { allowedDomains: [], blockedDomains: context.blocked ?? [] } },
    { runKey: "r", userText: `open ${url}`, fullAccess: context.fullAccess },
  );
  assert.equal(posted.length, 1);
  return posted[0].result;
}

test("the agent opens a local address only once the user has typed it in the address bar", async () => {
  const commands: string[] = [];
  globals.__callNative = async (command: string) => void commands.push(command);
  globals.__native = true;
  const refused = await navigate("a3", "http://localhost:7860/");
  globals.__native = false;
  assert.equal(refused.ok, false);
  assert.match(refused.error ?? "", /^localhost:7860 is on the user's computer.*Ask the user to open it there first\.$/);
  // A search engine's redirect link opens its target, so the target needs the grant too.
  const redirected = await navigate("a3-redirect", "https://www.google.com/url?q=http://localhost:7860/");
  assert.equal(redirected.error, "localhost:7860 is a local address, and the browser only opens public sites.");
  const web = await navigate("a3-web", "http://localhost:7860/");
  assert.equal(web.error, "localhost:7860 is a local address, and the browser only opens public sites.");
  assert.equal(JSON.stringify(useBrowserStore.getState().tabs).includes("localhost"), false);
  assert.deepEqual(commands, []);

  const userTab = useBrowserStore.getState().openTabIn(useBrowserStore.getState().chat, "http://localhost:7860/");
  assert.ok(userTab);
  globals.__granted = new Map([[userTab, "http://localhost:7860"]]);
  const count = useBrowserStore.getState().tabs.length;
  const opened = await navigate("a4", "http://localhost:7860/");
  assert.equal(opened.error, undefined);
  assert.equal(opened.ok, true);
  assert.equal(opened.url, "http://localhost:7860/");
  assert.equal(useBrowserStore.getState().tabs.length, count);
  assert.equal(useBrowserStore.getState().activeTabId, userTab);
  for (const [index, other] of ["http://localhost:7861/", "http://127.0.0.1:7860/", "https://localhost:7860/"].entries()) {
    assert.equal((await navigate(`a5-${index}`, other)).ok, false, other);
  }
  assert.deepEqual(commands, []);

  globals.__released = [];
  // the granted page showing an about:blank document is still the user's local tab
  useBrowserStore.getState().updateTab(userTab, { displayUrl: "about:blank" });
  const publicPage = await navigate("a6", "https://example.com/");
  assert.equal(publicPage.ok, true);
  assert.deepEqual(globals.__released, [userTab]);
  const local = useBrowserStore.getState().tabs.find((tab) => tab.id === userTab);
  const entry = local && currentEntry(local);
  assert.equal(entry?.kind === "web" ? entry.url : undefined, "http://localhost:7860/");
  assert.notEqual(useBrowserStore.getState().activeTabId, userTab);
  useBrowserStore.getState().closeTab(userTab);
  assert.equal((await navigate("closed-local", "http://localhost:7860/")).ok, false);
  globals.__granted = undefined;
});

test("a run keeps its own granted tab when another tab of the chat has the same local origin", async () => {
  globals.__native = false;
  const store = useBrowserStore.getState();
  const first = store.openTabIn(store.chat, "http://localhost:7870/")!;
  const second = store.openTabIn(store.chat, "http://localhost:7870/")!;
  globals.__granted = new Map([[second, "http://localhost:7870"]]);
  assert.equal((await navigate("b1", "http://localhost:7870/a")).ok, true);
  assert.equal(useBrowserStore.getState().activeTabId, second);
  globals.__granted = new Map([[first, "http://localhost:7870"], [second, "http://localhost:7870"]]);
  assert.equal((await navigate("b2", "http://localhost:7870/b")).ok, true);
  assert.equal(useBrowserStore.getState().activeTabId, second);
  const entry = currentEntry(useBrowserStore.getState().tabs.find((tab) => tab.id === second)!);
  assert.equal(entry.kind === "web" ? entry.url : undefined, "http://localhost:7870/b");
  store.closeTab(first);
  store.closeTab(second);
  globals.__granted = undefined;
});

test("a LAN site can be used only in its approved tab", async () => {
  const store = useBrowserStore.getState();
  const url = "http://192.168.1.20:8080/";
  const other = "http://192.168.1.21:8080/";
  assert.equal((await navigate("lan-web", url)).ok, false);
  globals.__native = true;
  assert.equal((await navigate("lan-desktop", url)).ok, false);
  const tab = store.openTabIn(store.chat, url)!;
  globals.__callNative = async (command: string, args: { tabId: string; command: { op: { op: string } } }) => {
    assert.equal(command, "browser_view_agent");
    assert.equal(args.tabId, tab);
    return {
      installed: true,
      result: args.command.op.op === "status"
        ? { ok: true, requests: 0, quietMs: 1000 }
        : { ok: true, text: "NAS status", links: [] },
    };
  };
  globals.__granted = new Map([[tab, new URL(url).origin]]);
  const result = await navigate("lan-approved", url + "dashboard");
  assert.equal(result.ok, true);
  assert.match(result.text ?? "", /NAS status/);
  assert.equal(result.approved_lan_origin, new URL(url).origin);
  assert.equal(useBrowserStore.getState().activeTabId, tab);
  for (const [id, target] of [other, url.replace("8080", "8081"), url.replace("http:", "https:"),
    "https://www.google.com/url?q=" + other].entries()) {
    assert.equal((await navigate("lan-other-" + id, target)).ok, false);
  }
  store.closeTab(tab);
  assert.equal((await navigate("lan-closed", url)).ok, false);
  globals.__native = false;
  globals.__callNative = undefined;
  globals.__granted = undefined;
});

test("Full access and an always allowed site open a private address without the user", async () => {
  const store = useBrowserStore.getState();
  const nativeAgent = async (_command: string, args: { command: { op: { op: string } } }) => ({
    installed: true,
    result: args.command.op.op === "status" ? { ok: true, requests: 0, quietMs: 1000 } : { ok: true, text: "Living room", links: [] },
  });
  globals.__callNative = nativeAgent;
  globals.__granted = undefined;
  const url = "http://ha.local:8123/";
  const count = () => useBrowserStore.getState().tabs.length;
  const before = count();

  assert.match((await navigate("full-web", url, { fullAccess: true })).error ?? "", /only opens public sites/);
  globals.__native = true;
  assert.match((await navigate("full-off", url)).error ?? "", /Ask the user to open it there first/);
  assert.match((await navigate("full-blocked", url, { fullAccess: true, blocked: ["ha.local"] })).error ?? "", /blocks ha\.local/);
  globals.__grantError = new Error("ha.local was not found on your private network.");
  assert.match((await navigate("full-missing", url, { fullAccess: true })).error ?? "", /not found on your private network/);
  globals.__grantError = undefined;
  assert.equal(count(), before);

  const full = await navigate("full-on", url, { fullAccess: true });
  assert.equal(full.error, undefined);
  assert.equal(full.approved_lan_origin, "http://ha.local:8123");
  assert.equal(count(), before + 1);
  assert.equal((await navigate("full-again", `${url}history`, { fullAccess: true })).ok, true);
  assert.equal(count(), before + 1);
  store.closeTab(useBrowserStore.getState().activeTabId!);
  globals.__granted = undefined;

  globals.__allowedSite = "192.168.1.20";
  assert.equal((await navigate("rule-on", "http://192.168.1.20:8080/")).ok, true);
  assert.equal((await navigate("rule-other", "http://192.168.1.21:8080/")).ok, false);
  globals.__allowedSite = undefined;
  globals.__native = false;
  globals.__callNative = undefined;
  globals.__granted = undefined;
});
