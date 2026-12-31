// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";

register("./helpers/browser-local-resolver.mjs", import.meta.url);
const { grantLocalOrigin, localAccessReady, localOriginGranted, reopenClosedTab } = await import("../src/features/browser/native-support.ts");
const { currentEntry, setNativeWebHistory, useBrowserStore } = await import("../src/features/browser/store.ts");
const { useBrowserAgentStore } = await import("../src/features/browser/agent/agent-store.ts");
const { DEFAULT_RULE } = await import("../src/features/browser/agent/permissions.ts");
const globals = globalThis as Record<string, unknown>;
// Native calls wait on a lazy import, so a fixed tick can pass before they're made.
async function until(done: () => boolean): Promise<void> {
  for (let tries = 0; !done() && tries < 200; tries++) await new Promise((resolve) => setTimeout(resolve, 5));
}

test("local grants belong to one tab and close even when the native view was pruned", async () => {
  const calls: { command: string; args: Record<string, unknown> }[] = [];
  globals.__localInvoke = async (command: string, args: Record<string, unknown>) => { calls.push({ command, args }); };
  const store = useBrowserStore.getState();
  const owner = store.openTabIn(store.chat, "http://localhost:7860/")!;
  const publicTab = store.openTabIn(store.chat, "https://example.com/")!;
  await grantLocalOrigin(owner, "http://localhost:7860/");
  assert.equal(localOriginGranted(owner, "http://localhost:7860/app"), true);
  assert.equal(localOriginGranted(publicTab, "http://localhost:7860/app"), false);
  assert.equal(localOriginGranted(owner, "http://localhost:7861/"), false);
  store.closeTab(owner);
  await until(() => calls.at(-1)?.command === "browser_view_close");
  assert.equal(localOriginGranted(owner, "http://localhost:7860/"), false);
  assert.deepEqual(calls.at(-1), { command: "browser_view_close", args: { tabId: owner, forgetLocal: true } });
  store.closeTab(publicTab);
});

test("a tab closed while a grant was pending cannot regain local access", async () => {
  let release!: () => void;
  const calls: string[] = [];
  globals.__localInvoke = async (command: string) => {
    calls.push(command);
    if (command === "browser_view_grant") await new Promise<void>((resolve) => { release = resolve; });
  };
  const store = useBrowserStore.getState();
  const tab = store.openTabIn(store.chat, "http://localhost:7860/")!;
  const granting = grantLocalOrigin(tab, "http://localhost:7860/");
  await until(() => calls.includes("browser_view_grant"));
  store.closeTab(tab);
  release();
  await granting;
  assert.equal(localOriginGranted(tab, "http://localhost:7860/"), false);
  assert.deepEqual(calls, ["browser_view_grant", "browser_view_close"]);
});

test("leaving a granted origin for a page that isn't web forgets the native grant too", async () => {
  const calls: { command: string; args: Record<string, unknown> }[] = [];
  globals.__localInvoke = async (command: string, args: Record<string, unknown>) => { calls.push({ command, args }); };
  const store = useBrowserStore.getState();
  store.newTab();
  const tab = useBrowserStore.getState().activeTabId!;
  store.navigate(tab, { url: "http://localhost:7860/" });
  await grantLocalOrigin(tab, "http://localhost:7860/");
  store.goBack(tab);
  await until(() => calls.at(-1)?.command === "browser_view_close");
  assert.equal(localOriginGranted(tab, "http://localhost:7860/"), false);
  assert.deepEqual(calls.at(-1), { command: "browser_view_close", args: { tabId: tab, forgetLocal: true } });
  store.closeTab(tab);
});

test("a native tab keeps the page it leaves for a local origin, whose view starts with no history", () => {
  setNativeWebHistory(true);
  try {
    const store = useBrowserStore.getState();
    const tab = store.openTabIn(store.chat, "https://example.com/")!;
    store.navigate(tab, { url: "https://example.org/" });
    store.updateTab(tab, { displayUrl: "https://example.org/docs/intro" });
    store.navigate(tab, { url: "http://localhost:7860/" });
    store.navigate(tab, { url: "http://localhost:7860/app" });
    const { history } = useBrowserStore.getState().tabs.find((item) => item.id === tab)!;
    assert.deepEqual(history.map((entry) => (entry.kind === "web" ? entry.url : entry.kind)), [
      "https://example.org/docs/intro",
      "http://localhost:7860/app",
    ]);
    store.goBack(tab);
    const entry = currentEntry(useBrowserStore.getState().tabs.find((item) => item.id === tab)!);
    assert.equal(entry.kind === "web" && entry.url, "https://example.org/docs/intro");
    store.closeTab(tab);
  } finally {
    setNativeWebHistory(false);
  }
});

test("the Local badge follows the tab's granted entry, not a data: or about:blank page it shows", () => {
  const panel = readSrc("features/browser/browser-panel.tsx");
  assert.match(panel, /const local = entry\.kind === "web" && !tab\.nativeError && localOriginGranted\(tab\.id, entry\.url\);/);
});

test("a generated page a native tab showed is not kept as its history across a local boundary", () => {
  setNativeWebHistory(true);
  try {
    const store = useBrowserStore.getState();
    const tab = store.openTabIn(store.chat, "https://example.com/")!;
    store.updateTab(tab, { displayUrl: "about:blank" });
    store.navigate(tab, { url: "http://localhost:7860/" });
    const { history } = useBrowserStore.getState().tabs.find((item) => item.id === tab)!;
    assert.deepEqual(history.map((entry) => (entry.kind === "web" ? entry.url : entry.kind)), [
      "https://example.com/",
      "http://localhost:7860/",
    ]);
    store.closeTab(tab);
  } finally {
    setNativeWebHistory(false);
  }
});

test("a reopened tab may open the local address it was closed on, before its page opens, and no other", async () => {
  const granted: unknown[] = [];
  globals.__localInvoke = async (command: string, args: Record<string, unknown>) => {
    if (command === "browser_view_grant") granted.push(args.url);
  };
  const store = useBrowserStore.getState();
  const [allowed, refused] = ["http://192.168.1.9:7860/", "http://192.168.1.9:9999/"];
  const reopen = (id: string) => {
    store.closeTab(id);
    reopenClosedTab();
    return useBrowserStore.getState().activeTabId ?? "";
  };
  const plain = reopen(store.openTabIn(store.chat, refused)!);
  await localAccessReady(plain, refused);
  assert.deepEqual(granted, []);
  store.closeTab(plain, true);
  const local = store.openTabIn(store.chat, allowed)!;
  await grantLocalOrigin(local, allowed);
  const again = reopen(local);
  await localAccessReady(again, allowed);
  assert.deepEqual(granted, [allowed, allowed]);
  assert.deepEqual([allowed, refused].map((url) => localOriginGranted(again, url)), [true, false]);
  store.closeTab(again, true);
});

test("a private site the user always allows is granted as its tab opens, and no other is", async () => {
  const granted: unknown[] = [];
  globals.__localInvoke = async (command: string, args: Record<string, unknown>) => {
    if (command === "browser_view_grant") granted.push(args.url);
  };
  const store = useBrowserStore.getState();
  const agent = useBrowserAgentStore.getState();
  const open = async (url: string) => {
    const tab = store.openTabIn(store.chat, url)!;
    await localAccessReady(tab, url);
    const ok = localOriginGranted(tab, url);
    store.closeTab(tab, true);
    return ok;
  };
  // Allowing every site by default says nothing about the private network.
  agent.setDefaultRule({ browsing: "allow" });
  assert.equal(await open("http://ha.local:8123/"), false);
  agent.setSiteRule("ha.local", { ...DEFAULT_RULE, browsing: "allow", hostOnly: true });
  assert.equal(await open("http://ha.local:8123/"), true);
  assert.equal(await open("http://nas.local/"), false);
  agent.setSiteRule("ha.local", { ...DEFAULT_RULE, browsing: "block" });
  assert.equal(await open("http://ha.local:8123/"), false);
  assert.deepEqual(granted, ["http://ha.local:8123/"]);
  agent.setSiteRule("ha.local", null);
  agent.setDefaultRule({ browsing: "ask" });
});

test("every way to reopen a closed tab restores its local permission", () => {
  const dir = new URL("../src/features/browser/", import.meta.url);
  const direct = readdirSync(dir, { recursive: true, encoding: "utf8" })
    .filter((name) => /\.tsx?$/.test(name) && readFileSync(new URL(name, dir), "utf8").includes(".reopenTab("));
  assert.deepEqual(direct, []);
});
