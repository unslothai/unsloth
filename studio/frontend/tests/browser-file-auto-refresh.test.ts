// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A tool result naming a file the browser shows must update that tab in place, and
// Reload on a chat file tab must re-read the file instead of re-showing its snapshot.

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { browserFile, currentEntry, useBrowserStore } = await import("../src/features/browser/store.ts");
const { refreshSandboxFileTabs } = await import("../src/components/assistant-ui/sandbox-file-refresh.ts");

type Globals = Record<string, unknown>;
const globals = globalThis as Globals;

const flush = () => new Promise((resolve) => setTimeout(resolve, 10));

function tabFor(openKey: string) {
  return useBrowserStore.getState().tabs.find((tab) => tab.openKey === openKey);
}

function fileEntry(tabId: string): { fileId: string } {
  const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId);
  const entry = tab && currentEntry(tab);
  assert.equal(entry?.kind, "file");
  return entry as { fileId: string };
}

function shownText(tabId: string): Promise<string> {
  return browserFile(fileEntry(tabId).fileId)?.text() ?? Promise.resolve("");
}

function openChatFile(key: string, text: string, refetch?: () => Promise<Blob>): string {
  useBrowserStore.getState().openFile({
    blob: new Blob([text], { type: "text/plain" }),
    name: "log.md",
    contentType: "text/plain",
    key,
    ...(refetch ? { refetch } : {}),
  });
  const tab = tabFor(`file:${key}`);
  assert.ok(tab, `no tab for ${key}`);
  return tab.id;
}

test("refreshFile swaps new bytes into the open tab without moving focus", async () => {
  const first = openChatFile("sandbox:s1:log.md", "v1");
  const second = openChatFile("sandbox:s1:other.md", "x");
  assert.equal(useBrowserStore.getState().activeTabId, second);
  useBrowserStore.getState().refreshFile("file:sandbox:s1:log.md", new Blob(["v2"]));
  await flush();
  assert.equal(await shownText(first), "v2");
  // The refresh is silent: the other tab stays active and no second tab appeared.
  assert.equal(useBrowserStore.getState().activeTabId, second);
  assert.equal(useBrowserStore.getState().tabs.filter((tab) => tab.openKey === "file:sandbox:s1:log.md").length, 1);
});

test("refreshFile with the same bytes leaves the tab's entry alone", async () => {
  const tabId = openChatFile("sandbox:s2:log.md", "same");
  const before = fileEntry(tabId).fileId;
  useBrowserStore.getState().refreshFile("file:sandbox:s2:log.md", new Blob(["same"]));
  await flush();
  assert.equal(fileEntry(tabId).fileId, before);
  assert.equal(await shownText(tabId), "same");
});

test("refreshFile updates a tab open in another chat", async () => {
  const tabId = openChatFile("sandbox:s3:log.md", "v1");
  useBrowserStore.setState((state) => ({
    tabs: state.tabs.map((tab) => (tab.id === tabId ? { ...tab, chat: "single:other" } : tab)),
  }));
  useBrowserStore.getState().refreshFile("file:sandbox:s3:log.md", new Blob(["v2"]));
  await flush();
  assert.equal(await shownText(tabId), "v2");
});

test("Reload on a chat file tab re-reads the file instead of the snapshot", async () => {
  let disk = "v1";
  const tabId = openChatFile("sandbox:s4:log.md", "v1", async () => new Blob([disk], { type: "text/plain" }));
  disk = "v2";
  useBrowserStore.getState().reload(tabId);
  await flush();
  assert.equal(await shownText(tabId), "v2");
});

test("Reload without a refetcher re-shows the snapshot as before", async () => {
  const tabId = openChatFile("sandbox:s5:log.md", "v1");
  const before = tabFor("file:sandbox:s5:log.md");
  assert.ok(before);
  useBrowserStore.getState().reload(tabId);
  await flush();
  assert.equal(await shownText(tabId), "v1");
  const after = tabFor("file:sandbox:s5:log.md");
  assert.ok(after);
  assert.equal(after.reloadKey, before.reloadKey + 1);
});

test("refreshSandboxFileTabs re-reads the file when a tab shows it", async () => {
  const tabId = openChatFile("sandbox:s6:log.md", "v1");
  globals.__authFetch = async () => new Response("v2");
  refreshSandboxFileTabs("s6", "log.md");
  await flush();
  assert.equal(await shownText(tabId), "v2");
});

test("refreshSandboxFileTabs is a no-op when no tab shows the file", async () => {
  let fetched = 0;
  globals.__authFetch = async () => {
    fetched += 1;
    return new Response("v2");
  };
  refreshSandboxFileTabs("s7", "log.md");
  await flush();
  assert.equal(fetched, 0);
});

test("refreshSandboxFileTabs keeps the last good bytes when the file is gone", async () => {
  const tabId = openChatFile("sandbox:s8:log.md", "v1");
  globals.__authFetch = async () => new Response(null, { status: 404 });
  refreshSandboxFileTabs("s8", "log.md");
  await flush();
  assert.equal(await shownText(tabId), "v1");
});
