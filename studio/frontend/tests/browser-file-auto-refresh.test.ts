// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A tool result naming a file the browser shows must update that tab in place, and
// Reload on a chat file tab must re-read the file instead of re-showing its snapshot.

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const {
  browserFile,
  currentEntry,
  hasRefetcher,
  isLatestRefreshToken,
  nextRefreshToken,
  useBrowserStore,
} = await import("../src/features/browser/store.ts");
const { refreshSandboxFileTabs } = await import("../src/components/assistant-ui/sandbox-file-refresh.ts");
const { readSrc } = await import("./helpers/kit.ts");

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

// The store is process-global and earlier tabs linger, so each test uses a session id no other
// test does; a reused key would focus the old tab instead of opening a new one.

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
  assert.equal(
    useBrowserStore.getState().tabs.filter((tab) => tab.openKey === "file:sandbox:s1:log.md").length,
    1,
  );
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

test("a rejecting refetch leaves the tab on its last good bytes", async () => {
  // The first refetcher returns "v3" on its second call, so if the replacement below
  // silently failed, Reload would show "v3" and this assertion would fail: the test is
  // sensitive to the refetcher swap, not just to the reject being caught.
  let calls = 0;
  const tabId = openChatFile("sandbox:s12:log.md", "v1", async () => {
    calls += 1;
    return new Blob([calls === 1 ? "v2" : "v3"], { type: "text/plain" });
  });
  useBrowserStore.getState().reload(tabId);
  await flush();
  assert.equal(await shownText(tabId), "v2");

  // The file is gone by the time Reload runs: the tab must not crash or blank out.
  useBrowserStore.getState().openFile({
    blob: new Blob(["v2"], { type: "text/plain" }),
    name: "log.md",
    contentType: "text/plain",
    key: "sandbox:s12:log.md",
    refetch: async () => {
      throw new Error("HTTP 404");
    },
  });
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

test("refreshSandboxFileTabs also refreshes an HTML preview tab", async () => {
  // HTML chips open under an html:-prefixed key so a preview tab and a source tab can coexist.
  // The key comes from the same helper the html card's opener uses, so a drift there fails here.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  assert.equal(sandboxHtmlOpenKey("s9", "page.html"), "sandbox:s9:page.html");
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>old</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s9", "page.html")}`,
  });
  const tab = tabFor("file:html:sandbox:s9:page.html");
  assert.ok(tab);
  globals.__authFetch = async () => new Response("<p>new</p>");
  refreshSandboxFileTabs("s9", "page.html");
  await flush();
  assert.equal(await shownText(tab.id), "<p>new</p>");
});

test("a closed tab's refetcher does not outlive it", () => {
  const tabId = openChatFile("sandbox:s10:log.md", "v1", async () => new Blob(["v2"]));
  assert.ok(hasRefetcher("file:sandbox:s10:log.md"));
  useBrowserStore.getState().closeTab(tabId);
  assert.ok(!hasRefetcher("file:sandbox:s10:log.md"));
});

test("the refetcher prune scans every chat, not just the closing tab's", () => {
  // Two tabs share one openKey across two chats. The prune must look at every remaining tab, so
  // closing one chat's tab keeps the key the other chat still shows; closing the last drops it.
  // A per-chat `remaining` would fail the middle assertion.
  const refetch = async () => new Blob(["v2"], { type: "text/plain" });
  const openKey = "file:sandbox:s11:shared.md";
  const first = openChatFile("sandbox:s11:shared.md", "v1", refetch);
  // Move it to another chat so a second open of the same key makes a new tab in this chat.
  useBrowserStore.setState((state) => ({
    tabs: state.tabs.map((tab) => (tab.id === first ? { ...tab, chat: "single:other" } : tab)),
  }));
  useBrowserStore.getState().openFile({
    blob: new Blob(["v1"], { type: "text/plain" }),
    name: "log.md",
    contentType: "text/plain",
    key: "sandbox:s11:shared.md",
    refetch,
  });
  const second = useBrowserStore.getState().tabs.find((tab) => tab.openKey === openKey && tab.id !== first)?.id;
  assert.ok(second, "the second open should make a new tab");
  assert.ok(hasRefetcher(openKey));

  // Closing the other chat's tab keeps the key: this chat's tab still shows it.
  useBrowserStore.getState().closeTab(first);
  assert.ok(hasRefetcher(openKey));

  // Closing the last tab drops the key.
  useBrowserStore.getState().closeTab(second);
  assert.ok(!hasRefetcher(openKey));
});

test("the chat adapter refreshes open tabs for every file a tool result names", () => {
  // Source-level pin: the hook is the wiring; a refactor that drops it must fail here.
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(
    adapter,
    /for \(const file of createdFiles\) refreshSandboxFileTabs\(fileSessionId, file\.name\);/,
  );
  assert.match(adapter, /const receipt = editedSandboxReceiptPath\(part\.toolName, rawResult\);/);
  assert.match(adapter, /if \(edited\) refreshSandboxFileTabs\(fileSessionId, edited\);/);
  // The session id must be the same expression the structured result uses, or the
  // refresh key's <sid> drifts from the tab's and every refresh silently no-ops.
  assert.match(adapter, /const fileSessionId = sandboxSessionId \|\| "_default";/);
  assert.match(adapter, /sessionId: sandboxSessionId \|\| "_default",/);
});

test("the refresh key's path form matches what chips and links open under", async () => {
  const { editedFilePath } = await import("../src/features/chat/lib/chat-files.ts");
  const { sandboxFileForHref } = await import("../src/components/assistant-ui/sandbox-files.ts");
  // The __FILES__ marker names (slash-joined os.path.relpath on the backend) and the
  // receipt's ./path normalize to the same form a markdown link target normalizes to,
  // so one openKey matches whichever source named the file; a drift here degrades every
  // refresh to a silent no-op. sandboxFileForHref is what SandboxFileLink calls.
  assert.equal(editedFilePath("./issues.md", {}), "issues.md");
  assert.equal(editedFilePath("./sub/./x.md", {}), "sub/x.md");
  assert.equal(sandboxFileForHref("./issues.md"), "issues.md");
  assert.equal(sandboxFileForHref("sub/./x.md"), "sub/x.md");
  // Encoded link targets decode to the marker's literal form.
  assert.equal(sandboxFileForHref("my%20notes.md"), "my notes.md");
  assert.equal(editedFilePath("./my notes.md", {}), "my notes.md");
});

test("a refresh token is superseded by a newer claim and consumed when it wins", () => {
  // The token lets a stale fetch drop itself; consuming on success keeps the scope map bounded.
  const first = nextRefreshToken("unit:scope");
  const second = nextRefreshToken("unit:scope");
  assert.equal(isLatestRefreshToken("unit:scope", first), false);
  assert.equal(isLatestRefreshToken("unit:scope", second), true);
  // Consumed: a second check finds the scope gone, so a late stale fetch cannot re-apply.
  assert.equal(isLatestRefreshToken("unit:scope", second), false);
});

test("an out-of-order refresh fetch does not apply stale bytes last", async () => {
  const tabId = openChatFile("sandbox:s13:log.md", "v1");
  // Hold both fetches open, then resolve the newer one first and the older one last.
  const held: ((text: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => {
      held.push((text) => resolve(new Response(text)));
    });

  refreshSandboxFileTabs("s13", "log.md"); // claims token 1, fetch parked at held[0]
  refreshSandboxFileTabs("s13", "log.md"); // claims token 2, fetch parked at held[1]

  held[1]("newest"); // the newer fetch resolves first
  await flush();
  held[0]("stale"); // the older fetch resolves last
  await flush();

  // Without the token the stale bytes would land last; the newest must win.
  assert.equal(await shownText(tabId), "newest");
});

test("sandbox file links and chips pass a refetch so Reload re-reads the file", () => {
  // If a refactor drops the refetch from these openers, auto-refresh still works but a manual
  // Reload on those tabs would silently fall back to the stale snapshot.
  const markdown = readSrc("components/assistant-ui/markdown-text.tsx");
  assert.match(
    markdown,
    /key: `sandbox:\$\{sessionId\}:\$\{file\}`,\n\s+refetch: \(\) => loadSandboxFile\(sessionId, file\),/,
  );
  const view = readSrc("components/assistant-ui/sandbox-files-view.tsx");
  assert.match(view, /const refetch = \(\) => loadSandboxFile\(sessionId, file\.name\);/);
});
