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
  fileRefetcher,
  fileTokenScope,
  isLatestRefreshToken,
  nextRefreshToken,
  siblingFileOpenKey,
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

test("Reload bumps the nonce even when the fetched bytes are unchanged", async () => {
  // Codex finding: an HTML tab's "Run again" goes through this path; with identical bytes the
  // entry is not swapped, so without the nonce bump the preview would never re-run its scripts.
  const tabId = openChatFile("sandbox:s15:log.md", "v1", async () => new Blob(["v1"], { type: "text/plain" }));
  const before = tabFor("file:sandbox:s15:log.md");
  assert.ok(before);
  useBrowserStore.getState().reload(tabId);
  await flush();
  const after = tabFor("file:sandbox:s15:log.md");
  assert.ok(after);
  assert.equal(after.reloadKey, before.reloadKey + 1);
  assert.equal(await shownText(tabId), "v1");
});

function holdComparison(text: string) {
  let start!: () => void;
  let release!: () => void;
  const started = new Promise<void>((resolve) => { start = resolve; });
  const held = new Promise<void>((resolve) => { release = resolve; });
  const next = new Blob([text]);
  const slice = next.slice.bind(next);
  next.slice = (...args) => {
    const chunk = slice(...args);
    const read = chunk.arrayBuffer.bind(chunk);
    chunk.arrayBuffer = async () => {
      start();
      await held;
      return read();
    };
    return chunk;
  };
  return { next, started, release };
}

test("Reload waits for comparison without restarting the old HTML preview", async () => {
  const key = "html:sandbox:slow-compare:page.html";
  const { next, started, release } = holdComparison("<p>v2</p>");
  const store = useBrowserStore.getState();
  store.openFile({ key, name: "page.html", blob: new Blob(["<p>v1</p>"]), refetch: async () => next });
  const before = tabFor("file:" + key)!;
  let done = false;
  const reload = Promise.resolve(store.reload(before.id)).then((ok) => { done = true; return ok; });
  await started;
  try {
    assert.equal(tabFor("file:" + key)?.reloadKey, before.reloadKey);
    assert.equal(done, false);
    assert.equal(await shownText(before.id), "<p>v1</p>");
  } finally {
    release();
  }
  assert.equal(await reload, true);
  assert.equal(await shownText(before.id), "<p>v2</p>");
  assert.equal(tabFor("file:" + key)?.reloadKey, before.reloadKey);
});

for (const mode of ["source", "changes"] as const) {
  for (const result of ["changed", "unchanged", "failed", "background"] as const) {
    test("Run again from " + mode + " waits for the file before showing Preview (" + result + ")", async () => {
      const state = useBrowserStore.getState;
      const key = "html:sandbox:run-" + mode + "-" + result + ":page.html";
      let finish!: (blob: Blob) => void;
      let fail!: () => void;
      const request = new Promise<Blob>((resolve, reject) => {
        finish = resolve;
        fail = () => reject(new Error("missing"));
      });
      state().openFile({
        key, name: "page.html", blob: new Blob(["v1"]), refetch: () => request,
        diff: mode === "changes" ? "@@ -1 +1 @@\n-v0\n+v1" : undefined,
      });
      const tab = tabFor("file:" + key)!;
      state().setFileView(tab.id, { mode });
      const run = state().runFilePreview(tab.id);
      assert.equal(state().fileViews[tab.id].mode, mode);
      if (result === "background") state().newTab();
      if (result === "failed") fail();
      else finish(new Blob([result === "changed" ? "v2" : "v1"]));
      await run;
      const success = result === "changed" || result === "unchanged";
      assert.equal(state().fileViews[tab.id].mode, success ? "preview" : mode);
      assert.equal(await shownText(tab.id), result === "changed" ? "v2" : "v1");
      assert.equal(tabFor("file:" + key)?.reloadKey, tab.reloadKey + Number(result === "unchanged" || result === "background"));
    });
  }
}

for (const choice of ["source", "reselect", "round trip", "wrap"] as const) {
  test("Run again respects the latest selection during a read: " + choice, async () => {
    const state = useBrowserStore.getState;
    const key = "html:sandbox:select-" + choice + ":page.html";
    let finish!: (blob: Blob) => void;
    const request = new Promise<Blob>((resolve) => { finish = resolve; });
    state().openFile({
      key, name: "page.html", blob: new Blob(["v1"]), refetch: () => request,
      diff: "@@ -1 +1 @@\n-v0\n+v1",
    });
    const tab = tabFor("file:" + key)!;
    const id = tab.id;
    state().setFileView(id, { mode: choice === "reselect" || choice === "round trip" ? "source" : "changes" });
    const run = state().runFilePreview(id);
    if (choice === "round trip") state().setFileView(id, { mode: "changes" });
    if (choice === "wrap") state().setFileView(id, { wrap: true });
    else state().setFileView(id, { mode: "source" });
    finish(new Blob(["v2"]));
    await run;
    assert.equal(await shownText(id), "v2");
    assert.equal(state().fileViews[id].mode, choice === "wrap" ? "preview" : "source");
    assert.equal(state().fileViews[id].wrap, choice === "wrap");
  });
}

for (const via of ["Reload", "tool"] as const) {
  test(via + " drops a stale diff only when the tracked file changes", async () => {
    const key = "sandbox:tracked-" + via + ":log.md";
    const diff = "@@ -1 +1 @@\n-a\n+b";
    const state = useBrowserStore.getState;
    let bytes = "b";
    const refetch = async () => new Blob([bytes]);
    state().openFile({ key, name: "log.md", blob: await refetch(), diff, refetch });
    const tab = () => tabFor("file:" + key)!;
    const id = tab().id;
    state().setFileView(id, { mode: "changes", wrap: true });
    const shownDiff = () => {
      const entry = currentEntry(tab());
      return entry.kind === "file" ? entry.diff : undefined;
    };
    const refresh = async () => {
      if (via === "Reload") await state().reload(id);
      else await state().refreshFile("file:" + key, await refetch());
    };
    await refresh();
    assert.equal(shownDiff(), diff);
    assert.equal(state().fileViews[id].mode, "changes");
    bytes = "c";
    await refresh();
    assert.equal(await shownText(id), "c");
    assert.equal(shownDiff(), undefined);
    assert.equal(state().fileViews[id].mode, "source");
    assert.equal(state().fileViews[id].wrap, true);
  });
}

test("a stale Reload does not clobber an in-memory edit", async () => {
  // Codex finding: editFile detaches the entry's openKey; a Reload still in flight must not
  // replace that edited entry when its fetch lands. The refetcher is the held promise itself.
  let release: ((blob: Blob) => void) | undefined;
  const heldRefetch = () =>
    new Promise<Blob>((resolve) => {
      release = (blob) => resolve(blob);
    });
  const tabId = openChatFile("sandbox:s14:log.md", "v1", heldRefetch);
  useBrowserStore.getState().reload(tabId);
  await flush();
  // The edit lands while the reload fetch is still open.
  useBrowserStore.getState().editFile(tabId, new Blob(["edited-in-memory"], { type: "text/plain" }));
  assert.ok(release);
  release(new Blob(["disk-v2"], { type: "text/plain" }));
  await flush();
  // The edit survives; the stale reload is dropped by the detached-openKey guard.
  assert.equal(await shownText(tabId), "edited-in-memory");
});

test("a refetcher survives while a keyed file is still in Back history", () => {
  // Codex finding: navigating a file tab to a web page clears the tab's openKey but keeps the
  // keyed file entry in history. Closing another tab must not drop that file's refetcher, or
  // going Back would silently fall back to the stale snapshot.
  const refetch = async () => new Blob(["v2"], { type: "text/plain" });
  const fileKey = "file:sandbox:s16:log.md";
  const tabId = openChatFile("sandbox:s16:log.md", "v1", refetch);
  useBrowserStore.getState().navigate(tabId, { url: "https://example.com", method: "GET" });
  assert.ok(fileRefetcher(fileKey));
  // Closing an unrelated tab must not drop the navigated tab's file refetcher.
  const other = openChatFile("sandbox:s16:other.md", "x", refetch);
  useBrowserStore.getState().closeTab(other);
  assert.ok(fileRefetcher(fileKey));
  // Closing the tab that held the file in history drops the key for good.
  useBrowserStore.getState().closeTab(tabId);
  assert.ok(!fileRefetcher(fileKey));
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
  const { sandboxHtmlOrigins } = await import("../src/components/assistant-ui/sandbox-html-images.ts");
  const origin = { sessionId: "s9", file: "page.html" };
  const blob = new Blob(["<p>old</p>"], { type: "text/html" });
  sandboxHtmlOrigins.set(blob, origin);
  useBrowserStore.getState().openFile({
    blob,
    refetch: () => loadSandboxFile(origin.sessionId, origin.file),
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
  const shownOrigin = () => sandboxHtmlOrigins.get(browserFile(fileEntry(tab.id).fileId)!);
  assert.deepEqual(shownOrigin(), origin);
  globals.__authFetch = async () => new Response("<p>reloaded</p>");
  useBrowserStore.getState().reload(tab.id);
  await flush();
  assert.equal(await shownText(tab.id), "<p>reloaded</p>");
  assert.deepEqual(shownOrigin(), origin);
});

test("a closed tab's refetcher does not outlive it", () => {
  const tabId = openChatFile("sandbox:s10:log.md", "v1", async () => new Blob(["v2"]));
  assert.ok(fileRefetcher("file:sandbox:s10:log.md"));
  useBrowserStore.getState().closeTab(tabId);
  assert.ok(!fileRefetcher("file:sandbox:s10:log.md"));
});

test("Reload on a reopened tab reads the file again without fetching while it is closed", async () => {
  const state = useBrowserStore.getState;
  let reads = 0;
  const id = openChatFile("sandbox:restore:log.md", "v1", async () => {
    reads++;
    return new Blob(["v2"]);
  });
  state().closeTab(id);
  assert.equal(reads, 0);
  const reopened = state().reopenTab();
  assert.ok(reopened);
  assert.equal(await shownText(reopened.id), "v1");
  state().reload(reopened.id);
  await flush();
  assert.equal(reads, 1);
  assert.equal(await shownText(reopened.id), "v2");
  state().closeTab(reopened.id, true);
  assert.equal(fileRefetcher("file:sandbox:restore:log.md"), undefined);
});

for (const view of ["source", "preview", "both"]) {
  test("a tool edit rereads a nested project file once with " + view + " open", async () => {
    const session = "project-nested-" + view;
    const file = "src/features/forms/components/index.html";
    const key = `sandbox:${session}:${file}`;
    let projectReads = 0;
    let sandboxReads = 0;
    globals.__authFetch = async () => {
      sandboxReads++;
      return new Response(null, { status: 404 });
    };
    const read = () => loadSandboxFile(session, file, async () => {
      projectReads++;
      return new Blob(["v2"], { type: "text/html" });
    });
    const tabs: string[] = [];
    if (view !== "preview") tabs.push(openChatFile(key, "v1", view === "source" ? read : undefined));
    if (view !== "source") tabs.push(openChatFile("html:" + key, "v1", read));

    refreshSandboxFileTabs(session, file);
    await flush();

    for (const id of tabs) assert.equal(await shownText(id), "v2");
    assert.equal(projectReads, 1);
    assert.equal(sandboxReads, 0);
  });
}

test("a project open shares read order with a sandbox refresh of the same file", async () => {
  const session = "project-42";
  const key = "sandbox:project-42:files/index.html";
  const pending: ((body: Blob) => void)[] = [];
  const open = loadSandboxFile(session, "files/index.html", () =>
    new Promise<Blob>((resolve) => pending.push(resolve)),
  );
  const source = openChatFile(key, "v1");
  globals.__authFetch = async () => new Response("v2");
  refreshSandboxFileTabs(session, "files/index.html");
  await flush();
  assert.equal(await shownText(source), "v2");
  pending[0](new Blob(["v1"]));
  assert.equal(await (await open).text(), "v2");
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
  assert.ok(fileRefetcher(openKey));

  // Closing the other chat's tab keeps the key: this chat's tab still shows it.
  useBrowserStore.getState().closeTab(first);
  assert.ok(fileRefetcher(openKey));

  // Closing the last tab drops the key.
  useBrowserStore.getState().closeTab(second);
  assert.ok(!fileRefetcher(openKey));
});

test("the chat adapter dispatches sandbox changes with the tool session", () => {
  const adapter = readSrc("features/chat/api/chat-adapter.ts");
  assert.match(adapter, /changedSandboxFiles\(existing\.toolName, mergedArgs, rawResult, createdFiles\)/);
  assert.match(adapter, /refreshSandboxFileTabs\(sandboxSessionId \|\| "_default", file\)/);
  assert.match(adapter, /sessionId: sandboxSessionId \|\| "_default",/);
});

test("the refresh key's path form matches what chips and links open under", async () => {
  // editedFilePath lives beside sandboxFileForHref in sandbox-files.ts, which carries no markdown
  // parser; the chat adapter imports it from there so the startup bundle stays under budget.
  const { editedFilePath, sandboxFileForHref } = await import(
    "../src/components/assistant-ui/sandbox-files.ts"
  );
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

test("an edit refreshes the same tab opened through a link with repeated separators", async () => {
  const { changedSandboxFiles, sandboxFileForHref } = await import("../src/components/assistant-ui/sandbox-files.ts");
  const file = sandboxFileForHref("sub//notes.md");
  assert.ok(file);
  const id = openChatFile("sandbox:link-path:" + file, "v1");
  const reads: string[] = [];
  globals.__authFetch = async (url: string) => {
    reads.push(url);
    return new Response("v2");
  };
  for (const path of changedSandboxFiles("edit_file", {}, "Edited ./sub/notes.md (1 replacement)", [])) {
    refreshSandboxFileTabs("link-path", path);
  }
  await flush();
  assert.deepEqual(reads, ["/api/inference/sandbox/link-path/sub/notes.md"]);
  assert.equal(await shownText(id), "v2");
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

test("a token is never reused after a middle refresh consumes the scope", () => {
  // Codex finding: with req1+req2 in flight, req2 finishing deletes the scope, and a per-scope
  // counter would hand req3 req1's old value, letting the stale req1 win. A global counter cannot.
  const first = nextRefreshToken("unit:reuse");
  const second = nextRefreshToken("unit:reuse");
  assert.equal(isLatestRefreshToken("unit:reuse", second), true); // req2 wins, consumes the scope
  const third = nextRefreshToken("unit:reuse"); // req3 starts after the delete
  assert.notEqual(third, first); // never reused
  assert.equal(isLatestRefreshToken("unit:reuse", first), false); // the stale req1 is dropped
  assert.equal(isLatestRefreshToken("unit:reuse", third), true); // the newest req3 wins
});

test("a file tab's openKey maps to the same token scope as a tool-result refresh", () => {
  // Codex finding: Reload and tool-result refreshes must share one scope per file, or a slow
  // Reload can overwrite a newer tool edit. Both the plain and HTML keys collapse to one scope.
  assert.equal(fileTokenScope("file:sandbox:s1:log.md"), "sandbox:s1:log.md");
  assert.equal(fileTokenScope("file:html:sandbox:s1:log.md"), "sandbox:s1:log.md");
  // The tool-result refresh builds its scope the same way.
  assert.equal(`sandbox:${"s1"}:${"log.md"}`, fileTokenScope("file:sandbox:s1:log.md"));
});

test("a chat file's openKey names the other view's key as its sibling", async () => {
  // The fan-out derives the HTML preview's key from the source tab's and back. The keys this app
  // opens under are pinned against the real vocabulary: only a chat file has a second view, so a
  // React preview, a backend file, or a web tab must have no sibling to fan out to.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  assert.equal(siblingFileOpenKey("file:sandbox:s1:log.md"), "file:html:sandbox:s1:log.md");
  assert.equal(siblingFileOpenKey("file:html:sandbox:s1:log.md"), "file:sandbox:s1:log.md");
  assert.equal(siblingFileOpenKey("file:html:react:app"), undefined);
  assert.equal(siblingFileOpenKey("file:backend:/api/files/x"), undefined);
  assert.equal(siblingFileOpenKey("url:https://example.com"), undefined);
  // A path carrying the prefixes itself still maps: the swap is on the key's head, not a scan.
  assert.equal(
    siblingFileOpenKey("file:sandbox:s1:html:weird.html"),
    "file:html:sandbox:s1:html:weird.html",
  );
  // And a key built by the template the html card and the chips use round-trips through it.
  assert.equal(
    siblingFileOpenKey(`file:html:${sandboxHtmlOpenKey("s1", "html:weird.html")}`),
    `file:${sandboxHtmlOpenKey("s1", "html:weird.html")}`,
  );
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

test("a delayed tool refresh does not overwrite a just-reopened file", async () => {
  // The file reopened after this refresh started. Its new tab keeps the newer read.
  const key = "sandbox:s18:log.md";
  const first = openChatFile(key, "v1");
  const held: ((text: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => {
      held.push((text) => resolve(new Response(text)));
    });

  refreshSandboxFileTabs("s18", "log.md"); // claims a token, fetch parked
  useBrowserStore.getState().closeTab(first);
  const reopened = openChatFile(key, "fresh-from-reopen");
  assert.notEqual(reopened, first);

  held[0]("stale-disk-read"); // the delayed refresh lands last
  await flush();
  assert.equal(await shownText(reopened), "fresh-from-reopen");
});

test("a Reload in one chat updates the file's tab in another chat too", async () => {
  // Imagineer99 finding: Reload claims the file's shared token, superseding an in-flight
  // tool-result refresh. Applying the Reload's bytes only to its own tab would leave the other
  // chat's tab stale — its refresh was dropped and the Reload never reached it — so the Reload
  // applies to every tab showing the file.
  const key = "sandbox:s19:log.md";
  const tabOther = openChatFile(key, "v1");
  // Move it to another chat so the same key can open a second tab in this one.
  useBrowserStore.setState((state) => ({
    tabs: state.tabs.map((tab) => (tab.id === tabOther ? { ...tab, chat: "single:other" } : tab)),
  }));
  openChatFile(key, "v1", () => loadSandboxFile("s19", "log.md"));
  const tabHere = useBrowserStore
    .getState()
    .tabs.find((tab) => tab.openKey === `file:${key}` && tab.id !== tabOther)?.id;
  assert.ok(tabHere, "the second open should make a new tab");

  const held: ((text: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => {
      held.push((text) => resolve(new Response(text)));
    });

  refreshSandboxFileTabs("s19", "log.md"); // claims a token, fetch parked
  useBrowserStore.getState().reload(tabHere); // claims a newer token, fetch parked
  held[1]("reload-v2"); // the Reload's fetch lands first
  await flush();
  held[0]("stale-refresh"); // the superseded tool refresh lands last
  await flush();

  assert.equal(await shownText(tabOther), "reload-v2");
  assert.equal(await shownText(tabHere), "reload-v2");
});

test("opening one variant of a file does not starve the other variant's refresh", async () => {
  // An open only orders reads on its own tab. The preview still needs the pending refresh.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  const previewKey = `file:html:${sandboxHtmlOpenKey("s20", "page.html")}`;
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:sandbox:s20:page.html`,
  });
  const preview = tabFor(previewKey);
  assert.ok(preview);

  const held: ((text: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => {
      held.push((text) => resolve(new Response(text)));
    });
  refreshSandboxFileTabs("s20", "page.html");

  // The source view of the same file opens while the refresh is in flight: a different key and
  // a fresh read, but the pending refresh must still reach the preview tab.
  const sourceId = openChatFile("sandbox:s20:page.html", "source-v1");
  held[0]("new-bytes");
  await flush();

  assert.equal(await shownText(preview.id), "new-bytes");
  assert.equal(await shownText(sourceId), "source-v1");
});

test("a Reload of one view updates the file's other view too", async () => {
  // Imagineer99 finding: one file shows under two keys, the HTML preview beside the source view.
  // A Reload claims the file's shared token, superseding the edit's refresh that would have
  // reached both, and then applied its bytes only to the key it was pressed on — so the preview
  // stayed stale even though both reads had returned v2.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  const { sandboxHtmlOrigins } = await import("../src/components/assistant-ui/sandbox-html-images.ts");
  const origin = { sessionId: "s24", file: "page.html" };
  const previewBlob = new Blob(["<p>preview-v1</p>"], { type: "text/html" });
  sandboxHtmlOrigins.set(previewBlob, origin);
  useBrowserStore.getState().openFile({
    blob: previewBlob,
    name: "page.html",
    contentType: "text/html",
    key: `html:sandbox:s24:page.html`,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s24", "page.html")}`);
  assert.ok(preview);

  // The edit's refresh is claimed first, then the manual Reload claims the same file's token.
  const heldRefresh: ((text: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => heldRefresh.push((text) => resolve(new Response(text))));
  refreshSandboxFileTabs("s24", "page.html");

  const heldReload: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s24:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        heldReload.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );

  useBrowserStore.getState().reload(source);
  heldReload[0]("v2"); // the manual read lands, and the edit's refresh is already superseded
  await flush();
  heldRefresh[0]("stale-disk-read");
  await flush();

  assert.equal(await shownText(source), "v2");
  // Without the fan-out the preview still holds the bytes it opened with.
  assert.equal(await shownText(preview.id), "v2");
  // The refreshed preview blob keeps the sandbox origin, so relative image paths still resolve.
  assert.deepEqual(sandboxHtmlOrigins.get(browserFile(fileEntry(preview.id).fileId)!), origin);
});

test("a Reload pressed on the preview updates the file's source view too", async () => {
  // The fan-out is symmetric: whichever view the Reload was pressed on, the other gets its bytes.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  const held: ((text: string) => void)[] = [];
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s27", "page.html")}`,
    refetch: () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s27", "page.html")}`);
  assert.ok(preview);
  const source = openChatFile("sandbox:s27:page.html", "source-v1");

  useBrowserStore.getState().reload(preview.id);
  held[0]("v2");
  await flush();

  assert.equal(await shownText(preview.id), "v2");
  assert.equal(await shownText(source), "v2");
});

test("a Reload fan-out does not clobber an in-memory edit in the file's other view", async () => {
  // The fan-out reaches the file's other view, so an edit made in that view must survive the
  // bytes. editFile's pushEntry nulls the tab's openKey, so the fan-out's per-key match skips the
  // edited tab — the same guard the pressed tab's own bail expresses.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s26", "page.html")}`,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s26", "page.html")}`);
  assert.ok(preview);
  useBrowserStore.getState().editFile(preview.id, new Blob(["<p>edited-in-memory</p>"], { type: "text/html" }));

  const held: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s26:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );
  useBrowserStore.getState().reload(source);
  held[0]("disk-v2");
  await flush();

  assert.equal(await shownText(source), "disk-v2");
  assert.equal(await shownText(preview.id), "<p>edited-in-memory</p>");
});

test("a Reload does not overwrite the other view reopened while its fetch was open", async () => {
  // The reopened view has a newer read. The other view still needs the Reload.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  const previewKey = `html:${sandboxHtmlOpenKey("s28", "page.html")}`;
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: previewKey,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s28", "page.html")}`);
  assert.ok(preview);

  const held: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s28:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );
  useBrowserStore.getState().reload(source); // claims a token, fetch parked
  const previewNonce = preview.reloadKey;
  // The preview is reopened from chat while the Reload is in flight.
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>fresh-from-reopen</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: previewKey,
  });
  held[0]("stale-disk-read");
  await flush();

  assert.equal(await shownText(preview.id), "<p>fresh-from-reopen</p>");
  assert.equal(await shownText(source), "stale-disk-read");
  // A skipped key is skipped whole: no spurious remount of a tab that already read the file.
  assert.equal(tabFor(`file:html:${sandboxHtmlOpenKey("s28", "page.html")}`)?.reloadKey, previewNonce);
});

test("a Reload whose pressed view was reopened still updates the other view", async () => {
  // Reopening the pressed tab supersedes the Reload only on that tab.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s29", "page.html")}`,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s29", "page.html")}`);
  assert.ok(preview);

  const held: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s29:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );
  useBrowserStore.getState().reload(source); // claims a token, fetch parked
  // The pressed view is re-clicked from chat while that fetch is open: same tab, fresh bytes.
  openChatFile("sandbox:s29:page.html", "fresh-from-reopen");
  held[0]("stale-disk-read");
  await flush();

  // The reopened pressed view keeps the read it did; the untouched preview still gets this one.
  assert.equal(await shownText(source), "fresh-from-reopen");
  assert.equal(await shownText(preview.id), "stale-disk-read");
});

test("a Reload whose pressed tab navigated away mid-fetch still updates the file's other view", async () => {
  // The pressed tab moving on voids its own update — its tab.openKey is gone, so neither the nonce
  // nor refreshFile reaches it — but the read is still owed to the view that stayed open.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s31", "page.html")}`,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s31", "page.html")}`);
  assert.ok(preview);

  const held: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s31:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );
  useBrowserStore.getState().reload(source); // claims a token, fetch parked
  // The pressed tab navigates to a web page while that fetch is open.
  useBrowserStore.getState().navigate(source, { url: "https://example.com" });
  held[0]("disk-v2");
  await flush();

  const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === source);
  const entry = tab && currentEntry(tab);
  assert.equal(entry?.kind, "web", "the pressed tab keeps where it navigated to");
  assert.equal(await shownText(preview.id), "disk-v2");
});

test("a Reload whose pressed tab was closed mid-fetch still updates the file's other view", async () => {
  // Closing the pressed tab does not void the read for the views that are still open.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  useBrowserStore.getState().openFile({
    blob: new Blob(["<p>preview-v1</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s30", "page.html")}`,
  });
  const preview = tabFor(`file:html:${sandboxHtmlOpenKey("s30", "page.html")}`);
  assert.ok(preview);

  const held: ((text: string) => void)[] = [];
  const source = openChatFile(
    "sandbox:s30:page.html",
    "source-v1",
    () =>
      new Promise<Blob>((resolve) => {
        held.push((text) => resolve(new Blob([text], { type: "text/html" })));
      }),
  );
  useBrowserStore.getState().reload(source);
  useBrowserStore.getState().closeTab(source);
  held[0]("disk-v2");
  await flush();

  assert.equal(await shownText(preview.id), "disk-v2");
});

test("a Reload re-renders both views even when the bytes are unchanged", async () => {
  // Both views hold the bytes this read returns, so sameBytes swaps no entry in either and the
  // nonce is the only thing that restarts a render — on the view that was pressed and on the one
  // that was not. The unchanged fileIds are what prove the nonce, not a swap, did the restarting.
  const { sandboxHtmlOpenKey } = await import("../src/components/assistant-ui/sandbox-html-preview.ts");
  const same = "<p>same</p>";
  const previewKey = `file:html:${sandboxHtmlOpenKey("s25", "page.html")}`;
  const sourceKey = "file:sandbox:s25:page.html";
  useBrowserStore.getState().openFile({
    blob: new Blob([same], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: `html:${sandboxHtmlOpenKey("s25", "page.html")}`,
  });
  const source = openChatFile("sandbox:s25:page.html", same, async () => new Blob([same]));

  const previewBefore = tabFor(previewKey);
  const sourceBefore = tabFor(sourceKey);
  assert.ok(previewBefore && sourceBefore);
  const previewId = previewBefore.id;
  const previewFileBefore = fileEntry(previewId).fileId;
  const sourceFileBefore = fileEntry(source).fileId;

  useBrowserStore.getState().reload(source);
  await flush();

  const previewAfter = tabFor(previewKey);
  const sourceAfter = tabFor(sourceKey);
  assert.ok(previewAfter && sourceAfter);
  assert.equal(previewAfter.reloadKey, previewBefore.reloadKey + 1);
  assert.equal(sourceAfter.reloadKey, sourceBefore.reloadKey + 1);
  assert.equal(fileEntry(previewId).fileId, previewFileBefore, "unchanged bytes swap no entry");
  assert.equal(fileEntry(source).fileId, sourceFileBefore, "unchanged bytes swap no entry");
  assert.equal(await shownText(previewId), same);
  assert.equal(await shownText(source), same);
});

test("a delayed Reload does not overwrite a just-reopened file", async () => {
  // Clicking the link again reuses the tab, so its ID alone cannot identify the older read.
  const key = "sandbox:s22:log.md";
  const heldReload: ((text: string) => void)[] = [];
  const tabId = openChatFile(key, "v1", () =>
    new Promise<Blob>((resolve) => {
      heldReload.push((text) => resolve(new Blob([text], { type: "text/plain" })));
    }),
  );
  useBrowserStore.getState().reload(tabId); // claims a token, fetch parked
  const reopened = openChatFile(key, "fresh-from-reopen"); // same tab, fresh bytes queued
  assert.equal(reopened, tabId);
  heldReload[0]("stale-disk-read");
  await flush();
  assert.equal(await shownText(tabId), "fresh-from-reopen");
});

test("a Reload in one chat does not clobber an in-memory edit in another chat's tab", async () => {
  // Safety net for the reload fan-out: editFile's pushEntry detaches that tab's openKey, so the
  // fan-out's per-tab openKey match skips the edited tab and keeps the user's unsaved edit.
  const key = "sandbox:s21:log.md";
  const tabOther = openChatFile(key, "v1");
  useBrowserStore.setState((state) => ({
    tabs: state.tabs.map((tab) => (tab.id === tabOther ? { ...tab, chat: "single:other" } : tab)),
  }));
  const heldReload: ((text: string) => void)[] = [];
  openChatFile(key, "v1", () =>
    new Promise<Blob>((resolve) => {
      heldReload.push((text) => resolve(new Blob([text], { type: "text/plain" })));
    }),
  );
  const tabHere = useBrowserStore
    .getState()
    .tabs.find((tab) => tab.openKey === `file:${key}` && tab.id !== tabOther)?.id;
  assert.ok(tabHere, "the second open should make a new tab");

  useBrowserStore.getState().reload(tabHere); // fetch parked
  // The other chat's tab is edited in memory while the reload fetch is open.
  useBrowserStore.getState().editFile(tabOther, new Blob(["edited-in-memory"], { type: "text/plain" }));
  heldReload[0]("disk-v2");
  await flush();

  assert.equal(await shownText(tabOther), "edited-in-memory");
  assert.equal(await shownText(tabHere), "disk-v2");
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
  // Imagineer99 found the chat's Files menu opening sandbox files without a refetch; the
  // sandbox-link context menu had the same gap. Both open the chips' keys, so both must refetch.
  const menu = readSrc("features/chat/components/chat-files-menu.tsx");
  assert.match(
    menu,
    /\? \(\) => loadSandboxFile\(place\.sessionId, place\.name\)/,
  );
  assert.match(menu, /code: decodeHtmlAttachmentBytes\(new Uint8Array\(await blob\.arrayBuffer\(\)\)\),\n\s+diff,\n\s+refetch,/);
  assert.match(menu, /openFileInBrowser\(\{ blob, name: file\.name, contentType, key, diff, sandbox, deleted, refetch \}\);/);
  const contextMenu = readSrc("components/assistant-ui/link-menu-content.tsx");
  assert.match(
    contextMenu,
    /refetch: sandbox \? \(\) => loadSandboxFile\(sandbox\.sessionId, sandbox\.file\) : undefined,/,
  );
  // The HTML card's opener goes through the ports, so its refetch is what gives a preview tab the
  // fan-out's other direction: without it a Reload pressed on the preview re-shows its snapshot and
  // never reaches the source view. The store forwards the port's refetch into the tab's refetcher.
  const htmlOpener = readSrc("components/assistant-ui/sandbox-html-open.ts");
  assert.match(htmlOpener, /refetch: \(\) => ports\.load\(target\.sessionId, target\.file\),/);
  const browserIndex = readSrc("features/browser/index.ts");
  assert.match(browserIndex, /\/\*\* Re-reads the file from the chat folder; the tab's Reload uses it\. \*\/\n\s+refetch\?: \(\) => Promise<Blob>;/);
  assert.match(browserIndex, /store\.openFile\(\{[\s\S]*?key: `html:\$\{key\}`,\n\s+refetch,\n\s+\}\);/);
  // And the card really is wired to that opener with the sandbox loader.
  assert.match(
    readSrc("features/chat/artifacts/sandbox-html-card.tsx"),
    /createSandboxHtmlOpener\(\{ load: loadSandboxFile, openPage: openHtmlInBrowser \}\)/,
  );
});

const { loadSandboxFile } = await import("../src/components/assistant-ui/sandbox-file-load.ts");

for (const via of ["tool", "reload"]) {
  for (const first of ["open", "refresh"]) {
    test("a re-click started before " + via + " cannot win when " + first + " returns first", async () => {
      const session = "race-" + via + "-" + first;
      const key = "sandbox:" + session + ":log.md";
      const read = () => loadSandboxFile(session, "log.md");
      const tab = openChatFile(key, "v1", read);
      const held: ((body: string) => void)[] = [];
      globals.__authFetch = () =>
        new Promise<Response>((resolve) => held.push((body) => resolve(new Response(body))));
      const reopen = read().then((blob) =>
        useBrowserStore.getState().openFile({ blob, key, name: "log.md", refetch: read }),
      );
      if (via === "tool") refreshSandboxFileTabs(session, "log.md");
      else useBrowserStore.getState().reload(tab);
      assert.equal(held.length, 2);
      if (first === "open") {
        held[0]("v1");
        await reopen;
        held[1]("v2");
      } else {
        held[1]("v2");
        await flush();
        assert.equal(await shownText(tab), "v2");
        held[0]("v1");
        await reopen;
      }
      await flush();
      assert.equal(await shownText(tab), "v2");
      assert.equal(useBrowserStore.getState().activeTabId, tab);
    });
  }
}

test("an older open sharing the Reload response during comparison still runs unchanged HTML once", async () => {
  const store = useBrowserStore.getState();
  const key = "html:sandbox:shared:page.html";
  const name = "page.html";
  const read = () => loadSandboxFile("shared", name);
  const { next, started, release } = holdComparison("<p>v1</p>");
  store.openFile({ key, name, blob: new Blob(["<p>v1</p>"]), refetch: read });
  const tab = tabFor("file:" + key)!;
  const held: ((response: Response) => void)[] = [];
  globals.__authFetch = () => new Promise<Response>((resolve) => held.push(resolve));
  const earlier = read();
  const reload = store.reload(tab.id);
  const response = new Response();
  response.blob = async () => next;
  held[1](response);
  await started;
  try {
    held[0](new Response("older"));
    const blob = await earlier;
    assert.equal(blob, next);
    store.openFile({ key, name, blob, refetch: read });
  } finally {
    release();
  }
  assert.equal(await reload, true);
  await flush();
  assert.equal(tabFor("file:" + key)?.reloadKey, tab.reloadKey + 1);
  assert.equal(await shownText(tab.id), "<p>v1</p>");
});

test("a later open that supplies the Reload response does not run its new preview twice", async () => {
  const store = useBrowserStore.getState();
  const key = "html:sandbox:newer:page.html";
  const name = "page.html";
  const read = () => loadSandboxFile("newer", name);
  store.openFile({ key, name, blob: new Blob(["v1"]), refetch: read });
  const tab = tabFor("file:" + key)!;
  const held: ((response: Response) => void)[] = [];
  globals.__authFetch = () => new Promise<Response>((resolve) => held.push(resolve));
  const reload = store.reload(tab.id);
  const later = read();
  held[1](new Response("v2"));
  store.openFile({ key, name, blob: await later, refetch: read });
  await flush();
  held[0](new Response("v1"));
  assert.equal(await reload, false);
  assert.equal(tabFor("file:" + key)?.reloadKey, tab.reloadKey);
  assert.equal(await shownText(tab.id), "v2");
});

test("a later read of identical bytes still supersedes a delayed re-click", async () => {
  const key = "sandbox:equal:log.md";
  const tab = openChatFile(key, "v2");
  const held: ((body: string) => void)[] = [];
  globals.__authFetch = () =>
    new Promise<Response>((resolve) => held.push((body) => resolve(new Response(body))));
  const reopened = loadSandboxFile("equal", "log.md");
  refreshSandboxFileTabs("equal", "log.md");
  held[1]("v2");
  await flush();
  held[0]("v1");
  useBrowserStore.getState().openFile({ blob: await reopened, key, name: "log.md" });
  await flush();
  assert.equal(await shownText(tab), "v2");
});

for (const first of ["open first", "refresh first", "open then refresh", "back to back", "unchanged refresh", "closed source"]) {
  test(`a delayed HTML preview uses the edit (${first})`, async () => {
    const { createSandboxHtmlOpener } = await import("../src/components/assistant-ui/sandbox-html-open.ts");
    const { sandboxHtmlOrigins } = await import("../src/components/assistant-ui/sandbox-html-images.ts");
    const sessionId = `preview-${first.replaceAll(" ", "-")}`;
    const file = "page.html";
    const key = `sandbox:${sessionId}:${file}`;
    const source = openChatFile(key, first === "unchanged refresh" ? "v2" : "v1");
    const initial = fileEntry(source).fileId;
    const held: ((text: string) => void)[] = [];
    globals.__authFetch = () =>
      new Promise<Response>((resolve) => held.push((text) => resolve(new Response(text))));
    const opener = createSandboxHtmlOpener({
      load: loadSandboxFile,
      openPage: ({ key, code: blob, name, sandbox }) => {
        sandboxHtmlOrigins.set(blob, sandbox);
        useBrowserStore.getState().openFile({ blob, key: `html:${key}`, name, contentType: "text/html" });
      },
    });
    const open = opener.open({ sessionId, file, view: "preview" });
    refreshSandboxFileTabs(sessionId, file);
    assert.equal(held.length, 2);
    if (first === "open then refresh") {
      held[0]("v1");
      held[1]("v2");
      await open;
    } else if (first === "open first") {
      held[0]("v1");
      await open;
      held[1]("v2");
    } else {
      held[1]("v2");
      if (first !== "back to back") await flush();
      if (first === "closed source") useBrowserStore.getState().closeTab(source);
      held[0]("v1");
      await open;
    }
    await flush();
    const preview = tabFor(`file:html:${key}`);
    assert.ok(preview);
    if (first !== "closed source") assert.equal(await shownText(source), "v2");
    assert.equal(await shownText(preview.id), "v2");
    assert.equal(useBrowserStore.getState().activeTabId, preview.id);
    const blob = browserFile(fileEntry(preview.id).fileId);
    assert.ok(blob);
    assert.deepEqual(sandboxHtmlOrigins.get(blob), { sessionId, file });
    if (first === "unchanged refresh") assert.equal(fileEntry(source).fileId, initial);
  });
}

test("overlapping reads stay within one sandbox and failed or settled reads do not replace new data", async () => {
  const held: ((response: Response) => void)[] = [];
  globals.__authFetch = () => new Promise<Response>((resolve) => held.push(resolve));
  const first = loadSandboxFile("a", "index.html");
  const other = loadSandboxFile("b", "index.html");
  const failed = loadSandboxFile("a", "index.html");
  held[1](new Response("other"));
  assert.equal(await (await other).text(), "other");
  held[2](new Response(null, { status: 404 }));
  await assert.rejects(failed, /404/);
  held[0](new Response("original"));
  assert.equal(await (await first).text(), "original");
  const next = loadSandboxFile("a", "index.html");
  held[3](new Response("new"));
  assert.equal(await (await next).text(), "new");
});
