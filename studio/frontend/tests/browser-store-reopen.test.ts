// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const {
  browserFile,
  cachePage,
  cachedPage,
  currentEntry,
  saveScroll,
  savedScroll,
  sentPosts,
  setNativeWebHistory,
  useBrowserStore,
} = await import("../src/features/browser/store.ts");

test("reopening a rewritten file shows its new bytes; an unchanged one keeps its viewer", async () => {
  const store = useBrowserStore.getState();
  const open = (text: string) => store.openFile({ blob: new Blob([text]), name: "a.txt", key: "sandbox/a.txt" });
  const shown = () => {
    const tab = useBrowserStore.getState().tabs[0];
    const entry = tab && currentEntry(tab);
    return entry?.kind === "file" ? entry.fileId : null;
  };
  open("version 1");
  const first = shown();
  open("version 1");
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(shown(), first);
  open("version 2");
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.notEqual(shown(), first);
  assert.equal(await browserFile(shown() ?? "")?.text(), "version 2");
  open("version 3");
  open("version 4");
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(await browserFile(shown() ?? "")?.text(), "version 4");
  assert.equal(useBrowserStore.getState().tabs.length, 1);
  store.openFile({ blob: new Blob(["other"]), name: "b.txt", key: "sandbox/b.txt" });
  open("version 5");
  store.closeTab(useBrowserStore.getState().tabs[1]?.id ?? "");
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(await browserFile(shown() ?? "")?.text(), "version 5");
});

test("a large file differing only in its last byte is told apart across compare slices", async () => {
  const store = useBrowserStore.getState();
  const bytes = new Uint8Array(2.5 * 1024 * 1024 + 3).fill(7);
  const open = (data: Uint8Array<ArrayBuffer>) => store.openFile({ blob: new Blob([data]), name: "big.bin", key: "sandbox/big.bin" });
  const shown = () => {
    const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.openKey === "file:sandbox/big.bin");
    const entry = tab && currentEntry(tab);
    return entry?.kind === "file" ? entry.fileId : null;
  };
  open(bytes);
  const first = shown();
  open(bytes.slice());
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.equal(shown(), first);
  const changed = bytes.slice();
  changed[changed.length - 1] = 8;
  open(changed);
  await new Promise((resolve) => setTimeout(resolve, 50));
  assert.notEqual(shown(), first);
});

test("a native tab's navigations replace its entry unless asked to keep it", () => {
  setNativeWebHistory(true);
  const store = useBrowserStore.getState();
  store.openUrl("https://a.example/", { newTab: true });
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id);
  const id = useBrowserStore.getState().activeTabId ?? "";
  store.navigate(id, { url: "https://b.example/" });
  assert.equal(tab()?.history.length, 1);
  store.navigate(id, { url: "https://c.example/" }, { replace: false });
  assert.deepEqual(
    tab()?.history.map((entry) => (entry.kind === "web" ? entry.url : "")),
    ["https://b.example/", "https://c.example/"],
  );
  setNativeWebHistory(false);
});

test("a reload refetches its own page, not the pages behind it", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://a.example/", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const entry = () => {
    const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === id);
    assert.ok(tab);
    return currentEntry(tab);
  };
  const page = (url: string) => ({ kind: "html" as const, url, base: url, html: "<p>x</p>", refresh: null });
  const first = entry();
  cachePage(first, page("https://a.example/"));
  store.navigate(id, { url: "https://b.example/" });
  const second = entry();
  cachePage(second, page("https://b.example/"));
  store.reload(id);
  assert.equal(cachedPage(second), undefined);
  assert.ok(cachedPage(first));
});

test("a reload keeps where the page's router moved it on the same site, and nowhere else", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://huggingface.co/models", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id);
  const url = () => {
    const entry = currentEntry(tab()!);
    return entry.kind === "web" ? entry.url : "";
  };
  const length = tab()!.history.length;
  store.updateTab(id, { displayUrl: "https://huggingface.co/models?search=qwen" });
  store.reload(id);
  assert.equal(url(), "https://huggingface.co/models?search=qwen");
  // Replaced, not pushed: Back still leaves the site.
  assert.equal(tab()!.history.length, length);
  // A page can't report another site and have Reload load it.
  store.updateTab(id, { displayUrl: "https://evil.example/" });
  store.reload(id);
  assert.equal(url(), "https://huggingface.co/models?search=qwen");
});

test("Back returns to where the page's router moved it, not the address it first loaded", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://spa.example/project", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id)!;
  const url = () => {
    const entry = currentEntry(tab());
    return entry.kind === "web" ? entry.url : "";
  };
  store.updateTab(id, { displayUrl: "https://spa.example/project/settings" });
  saveScroll(currentEntry(tab()), { x: 0, y: 900 }, "https://spa.example/project/settings");
  store.navigate(id, { url: "https://other.example/" });
  store.goBack(id);
  assert.equal(url(), "https://spa.example/project/settings");
  assert.deepEqual(savedScroll(currentEntry(tab())), { x: 0, y: 900 });
  store.updateTab(id, { displayUrl: "https://evil.example/" });
  store.navigate(id, { url: "https://other.example/" });
  store.goBack(id);
  assert.equal(url(), "https://spa.example/project/settings");
});

test("a reload at the router's address keeps the pages ahead in Forward", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://huggingface.co/models", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id)!;
  const url = () => {
    const entry = currentEntry(tab());
    return entry.kind === "web" ? entry.url : "";
  };
  store.navigate(id, { url: "https://huggingface.co/datasets" }, { replace: false });
  store.goBack(id);
  store.updateTab(id, { displayUrl: "https://huggingface.co/models?search=qwen" });
  store.reload(id);
  assert.equal(url(), "https://huggingface.co/models?search=qwen");
  store.goForward(id);
  assert.equal(url(), "https://huggingface.co/datasets");
});

test("closing the last tab leaves full view, so the browser reopens beside the chat", () => {
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  store.openUrl("https://a.example/", { newTab: true });
  store.setFullView(true);
  store.closeTab(useBrowserStore.getState().activeTabId ?? "");
  assert.equal(useBrowserStore.getState().open, false);
  assert.equal(useBrowserStore.getState().fullView, false);
});

test("a dragged tab moves to where it is dropped, keeping which tab is open", () => {
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  for (const host of ["a", "b", "c"]) store.openUrl(`https://${host}.example/`, { newTab: true });
  const hosts = () =>
    useBrowserStore.getState().tabs.map((tab) => {
      const entry = currentEntry(tab);
      return entry.kind === "web" ? new URL(entry.url).hostname[0] : "?";
    });
  const [first] = useBrowserStore.getState().tabs;
  const active = useBrowserStore.getState().activeTabId;
  store.moveTab(first?.id ?? "", 2);
  assert.deepEqual(hosts(), ["b", "c", "a"]);
  store.moveTab(first?.id ?? "", 99);
  assert.deepEqual(hosts(), ["b", "c", "a"]);
  store.moveTab(first?.id ?? "", 0);
  assert.deepEqual(hosts(), ["a", "b", "c"]);
  assert.equal(useBrowserStore.getState().activeTabId, active);
});

test("a duplicated form result asks before posting again; a duplicated page just loads", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://example.com/order", { method: "POST", body: "item=1" });
  store.openUrl("https://example.com/page", { newTab: true });
  const [posted, page] = useBrowserStore.getState().tabs.slice(-2);
  store.duplicateTab(posted?.id ?? "");
  store.duplicateTab(page?.id ?? "");
  const copyOf = (id: string | undefined) => {
    const tabs = useBrowserStore.getState().tabs;
    return tabs[tabs.findIndex((tab) => tab.id === id) + 1];
  };
  const [postTab, pageTab] = [copyOf(posted?.id), copyOf(page?.id)];
  assert.ok(postTab && pageTab);
  const postCopy = currentEntry(postTab);
  assert.equal(postCopy.kind === "web" && postCopy.method, "POST");
  assert.equal(sentPosts.has(postCopy), true);
  assert.equal(sentPosts.has(currentEntry(pageTab)), false);
});

test("a duplicated tab opens the page its links reached, not the one its entry started on", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://a.example/", { newTab: true });
  const tab = useBrowserStore.getState().tabs.at(-1);
  assert.ok(tab);
  store.updateTab(tab.id, { displayUrl: "https://a.example/deep" });
  store.duplicateTab(tab.id);
  const tabs = useBrowserStore.getState().tabs;
  const copy = tabs[tabs.findIndex((candidate) => candidate.id === tab.id) + 1];
  assert.ok(copy);
  const entry = currentEntry(copy);
  assert.equal(entry.kind === "web" && entry.url, "https://a.example/deep");
  const original = currentEntry(useBrowserStore.getState().tabs.find((candidate) => candidate.id === tab.id) ?? copy);
  assert.equal(original.kind === "web" && original.url, "https://a.example/");
});

test("a form result pushed out of the cache still asks before posting again", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://example.com/pay", { method: "POST", body: "card=1" });
  const posted = useBrowserStore.getState().tabs.at(-1);
  assert.ok(posted);
  const entry = currentEntry(posted);
  sentPosts.add(entry);
  cachePage(entry, { kind: "html", url: "https://example.com/pay", base: "https://example.com/pay", refresh: null, html: "paid" });
  for (let i = 0; i < 12; i++) {
    store.openUrl(`https://example.com/${i}`, { newTab: true });
    const tab = useBrowserStore.getState().tabs.at(-1);
    assert.ok(tab);
    cachePage(currentEntry(tab), { kind: "html", url: `https://example.com/${i}`, base: `https://example.com/${i}`, refresh: null, html: "x" });
  }
  assert.equal(cachedPage(entry), undefined);
  assert.equal(sentPosts.has(entry), true);
});

test("going Back to a keyed file restores its key, so its card finds the tab again", () => {
  const store = useBrowserStore.getState();
  store.openFile({ blob: new Blob(["<p>hi</p>"]), name: "page.html", contentType: "text/html", key: "html:back" });
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId);
  assert.equal(tab()?.openKey, "file:html:back");
  store.navigate(tabId, { url: "https://example.com/" });
  assert.equal(tab()?.openKey, null);
  store.goBack(tabId);
  assert.equal(tab()?.openKey, "file:html:back");
  store.goForward(tabId);
  assert.equal(tab()?.openKey, null);
  // A copy going Back does not claim the original's key.
  store.goBack(tabId);
  store.duplicateTab(tabId);
  const copy = useBrowserStore.getState().tabs.find((candidate) => candidate.id !== tabId && candidate.history.some((entry) => entry.kind === "file" && entry.name === "page.html"));
  assert.equal(copy?.openKey, null);
  store.navigate(copy?.id ?? "", { url: "https://example.com/" });
  store.goBack(copy?.id ?? "");
  assert.equal(useBrowserStore.getState().tabs.find((candidate) => candidate.id === copy?.id)?.openKey, null);
});

test("a page's link that turns out to be a download leaves that page showing", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://a.example/page", { newTab: true });
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId)!;
  const page = currentEntry(tab());
  store.navigate(tabId, { url: "https://cdn.example/setup.zip", from: "https://a.example/page" });
  const file = currentEntry(tab());
  assert.equal(file.kind === "web" && file.from, "https://a.example/page");
  store.leaveDownload(tabId, file);
  assert.equal(currentEntry(tab()), page);
  assert.equal(tab().history.length, 1);
  assert.equal(tab().history.includes(file), false);
  store.navigate(tabId, { url: "https://a.example/wait" });
  store.navigate(tabId, { url: "https://cdn.example/f.zip", from: "https://a.example/wait" }, { replace: true });
  const replaced = currentEntry(tab());
  store.leaveDownload(tabId, replaced);
  assert.equal(currentEntry(tab()), replaced);
  store.navigate(tabId, { url: "https://cdn.example/typed.zip" });
  const typed = currentEntry(tab());
  store.leaveDownload(tabId, typed);
  assert.equal(currentEntry(tab()), typed);
  store.navigate(tabId, { url: "https://cdn.example/g.zip", from: "https://cdn.example/typed.zip" });
  const later = currentEntry(tab());
  store.navigate(tabId, { url: "https://b.example/" });
  store.leaveDownload(tabId, later);
  const after = currentEntry(tab());
  assert.equal(after.kind === "web" && after.url, "https://b.example/");
  store.closeTab(tabId);
});

test("leaving a chat closes tabs containing its pages in history, and only those", () => {
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  const html = (name: string, key: string) =>
    store.openFile({ blob: new Blob(["<p>hi</p>"], { type: "text/html" }), name, contentType: "text/html", key: `html:${key}` });
  html("shown.html", "a1");
  html("left.html", "a2");
  store.navigate(useBrowserStore.getState().activeTabId ?? "", { url: "https://example.com/" });
  html("back.html", "a3");
  const back = useBrowserStore.getState().activeTabId ?? "";
  store.navigate(back, { url: "https://other.example/" });
  store.goBack(back);
  store.openUrl("https://site.example/", { newTab: true });
  store.openFile({ blob: new Blob(["notes"]), name: "notes.txt", key: "sandbox:s:notes.txt" });
  store.closeChatPages();
  const shown = useBrowserStore.getState().tabs.map((tab) => {
    const entry = currentEntry(tab);
    return entry.kind === "file" ? entry.name : entry.kind === "web" ? entry.url : entry.kind;
  });
  assert.deepEqual(shown, ["https://site.example/", "notes.txt"]);
  assert.equal(
    useBrowserStore.getState().tabs.some((tab) =>
      tab.history.some((entry) => entry.kind === "file" && entry.chatPage),
    ),
    false,
  );
  assert.equal(useBrowserStore.getState().open, true);
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  html("only.html", "a4");
  store.closeChatPages();
  assert.equal(useBrowserStore.getState().tabs.length, 0);
  assert.equal(useBrowserStore.getState().open, false);
});

test("leaving a chat closes a duplicated page that no longer claims the card's key", () => {
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  store.openFile({
    blob: new Blob(["<p>hi</p>"], { type: "text/html" }),
    name: "page.html",
    contentType: "text/html",
    key: "html:duplicate",
  });
  store.duplicateTab(useBrowserStore.getState().activeTabId ?? "");
  assert.equal(useBrowserStore.getState().tabs.length, 2);
  assert.equal(
    useBrowserStore.getState().tabs.filter((tab) => tab.openKey === "file:html:duplicate").length,
    1,
  );
  store.closeChatPages();
  assert.equal(useBrowserStore.getState().tabs.length, 0);
});

test("a file opened at a page asks for it again on every reopen, and a reopen with no page leaves it", () => {
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  const open = (page?: number) =>
    store.openFile({ blob: new Blob(["%PDF"]), name: "guide.pdf", key: "rag:doc-1", ...(page ? { page } : {}) });
  const target = () => {
    const state = useBrowserStore.getState();
    return state.fileViews[state.activeTabId ?? ""]?.pageTarget ?? null;
  };
  open(3);
  const first = target();
  assert.deepEqual(first, { page: 3 });
  open(3);
  assert.deepEqual(target(), { page: 3 });
  assert.notEqual(target(), first);
  open(7);
  assert.deepEqual(target(), { page: 7 });
  const seventh = target();
  open();
  assert.equal(target(), seventh);
  assert.equal(useBrowserStore.getState().tabs.length, 1);
  store.openFile({ blob: new Blob(["%PDF"]), name: "other.pdf", key: "rag:doc-2" });
  assert.equal(target(), null);
});

test("Back after a redirect keeps the page it already has, so a saved attachment is not fetched again", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://dl.example/get?id=1", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id)!;
  const file = { kind: "raw" as const, url: "https://dl.example/files/report.zip", blob: new Blob(["zip"]), contentType: "application/zip", attachment: true };
  cachePage(currentEntry(tab()), file);
  store.updateTab(id, { displayUrl: file.url });
  store.navigate(id, { url: "https://other.example/" });
  store.goBack(id);
  assert.equal(cachedPage(currentEntry(tab())), file);

  store.openUrl("https://spa.example/project", { newTab: true });
  const spa = useBrowserStore.getState().activeTabId ?? "";
  const spaTab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === spa)!;
  cachePage(currentEntry(spaTab()), { kind: "html", url: "https://spa.example/project", base: "https://spa.example/project", refresh: null, html: "x" });
  store.updateTab(spa, { displayUrl: "https://spa.example/project/settings" });
  store.navigate(spa, { url: "https://other.example/" });
  store.goBack(spa);
  assert.equal(cachedPage(currentEntry(spaTab())), undefined);
});

test("Back after a jump to an anchor keeps the loaded page, and a routed page keeps the link it came from", () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://docs.example/guide", { newTab: true });
  const id = useBrowserStore.getState().activeTabId ?? "";
  const tab = () => useBrowserStore.getState().tabs.find((candidate) => candidate.id === id)!;
  const page = { kind: "html" as const, url: "https://docs.example/guide", base: "https://docs.example/guide", refresh: null, html: "x" };
  const loaded = currentEntry(tab());
  cachePage(loaded, page);
  store.updateTab(id, { displayUrl: "https://docs.example/guide#install" });
  store.navigate(id, { url: "https://other.example/" });
  store.goBack(id);
  assert.equal(currentEntry(tab()), loaded);
  assert.equal(cachedPage(loaded), page);

  store.navigate(id, { url: "https://spa.example/project", from: "https://docs.example/guide" });
  store.updateTab(id, { displayUrl: "https://spa.example/project/settings" });
  store.navigate(id, { url: "https://other.example/" });
  store.goBack(id);
  const back = currentEntry(tab());
  assert.equal(back.kind === "web" && back.url, "https://spa.example/project/settings");
  assert.equal(back.kind === "web" && back.from, "https://docs.example/guide");
});

test("reopening unchanged bytes with a diff adds it to the open tab, keeping its viewer", async () => {
  const store = useBrowserStore.getState();
  const entry = () => {
    const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.openKey === "file:sandbox/edited.py");
    const shown = tab && currentEntry(tab);
    return shown?.kind === "file" ? shown : null;
  };
  const diff = "@@ -1 +1 @@\n-x = 1\n+x = 2";
  store.openFile({ blob: new Blob(["x = 2"]), name: "edited.py", key: "sandbox/edited.py" });
  const first = entry()?.fileId;
  assert.equal(entry()?.diff, undefined);
  store.openFile({ blob: new Blob(["x = 2"]), name: "edited.py", key: "sandbox/edited.py", diff });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(entry()?.fileId, first);
  assert.equal(entry()?.diff, diff);
  store.openFile({ blob: new Blob(["x = 2"]), name: "edited.py", key: "sandbox/edited.py" });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(entry()?.diff, diff);
});

const urls = () => useBrowserStore.getState().tabs.map((tab) => { const entry = currentEntry(tab); return entry.kind === "web" ? entry.url : entry.kind; });
function startWith(...pages: string[]) {
  const store = useBrowserStore.getState();
  for (const tab of store.tabs) store.closeTab(tab.id, true);
  store.forgetClosedTabs();
  for (const url of pages) store.openUrl(url, { newTab: true });
}

test("a closed tab comes back in its place, with its history and the address it had reached", () => {
  startWith("https://a.example/", "https://b.example/", "https://c.example/");
  const store = useBrowserStore.getState();
  const middle = useBrowserStore.getState().tabs[1];
  store.navigate(middle.id, { url: "https://b.example/next" });
  store.updateTab(middle.id, { displayUrl: "https://b.example/routed", title: "Routed" });
  store.closeTab(middle.id);
  assert.deepEqual(urls(), ["https://a.example/", "https://c.example/"]);
  store.reopenTab();
  assert.deepEqual(urls(), ["https://a.example/", "https://b.example/routed", "https://c.example/"]);
  const back = useBrowserStore.getState().tabs[1];
  assert.equal(useBrowserStore.getState().activeTabId, back.id);
  assert.equal(back.title, "Routed");
  store.goBack(back.id);
  assert.deepEqual(urls()[1], "https://b.example/");
  // Nothing left to bring back.
  store.reopenTab();
  assert.equal(useBrowserStore.getState().tabs.length, 3);
});

test("tabs closed together come back one at a time, latest first, and the last one reopens the panel", () => {
  startWith("https://a.example/", "https://b.example/");
  const store = useBrowserStore.getState();
  for (const tab of useBrowserStore.getState().tabs) store.closeTab(tab.id);
  assert.equal(useBrowserStore.getState().open, false);
  store.reopenTab();
  assert.equal(useBrowserStore.getState().open, true);
  assert.deepEqual(urls(), ["https://b.example/"]);
  store.reopenTab();
  assert.deepEqual(urls(), ["https://a.example/", "https://b.example/"]);
});

test("blank tabs, tabs closed by Studio and cleared ones can't be reopened; each chat reopens its own", () => {
  startWith("https://a.example/");
  const store = useBrowserStore.getState();
  store.newTab();
  store.closeTab(useBrowserStore.getState().activeTabId ?? "");
  store.openUrl("https://b.example/", { newTab: true });
  store.closeTab(useBrowserStore.getState().activeTabId ?? "", true);
  assert.equal(useBrowserStore.getState().closed.length, 0);

  const chat = useBrowserStore.getState().chat;
  store.openUrl("https://c.example/", { newTab: true });
  store.closeTab(useBrowserStore.getState().activeTabId ?? "");
  store.showChat("single:other");
  store.reopenTab();
  assert.ok(!urls().includes("https://c.example/"));
  store.showChat(chat);
  store.forgetClosedTabs();
  store.reopenTab();
  assert.ok(!urls().includes("https://c.example/"));
});

test("a closed file keeps its bytes to reopen with; a big one is let go", async () => {
  startWith();
  const store = useBrowserStore.getState();
  store.openFile({ blob: new Blob(["notes"]), name: "a.txt", key: "chat/a.txt" });
  store.closeTab(useBrowserStore.getState().activeTabId ?? "");
  store.reopenTab();
  const tab = useBrowserStore.getState().tabs.at(-1);
  const entry = tab && currentEntry(tab);
  assert.ok(entry?.kind === "file");
  assert.equal(await browserFile(entry.fileId)?.text(), "notes");
  // Opening it from the chat again finds this tab.
  store.openFile({ blob: new Blob(["notes"]), name: "a.txt", key: "chat/a.txt" });
  assert.equal(useBrowserStore.getState().tabs.filter((other) => currentEntry(other).kind === "file").length, 1);

  store.openFile({ blob: new Blob([new Uint8Array(11 * 1024 * 1024)]), name: "big.bin", key: "chat/big.bin" });
  const big = useBrowserStore.getState().tabs.find((other) => other.title === "big.bin");
  const bigEntry = big && currentEntry(big);
  store.closeTab(big?.id ?? "");
  assert.equal(useBrowserStore.getState().closed.length, 0);
  assert.equal(browserFile(bigEntry?.kind === "file" ? bigEntry.fileId : ""), undefined);
});

test("the bookmark key does nothing on a file, rather than bookmarking the next page shown", () => {
  startWith("https://a.example/");
  const store = useBrowserStore.getState();
  const before = store.bookmarkSequence;
  store.openFile({ blob: new Blob(["x"]), name: "app.py", key: "chat/app.py" });
  store.bookmarkPage();
  assert.equal(useBrowserStore.getState().bookmarkSequence, before);
  store.activateTab(useBrowserStore.getState().tabs[0].id);
  store.bookmarkPage();
  assert.equal(useBrowserStore.getState().bookmarkSequence, before + 1);
});
