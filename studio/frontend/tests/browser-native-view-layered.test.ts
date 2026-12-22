// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

// macOS: the page sits under the app's webview, so panel UI draws over it without a snapshot.
const frames: (() => void)[] = [];
const mutations: (() => void)[] = [];
const rect = (x: number, y: number, width: number, height: number) =>
  ({ left: x, top: y, right: x + width, bottom: y + height, width, height }) as DOMRect;
type Overlay = {
  getBoundingClientRect: () => DOMRect;
  closest: () => null;
  querySelector: (selector: string) => object | null;
};
const overlay = (box: DOMRect): Overlay => ({
  getBoundingClientRect: () => box,
  closest: () => null,
  querySelector: () => null,
});
// overlays by selector: menus and dialogs block, toasts and the find bar take only their rects
const blocking: Overlay[] = [];
const clickable: Overlay[] = [];

function node(name: string, background: string, parent: object | null) {
  const vars = new Map<string, string>();
  const attributes = new Set<string>();
  return {
    name,
    background,
    parentElement: parent,
    className: name,
    classList: { contains: (token: string) => token === name },
    isConnected: true,
    offsetParent: {},
    attributes,
    vars,
    style: {
      setProperty: (key: string, value: string) => vars.set(key, value),
      removeProperty: (key: string) => vars.delete(key),
      getPropertyValue: (key: string) => vars.get(key) ?? "",
    },
    setAttribute: (key: string) => attributes.add(key),
    removeAttribute: (key: string) => attributes.delete(key),
    getBoundingClientRect: () => rect(500, 100, 500, 600),
    closest: () => null,
  };
}
type FakeNode = ReturnType<typeof node>;
const html = node("html", "rgb(255, 255, 255)", null);
const section = node("section", "oklch(0.97 0 0)", html);
const wrapper = node("wrapper", "rgba(0, 0, 0, 0)", section);
const placeholder = node("placeholder", "oklch(1 0 0 / 1)", wrapper);
const wallpaper = Object.assign(node("wallpaper", "rgba(0, 0, 0, 0)", html), {
  getBoundingClientRect: () => rect(100, 40, 1000, 800),
  classList: { contains: (token: string) => token === "chat-wallpaper" },
});
Object.assign(section, {
  hasAttribute: (name: string) => name === "data-wallpaper-workspace",
  children: [wallpaper, wrapper],
});

const noop = () => undefined;
const listeners = new Map<string, (event: { target: unknown }) => void>();
let panelFocused = true;
Object.assign(globalThis, {
  window: Object.assign(globalThis, { innerWidth: 1000, location: { protocol: "http:" }, addEventListener: noop, removeEventListener: noop }),
  document: {
    documentElement: Object.assign(html, { dataset: {} }),
    body: {},
    activeElement: null,
    hasFocus: () => panelFocused,
    addEventListener: (type: string, listener: (event: { target: unknown }) => void) => listeners.set(type, listener),
    removeEventListener: (type: string) => listeners.delete(type),
    querySelector: (selector: string) => (selector.startsWith("[data-native-page") ? placeholder : null),
    querySelectorAll: (selector: string) =>
      selector.startsWith("[data-sonner-toast]") ? clickable : selector.startsWith("[data-radix") ? blocking : [],
  },
  getComputedStyle: (element: FakeNode & { position?: string; zIndex?: string }) => ({
    backgroundColor: element.background,
    backgroundImage: "none",
    position: element.position ?? "static",
    zIndex: element.zIndex ?? "auto",
  }),
  CSS: { escape: (value: string) => value },
  DOMRect: class {
    constructor(x: number, y: number, width: number, height: number) {
      // biome-ignore lint/correctness/noConstructorReturn: a plain rect stands in for DOMRect
      return rect(x, y, width, height);
    }
  },
  requestAnimationFrame: (callback: () => void) => frames.push(callback),
  cancelAnimationFrame: noop,
  ResizeObserver: class {
    observe() {}
    unobserve() {}
    disconnect() {}
  },
  MutationObserver: class {
    constructor(callback: () => void) {
      mutations.push(callback);
    }
    observe() {}
    disconnect() {}
  },
});

type Call = { command: string; args?: Record<string, unknown> };
const calls: Call[] = [];
(globalThis as { nativeViewCall?: unknown }).nativeViewCall = (command: string, args?: Record<string, unknown>) => {
  calls.push({ command, args });
  return Promise.resolve(command === "browser_view_layered" ? true : undefined);
};

register("./helpers/browser-store-resolver.mjs", import.meta.url);
register("./helpers/native-view-resolver.mjs", import.meta.url);
const { currentEntry, setNativeWebHistory, useBrowserStore } = await import("../src/features/browser/store.ts");
const { keepInBackground, nativeAction, releaseBackground, returnToNativePage, startNativeViews } = await import(
  "../src/features/browser/native-view.ts"
);

const settle = () => new Promise((resolve) => setTimeout(resolve, 5));
async function frame(): Promise<void> {
  for (const callback of mutations) callback();
  for (const callback of frames.splice(0)) callback();
  await settle();
}
const lastInput = () => calls.filter(({ command }) => command === "browser_view_input").at(-1)?.args;

test("a menu over a layered page neither captures nor hides it, and owns its input", async () => {
  useBrowserStore.getState().openUrl("https://example.com/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    const tabId = useBrowserStore.getState().activeTabId;
    assert.ok(calls.some(({ command, args }) => command === "browser_view_show" && args?.tabId === tabId));

    // every opaque background around the page skips its rect; transparent ones are left alone
    assert.equal(html.vars.get("--native-hole-x"), "500px");
    assert.equal(html.vars.get("--native-hole-h"), "600px");
    assert.deepEqual(
      [html, section, wrapper, placeholder].map((element) => element.attributes.has("data-native-hole")),
      [true, true, false, true],
    );
    assert.equal(section.vars.get("--native-hole-bg"), "oklch(0.97 0 0)");
    // the rect goes on each holed node (the vars don't inherit), so moving it restyles only those
    assert.equal(placeholder.vars.get("--native-hole-y"), "100px");
    assert.equal(wrapper.vars.has("--native-hole-x"), false);
    assert.equal(wallpaper.attributes.has("data-native-hole-mask"), true);
    assert.equal(wallpaper.attributes.has("data-native-hole"), false);
    assert.equal(wallpaper.vars.get("--native-hole-x"), "400px");
    assert.equal(wallpaper.vars.get("--native-hole-y"), "60px");
    assert.equal(wallpaper.vars.get("--native-hole-w"), "500px");

    // under the app's interface zoom the rect is divided by it: WebKit scales a fixed background's
    // lengths by the zoom on top of the layout they came from
    const zoomChanged = (globalThis as { nativeViewZoomChanged?: () => void }).nativeViewZoomChanged;
    (globalThis as { nativeViewZoom?: number }).nativeViewZoom = 0.8;
    zoomChanged?.();
    assert.equal(html.vars.get("--native-hole-x"), "625px");
    assert.equal(placeholder.vars.get("--native-hole-h"), "750px");
    // the plain lengths are scaled once: dividing them too cut the page's left and top
    assert.equal(html.vars.get("background-position"), "0 0, 0 700px, 0 100px, 1000px 100px");
    assert.equal(wallpaper.vars.get("--native-hole-x"), "400px");
    assert.equal(wallpaper.vars.get("--native-hole-w"), "500px");
    (globalThis as { nativeViewZoom?: number }).nativeViewZoom = 1;
    zoomChanged?.();
    assert.equal(html.vars.get("--native-hole-x"), "500px");

    // a theme switch recolors them, though the page didn't move; read mid-switch, it tries again
    html.className = "html dark";
    for (const element of [html, section, placeholder]) element.background = "rgba(0, 0, 0, 0)";
    await frame();
    assert.equal(section.attributes.has("data-native-hole"), false);
    section.background = "oklch(0.2 0 0)";
    await frame();
    assert.equal(section.vars.get("--native-hole-bg"), "oklch(0.2 0 0)");

    // A split drag pins the page at its old width while the panel shrinks past it; the hole is cut
    // no wider than the panel and the page view is not resized, which would relayout every frame.
    let panelLeft = 650;
    const panelBody = { getBoundingClientRect: () => rect(panelLeft, 0, 1000 - panelLeft, 800), closest: () => null };
    // the pinned outer page box keeps its old rect, the page's own
    const outerPage: { parentElement: object; closest: () => unknown; getBoundingClientRect: () => unknown } = {
      parentElement: panelBody,
      closest: () => outerPage,
      getBoundingClientRect: () => rect(500, 100, 500, 600),
    };
    const innerPage = { parentElement: outerPage, closest: () => innerPage };
    const unpinned = placeholder.closest;
    Object.assign(placeholder, { closest: (selector: string) => (selector === "[data-browser-page]" ? innerPage : null) });
    const showsBeforeDrag = calls.filter(({ command }) => command === "browser_view_show").length;
    for (const left of [650, 700, 750]) {
      panelLeft = left;
      await frame();
      assert.equal(section.vars.get("--native-hole-x"), `${left}px`);
      assert.equal(section.vars.get("--native-hole-w"), `${1000 - left}px`);
    }
    assert.equal(calls.filter(({ command }) => command === "browser_view_show").length, showsBeforeDrag, "the page view keeps its frame");
    // input over the covered strip goes to the app, not the page view still under it
    assert.deepEqual(lastInput(), {
      blocked: false,
      exclude: [{ x: 500, y: 100, width: 250, height: 600, viewportWidth: 1000 }],
    });
    Object.assign(placeholder, { closest: unpinned });
    await frame();
    assert.equal(section.vars.get("--native-hole-x"), "500px", "released: the whole page again");

    const shows = calls.filter(({ command }) => command === "browser_view_show").length;
    blocking.push(overlay(rect(900, 100, 100, 200)));
    await frame();
    assert.deepEqual(lastInput(), { blocked: true, exclude: [] });
    assert.equal(calls.filter(({ command }) => command === "browser_view_show").length, shows, "the page stays put");
    assert.ok(!calls.some(({ command }) => command === "browser_capture"), "nothing is captured");

    // zoom from the menu reaches the live page at once
    if (tabId) useBrowserStore.getState().setZoom(tabId, 1.5);
    await frame();
    assert.ok(calls.some(({ command, args }) => command === "browser_view_zoom" && args?.zoom === 1.5));
    if (tabId) {
      const before = calls.length;
      useBrowserStore.getState().navigate(tabId, { url: "http://localhost:7860/" }, { replace: false });
      await frame();
      const after = calls.slice(before).map(({ command, args }) => (command === "browser_view_zoom" ? args?.zoom : command));
      const navigated = after.indexOf("browser_view_navigate");
      assert.ok(navigated >= 0 && after.indexOf(1.5, navigated) > navigated, JSON.stringify(after));
    }

    // a menu away from the page owns it too, so a click there closes the menu; a hover card doesn't
    blocking.length = 0;
    blocking.push(overlay(rect(0, 600, 200, 100)));
    await frame();
    assert.deepEqual(lastInput(), { blocked: true, exclude: [] });
    blocking.length = 0;
    blocking.push({
      ...overlay(rect(0, 600, 200, 100)),
      querySelector: (selector: string) => (selector.includes("hover-card") ? {} : null),
    });
    await frame();
    assert.deepEqual(lastInput(), { blocked: false, exclude: [] });

    // the dialog the browser opens in (compare, projects, phones) holds the page: it isn't over it
    blocking.length = 0;
    blocking.push({
      ...overlay(rect(0, 0, 1000, 800)),
      querySelector: (selector: string) => (selector.startsWith("[data-native-page") ? placeholder : null),
    });
    await frame();
    assert.deepEqual(lastInput(), { blocked: false, exclude: [] });

    // a dialog the site raised while its page had the keys takes them, and gives them back on close
    blocking.length = 0;
    await frame();
    panelFocused = false;
    blocking.push(overlay(rect(600, 200, 300, 200)));
    await frame();
    const actions = () => calls.filter(({ command }) => command === "browser_view_action").map(({ args }) => args?.action);
    assert.deepEqual(actions().slice(-1), ["blur"]);
    panelFocused = true;
    blocking.length = 0;
    await frame();
    await frame();
    assert.deepEqual(actions().slice(-1), ["focus"]);

    // switched to another tab meanwhile: the hidden page doesn't get the keys back
    panelFocused = false;
    blocking.push(overlay(rect(600, 200, 300, 200)));
    await frame();
    useBrowserStore.getState().openUrl("https://example.org/other", { newTab: true });
    await frame();
    await frame();
    panelFocused = true;
    blocking.length = 0;
    await frame();
    await frame();
    assert.equal(
      calls.filter(({ command, args }) => command === "browser_view_action" && args?.action === "focus" && args?.tabId === tabId).length,
      1,
      "only the earlier hand-back focused the first tab",
    );

    // a toast over the page takes input only where it is
    blocking.length = 0;
    clickable.push(overlay(rect(600, 600, 200.5, 50)));
    await frame();
    assert.deepEqual(lastInput(), {
      blocked: false,
      exclude: [{ x: 600, y: 600, width: 202, height: 51, viewportWidth: 1000 }],
    });
    // a toast sliding in is measured as it moves, not on the next recheck
    clickable[0] = overlay(rect(600, 560, 200, 50));
    listeners.get("transitionrun")?.({ target: { closest: () => ({}) } });
    for (const callback of frames.splice(0)) callback();
    await settle();
    assert.equal((lastInput()?.exclude as { y: number }[])[0].y, 560);
    assert.ok(frames.length > 0, "and again next frame while it moves");
    clickable.length = 0;
    await frame();
    assert.deepEqual(lastInput(), { blocked: false, exclude: [] });
  } finally {
    stop();
  }
  assert.equal(placeholder.attributes.has("data-native-hole"), false, "closing the panel fills the hole");
  assert.equal(html.vars.has("--native-hole-x"), false);
});

test("a page at work in a chat off screen opens hidden, follows its tab, and outlives the panel", async () => {
  const store = useBrowserStore.getState();
  store.closePanel();
  store.showChat("single:shown");
  const tabId = store.openTabIn("single:away", "https://away.example/") ?? "";
  calls.length = 0;
  keepInBackground(tabId);
  await settle();
  const opened = calls.find(({ command }) => command === "browser_view_open_background");
  assert.deepEqual([opened?.args?.tabId, opened?.args?.url], [tabId, "https://away.example/"]);
  // The agent moves it on: the hidden page follows, and is never shown over this chat.
  store.navigate(tabId, { url: "https://away.example/next" }, { replace: false });
  await settle();
  assert.ok(calls.some(({ command, args }) => command === "browser_view_navigate" && args?.url === "https://away.example/next"));
  // A panel opening and closing over this chat leaves it open (closed pages go; a kept one is hidden).
  store.openUrl("https://mine.example/");
  const stop = startNativeViews();
  await frame();
  await frame();
  stop();
  assert.ok(!calls.some(({ command, args }) => command === "browser_view_show" && args?.tabId === tabId));
  assert.ok(!calls.some(({ command, args }) => command === "browser_view_close" && args?.tabId === tabId));
  assert.deepEqual(calls.at(-1), { command: "browser_view_show", args: { tabId: null } });
  // Let go with no panel up, it closes.
  releaseBackground(tabId);
  assert.ok(calls.some(({ command, args }) => command === "browser_view_close" && args?.tabId === tabId));
});

test("a kept tab that leaves its local origin is closed through the views, so its next page opens a new one", async () => {
  const store = useBrowserStore.getState();
  store.closePanel();
  store.newTab();
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  store.navigate(tabId, { url: "http://localhost:7860/" }, { replace: false });
  const globals = globalThis as { nativeViewGranted?: (tab: string, url: string) => boolean; nativeViewCloseLocal?: (tab: string) => void };
  globals.nativeViewGranted = (tab, url) => tab === tabId && url.startsWith("http://localhost:7860/");
  keepInBackground(tabId);
  await settle();
  // Back to a new tab page drops the grant, and the views close the page themselves
  store.goBack(tabId);
  globals.nativeViewGranted = undefined;
  calls.length = 0;
  globals.nativeViewCloseLocal?.(tabId);
  assert.deepEqual(calls.at(-1), { command: "browser_view_close", args: { tabId, forgetLocal: true } });
  keepInBackground(tabId);
  store.navigate(tabId, { url: "https://example.com/" }, { replace: false });
  await settle();
  assert.ok(calls.some(({ command, args }) => command === "browser_view_open_background" && args?.url === "https://example.com/"));
  assert.ok(!calls.some(({ command }) => command === "browser_view_navigate"));
  releaseBackground(tabId);
});

test("a background page's popup opens in its own chat, and a page that fails to open isn't retried in a loop", async () => {
  const store = useBrowserStore.getState();
  store.closePanel();
  store.showChat("single:viewer");
  const tabId = store.openTabIn("single:worker", "https://worker.example/") ?? "";
  // A target=_blank link the agent clicked there: the popup joins that chat, behind its front tab.
  const listener = (globalThis as { nativeViewListener?: (event: { payload: unknown }) => void }).nativeViewListener;
  listener?.({ payload: { kind: "newTab", tabId, url: "https://popup.example/" } });
  const popup = useBrowserStore.getState().tabs.find((tab) => {
    const entry = currentEntry(tab);
    return entry.kind === "web" && entry.url === "https://popup.example/";
  });
  assert.equal(popup?.chat, "single:worker");
  assert.equal(useBrowserStore.getState().tabs.filter((tab) => tab.chat === "single:viewer").length, 0);

  // Opening it keeps failing: one try per request, not a busy loop.
  const failing = store.openTabIn("single:worker", "https://broken.example/") ?? "";
  const call = (globalThis as { nativeViewCall?: unknown }).nativeViewCall;
  let opens = 0;
  (globalThis as { nativeViewCall?: unknown }).nativeViewCall = (command: string, args?: Record<string, unknown>) => {
    if (command === "browser_view_open_background" && args?.tabId === failing) {
      opens += 1;
      return Promise.reject(new Error("refused"));
    }
    return (call as (command: string, args?: Record<string, unknown>) => Promise<unknown>)(command, args);
  };
  keepInBackground(failing);
  await settle();
  await settle();
  assert.equal(opens, 1);
  assert.match(useBrowserStore.getState().tabs.find((tab) => tab.id === failing)?.nativeError ?? "", /refused/);
  (globalThis as { nativeViewCall?: unknown }).nativeViewCall = call;
  // The agent's next action opens it after all: the old failure no longer marks the page broken.
  keepInBackground(failing);
  await settle();
  assert.equal(useBrowserStore.getState().tabs.find((tab) => tab.id === failing)?.nativeError, null);
  releaseBackground(failing);
  releaseBackground(tabId);
});

test("a temporary page's popup in a chat off screen stays out of history", () => {
  const store = useBrowserStore.getState();
  store.closePanel();
  store.showChat("single:saved");
  const tabId = store.openTabIn("single:temporary", "https://worker.example/", { temporary: true }) ?? "";
  const listener = (globalThis as { nativeViewListener?: (event: { payload: unknown }) => void }).nativeViewListener;
  listener?.({ payload: { kind: "newTab", tabId, url: "https://popup-temp.example/" } });
  const popup = useBrowserStore.getState().tabs.find((tab) => {
    const entry = currentEntry(tab);
    return entry.kind === "web" && entry.url === "https://popup-temp.example/";
  });
  assert.equal(popup?.chat, "single:temporary");
  const entry = popup && currentEntry(popup);
  assert.equal(entry?.kind === "web" ? entry.temporary : undefined, true);
});

test("an address a local page can't go to itself is offered, not opened", async () => {
  const store = useBrowserStore.getState();
  store.closePanel();
  store.showChat("single:local");
  const tabId = store.openTabIn("single:local", "http://localhost:7860/") ?? "";
  const tabs = useBrowserStore.getState().tabs.length;
  const seen = ((globalThis as { nativeViewSeen?: { message: string }[] }).nativeViewSeen ??= []);
  const before = seen.length;
  const listener = (globalThis as { nativeViewListener?: (event: { payload: unknown }) => void }).nativeViewListener;
  listener?.({ payload: { kind: "refused", tabId, url: "https://docs.example/" } });
  assert.equal(useBrowserStore.getState().tabs.length, tabs);
  assert.deepEqual(seen.slice(before).map(({ message }) => message), ["browser.native.externalPrompt"]);
});

test("a page whose protections fail shows an error, and Try again opens a new view instead of reusing it", async () => {
  const store = useBrowserStore.getState();
  store.openUrl("https://unprotected.example/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    const tabId = useBrowserStore.getState().activeTabId ?? "";
    assert.ok(calls.some(({ command, args }) => command === "browser_view_show" && args?.tabId === tabId));
    const before = calls.length;
    const listener = (globalThis as { nativeViewListener?: (event: { payload: unknown }) => void }).nativeViewListener;
    // the old view had moved on; its replacement for the typed address is the one that fails
    listener?.({ payload: { kind: "url", tabId, url: "https://unprotected.example/moved" } });
    useBrowserStore.getState().navigate(tabId, { url: "http://localhost:7860/" }, { replace: false });
    await frame();
    listener?.({ payload: { kind: "failed", tabId, error: "the page's protections couldn't be set up, so it wasn't opened" } });
    const failed = useBrowserStore.getState().tabs.find((tab) => tab.id === tabId);
    const shown = failed && currentEntry(failed);
    assert.equal(shown?.kind === "web" && shown.url, "http://localhost:7860/");
    assert.equal(failed?.nativeError, "the page's protections couldn't be set up, so it wasn't opened");
    assert.equal(failed?.loading, false);
    assert.ok(calls.slice(before).some(({ command, args }) => command === "browser_view_close" && args?.tabId === tabId));
    await frame();

    const retryFrom = calls.length;
    useBrowserStore.getState().updateTab(tabId, { nativeError: null });
    useBrowserStore.getState().reload(tabId);
    await frame();
    await frame();
    const retried = calls.slice(retryFrom).filter(({ args }) => args?.tabId === tabId).map(({ command }) => command);
    assert.ok(retried.includes("browser_view_show"), retried.join(","));
    assert.ok(!retried.includes("browser_view_navigate") && !retried.includes("browser_view_action"), retried.join(","));
  } finally {
    stop();
  }
});

const emit = (payload: Record<string, unknown>) =>
  (globalThis as { nativeViewListener?: (event: { payload: unknown }) => void }).nativeViewListener?.({ payload });
const tabOf = (tabId: string) => useBrowserStore.getState().tabs.find((tab) => tab.id === tabId);
const sent = (from: number, command: string) => calls.slice(from).filter((call) => call.command === command);

async function withTypedPage(url: string, run: (tabId: string) => Promise<void>): Promise<void> {
  const store = useBrowserStore.getState();
  store.openUrl(new URL("/first", url).href);
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  store.navigate(tabId, { url }, { replace: true });
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    assert.equal(tabOf(tabId)?.loading, true);
    await run(tabId);
  } finally {
    stop();
  }
}

test("a page that can't be reached shows an error, and Try again and Reload load the failed address", () =>
  withTypedPage("https://offline.example/start", async (tabId) => {
    const url = "https://offline.example/moved";
    const tryAgain = () => useBrowserStore.getState().updateTab(tabId, { nativeError: null });
    for (const again of [tryAgain, () => nativeAction(tabId, "reload")]) {
      const from = calls.length;
      emit({ kind: "failed", tabId, url, error: "offline" });
      await frame();
      await frame();
      const { nativeError, loading, displayUrl } = tabOf(tabId) ?? {};
      assert.deepEqual({ nativeError, loading, displayUrl }, { nativeError: "offline", loading: false, displayUrl: url });
      assert.deepEqual([...sent(from, "browser_view_close"), ...sent(from, "browser_view_navigate")], []);
      again();
      await frame();
      await frame();
      assert.deepEqual(sent(from, "browser_view_navigate").map(({ args }) => args), [{ tabId, url }]);
      assert.equal(tabOf(tabId)?.loading, true);
    }
  }));

test("Back from a dead link returns to the page it was on, still open", () =>
  withTypedPage("https://links.example/", async (tabId) => {
    emit({ kind: "load", tabId, url: "https://links.example/", loading: false });
    const from = calls.length;
    emit({ kind: "failed", tabId, url: "https://dead.example/", error: "not found" });
    assert.equal(tabOf(tabId)?.displayUrl, "https://dead.example/");
    assert.equal(returnToNativePage(tabId), true);
    await frame();
    await frame();
    assert.equal(tabOf(tabId)?.nativeError, null);
    assert.equal(tabOf(tabId)?.displayUrl, "https://links.example/");
    nativeAction(tabId, "reload");
    assert.deepEqual([...sent(from, "browser_view_close"), ...sent(from, "browser_view_navigate")], []);
    assert.equal(sent(from, "browser_view_action").length, 1);
  }));

for (const [reached, dead, history] of [
  ["/on", "/dead", ["/on", "/dead"]],
  ["/typed", "/dead", ["/typed", "/dead"]],
  ["/on", "/typed", ["/on", "/typed"]],
  ["/typed", "/typed", ["/typed"]],
  ["/on", "/on", ["/typed", "/on"]],
] as const) {
  test(`${dead} failing on ${reached} keeps its error and the page before it once the panel closes`, async () => {
    const site = "https://typed.example";
    let id = "";
    setNativeWebHistory(true);
    await withTypedPage(`${site}/typed`, async (tabId) => {
      id = tabId;
      emit({ kind: "load", tabId, url: site + reached, loading: false });
      emit({ kind: "failed", tabId, url: site + dead, error: "not found" });
    });
    const tab = tabOf(id);
    const paths = tab?.history.map((entry) => (entry.kind === "web" ? new URL(entry.url).pathname : ""));
    assert.deepEqual(paths?.slice(-history.length), history);
    assert.equal(paths?.lastIndexOf(dead), tab?.index);
    assert.equal(paths?.filter((path) => path === dead).length, 1);
    assert.equal(tab?.nativeError, "not found");
    setNativeWebHistory(false);
  });
}

test("a load that became a download only stops the spinner", () =>
  withTypedPage("https://files.example/app.zip", async (tabId) => {
    emit({ kind: "stopped", tabId });
    assert.equal(tabOf(tabId)?.loading, false);
    assert.equal(tabOf(tabId)?.nativeError, null);
  }));

test("a page off screen that can't be reached loads again only when asked", async () => {
  const url = "https://agent-offline.example/";
  useBrowserStore.getState().openTabIn("agent-offline", url, { background: true });
  const tabId = useBrowserStore.getState().tabs.find((tab) => tab.chat === "agent-offline")?.id ?? "";
  const from = calls.length;
  keepInBackground(tabId);
  try {
    emit({ kind: "failed", tabId, url, error: "offline" });
    await settle();
    assert.equal(tabOf(tabId)?.nativeError, "offline");
    assert.deepEqual(sent(from, "browser_view_navigate"), []);
    nativeAction(tabId, "reload");
    await settle();
    assert.deepEqual(sent(from, "browser_view_navigate").map(({ args }) => args), [{ tabId, url }]);
  } finally {
    releaseBackground(tabId);
  }
});

test("a dragged floating window shows its layered page as a snapshot, and the live page again on the drop", async () => {
  const doc = (globalThis as unknown as { document: { querySelector: (selector: string) => unknown } }).document;
  const globals = globalThis as unknown as Record<string, unknown>;
  const { querySelector } = doc;
  const { Image, nativeViewCall } = globals;
  globals.Image = class {
    src = "";
    style = {};
    parentElement: unknown = null;
    decode = () => Promise.resolve();
    remove = () => shown.splice(shown.indexOf(this as unknown as (typeof shown)[number]), 1);
  };
  globals.nativeViewCall = (command: string, args?: Record<string, unknown>) => {
    calls.push({ command, args });
    if (command === "browser_capture") return Promise.resolve(new Uint8Array([137, 80, 78, 71]).buffer);
    return Promise.resolve(command === "browser_view_layered" ? true : undefined);
  };
  const unpinned = placeholder.closest;
  Object.assign(placeholder, { closest: (selector: string) => (selector === "[data-browser-floating]" ? {} : null) });
  const shown: { style: Record<string, string>; parentElement: unknown; remove: () => void }[] = [];
  Object.assign(placeholder, {
    appendChild: (child: (typeof shown)[number]) => {
      child.parentElement = placeholder;
      shown.push(child);
    },
  });
  let moving = false;
  doc.querySelector = (selector: string) =>
    selector.startsWith("[data-floating-gesture") ? (moving ? {} : null) : querySelector(selector);
  // an earlier test left only the section opaque
  const cut = () => section.attributes.has("data-native-hole") && section.vars.get("--native-hole-w") !== "0px";
  useBrowserStore.getState().openUrl("https://drag.example/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    const tabId = useBrowserStore.getState().activeTabId;
    assert.ok(cut(), "cut open while still");

    const from = calls.length;
    moving = true;
    await frame();
    await frame();
    const during = calls.slice(from);
    assert.ok(during.some(({ command, args }) => command === "browser_capture" && args?.tabId === tabId));
    assert.ok(during.some(({ command, args }) => command === "browser_view_show" && args?.parked === true));
    assert.ok(!cut(), "the picture shows, uncut, while the window moves");
    assert.ok(section.attributes.has("data-native-hole"), "cuts stay marked, so the app is not restyled");
    await settle();
    assert.equal(shown.length, 1, "the picture is laid over the page");
    const parked = calls.length;
    await frame();
    assert.equal(calls.length, parked, "nothing is sent per frame of the drag");

    moving = false;
    await frame();
    await frame();
    const dropped = calls.slice(parked);
    assert.ok(dropped.some(({ command, args }) => command === "browser_view_show" && args?.tabId === tabId && !args?.parked));
    assert.ok(cut(), "cut open again on the drop");
    assert.equal(shown.length, 1, "the picture stays a moment, while the page draws");
    const held = calls.length;
    await new Promise((resolve) => setTimeout(resolve, 450));
    assert.equal(shown.length, 0, "and is taken away");
    assert.ok(
      calls.slice(held).some(({ command, args }) => command === "browser_capture" && args?.tabId === tabId),
      "a fresh picture is taken for the next drag, with the pointer still on the bar",
    );
    await settle();
    moving = true;
    await frame();
    assert.equal(shown.length, 1, "so the next drag shows it from its first frame");
    moving = false;
    await frame();
    await frame();
  } finally {
    stop();
    Object.assign(placeholder, { closest: unpinned });
    doc.querySelector = querySelector;
    globals.Image = Image;
    globals.nativeViewCall = nativeViewCall;
  }
});

test("a node around a layered page that starts painting later, with no class change, is cut too", async () => {
  useBrowserStore.getState().openUrl("https://late.example/");
  const stop = startNativeViews();
  const before = wrapper.background;
  try {
    await frame();
    await frame();
    assert.ok(!wrapper.attributes.has("data-native-hole"), "transparent when marked");
    // e.g. switching to the floating window: the panel's background lands a frame later
    wrapper.background = "rgb(254, 254, 253)";
    await frame();
    assert.ok(wrapper.attributes.has("data-native-hole"), "cut once it paints");
  } finally {
    stop();
    wrapper.background = before;
  }
});

test("the app under the dialog a layered page opens in is cut too, though no ancestor of it", async () => {
  const backdrop = Object.assign(node("backdrop", "rgba(255, 255, 255, 0.8)", section), {
    getBoundingClientRect: () => rect(0, 0, 1000, 800),
  });
  const dialog = Object.assign(node("dialog", "rgb(255, 255, 255)", backdrop), {
    getAttribute: (name: string) => (name === "aria-modal" ? "true" : null),
  });
  const landing = Object.assign(node("landing", "rgba(0, 0, 0, 0)", section), {
    getBoundingClientRect: () => rect(300, 0, 700, 800),
  });
  const sidebar = Object.assign(node("sidebar", "rgb(250, 250, 250)", html), {
    getBoundingClientRect: () => rect(0, 0, 300, 800),
  });
  const toasts = node("toasts", "rgba(0, 0, 0, 0)", html);
  Object.assign(backdrop, { previousElementSibling: landing });
  Object.assign(section, { previousElementSibling: sidebar, nextElementSibling: toasts });
  const parent = wrapper.parentElement;
  Object.assign(wrapper, { parentElement: dialog });
  useBrowserStore.getState().openUrl("https://project.example/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    assert.ok(dialog.attributes.has("data-native-hole"));
    assert.deepEqual(
      [landing, sidebar].map((element) => element.attributes.has("data-native-hole-mask")),
      [true, true],
      "the project page and the sidebar behind the dialog skip the page's rect",
    );
    assert.equal(landing.vars.get("--native-hole-x"), "200px");
    assert.equal(sidebar.vars.get("--native-hole-x"), "500px");
    assert.equal(toasts.attributes.has("data-native-hole-mask"), false, "what draws over it is left alone");
  } finally {
    stop();
    Object.assign(wrapper, { parentElement: parent });
    Object.assign(section, { previousElementSibling: undefined, nextElementSibling: undefined });
  }
  assert.equal(landing.attributes.has("data-native-hole-mask"), false, "closing the panel fills the hole");
});

test("the notification rail above the dialog a layered page opens in is not cut", async () => {
  const backdrop = Object.assign(node("backdrop", "rgba(255, 255, 255, 0.8)", section), { position: "fixed", zIndex: "50" });
  const dialog = Object.assign(node("dialog", "rgb(255, 255, 255)", backdrop), {
    getAttribute: (name: string) => (name === "aria-modal" ? "true" : null),
  });
  const rail = Object.assign(node("rail", "rgba(0, 0, 0, 0)", html), { position: "fixed", zIndex: "9000" });
  const sidebar = Object.assign(node("sidebar", "rgb(250, 250, 250)", html), { previousElementSibling: rail });
  Object.assign(section, { previousElementSibling: sidebar });
  const parent = wrapper.parentElement;
  Object.assign(wrapper, { parentElement: dialog });
  useBrowserStore.getState().openUrl("https://project.example/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    assert.ok(sidebar.attributes.has("data-native-hole-mask"));
    assert.equal(rail.attributes.has("data-native-hole-mask"), false, "its cards stay visible over the page");
  } finally {
    stop();
    Object.assign(wrapper, { parentElement: parent });
    Object.assign(section, { previousElementSibling: undefined });
  }
});

test("the resource monitor raised over the dialog a layered page opens in is not cut", async () => {
  const backdrop = Object.assign(node("backdrop", "rgba(255, 255, 255, 0.8)", section), { position: "fixed", zIndex: "50" });
  const dialog = Object.assign(node("dialog", "rgb(255, 255, 255)", backdrop), {
    getAttribute: (name: string) => (name === "aria-modal" ? "true" : null),
  });
  const monitor = Object.assign(node("monitor", "rgba(0, 0, 0, 0)", html), { position: "fixed", zIndex: "9100" });
  const sidebar = Object.assign(node("sidebar", "rgb(250, 250, 250)", html), {
    position: "fixed",
    zIndex: "10",
    previousElementSibling: monitor,
  });
  Object.assign(section, { previousElementSibling: sidebar });
  const parent = wrapper.parentElement;
  Object.assign(wrapper, { parentElement: dialog });
  useBrowserStore.getState().openUrl("https://project.example/");
  const stop = startNativeViews();
  try {
    await frame();
    await frame();
    assert.ok(sidebar.attributes.has("data-native-hole-mask"), "a fixed layer below the dialog is still cut");
    assert.equal(monitor.attributes.has("data-native-hole-mask"), false, "its controls stay visible over the page");
  } finally {
    stop();
    Object.assign(wrapper, { parentElement: parent });
    Object.assign(section, { previousElementSibling: undefined });
  }
});

test("a router's page is a visit of its own, and its early title doesn't rename the page before it", async () => {
  useBrowserStore.getState().openUrl("https://app.example/a");
  const stop = startNativeViews();
  await frame();
  await frame();
  const tabId = useBrowserStore.getState().activeTabId;
  const seen = globalThis as { nativeViewListener?: (event: object) => void; nativeViewTitles?: Map<string, string> };
  const send = (kind: string, payload: object) => seen.nativeViewListener?.({ payload: { kind, tabId, ...payload } });
  send("load", { url: "https://app.example/a", loading: true });
  send("title", { title: "A" });
  send("load", { url: "https://app.example/a", loading: false });
  send("title", { title: "B" });
  send("url", { url: "https://app.example/b" });
  await new Promise((resolve) => setTimeout(resolve, 1100));
  stop();
  assert.deepEqual(["a", "b"].map((page) => seen.nativeViewTitles?.get(`https://app.example/${page}`)), ["A", "B"]);
});

test("a muted tab is muted before its page opens, whatever the app remembers", async () => {
  useBrowserStore.getState().openUrl("https://loud.example/", { newTab: true });
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  useBrowserStore.getState().setMuted(tabId, true);
  const from = calls.length;
  const stop = startNativeViews();
  await frame();
  await frame();
  stop();
  const order = calls.slice(from).filter(({ args }) => args?.tabId === tabId).map(({ command }) => command);
  assert.deepEqual(order.slice(0, 2), ["browser_view_mute", "browser_view_show"]);
});

test("a reopened local page waits for its address to be allowed", async () => {
  let allow!: () => void;
  const waiting = globalThis as { nativeViewReady?: Promise<void> };
  waiting.nativeViewReady = new Promise((resolve) => { allow = resolve; });
  useBrowserStore.getState().openUrl("http://localhost:7860/", { newTab: true });
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  const shows = () => calls.filter(({ command, args }) => command === "browser_view_show" && args?.tabId === tabId).length;
  const stop = startNativeViews();
  await frame();
  await frame();
  assert.equal(shows(), 0);
  allow();
  await frame();
  await frame();
  stop();
  waiting.nativeViewReady = undefined;
  assert.ok(shows() > 0);
});
