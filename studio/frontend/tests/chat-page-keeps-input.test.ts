// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { register } from "node:module";
import test from "node:test";
import vm from "node:vm";

import * as canvasConsole from "../src/features/chat/artifacts/canvas-console.ts";
import { hashArtifactCode } from "../src/features/chat/artifacts/types.ts";
import { open as view, react } from "./helpers/component-view.ts";
import { readSrc } from "./helpers/kit.ts";
import { type StubElement, loadWithStubs, stubJsxRuntime } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
register("./helpers/file-kind-resolver.mjs", import.meta.url);
const browserStore = await import("../src/features/browser/store.ts");
const fileKind = await import("../src/features/browser/file-kind.ts");
const { REACT_PREVIEW_KEY_PREFIX, REACT_PREVIEW_TYPE } = await import("../src/features/browser/react-preview-type.ts");
const { useBrowserStore } = browserStore;

const store = () => useBrowserStore.getState();
const tabNamed = (name: string) => store().tabs.find((tab) => tab.title === name);

function openPage(name: string, key = `html:${name}`): string {
  store().openFile({ blob: new Blob([name], { type: "text/html" }), name, contentType: "text/html", key });
  return store().activeTabId!;
}

const panel = readSrc("features/browser/browser-panel.tsx");
const chatPage = readSrc("features/chat/chat-page.tsx");
const from = chatPage.indexOf("const previous = browserChatRef.current;");
const switchChat = new Function(
  "browserChatRef", "shownChatKey", "useBrowserStore", "unsavedChatKey", "activeThreadId", "chatKeyOfThread", "view", "projectBrowserBaseline",
  chatPage.slice(from, chatPage.indexOf("}, [shownChatKey]);", from)),
);
const show = (previous: string, next: string) =>
  switchChat({ current: previous }, next, useBrowserStore, null, next.slice("single:".length), (id: string) => `single:${id}`, { mode: "single" }, null);

test.beforeEach(() => {
  Object.assign(globalThis, { __storedThreads: new Set(["a", "b"]) });
  for (const tab of store().tabs) store().closeTab(tab.id, true);
  store().showChat("single:a");
});

const row = () => browserStore.chatTabs(store()).map((tab) => tab.title);
const waits = (name: string) => tabNamed(name)?.keptFor;
const use = (id: string) => store().updateTab(id, { typedAt: 1 });

test("a page somebody used closes with its chat, and its card opens it as it was left", () => {
  const used = openPage("list.html");
  use(used);
  show("single:a", "single:b");
  assert.deepEqual([store().open, row(), waits("list.html")], [false, [], "single:a"]);
  show("single:b", "single:a");
  assert.deepEqual([store().open, row()], [false, []], "the panel stays closed, as before");
  openPage("other.html");
  openPage("list.html");
  assert.deepEqual([store().open, store().activeTabId, row()], [true, used, ["other.html", "list.html"]], "the same tab, so the same page");
  assert.equal(tabNamed("list.html")?.typedAt, 1);
});

test("the panel goes on without the page as if it were gone", () => {
  store().openUrl("https://example.com/", { newTab: true });
  use(openPage("list.html"));
  show("single:a", "single:b");
  show("single:b", "single:a");
  assert.deepEqual([store().open, row().length], [true, 1], "the website beside it is in front");
  store().closeTab(store().activeTabId!);
  show("single:a", "single:b");
  store().openUrl("https://example.org/", { newTab: true });
  show("single:b", "single:a");
  assert.deepEqual([store().open, store().tabs.find((tab) => tab.id === store().activeTabId)?.history[0].kind], [true, "newtab"]);
  store().closePanel();
  store().openPanel();
  assert.equal(row().length, 1);
});

test("only a page that can be opened again as it is waits", () => {
  openPage("looked-at.html");
  use(openPage("copied.html"));
  store().duplicateTab(store().activeTabId!);
  use(store().activeTabId!);
  const wentOn = openPage("went-on.html");
  store().navigate(wentOn, { url: "https://example.com/" });
  store().goBack(wentOn);
  use(wentOn);
  show("single:a", "single:b");
  assert.deepEqual(store().tabs.map((tab) => [tab.title, tab.keptFor]), [["copied.html", "single:a"]]);
});

test("a waiting page goes with its chat, and stays with it under a new name", async () => {
  use(openPage("list.html"));
  show("single:a", "single:b");
  store().adoptChat("single:a", "single:saved");
  assert.equal(waits("list.html"), "single:saved");
  store().forgetChat("single:saved");
  assert.equal(tabNamed("list.html"), undefined);
  store().showChat("project:p:nonce");
  use(openPage("draft.html"));
  show("project:p:nonce", "single:b");
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(tabNamed("draft.html"), undefined, "a chat that was never saved");
});

test("a waiting page that stops running takes its tab and its file along", () => {
  const start = panel.indexOf("for (const tab of pendingDrafts) useBrowserStore");
  const discard = new Function("pendingDrafts", "useBrowserStore", panel.slice(start, panel.indexOf("\n", start)));
  const unmounted = (id: string) => store().updateTab(id, { typedAt: undefined });
  const kept = openPage("kept.html");
  use(kept);
  const stops: [string, (id: string) => void][] = [
    ["discarded.html", (id) => discard(store().tabs.filter((tab) => tab.id === id), useBrowserStore)],
    ["unmounted.html", unmounted],
  ];
  for (const [name, stop] of stops) {
    const used = openPage(name);
    use(used);
    const { fileId } = browserStore.currentEntry(tabNamed(name)!) as { fileId: string };
    show("single:a", "single:b");
    assert.ok(browserStore.browserFile(fileId));
    stop(used);
    assert.deepEqual([tabNamed(name), browserStore.browserFile(fileId), waits("kept.html")], [undefined, undefined, "single:a"], name);
    unmounted(used);
    show("single:b", "single:a");
    openPage(name);
    assert.notEqual(store().activeTabId, used, "its card opens it anew");
    openPage("kept.html");
    assert.equal(store().activeTabId, kept);
  }
});

test("Cancel in the question before unloading brings the page back into its chat", () => {
  const used = openPage("list.html");
  use(used);
  show("single:a", "single:b");
  const start = panel.indexOf("  const cancelEviction = () => {");
  const cancel = ts.transpile(`${panel.slice(start, panel.indexOf("\n  };\n", start) + 6)} cancelEviction();`, { target: ts.ScriptTarget.ES2022 });
  const opened: unknown[] = [];
  new Function("keepable", "selection", "pendingDrafts", "setMounted", "useBrowserStore", "threadOfChatKey", "navigate", cancel)(
    store().tabs, { previous: used }, [], () => {}, useBrowserStore, (chat: string) => chat.slice("single:".length), async (to: unknown) => void opened.push(to),
  );
  assert.deepEqual(opened, [{ to: "/chat", search: { thread: "a" } }]);
  show("single:b", "single:a");
  assert.deepEqual([store().open, store().activeTabId, row()], [true, used, ["list.html"]]);
});

test("marks on a waiting page stay with its chat", async () => {
  const { followTabs, useAnnotateMarks } = await import("../src/features/browser/annotate-marks.ts");
  const used = openPage("list.html");
  use(used);
  const marked = { tabId: used, chat: "single:a", document: "file:html:list.html", marks: [] };
  useAnnotateMarks.setState({ documents: { key: marked } } as never);
  const before = store().tabs;
  show("single:a", "single:b");
  followTabs(store().tabs, before);
  assert.equal(useAnnotateMarks.getState().documents.key!.chat, "single:a");
  store().adoptChat("single:a", "single:saved");
  assert.equal(useAnnotateMarks.getState().documents.key!.chat, "single:saved");
  store().forgetChat("single:saved");
  assert.equal(useAnnotateMarks.getState().documents.key, undefined);
});

test("the panel draws its pages in a fixed order, as a frame that is moved starts anew", () => {
  const [, order] = panel.match(/\{(\[\.\.\.keepable\]\.sort\(.*?\))\.map\(\(tab\) =>/)!;
  const drawn = (ids: string[]) => new Function("keepable", `return ${order};`)(ids.map((id) => ({ id }))) as { id: string }[];
  assert.deepEqual(drawn(["b", "c", "a"]), drawn(["c", "a", "b"]));
});

function frame(code: string, onUsedChange: (used: boolean) => void) {
  const effects: Array<() => unknown> = [];
  let handler: (event: unknown) => void = () => {};
  const contentWindow = { postMessage() {} };
  let first = true;
  const { ArtifactHtmlFrame } = loadWithStubs<typeof import("../src/features/chat/artifacts/html-frame.tsx")>(
    new URL("../src/features/chat/artifacts/html-frame.tsx", import.meta.url),
    {
      ...Object.fromEntries(
        `@/components/ui/alert @/components/ui/button @/components/ui/tooltip @/features/browser/agent/tools
        @/features/settings/stores/settings-dialog-store @hugeicons/core-free-icons @hugeicons/react`.split(/\s+/).map((name) => [name, {}]),
      ),
      react: {
        useCallback: (fn: unknown) => fn,
        useMemo: (make: () => unknown) => make(),
        useState: (value: unknown) => [typeof value === "function" ? value() : value, () => {}],
        useRef: (current: unknown) => {
          const ref = { current: first ? { contentWindow } : current };
          first = false;
          return ref;
        },
        useEffect: (effect: () => unknown) => void effects.push(effect),
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "@/i18n": { useT: () => String, useLocale: () => "en" },
      "@/lib/api-base": { apiUrl: String },
      "@/lib/utils": { cn: String },
      "../stores/chat-runtime-store": { useChatRuntimeStore: () => false },
      "./canvas-console": canvasConsole,
      "./types": { hashArtifactCode },
    },
  );
  Object.assign(globalThis, {
    window: { addEventListener: (_: string, listener: typeof handler) => (handler = listener), removeEventListener() {} },
  });
  const tree = ArtifactHtmlFrame({ code, onUsedChange });
  const found = (node: unknown, type: string): StubElement => {
    const { props } = node as StubElement;
    if ((node as StubElement).type === type) return node as StubElement;
    for (const child of [props.children].flat()) if (child && typeof child === "object") return found(child, type);
    throw new Error(type);
  };
  const undo = effects.map((effect) => effect());
  return {
    report: (v: string) => handler({ source: contentWindow, origin: "null", data: { type: "unsloth:artifact-used", v } }),
    load: () => (found(tree, "iframe").props.onLoad as () => void)(),
    leave: () => undo.forEach((run) => typeof run === "function" && run()),
  };
}

test("only the page on screen is marked as used, and a new version starts unused", (t) => {
  t.after(() => delete (globalThis as { window?: unknown }).window);
  const used: boolean[] = [];
  const page = frame("<p>one</p>", (value) => used.push(value));
  page.report(hashArtifactCode("<p>an older version</p>"));
  assert.deepEqual(used, []);
  page.report(hashArtifactCode("<p>one</p>"));
  assert.deepEqual(used, [true]);
  page.leave();
  assert.deepEqual(used, [true, false]);
});

test("a link followed in the page takes what was entered away", (t) => {
  t.after(() => delete (globalThis as { window?: unknown }).window);
  const used: boolean[] = [];
  const page = frame("<p>one</p>", (value) => used.push(value));
  page.report(hashArtifactCode("<p>one</p>"));
  page.load();
  page.load();
  assert.equal(used.at(-1), true, "the shell and the page in it");
  page.load();
  assert.equal(used.at(-1), false, "a link inside it was followed");
});

const element = (html: string) => new Blob([html], { type: "text/html" });

for (const [kind, open] of [
  ["HTML", () => store().openFile({ blob: element("<p>page</p>"), name: "page.html", contentType: "text/html", key: "html:1" })],
  ["React", () => store().openFile({ blob: new Blob(["export default () => null"]), name: "app.tsx", contentType: REACT_PREVIEW_TYPE, key: `${REACT_PREVIEW_KEY_PREFIX}1` })],
] as [string, () => void][]) {
  test(`what the ${kind} page reports reaches its tab`, async () => {
    const jsx = stubJsxRuntime();
    const { ReactPreview } = loadWithStubs<{ ReactPreview: unknown }>(
      new URL("../src/features/chat/artifacts/react-preview/react-preview.tsx", import.meta.url),
      {
        react,
        "react/jsx-runtime": jsx,
        "@/components/ui/spinner": { Spinner: "Spinner" },
        "@/i18n": { useT: () => String },
        "../html-frame": { ArtifactHtmlFrame: "Frame" },
        "./compile-api": { compileReactPreview: async () => ({ status: "ok", code: "", deps: [] }) },
        "./node-availability": { needsNode: () => false, noteNodeAvailability() {} },
        "./preview-document": { unknownImportDiagnostics: () => [], buildPreviewDocument: async () => "<p>app</p>" },
      },
    );
    const { FileView } = loadWithStubs<{ FileView: unknown }>(new URL("../src/features/browser/file-view.tsx", import.meta.url), {
      ...Object.fromEntries(
        `@/features/auth @/components/code-source-view @/components/diff-view @/components/markdown/markdown-preview
        @/components/ui/spinner @/lib/markdown-plugins ./image-view ./video-file ./stage-edits`.split(/\s+/).map((name) => [name, {}]),
      ),
      react,
      "react/jsx-runtime": jsx,
      "@/components/assistant-ui/link-context-menu": { noteLaterVersion() {} },
      "@/components/assistant-ui/sandbox-html-images": { sandboxHtmlOrigins: new Map() },
      "@/components/file-viewer": { MAX_DOCUMENT_PREVIEW_BYTES: 1, decodeFileText: (bytes: Uint8Array) => new TextDecoder().decode(bytes), documentKind: () => null },
      "@/features/chat": { ArtifactHtmlFrame: "Frame", ReactPreview, attachmentTextLanguage: () => null, truncateAttachmentPreviewText: (text: string) => ({ text }) },
      "@/features/chat/attachment-content": { decodeHtmlAttachmentBytes: (bytes: Uint8Array) => new TextDecoder().decode(bytes) },
      "@/i18n": { useT: () => String },
      "@/lib/utils": { cn: String },
      "./file-kind": fileKind,
      "./file-places": { filePlace: () => undefined, keepFilePlace() {} },
      "./page-frame": { registerArtifactFrame: () => () => {} },
      "./store": { ...browserStore, useBrowserStore: Object.assign((select: (state: object) => unknown) => select(store()), { getState: store }) },
      "./use-text-place": { useTextPlace: () => () => {} },
    });
    open();
    const id = store().activeTabId!;
    const entry = browserStore.currentEntry(store().tabs.find((tab) => tab.id === id)!) as { fileId: string; name: string; contentType: string };
    const shown = view(FileView as never, () => ({ ...entry, blob: browserStore.browserFile(entry.fileId), chatPage: true, tabId: id }));
    await shown.settle();
    const typedAt = () => store().tabs.find((tab) => tab.id === id)?.typedAt;
    assert.equal(typedAt(), undefined);
    shown.find("Frame")[0]!.props.onUsedChange(true);
    assert.notEqual(typedAt(), undefined);
    const before = store().tabs;
    let updates = 0;
    const stop = useBrowserStore.subscribe(() => void (updates += 1));
    for (let i = 0; i < 500; i += 1) shown.find("Frame")[0]!.props.onUsedChange(true);
    stop();
    assert.ok(updates <= 2 && before.length === store().tabs.length, "a page that reports itself all the time");
    shown.find("Frame")[0]!.props.onUsedChange(false);
    assert.equal(typedAt(), undefined);
  });
}

function shell(now: () => number, network = false) {
  const backend = readFileSync(new URL("../../backend/routes/inference.py", import.meta.url), "utf8");
  const html = backend.match(/_ARTIFACT_PREVIEW_FRAME_HTML = """([\s\S]*?)"""/)![1]!.replace(/\\(["\\])/g, "$1");
  const listeners = new Map<string, Array<(event: unknown) => void>>();
  const reports: Array<{ type: string; v: string }> = [];
  const parent = { postMessage: (report: (typeof reports)[number]) => reports.push(report) };
  const timers = new Map<number, { at: number; every?: number; run: () => void }>();
  let ids = 0;
  const frames = new Map<number, (at: number) => void>();
  let frameIds = 0;
  const timer = (repeat: boolean) => (run: string | ((...args: unknown[]) => void), delay = 0, ...args: unknown[]) => {
    timers.set(++ids, { at: now() + delay, ...(repeat ? { every: delay } : {}),
      run: () => typeof run === "string" ? vm.runInContext(run, context) : run(...args) });
    return ids;
  };
  class HTMLMediaElement extends EventTarget {
    paused = true;
    src = "song";
    isConnected = false;
    auto = false;
    get autoplay() { return this.auto; }
    set autoplay(on: boolean) { this.auto = on; }
    async play() { this.paused = false; }
    pause() { this.paused = true; }
    load() { this.paused = true; }
    loaded() {
      this.paused = false;
      this.dispatchEvent(new Event("play"));
    }
  }
  class AudioContext extends EventTarget {
    state = "running";
    async suspend() { if (this.state === "running") this.state = "suspended"; }
    async resume() {
      await null;
      this.state = "running";
      this.dispatchEvent(new Event("statechange"));
    }
    async close() {
      this.state = "closed";
      this.dispatchEvent(new Event("statechange"));
    }
  }
  class AudioNode {
    context: AudioContext;
    constructor(context: AudioContext) { this.context = context; }
    connect(to: unknown) { return to; }
  }
  class SpeechSynthesis {
    speaking = false;
    paused = false;
    said: string[] = [];
    pause() { this.paused = true; }
    resume() { this.paused = false; }
    speak({ text }: { text: string }) { this.said.push(text); }
    cancel() {}
  }
  const inPage = new HTMLMediaElement();
  const context = vm.createContext({
    parent,
    URLSearchParams,
    location: { search: network ? "?v=load-1&allow_network=1" : "?v=load-1" },
    performance: { now },
    console: { error() {}, warn() {}, info() {}, log() {}, debug() {} },
    HTMLFormElement: class {},
    SpeechSynthesis,
    speechSynthesis: new SpeechSynthesis(),
    HTMLMediaElement,
    AudioContext,
    AudioNode,
    setTimeout: timer(false),
    setInterval: timer(true),
    requestAnimationFrame: (run: (at: number) => void) => {
      frames.set(++frameIds, run);
      return frameIds;
    },
    cancelAnimationFrame: (id: number) => void frames.delete(id),
    requestIdleCallback: (run: () => void) => timer(false)(run, 120),
    cancelIdleCallback: (id: number) => void timers.delete(id),
    clearTimeout: (id: number) => void timers.delete(id),
    clearInterval: (id: number) => void timers.delete(id),
    addEventListener: (type: string, listener: (event: unknown) => void) =>
      listeners.set(type, [...(listeners.get(type) ?? []), listener]),
    document: { open: () => listeners.clear(), write() {}, close() {}, addEventListener() {}, querySelectorAll: () => [inPage] },
  });
  context.window = context;
  vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)![1]!.replace("/* ANNOTATE_JS */", ""), context);
  const fire = (type: string, event: object) => [...(listeners.get(type) ?? [])].forEach((listener) => listener(event));
  fire("message", { source: parent, data: { type: "unsloth:artifact-html", html: "<p>page</p>" } });
  return {
    context,
    inPage,
    reports,
    fire,
    pause: (on: boolean) => fire("message", { source: parent, data: { type: "unsloth:browser-command", command: "pause", on } }),
    draw: () => {
      const due = [...frames.values()];
      frames.clear();
      for (const run of due) run(now());
    },
    tick: () => {
      for (const [id, due] of [...timers]) {
        if (due.at > now() || !timers.has(id)) continue;
        if (due.every === undefined) timers.delete(id);
        else due.at += due.every;
        due.run();
      }
    },
  };
}

test("the preview reports typing, clicks and keys of the reader, not of the page's own scripts", () => {
  const { fire, reports } = shell(() => 0);
  const used = () => reports.filter((report) => report.type === "unsloth:artifact-used").map((report) => report.v);

  fire("input", { isTrusted: false });
  fire("pointerdown", { isTrusted: true });
  assert.deepEqual(used(), [], "a finger that starts to scroll is not a use");
  for (const type of ["pointerup", "keydown", "input", "drop"]) fire(type, { isTrusted: true });
  assert.deepEqual(used(), Array(4).fill("load-1"));
});

test("a page waits while its chat is not on screen, and goes on where it was", () => {
  let now = 0;
  const page = shell(() => now);
  const log: string[] = [];
  Object.assign(page.context, { say: (text: string) => log.push(text) });
  vm.runInContext(
    `setInterval((word) => say(word), 100, "beat");
     setTimeout((word) => { say(word); clearTimeout(second); }, 150, "first");
     const second = setTimeout(() => say("second"), 160);
     const third = setTimeout(() => say("third"), 170);
     setTimeout(() => say("fourth"), 180);
     requestIdleCallback(() => say("idle"));
     const other = requestIdleCallback(() => say("other"));
     function dropThird() { clearTimeout(third); cancelIdleCallback(other); }`,
    page.context,
  );
  const pass = (ms: number) => {
    for (const end = now + ms; now < end; ) {
      now += 10;
      page.tick();
    }
  };
  pass(100);
  assert.deepEqual(log, ["beat"]);
  page.pause(true);
  pass(1000);
  assert.deepEqual(log, ["beat"], "nothing runs");
  vm.runInContext("dropThird()", page.context);
  page.pause(false);
  page.pause(true);
  pass(100);
  assert.deepEqual(log, ["beat"], "away again at once");
  page.pause(false);
  pass(50);
  assert.deepEqual(log, ["beat", "idle", "first", "fourth"], "each once, and not the ones taken back");
  pass(100);
  assert.deepEqual(log.slice(4), ["beat"], "intervals skip what they missed");
});

test("network previews pause string timers and resume only the remaining callbacks", () => {
  let now = 0;
  const page = shell(() => now, true);
  vm.runInContext(`window.log = "";
    setInterval("log += 'i'", 10);
    setTimeout("log += 't'", 15);
    const cancel = setTimeout("log += 'x'", 15);`, page.context);
  now = 10;
  page.tick();
  page.pause(true);
  now = 20;
  page.tick();
  assert.equal(page.context.log, "i");
  vm.runInContext("clearTimeout(cancel)", page.context);
  page.pause(false);
  page.tick();
  now = 30;
  page.tick();
  assert.equal(page.context.log, "iti");
});

test("drawing waits too, where a hidden frame would draw on", () => {
  let now = 0;
  const page = shell(() => now);
  const log: string[] = [];
  Object.assign(page.context, { say: (text: string) => log.push(text) });
  vm.runInContext(
    `(function loop(at) { say("frame " + at); requestAnimationFrame(loop); })(0);
     const other = requestAnimationFrame(() => say("other"));
     const timeout = setTimeout(() => say("timeout"), 5);
     function drop() { cancelAnimationFrame(other); }`,
    page.context,
  );
  page.pause(true);
  now = 5;
  page.draw();
  page.tick();
  page.draw();
  assert.deepEqual(log, ["frame 0"]);
  vm.runInContext("drop()", page.context);
  now = 900;
  page.pause(false);
  page.tick();
  assert.deepEqual(log, ["frame 0", "frame 5", "timeout"], "a frame and a timer can have the same id");
  now = 916;
  page.draw();
  assert.equal(log.at(-1), "frame 916");
});

test("sound and video pause with the page, and only what was playing goes on", async () => {
  const page = shell(() => 0);
  const { HTMLMediaElement, AudioContext, AudioNode } = page.context;
  const [song, idle, late] = [new HTMLMediaElement(), new HTMLMediaElement(), new HTMLMediaElement()];
  const [tone, quiet] = [new AudioContext(), new AudioContext()];
  new AudioNode(tone).connect("speakers");
  new AudioNode(quiet).connect("speakers");
  await quiet.suspend();
  await song.play();
  await idle.play();
  idle.pause();
  page.inPage.paused = false; // By its own controls.
  const playing = () => [song, idle, late, page.inPage].map((item) => !item.paused);
  page.pause(true);
  await late.play();
  assert.deepEqual([playing(), tone.state, quiet.state], [[false, false, false, false], "suspended", "suspended"]);
  page.pause(false);
  page.pause(true);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual([playing(), tone.state], [[false, false, false, false], "suspended"], "away again before the sound was back");
  page.pause(false);
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual([playing(), tone.state, quiet.state], [[true, false, true, true], "running", "suspended"]);
  const { speechSynthesis } = page.context;
  for (const speaking of [false, true]) {
    speechSynthesis.speaking = speaking;
    page.pause(true);
    assert.equal(speechSynthesis.paused, speaking, "Studio itself may be reading aloud");
    page.pause(false);
    assert.equal(speechSynthesis.paused, false);
  }
});

test("what a page starts or stops while it waits counts on return, and waits again the next time", async () => {
  const page = shell(() => 0);
  const { HTMLMediaElement, AudioContext, AudioNode, speechSynthesis } = page.context;
  const settled = () => new Promise((resolve) => setImmediate(resolve));
  const [before, late, auto, lateAuto] = Array.from({ length: 4 }, () => new HTMLMediaElement());
  const [known, fresh] = [new AudioContext(), new AudioContext()];
  const state = () => [[before, late, auto, lateAuto, page.inPage].map((item) => !item.paused), known.state, fresh.state];
  const silent = [Array(5).fill(false), "suspended", "suspended"];
  const stops: ((item: typeof before) => void)[] = [
    (item) => item.pause(),
    (item) => item.load(),
    (item) => (item.src = "other"),
    (item) => (item.isConnected = false),
  ];
  const ended = stops.map(() => Object.assign(new HTMLMediaElement(), { isConnected: true }));
  const [left, off] = [new AudioContext(), new AudioContext()];
  for (const context of [left, off]) new AudioNode(context).connect("speakers");
  for (const item of ended) await item.play();
  const over = () => [ended.map((item) => item.paused), left.state, off.state];
  await off.suspend();
  new AudioNode(known).connect("speakers");
  await before.play();
  auto.autoplay = true;
  auto.loaded();
  page.pause(true);
  await late.play();
  lateAuto.autoplay = true;
  lateAuto.loaded();
  page.inPage.paused = false;
  page.fire("play", { target: page.inPage });
  new AudioNode(fresh).connect("speakers");
  await known.resume();
  stops.forEach((stop, at) => stop(ended[at]!));
  await left.suspend();
  await off.resume();
  await off.suspend();
  speechSynthesis.speak({ text: "dropped" });
  speechSynthesis.cancel();
  speechSynthesis.speak({ text: "hello" });
  await settled();
  assert.deepEqual([state(), speechSynthesis.said], [silent, []]);
  for (const round of ["first", "second"]) {
    page.pause(false);
    page.tick();
    await settled();
    assert.deepEqual([state(), speechSynthesis.said], [[Array(5).fill(true), "running", "running"], ["hello"]], `${round} return`);
    assert.deepEqual(over(), [stops.map(() => true), "suspended", "suspended"], "what the page stopped itself");
    page.pause(true);
    await settled();
    assert.deepEqual(state(), silent, `away after the ${round} return`);
  }
});

test("a page that makes a new sound each time does not pile them up", () => {
  const page = shell(() => 0);
  const { HTMLMediaElement, AudioContext, AudioNode } = page.context;
  const closed = new AudioContext();
  new AudioNode(closed).connect("speakers");
  closed.close();
  const over = new HTMLMediaElement();
  over.autoplay = true;
  over.loaded();
  over.paused = true;
  const next = new HTMLMediaElement();
  next.autoplay = true;
  next.loaded();
  const asked: string[] = [];
  for (const [item, name] of [[closed, "state"], [over, "paused"]] as const) {
    const value = item[name as keyof typeof item];
    Object.defineProperty(item, name, { get: () => (asked.push(name), value) });
  }
  page.pause(true);
  assert.deepEqual([asked, next.paused], [[], true]);
});

test("the panel tells a page to wait while its chat is away, and to go on once it is in front", async () => {
  const start = panel.indexOf("  const shownChat = useBrowserStore(");
  const end = "}, [keepable, shownChat, activeTabId]);";
  const code = panel.slice(start, panel.indexOf(end, start) + end.length);
  const used = openPage("list.html");
  use(used);
  const linked = openPage("linked.html", "sandbox:s:linked.html");
  use(linked);
  store().openUrl("https://example.com/", { newTab: true });
  use(store().activeTabId!);
  let told: [string, boolean][] = [];
  const names = { [used]: "page", [linked]: "linked" };
  const shown = view(() => {
    const { open, activeTabId, tabs } = store();
    new Function("useBrowserStore", "useEffect", "open", "keepable", "activeTabId", "currentEntry", "sendFrameCommand", code)(
      (select: (state: object) => unknown) => select(store()), react.useEffect, open, tabs, open ? activeTabId : null, browserStore.currentEntry,
      (id: string, command: { command: string; on: boolean }) => told.push([`${command.command} ${names[id]}`, command.on]),
    );
    return null;
  });
  const now = async () => {
    told = [];
    await shown.settle();
    return told;
  };
  assert.deepEqual(await now(), [], "behind another tab they run on");
  show("single:a", "single:b");
  assert.deepEqual((await now()).sort(), [["pause linked", true], ["pause page", true]]);
  show("single:b", "single:a");
  assert.deepEqual(await now(), [["pause page", true]], "the linked one is behind the website and waits on");
  store().activateTab(linked);
  assert.deepEqual((await now()).sort(), [["pause linked", false], ["pause page", true]]);
  openPage("list.html");
  assert.deepEqual(await now(), [["pause page", false]]);
});
