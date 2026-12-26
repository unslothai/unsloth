// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { chatHost } from "./helpers/chat-host.ts";
import { jsxRuntime, open, type Props, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const store = await import("../src/features/browser/store.ts");
const marks = await import("../src/features/browser/annotate-marks.ts");
const images = await import("../src/components/assistant-ui/sandbox-html-images.ts");
const documentAnnotations = await import("../src/features/chat/utils/document-annotations.ts");
const projectFiles = await import("../src/features/chat/utils/project-files.ts");
const { useBrowserStore } = store;

const noop = () => undefined;
const others: Props = new Proxy({}, { get: () => noop });
const load = (path: string, known: Props) =>
  loadWithStubs<Props>(
    new URL(`../src/features/${path}`, import.meta.url),
    new Proxy(known, { has: () => true, get: (_target, module: string) => known[module] ?? others }),
  );

const page = { addEventListener: noop, removeEventListener: noop, classList: { add: noop, remove: noop }, closest: noop };
const watcher = class { observe = noop; disconnect = noop; };
Object.assign(globalThis, {
  window: { ...page, setTimeout, clearTimeout }, document: { activeElement: null, body: {} }, DOMRect: class {},
  ResizeObserver: watcher, MutationObserver: watcher, requestAnimationFrame: noop, cancelAnimationFrame: noop,
});

const { openProjectFile } = load("chat/components/chat-files-menu.tsx", {
  zustand: { create: () => noop },
  "@/components/assistant-ui/math-block-containment": { engineFindsSkippedContent: () => true },
  "@/features/browser": {
    ...store,
    filesOpenInPanel: () => true,
    canShowFile: () => true,
    rereadFileWith: noop,
    openFileInBrowser: ({ sandbox, ...file }: Props) => {
      images.sandboxHtmlOrigins.set(file.blob, sandbox);
      useBrowserStore.getState().openFile(file as never);
    },
  },
  "../api/chat-api": { readProjectFile: async () => new Blob(["9 euros"], { type: "text/markdown" }) },
  "../hooks/use-chat-projects": { projectFolder: (id: string) => ({ sessionId: `project-${id}@1` }) },
});
const read = (state: Props) => Object.assign((select: (value: unknown) => unknown) => select(state.getState()), state);
const { AnnotateLayer } = load("browser/annotate-layer.tsx", {
  react,
  "react/jsx-runtime": jsxRuntime,
  "react-dom": { flushSync: (run: () => void) => run() },
  "@/components/assistant-ui/sandbox-html-images": images,
  "@/features/chat/utils/picture-support": { pickedModelTakesPictures: () => false },
  "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ incognito: false }) } },
  "@/features/chat/utils/annotation-place": { annotationPlace: () => "" },
  "@/i18n": { useT: () => (key: string) => key },
  "@/lib/utils": { cn: () => "" },
  "./annotate-marks": { ...marks, useAnnotateMarks: read(marks.useAnnotateMarks) },
  "./annotate-place": {
    PlaceCache: class {}, readScene: () => ({}), locate: () => "here", locationNow: noop, rectsOf: () => [], pictured: noop,
  },
  "./shown-as": { shownAs: () => ({ kind: "text", view: "source" }) },
  "./store": { ...store, useBrowserStore: read(useBrowserStore) },
});

test("marks go to the chat with the place of the file they are on", async () => {
  const sent: unknown[] = [];
  useBrowserStore.setState({ sendAnnotations: async (_marks, _files, place) => Boolean(sent.push(place)) });
  const send = async (path: string, edited = false) => {
    await openProjectFile("shop", path);
    const shown = () => useBrowserStore.getState().tabs.find(({ id }) => id === useBrowserStore.getState().activeTabId)!;
    if (edited) useBrowserStore.getState().editFile(shown().id, new Blob(["10 euros"]));
    marks.addMark(shown(), { quote: "9 euros", request: "make this 12 euros", anchor: { kind: "lines", view: "source", first: 1, last: 1, text: "x" } }, false);
    const view = open(AnnotateLayer, () => ({ tab: shown(), page, fileName: "offer.md" }));
    await view.settle();
    view.find("button").find(({ props }) => props.children === "browser.annotate.send")!.props.onClick();
    await view.settle();
    view.close();
    return sent.at(-1);
  };
  assert.deepEqual(await send("letters/offer-miller.md"), { sessionId: "project-shop@1", file: "letters/offer-miller.md" });
  assert.equal(await send("letters/offer-miller.md", true), undefined);
});

const place = { sessionId: "project-shop@1", file: "letters/offer-miller.md" };
const annotations = { file: "offer-miller.md", items: [{ quote: "9 euros", request: "make this 12 euros" }] };

test("the chat attaches the marks with that place", async () => {
  const { state, added } = await chatHost();
  assert.equal(await state.sendAnnotations(annotations, [], place), true);
  assert.deepEqual(projectFiles.projectPlaceOf(added[0]), place);
});

test("a draft keeps that place over a reload", async () => {
  const saved = new Map<string, { key: string }>();
  class Dexie {
    drafts = {
      put: async (draft: { key: string }) => void saved.set(draft.key, structuredClone(draft)),
      get: async (key: string) => saved.get(key),
      orderBy: () => ({ reverse: () => ({ primaryKeys: async () => [...saved.keys()] }) }),
    };
    version = () => ({ stores: noop });
  }
  const draftFiles = () =>
    loadWithStubs<typeof import("../src/features/chat/utils/draft-files.ts")>(new URL("../src/features/chat/utils/draft-files.ts", import.meta.url), {
      dexie: { default: Dexie },
      "../../../lib/account-transition.ts": { DRAFT_FILES_DATABASE: "drafts" },
      "./pasted-text.ts": { pastedTextOf: noop },
      "./document-annotations.ts": documentAnnotations,
      "./project-files.ts": projectFiles,
    });
  await draftFiles().keepDraftFiles("chat", [projectFiles.withProjectPlace(documentAnnotations.createAnnotationsFile(annotations), place)]);
  const [file] = await draftFiles().draftFiles("chat");
  assert.deepEqual(projectFiles.projectPlaceOf(file), place);
  assert.deepEqual(documentAnnotations.annotationsOfFile(file), annotations);
});

test("a text file opened from its card in the chat carries its place", async () => {
  const opened: Props[] = [];
  const view = load("../components/assistant-ui/sandbox-files-view.tsx", {
    react, "react/jsx-runtime": jsxRuntime,
    "@/lib/api-base": { isTauri: false },
    "@/features/browser": { filesOpenInBrowser: () => true, openFileInBrowser: (file: Props) => void opened.push(file) },
    "./link-context-menu": { FileContextMenu: ({ children }: Props) => children, loadSandboxFile: async () => new Blob(["x"], { type: "text/markdown" }) },
  });
  const files = open(view.SandboxFiles, () => ({ sessionId: place.sessionId, files: [{ name: place.file, size: 9 }] }));
  await files.settle();
  files.find("button", { title: `Open ${place.file}` })[0]!.props.onClick();
  await files.settle();
  files.close();
  assert.deepEqual(opened.map(({ name, sandbox }) => [name, sandbox]), [["offer-miller.md", place]]);
});
