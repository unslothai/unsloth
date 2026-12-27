// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { enText } from "./helpers/en-text.ts";
import ts from "./helpers/typescript.mjs";
import { create } from "zustand";

import * as dropPaths from "../src/features/native-intents/drop-paths.ts";
import type { NativeIntent } from "../src/features/native-intents/types.ts";
import type { useNativeModelDrop } from "../src/features/native-intents/use-native-drop.ts";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";

type DropOptions = Parameters<typeof useNativeModelDrop>[0];
type View = {
  mode: "project" | "single" | "compare";
  projectId?: string;
  threadId?: string;
  newThreadNonce?: string;
  pairId?: string;
};
const source = ts.createSourceFile(
  "chat-page.tsx",
  readFileSync(
    new URL("../src/features/chat/chat-page.tsx", import.meta.url),
    "utf8",
  ),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);

function findNode(predicate: (node: ts.Node) => boolean): ts.Node {
  let result: ts.Node | undefined;
  function visit(node: ts.Node) {
    if (!result && predicate(node)) result = node;
    if (!result) ts.forEachChild(node, visit);
  }
  visit(source);
  assert.ok(result, "expected ChatPage's native-drop wiring to exist");
  return result;
}

function declaration(name: string): string {
  return `const ${findNode((node) => ts.isVariableDeclaration(node) && node.name.getText(source) === name).getText(source)};`;
}

// Runs the shipped callbacks and JSX rather than copying their predicates into the test.
function evaluate<T>(body: string, bindings: Record<string, unknown>): T {
  const { outputText } = ts.transpileModule(body, {
    fileName: "chat-drop-fragment.tsx",
    compilerOptions: {
      target: ts.ScriptTarget.ES2022,
      module: ts.ModuleKind.CommonJS,
      jsx: ts.JsxEmit.ReactJSX,
    },
  });
  return new Function(
    "require",
    "exports",
    ...Object.keys(bindings),
    outputText,
  )(() => stubJsxRuntime(), {}, ...Object.values(bindings)) as T;
}

function pageOptions(
  view: View,
  nonce: string,
  store: unknown,
  savedScopes: Map<string, string>,
  implicitDropTarget: { current: string | null },
  implicit = false,
  splitThreadId?: string,
  focusRequests: boolean[] = [],
): DropOptions {
  const keyStart = findNode(
    (node) =>
      ts.isVariableDeclaration(node) &&
      node.name.getText(source) === "artifactViewKey",
  ).parent.parent.getStart(source);
  const keyEnd = findNode(
    (node) =>
      ts.isVariableDeclaration(node) &&
      node.name.getText(source) === "attachmentScope",
  ).parent.parent.end;
  const names = [
    "splitAttachmentTargetKey",
    "handleNativeImageDrop",
    "handleNativeDocumentDrop",
    "handleNativeAudioDrop",
    "handleNativeVideoDrop",
    "nativeModelDropState",
  ];
  return evaluate(
    `${source.text.slice(keyStart, keyEnd)}\n${names.map(declaration).join("\n")} return nativeModelDropState;`,
    {
      view,
      search: implicit ? {} : { thread: view.threadId },
      useRef: () => implicitDropTarget,
      createThreadNonce: () => nonce,
      splitThreadId,
      chatSplit: splitThreadId ? { threadId: splitThreadId } : null,
      splitShown: Boolean(splitThreadId),
      requestPane: (right: boolean) => focusRequests.push(right),
      chatKeyOfThread: (id: string) => "single:" + id,
      nativeDropElementAt: () => ({ closest: (selector: string) => selector === "[data-split-chat-pane]" }),
      projectNewThreadNonce: nonce,
      nativeAttachmentScopesByThread: { current: savedScopes },
      active: true,
      nativePathLeasesSupported: true,
      hasActiveModel: false,
      loadingModel: null,
      modelLoading: false,
      useCallback: (callback: unknown) => callback,
      t: enText,
      useNativeIntentStore: store,
      useNativeModelDrop: (options: DropOptions) => options,
      handleNativeModelDropAutoLoad: () => {
        throw new Error("unexpected model load");
      },
    },
  );
}

function consumerContexts(view: View, targetKey: string, dragging = true) {
  const runtime = findNode(
    (node) =>
      ts.isJsxElement(node) &&
      node.openingElement.tagName.getText(source) === "ChatRuntimeProvider" &&
      node.openingElement.attributes.properties.some(
        (prop) =>
          ts.isJsxAttribute(prop) &&
          prop.name.getText(source) === "modelType" &&
          prop.initializer?.getText(source) === '"base"',
      ),
  );
  const targetBindings = ["attachmentThreadId", "baseAttachmentTarget"].map(declaration);
  const rendered = evaluate<StubElement>(
    `${targetBindings.join("\n")} return (${runtime.getText(source)});`,
    {
      ChatRuntimeProvider: "runtime",
      baseView: view,
      projectNewThreadNonce: "draft",
      unsavedChatKey: "single:draft",
      baseBackgrounded: false,
      splitFocused: false,
      splitOwnsFocus: false,
      splitThreadId: undefined,
      contextMeter: null,
      markProjectRuntimeReady: () => {},
      handleCompactionCountChange: () => {},
      NativeAttachmentTargetContext: { Provider: "target" },
      NativeAttachmentDragContext: { Provider: "drag" },
      baseAttachmentTargetKey: targetKey,
      unroutedThreadId: null,
      useMemo: (get: () => unknown) => get(),
      nativeModelDropState: { status: dragging ? "attach" : "idle" },
      ProjectLanding: "project",
      SingleContent: "single",
      previewChatKey: "draft",
      previewThreadId: undefined,
      editorPreviewOpen: false,
      closeEditorPreview: () => {},
      TemporaryChatSaveBridge: "temporary-save",
      ChatFilesBridge: "chat-files",
      WorkspaceBridges: "workspace-bridges",
      currentProject: { name: "Project" },
      currentProjectItems: [],
      rotateProjectNewThreadNonce: () => {},
      currentProjectItemsLoaded: true,
      projectsLoading: false,
      projectRuntimeReady: true,
    },
  );
  const found: Array<{
    component: unknown;
    target: unknown;
    dragging: unknown;
  }> = [];
  function walk(value: unknown, target?: unknown, drag?: unknown) {
    if (Array.isArray(value)) {
      for (const child of value) walk(child, target, drag);
      return;
    }
    if (!value || typeof value !== "object" || !("props" in value)) return;
    const node = value as StubElement;
    if (node.type === "target") target = node.props.value;
    if (node.type === "drag") drag = node.props.value;
    if (node.type === "project" || node.type === "single")
      found.push({ component: node.type, target, dragging: drag });
    walk(node.props.children, target, drag);
  }
  walk(rendered);
  return found;
}

function intent(path: string): NativeIntent {
  return {
    id: path,
    kind: "attachment",
    sourceKind: "drop",
    displayLabel: path,
    path: {
      token: path,
      kind: "attachment",
      displayLabel: path,
      allowedOperations: ["attach"],
      expiresAtMs: Date.now() + 60_000,
    },
  };
}

async function harness(
  view: View,
  nonce = "draft-one",
  register = async (path: string) => intent(path),
  savedScopes = new Map<string, string>(),
  splitThreadId?: string,
) {
  const { useNativeIntentStore: realStore } = loadWithStubs<
    typeof import("../src/features/native-intents/store.ts")
  >(
    new URL("../src/features/native-intents/store.ts", import.meta.url),
    { zustand: { create } },
    { relativePassthrough: true },
  );
  const store = Object.assign(
    (select: (state: ReturnType<typeof realStore.getState>) => unknown) =>
      select(realStore.getState()),
    { getState: realStore.getState },
  );
  const implicitDropTarget = { current: null };
  const focusRequests: boolean[] = [];
  let options = pageOptions(view, nonce, store, savedScopes, implicitDropTarget, false, splitThreadId, focusRequests);
  const optionsRef = { current: options };
  let overlay: ReturnType<typeof useNativeModelDrop> = { status: "idle" };
  let mounted = false;
  let dispose: (() => void) | undefined;
  const errors: string[] = [];
  const descriptions: string[] = [];
  let deliver!: (event: {
    payload: {
      type: string;
      paths: string[];
      position: { x: number; y: number };
    };
  }) => Promise<void>;
  let installed!: () => void;
  const ready = new Promise<void>((resolve) => {
    installed = resolve;
  });
  const hook = loadWithStubs<{ useNativeModelDrop: typeof useNativeModelDrop }>(
    new URL(
      "../src/features/native-intents/use-native-drop.ts",
      import.meta.url,
    ),
    {
      "@/lib/api-base": { isTauri: true },
      "@/lib/toast": {
        toast: {
          error(message: string, options?: { description?: string }) {
            errors.push(message);
            if (options?.description) {
              descriptions.push(options.description);
            }
          },
        },
      },
      react: {
        useRef: () => optionsRef,
        useState: () => [
          overlay,
          (
            next: typeof overlay | ((prev: typeof overlay) => typeof overlay),
          ) => {
            overlay = typeof next === "function" ? next(overlay) : next;
          },
        ],
        useEffect: (effect: () => (() => void) | undefined) => {
          if (!mounted) {
            mounted = true;
            dispose = effect();
          }
        },
      },
      "./api": {
        registerNativeAttachmentPath: register,
        registerNativeModelPath: () => {
          throw new Error("unexpected model registration");
        },
      },
      "./drop-paths": dropPaths,
      "./native-drop-targets": { nativeDropTargetAt: () => null },
      "./store": { useNativeIntentStore: store },
      "@tauri-apps/api/webview": {
        getCurrentWebview: () => ({
          onDragDropEvent: (callback: typeof deliver) => {
            deliver = callback;
            installed();
            return Promise.resolve(() => {});
          },
        }),
      },
    },
  );
  hook.useNativeModelDrop(options);
  await ready;
  return {
    store: realStore,
    focusRequests,
    errors,
    descriptions,
    get options() {
      return options;
    },
    get overlay() {
      return overlay;
    },
    dispatch: (type: string, paths: string[]) =>
      deliver({ payload: { type, paths, position: { x: 0, y: 0 } } }),
    navigate(nextView: View, nextNonce = nonce, implicit = false) {
      options = pageOptions(nextView, nextNonce, store, savedScopes, implicitDropTarget, implicit);
      hook.useNativeModelDrop(options);
    },
    dispose: () => dispose?.(),
  };
}

for (const [label, view] of [
  ["project new chat", { mode: "project", projectId: "project-one" }],
  [
    "standalone new chat",
    { mode: "single", newThreadNonce: "standalone-draft" },
  ],
  ["existing single chat", { mode: "single", threadId: "existing-thread" }],
] as const) {
  test(`${label} accepts files and provides the queue target and drag state to its composer`, async () => {
    const h = await harness(view);
    try {
      const key = h.options.attachmentTargetKey!;
      assert.deepEqual(consumerContexts(view, key), [
        {
          component: view.mode,
          target: { key, threadId: "threadId" in view ? view.threadId : null },
          dragging: true,
        },
      ]);
      const paths = [
        "/tmp/notes.pdf",
        "/tmp/photo.png",
        "/tmp/voice.wav",
        "/tmp/movie.mp4",
      ];
      await h.dispatch("enter", paths);
      assert.deepEqual(h.overlay, { status: "attach" });
      await h.dispatch("drop", paths);
      assert.deepEqual(h.errors, []);
      const state = h.store.getState();
      assert.deepEqual(
        state.takeOpenDocumentAttachments(key).map((item) => item.id),
        paths.slice(0, 2),
      );
      assert.deepEqual(
        state.takeAudioAttachments(key).map((item) => item.id),
        [paths[2]],
      );
      assert.deepEqual(
        state.takeVideoAttachments(key).map((item) => item.id),
        [paths[3]],
      );
      assert.equal(
        state.registeringImageDrops +
          state.registeringAudioDrops +
          state.registeringVideoDrops,
        0,
      );
      await h.dispatch("drop", ["/tmp/another-photo.png"]);
      assert.deepEqual(
        h.store
          .getState()
          .takeImageAttachments(key)
          .map((item) => item.id),
        ["/tmp/another-photo.png"],
      );
    } finally {
      h.dispose();
    }
  });
}

test("a mixed drop queues valid files and names each skipped file", async () => {
  const registered: string[] = [];
  const h = await harness(
    { mode: "single", threadId: "chat" },
    "draft",
    (path) => {
      registered.push(path);
      if (path.endsWith("locked.pdf")) {
        return Promise.reject(new Error("Permission denied"));
      }
      return Promise.resolve(intent(path));
    },
  );
  try {
    const key = h.options.attachmentTargetKey;
    assert.ok(key);
    const paths = ["/tmp/a.pdf", "/tmp/b.png", "/tmp/locked.pdf"];
    const batch = [...paths, "/tmp/skip.dmg", "C:\\docs\\other.unknown"];
    await h.dispatch("enter", batch);
    assert.deepEqual(h.overlay, { status: "attach" });
    await h.dispatch("drop", batch);
    assert.deepEqual(registered.sort(), paths);
    const state = h.store.getState();
    assert.deepEqual(
      state.takeOpenDocumentAttachments(key).map((item) => item.id),
      paths.slice(0, 2),
    );
    assert.equal(state.imageDropFailures[key], 1);
    assert.deepEqual(h.descriptions, [
      [
        "skip.dmg: Unsupported file type",
        "other.unknown: Unsupported file type",
        "locked.pdf: Permission denied",
      ].join("\n"),
    ]);
  } finally {
    h.dispose();
  }
});

test("a skipped file signals a failed drop only in the original chat", async () => {
  let release!: () => void;
  const registering = new Promise<void>((resolve) => {
    release = resolve;
  });
  const h = await harness(
    { mode: "project", projectId: "project" },
    "draft",
    async (path) => {
      await registering;
      return intent(path);
    },
  );
  try {
    const key = h.options.attachmentTargetKey;
    assert.ok(key);
    const pending = h.dispatch("drop", ["a.wav", "b.mp4", "skip.dmg"]);
    assert.equal(h.store.getState().registeringAudioDrops, 1);
    h.navigate({ mode: "single", threadId: "other" });
    release();
    await pending;
    const state = h.store.getState();
    assert.deepEqual(state.audioDropFailures, { [key]: 1 });
    assert.deepEqual(state.videoDropFailures, { [key]: 1 });
    assert.equal(state.registeringAudioDrops + state.registeringVideoDrops, 0);
    assert.equal(state.takeAudioAttachments(key)[0].id, "a.wav");
    assert.equal(state.takeVideoAttachments(key)[0].id, "b.mp4");
  } finally {
    release();
    h.dispose();
  }
});

test("Compare rejects attachments and models before registering a path", async () => {
  let registrations = 0;
  const h = await harness(
    { mode: "compare", pairId: "comparison" },
    "draft",
    async (path) => {
      registrations += 1;
      return intent(path);
    },
  );
  try {
    await h.dispatch("enter", ["/tmp/notes.pdf"]);
    assert.equal(h.overlay.status, "invalid");
    await h.dispatch("drop", ["/tmp/notes.pdf"]);
    await h.dispatch("drop", ["/tmp/notes.pdf", "/tmp/skip.dmg"]);
    await h.dispatch("drop", ["/tmp/model.gguf"]);
    assert.equal(registrations, 0);
    assert.deepEqual(h.errors, [
      h.options.dropsUnsupportedReason,
      h.options.dropsUnsupportedReason,
      h.options.dropsUnsupportedReason,
    ]);
  } finally {
    h.dispose();
  }
});

for (const [label, nextView, nextNonce] of [
  [
    "another project",
    { mode: "project", projectId: "project-two" },
    "draft-one",
  ],
  [
    "another draft in the same project",
    { mode: "project", projectId: "project-one" },
    "draft-two",
  ],
] as const) {
  test(`an in-flight drop cannot attach to ${label}`, async () => {
    let release!: () => void;
    const registering = new Promise<void>((resolve) => {
      release = resolve;
    });
    const h = await harness(
      { mode: "project", projectId: "project-one" },
      "draft-one",
      async (path) => {
        await registering;
        return intent(path);
      },
    );
    try {
      const originalKey = h.options.attachmentTargetKey!;
      const pending = h.dispatch("drop", ["/tmp/notes.pdf"]);
      assert.equal(h.store.getState().registeringImageDrops, 1);
      h.navigate(nextView, nextNonce);
      const nextKey = h.options.attachmentTargetKey!;
      assert.notEqual(originalKey, nextKey);
      release();
      await pending;
      assert.deepEqual(
        h.store.getState().takeOpenDocumentAttachments(nextKey),
        [],
      );
      assert.deepEqual(
        h.store
          .getState()
          .takeOpenDocumentAttachments(originalKey)
          .map((item) => item.id),
        ["/tmp/notes.pdf"],
      );
      assert.deepEqual(h.errors, []);
    } finally {
      release();
      h.dispose();
    }
  });
}


function rememberScope(remembered: Map<string, string>, projectChatShownId: string, nativeAttachmentTargetKey: string) {
  const statement = findNode(
    (node) => ts.isIfStatement(node) && node.expression.getText(source) === "projectChatShownId",
  );
  evaluate(statement.getText(source), {
    nativeAttachmentScopesByThread: { current: remembered },
    projectChatShownId,
    nativeAttachmentTargetKey,
  });
}

test("a split drop holds Send through registration and reports failures only to the receiving chat", async () => {
  let release!: () => void;
  const registration = new Promise<void>((resolve) => { release = resolve; });
  const h = await harness({ mode: "single", threadId: "A" }, "draft", async (path) => {
    await registration;
    if (path.endsWith("missing.png")) throw new Error("gone");
    return intent(path);
  }, new Map(), "B");
  try {
    const drop = h.dispatch("drop", ["notes.pdf", "missing.png", "voice.wav", "video.mp4"]);
    assert.deepEqual(h.focusRequests, [true]);
    const state = h.store.getState;
    assert.deepEqual([state().registeringImageDrops, state().registeringAudioDrops, state().registeringVideoDrops], [1, 1, 1]);
    h.navigate({ mode: "single", threadId: "C" });
    release();
    await drop;
    assert.deepEqual([state().registeringImageDrops, state().registeringAudioDrops, state().registeringVideoDrops], [0, 0, 0]);
    assert.deepEqual(state().imageDropFailures, { "single:B": 1 });
    assert.equal(state().takeOpenDocumentAttachments("single:B")[0]?.id, "notes.pdf");
    assert.equal(state().takeAudioAttachments("single:B")[0]?.id, "voice.wav");
    assert.equal(state().takeVideoAttachments("single:B")[0]?.id, "video.mp4");
  } finally {
    release();
    h.dispose();
  }
});

test("a drop follows a promoted draft from split to main during registration", async () => {
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  const h = await harness({ mode: "single", threadId: "A" }, "draft", async (path) => {
    await pending;
    return intent(path);
  }, new Map([["B", "single:original-draft"]]), "B");
  try {
    const drop = h.dispatch("drop", ["notes.pdf"]);
    h.navigate({ mode: "single", threadId: "B" });
    release();
    await drop;
    const key = h.options.attachmentTargetKey!;
    assert.equal(key, "single:original-draft");
    assert.equal(h.store.getState().takeOpenDocumentAttachments(key)[0]?.id, "notes.pdf");
  } finally {
    release();
    h.dispose();
  }
});

for (const finishInSavedChat of [true, false]) {
  const destination = finishInSavedChat ? "its thread route" : "another chat";
  test(`a saved project's drop survives registration finishing in ${destination}`, async () => {
    let release!: () => void;
    const registration = new Promise<void>((resolve) => { release = resolve; });
    const project: View = { mode: "project", projectId: "project" };
    const saved: View = { mode: "single", threadId: "saved" };
    const other: View = { mode: "single", threadId: "other" };
    const remembered = new Map<string, string>();
    const h = await harness(project, "draft", async (path) => {
      await registration;
      return intent(path);
    }, remembered);
    try {
      rememberScope(remembered, saved.threadId!, h.options.attachmentTargetKey!);
      const drop = h.dispatch("drop", ["/tmp/notes.pdf"]);
      h.navigate(finishInSavedChat ? saved : other);
      release();
      await drop;
      const store = h.store.getState();
      if (!finishInSavedChat) {
        assert.deepEqual(store.takeOpenDocumentAttachments(h.options.attachmentTargetKey!), []);
        h.navigate(saved);
      }
      const files = store.takeOpenDocumentAttachments(h.options.attachmentTargetKey!);
      assert.deepEqual(files.map((item) => item.id), ["/tmp/notes.pdf"]);
    } finally {
      release();
      h.dispose();
    }
  });
}

test("a drop begun at bare /chat follows its first save and stays out of the next draft", async () => {
  let release!: () => void;
  const registration = new Promise<void>((resolve) => { release = resolve; });
  const h = await harness({ mode: "single" }, "first", async (path) => {
    await registration;
    return intent(path);
  });
  try {
    const original = h.options.attachmentTargetKey!;
    const drop = h.dispatch("drop", ["/tmp/notes.pdf"]);
    h.navigate({ mode: "single", threadId: "saved" }, "first", true);
    assert.equal(h.options.attachmentTargetKey, original);
    h.navigate({ mode: "single", threadId: "saved" });
    assert.equal(h.options.attachmentTargetKey, original);
    h.navigate({ mode: "single" }, "next");
    assert.notEqual(h.options.attachmentTargetKey, original);
    release();
    await drop;
    const store = h.store.getState();
    assert.deepEqual(store.takeOpenDocumentAttachments(h.options.attachmentTargetKey!), []);
    h.navigate({ mode: "single", threadId: "saved" });
    const files = store.takeOpenDocumentAttachments(h.options.attachmentTargetKey!);
    assert.deepEqual(files.map((item) => item.id), ["/tmp/notes.pdf"]);
  } finally {
    release();
    h.dispose();
  }
});

test("Compare keeps the background draft's pending drop separate from its own", async () => {
  let release!: () => void;
  const registration = new Promise<void>((resolve) => { release = resolve; });
  const h = await harness({ mode: "single" }, "initial", async (path) => {
    await registration;
    return intent(path);
  });
  try {
    const original = h.options.attachmentTargetKey!;
    const drop = h.dispatch("drop", ["/tmp/notes.pdf"]);
    h.navigate({ mode: "compare", pairId: "pair" });
    assert.equal(h.options.attachmentTargetKey, "compare:pair");
    h.navigate({ mode: "single" }, "after-compare");
    assert.equal(h.options.attachmentTargetKey, original);
    release();
    await drop;
    const store = h.store.getState();
    assert.deepEqual(store.takeOpenDocumentAttachments("compare:pair"), []);
    assert.deepEqual(store.takeOpenDocumentAttachments(original).map((item) => item.id), ["/tmp/notes.pdf"]);
  } finally {
    release();
    h.dispose();
  }
});
