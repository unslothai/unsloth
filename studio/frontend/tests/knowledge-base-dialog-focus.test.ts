// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";

// A small hook host; a StrictMode mount runs effects, cleanups, then effects again, as React 19 does.

type Effect = {
  deps?: unknown[];
  cleanup?: (() => void) | void;
  run?: () => (() => void) | void;
};

class Host {
  slots: unknown[] = [];
  cursor = 0;
  queued: number[] = [];

  begin() {
    this.cursor = 0;
    this.queued = [];
  }

  flushEffects() {
    for (const index of this.queued.splice(0)) {
      const effect = this.slots[index] as Effect;
      effect.cleanup?.();
      effect.cleanup = effect.run?.();
    }
  }

  strictRemount() {
    for (const slot of this.slots) {
      const effect = slot as Effect | undefined;
      if (effect && typeof effect === "object" && "run" in effect) effect.cleanup?.();
    }
    for (const slot of this.slots) {
      const effect = slot as Effect | undefined;
      if (effect && typeof effect === "object" && "run" in effect) effect.cleanup = effect.run?.();
    }
  }

  unmount() {
    for (const slot of this.slots) {
      const effect = slot as Effect | undefined;
      if (effect && typeof effect === "object" && "run" in effect) effect.cleanup?.();
    }
  }
}

const sameDeps = (a?: unknown[], b?: unknown[]) =>
  Boolean(a && b && a.length === b.length && a.every((v, i) => Object.is(v, b[i])));

let current: Host;
const react = {
  useState(initial: unknown) {
    const host = current;
    const index = host.cursor++;
    if (!(index in host.slots)) host.slots[index] = initial;
    return [
      host.slots[index],
      (next: unknown) => {
        host.slots[index] =
          typeof next === "function"
            ? (next as (prev: unknown) => unknown)(host.slots[index])
            : next;
      },
    ];
  },
  useRef(initial: unknown) {
    const index = current.cursor++;
    current.slots[index] ??= { current: initial };
    return current.slots[index];
  },
  useCallback(fn: unknown, deps: unknown[]) {
    const index = current.cursor++;
    const prev = current.slots[index] as { fn: unknown; deps: unknown[] } | undefined;
    if (prev && sameDeps(prev.deps, deps)) return prev.fn;
    current.slots[index] = { fn, deps };
    return fn;
  },
  useEffect(run: () => (() => void) | void, deps?: unknown[]) {
    const index = current.cursor++;
    const prev = current.slots[index] as Effect | undefined;
    if (prev && sameDeps(prev.deps, deps)) return;
    current.slots[index] = { ...prev, deps, run };
    current.queued.push(index);
  },
};

globalThis.window = { setTimeout, clearTimeout } as unknown as Window &
  typeof globalThis;

const KB = { id: "kb-1", name: "Product docs", documentCount: 0 };
const ITEM = { kind: "native", token: "tok-notes", name: "notes.md" };

function harness(
  rows: Array<typeof KB> = [KB],
  lister: () => Promise<Array<typeof KB>> = async () => rows,
) {
  const state = { uploading: false };
  const uploads: unknown[][] = [];
  const abandoned: unknown[][] = [];
  const errors: string[] = [];
  const { KnowledgeBaseManager } = loadWithStubs<{
    KnowledgeBaseManager: (props: Record<string, unknown>) => StubElement;
  }>(
    new URL(
      "../src/features/rag/components/knowledge-base-dialog.tsx",
      import.meta.url,
    ),
    {
      react,
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/core-free-icons": {},
      "@/lib/hugeicons-derived": {},
      "@/lib/folder-icons": {},
      "@/lib/chevron-icons": {},
      "@hugeicons/react": {},
      "lucide-react": {},
      "@/components/ui/alert-dialog": {},
      "@/components/segmented-control": {},
      "@/components/ui/button": { Button: "Button" },
      "@/components/ui/dialog": {
        Dialog: "Dialog",
        DialogContent: "DialogContent",
        DialogDescription: "DialogDescription",
        DialogHeader: "DialogHeader",
        DialogTitle: "DialogTitle",
      },
      "@/components/ui/input": {},
      "@/components/ui/label": {},
      "@/components/ui/spinner": {},
      "@/components/ui/textarea": {},
      "@/lib/toast": {
        toast: { error: (message: string) => errors.push(message) },
      },
      "@/lib/utils": { cn: () => "" },
      "../api/rag-api": {
        listKnowledgeBases: () => lister(),
        listKnowledgeBaseDocuments: async () => [],
      },
      "../api/rag-availability": {
        useRagAvailabilityStore: (
          select: (s: {
            isUnavailable: () => boolean;
            unavailableReason: () => string | null;
          }) => unknown,
        ) =>
          select({ isUnavailable: () => false, unavailableReason: () => null }),
      },
      "../types/rag": {},
      "./document-list": {},
      "./search-language-notice": {},
      "./try-search": {},
      "./linked-folders-manager": {},
      "./pick-source-folder": {},
      "@/lib/api-base": { isTauri: false },
      "./source-drop-policy": { RAG_SOURCE_UPLOAD_ACCEPT: "" },
      "./source-folder-copy": { embeddedSummary: () => "" },
      "./use-rag-documents": {
        // Like the real hook: a fresh `upload` every render, and unmount abandons running uploads.
        useRagDocuments: () => {
          const generation = react.useRef(0) as { current: number };
          react.useEffect(
            () => () => {
              generation.current += 1;
            },
            [],
          );
          return {
            documents: [],
            loading: false,
            uploading: state.uploading,
            refresh: async () => {},
            upload: async (items: unknown[]) => {
              const started = generation.current;
              await Promise.resolve();
              (started === generation.current ? uploads : abandoned).push(items);
            },
            remove: async () => {},
          };
        },
      },
      "./use-source-drop": {
        useSourceDrop: () => ({
          dragging: false,
          dropProps: {},
          nativeDropTarget: () => {},
        }),
      },
      "./use-upload-queue": {
        useUploadQueue: (run: (items: unknown[]) => void) => ({
          enqueue: run,
          queued: 0,
        }),
      },
    },
  );

  const dialog = new Host();
  let documents: Host | null = null;
  let documentsMounts = 0;
  let tree: StubElement;
  let props: Record<string, unknown> = {};

  function find(
    node: unknown,
    match: (element: StubElement) => boolean,
  ): StubElement | undefined {
    if (Array.isArray(node)) {
      for (const child of node) {
        const hit = find(child, match);
        if (hit) return hit;
      }
      return undefined;
    }
    if (!node || typeof node !== "object" || !("props" in node)) return undefined;
    const element = node as StubElement;
    if (match(element)) return element;
    return find(element.props.children, match);
  }

  // Radix renders DialogContent only while open, so a closed dialog has no documents view.
  const documentsView = () =>
    props.open
      ? find(
          tree,
          (e) =>
            typeof e.type === "function" && e.type.name === "KnowledgeBaseDocuments",
        )
      : undefined;

  function render() {
    current = dialog;
    dialog.begin();
    // The props KnowledgeBaseDialog passes; the manager's hooks sit at Dialog level, outside the content.
    tree = KnowledgeBaseManager({
      ...props,
      frame: (content: unknown) => (props.open ? content : null),
      renderHeader: (title: string) => ({ type: "DialogTitle", props: { children: title } }),
    });
    dialog.flushEffects();
    const view = documentsView();
    if (!view) {
      documents?.unmount();
      documents = null;
      return;
    }
    const mounting = documents === null;
    if (mounting) documentsMounts += 1;
    documents ??= new Host();
    current = documents;
    documents.begin();
    (view.type as (p: Record<string, unknown>) => StubElement)(view.props);
    documents.flushEffects();
    if (mounting) documents.strictRemount();
  }

  async function settle() {
    for (let i = 0; i < 4; i++) {
      render();
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    }
  }

  return {
    uploads,
    abandoned,
    errors,
    async open(focus: Record<string, unknown> | null) {
      props = { open: true, onOpenChange() {}, focus };
      await settle();
    },
    async close() {
      props = { ...props, open: false, focus: null };
      await settle();
    },
    settle,
    get title() {
      return find(tree, (e) => e.type === "DialogTitle")?.props.children;
    },
    get documentsView() {
      return documentsView();
    },
    get documentsMounts() {
      return documentsMounts;
    },
    set uploading(value: boolean) {
      state.uploading = value;
    },
    get rowCount() {
      let count = 0;
      const walk = (node: unknown): void => {
        if (Array.isArray(node)) return node.forEach(walk);
        if (!node || typeof node !== "object" || !("props" in node)) return;
        const element = node as StubElement;
        if (element.props.title === "Open to add or remove documents") count += 1;
        walk(element.props.children);
      };
      walk(tree);
      return count;
    },
    openRow() {
      const row = find(tree, (e) => e.props.title === "Open to add or remove documents");
      (row!.props.onClick as () => void)();
    },
    back() {
      (documentsView()!.props.onBack as () => void)();
    },
  };
}

test("files handed to a knowledge base upload once, on the StrictMode mount that stays", async () => {
  const app = harness();
  await app.open({ kbId: KB.id, uploads: [ITEM] });
  assert.equal(app.title, KB.name);
  assert.deepEqual(app.uploads, [[ITEM]]);
  assert.deepEqual(app.abandoned, []);

  await app.settle();
  assert.deepEqual(app.uploads, [[ITEM]]);
});

test("going back and opening the knowledge base again does not upload the files twice", async () => {
  const app = harness();
  await app.open({ kbId: KB.id, uploads: [ITEM] });
  app.back();
  await app.settle();
  assert.equal(app.documentsView, undefined);
  app.openRow();
  await app.settle();
  assert.equal(app.title, KB.name);
  assert.deepEqual(app.uploads, [[ITEM]]);
});

test("reopening the dialog on the same knowledge base without files uploads nothing more", async () => {
  const app = harness();
  await app.open({ kbId: KB.id, uploads: [ITEM] });
  await app.close();
  assert.equal(app.documentsView, undefined);
  await app.open({ kbId: KB.id });
  assert.equal(app.title, KB.name);
  // The host fires the mount's timer before the open effect's reset, stricter than React.
  assert.equal(app.documentsMounts, 2);
  assert.deepEqual(app.uploads, [[ITEM]]);
});

test("a missing knowledge base says so only when files were handed over", async () => {
  const withFiles = harness([]);
  await withFiles.open({ kbId: KB.id, uploads: [ITEM] });
  assert.equal(withFiles.title, "Knowledge bases");
  assert.deepEqual(withFiles.errors, ["Knowledge base not found"]);
  assert.deepEqual(withFiles.uploads, []);

  const fromChip = harness([]);
  await fromChip.open({ kbId: KB.id });
  assert.equal(fromChip.title, "Knowledge bases");
  assert.deepEqual(fromChip.errors, []);
});

test("files handed to a missing knowledge base go to the one opened next, once", async () => {
  const app = harness();
  await app.open({ kbId: "kb-deleted", uploads: [ITEM] });
  assert.equal(app.title, "Knowledge bases");
  assert.deepEqual(app.errors, ["Knowledge base not found"]);
  assert.deepEqual(app.uploads, []);

  app.openRow();
  await app.settle();
  assert.equal(app.title, KB.name);
  assert.deepEqual(app.uploads, [[ITEM]]);

  app.back();
  await app.settle();
  app.openRow();
  await app.settle();
  assert.deepEqual(app.uploads, [[ITEM]]);
});

test("a handoff that arrives while another waits joins it instead of replacing it", async () => {
  const app = harness();
  await app.open({ kbId: "kb-deleted", uploads: [ITEM] });
  assert.deepEqual(app.uploads, []);
  const LATER = { kind: "native", token: "tok-faq", name: "faq.md" };
  await app.open({ kbId: KB.id, uploads: [LATER] });
  assert.equal(app.title, KB.name);
  assert.deepEqual(app.uploads, [[ITEM, LATER]]);

  const LAST = { kind: "native", token: "tok-last", name: "last.md" };
  await app.open({ kbId: KB.id, uploads: [LAST] });
  assert.deepEqual(app.uploads, [[ITEM, LATER], [LAST]]);
});

test("a handoff into the knowledge base on screen waits for its running upload without remounting", async () => {
  const app = harness();
  await app.open({ kbId: KB.id, uploads: [ITEM] });
  assert.deepEqual(app.uploads, [[ITEM]]);
  app.uploading = true;
  const LATER = { kind: "native", token: "tok-faq", name: "faq.md" };
  await app.open({ kbId: KB.id, uploads: [LATER] });
  assert.equal(app.documentsMounts, 1);
  assert.deepEqual(app.uploads, [[ITEM]]);
  app.uploading = false;
  await app.settle();
  assert.deepEqual(app.uploads, [[ITEM], [LATER]]);
  assert.deepEqual(app.abandoned, []);
});

test("an older list answer never replaces a newer one", async () => {
  const OTHER = { ...KB, id: "kb-2", name: "Old notes" };
  const answers: Array<(rows: Array<typeof KB>) => void> = [];
  const app = harness([KB], () => new Promise((resolve) => answers.push(resolve)));
  const openWith = app.open(null);
  answers.shift()!([KB, OTHER]);
  await openWith;
  assert.equal(app.rowCount, 2);

  app.openRow();
  await app.settle();
  app.back();
  const stale = answers.shift()!;
  await app.settle();
  app.openRow();
  await app.settle();
  app.back();
  answers.shift()!([KB]);
  await app.settle();
  stale([KB, OTHER]);
  await app.settle();
  assert.equal(app.rowCount, 1);
});

test("a failed progress poll still schedules the next one", async () => {
  const embedding = { ...KB, documentCount: 2, indexedCount: 1, indexingCount: 1 };
  const answers = [
    async () => [embedding],
    async () => {
      throw new Error("network");
    },
    async () => [{ ...embedding, indexedCount: 2, indexingCount: 0 }],
  ];
  let calls = 0;
  const realTimeout = window.setTimeout;
  window.setTimeout = ((fn: () => void) => realTimeout(fn, 0)) as typeof window.setTimeout;
  try {
    const app = harness([KB], () => (answers[Math.min(calls++, answers.length - 1)])());
    await app.open(null);
    for (let i = 0; i < 6 && calls < 3; i++) await app.settle();
    assert.equal(calls, 3);
  } finally {
    window.setTimeout = realTimeout;
  }
});
