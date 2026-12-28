// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as ragSourceUtils from "../src/features/chat/utils/rag-source.ts";
import * as sourceFolderCopy from "../src/features/rag/components/source-folder-copy.ts";
import * as sourceDropPolicy from "../src/features/rag/components/source-drop-policy.ts";
import {
  loadWithStubs,
  stubJsxRuntime,
  type StubElement,
} from "./helpers/module-stubs.ts";

const ID = "__LOCALID_attachment";
const SAVED_ID = "saved-target";
const OUTGOING_ID = "__LOCALID_outgoing";
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));
type Scope = { type: "thread"; threadId: string };

type AnnouncedRow = {
  id: string;
  projectId?: string | null;
  updatedAt?: number;
  modifiedAt?: number | null;
};

function harness(
  options: {
    propId?: string | null;
    initialized?: boolean;
    missing?: boolean;
    temporary?: boolean;
    persist?: Promise<void>;
    itemId?: string;
    storedIds?: string[];
    row?: AnnouncedRow;
    ragSource?: ragSourceUtils.RagSource;
  } = {},
) {
  let initialized = options.initialized ?? false;
  let incognito = false;
  let initializeCalls = 0;
  let pendingCleared = false;
  let nativePending = false;
  let cursor = 0;
  const slots: unknown[] = [];
  const effects: Array<() => void> = [];
  const cleanups: Array<() => void> = [];
  const uploads: Scope[] = [];
  const uploadedNames: string[] = [];
  const errors: string[] = [];
  const toasts: Array<{
    title: string;
    data: { duration?: number; action?: { label: string; onClick: () => void } };
  }> = [];
  const dismissed: number[] = [];
  const adopted: string[] = [];
  let threadReads = 0;
  const announce: Array<(detail: { thread?: AnnouncedRow }) => void> = [];
  const scopes: unknown[] = [];
  const itemId = options.itemId ?? ID;
  const storedIds = new Set(options.storedIds ?? []);
  const state = {
    ragEnabled: true,
    ragPanelHidden: false,
    setRagPanelHidden() {},
    setRagPanelFileCount() {},
    ragSource: options.ragSource ?? { type: "thread" },
    activeProjectId: null,
    projectAttachmentTarget: "thread",
    projectAttachmentTargetByThread: {},
    adoptPendingProjectAttachmentTarget: (id: string) => adopted.push(id),
    clearPendingProjectAttachmentTarget() { pendingCleared = true; },
  };
  const store = Object.assign(
    (select: (s: typeof state) => unknown) => select(state),
    {
      getState: () => state,
    },
  );
  const item = {
    getState: () => ({
      id: itemId,
      remoteId: initialized ? itemId : undefined,
      status: initialized ? "regular" : "new",
    }),
    initialize: async () => {
      initializeCalls++;
      await Promise.resolve();
      initialized = true;
      incognito = options.temporary ?? false;
      return { remoteId: itemId };
    },
  };
  const nativeState = {
    pendingAttachments: {},
    takeAttachments: () => {
      nativePending = false;
      return [
        {
          path: {
            token: "native-docx",
            sizeBytes: 20,
            modifiedMs: 1,
            expiresAtMs: Date.now() + 900_000,
          },
          displayLabel: "report.docx",
        },
      ];
    },
  };
  let pickedFiles: ((files: File[]) => void) | null = null;
  let pickerAccept = "";
  const nativeStore = Object.assign(() => nativePending, {
    getState: () => nativeState,
  });
  const { ThreadDocumentsBar } = loadWithStubs<{
    ThreadDocumentsBar: (props: { threadId: string | null; focused: boolean }) => StubElement;
  }>(
    new URL(
      "../src/features/rag/components/thread-documents-bar.tsx",
      import.meta.url,
    ),
    {
      react: {
        useRef(value: unknown) {
          const index = cursor++;
          slots[index] ??= { current: value };
          return slots[index];
        },
        useState(value: unknown) {
          const index = cursor++;
          if (!(index in slots)) slots[index] = value;
          return [
            slots[index],
            (next: unknown) => {
              slots[index] =
                typeof next === "function"
                  ? (next as (previous: unknown) => unknown)(slots[index])
                  : next;
            },
          ];
        },
        createContext: (value: unknown) => ({ Provider: () => null, value }),
        useContext: (context: { value: unknown }) => context.value,
        useCallback: (fn: unknown) => fn,
        useMemo: (fn: () => unknown) => fn(),
        useEffect(effect: () => void, deps: unknown[]) {
          const index = cursor++;
          const previous = slots[index] as unknown[] | undefined;
          if (previous && deps.every((dep, i) => Object.is(dep, previous[i])))
            return;
          slots[index] = deps;
          effects.push(effect);
        },
      },
      "react/jsx-runtime": stubJsxRuntime(),
      "@hugeicons/react": {},
      "@hugeicons/core-free-icons": {},
      "@/lib/folder-icons": {},
      "@/lib/hugeicons-derived": {},
      "lucide-react": {},
      "@/lib/tick-icon": {},
      "@/lib/open-file-picker": {
        openFilePicker: (accept: string, onFiles: (files: File[]) => void) => {
          pickerAccept = accept;
          pickedFiles = onFiles;
        },
      },
      "@/components/assistant-ui/attachment": {},
      "@/components/assistant-ui/attachment-card-preview": {},
      "@/components/assistant-ui/attachment-document-dialog": {},
      "./rag-document-trigger": {},
      "@/components/file-viewer": {},
      "@/components/ui/tooltip": {},
      "@/components/ui/spinner": {},
      "@/lib/chevron-icons": {},
      "@assistant-ui/react": {
        useAui: () => ({ threadListItem: () => item }),
        useAuiState: (select: (s: { threadListItem: { id: string } }) => unknown) =>
          select({ threadListItem: { id: itemId } }),
      },
      "@/lib/utils": { cn: () => "" },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: store,
        readPendingAttachmentTargetClaim: () => null,
      },
      "@/features/chat/stores/chat-preferences-store": {
        useChatPreferencesStore: (
          select: (s: { filesPanelCollapsed: boolean; setFilesPanelCollapsed: () => void }) => unknown,
        ) => select({ filesPanelCollapsed: false, setFilesPanelCollapsed: () => {} }),
      },
      "@/features/chat/utils/rag-source": ragSourceUtils,
      "@/features/chat/hooks/use-rag-tool-disabled": {
        useRagToolDisabled: () => false,
      },
      "@/features/chat": {
        setChatUploads() {},
        chatHistoryClearBoundary: { capture: () => 0 },
        ChatThreadDeletedError: class extends Error {},
        isThreadIncognito: () => incognito,
        isPastedTextFile: () => false,
        annotationsOfFile: () => null,
        getStoredChatThread: async () => {
          threadReads += 1;
          return options.row;
        },
        subscribeChatHistoryUpdated: (listener: (typeof announce)[number]) => {
          announce.push(listener);
          return () => {
            announce.splice(announce.indexOf(listener), 1);
          };
        },
        ensureStoredChatThread: async (threadId: string) => {
          if (storedIds.has(threadId)) return { id: threadId };
          if (!initialized || options.missing) return undefined;
          await options.persist;
          return threadId === itemId ? { id: itemId } : undefined;
        },
      },
      "@/features/native-intents": {
        useNativeAttachmentTargetKey: () => ID,
        useNativeIntentStore: nativeStore,
      },
      "@/lib/toast": {
        toast: Object.assign(
          (title: string, data: (typeof toasts)[number]["data"]) =>
            toasts.push({ title, data }) - 1,
          {
            error: (message: string) => errors.push(message),
            dismiss: (id: number) => dismissed.push(id),
          },
        ),
      },
      "@/components/ui/dropdown-menu": {},
      "@/components/ui/alert-dialog": {},
      "../api/rag-api": {
        listKnowledgeBases: async () => [{ id: "kb-1", name: "Product docs" }],
        subscribeKnowledgeBasesChanged: () => () => {},
      },
      "../api/rag-availability": {
        useRagAvailabilityStore: (
          select: (s: { isUnavailable: () => boolean }) => unknown,
        ) => select({ isUnavailable: () => false }),
      },
      "../types/rag": {},
      "./source-drop-policy": sourceDropPolicy,
      "./use-source-drop": {},
      "./use-upload-queue": {
        useUploadQueue: (run: (items: unknown[]) => void) => ({
          enqueue: run,
          queued: 0,
        }),
      },
      "./linked-folder-groups": {
        groupByLinkedFolder: (docs: unknown[]) => ({ loose: docs, folders: [] }),
        useLinkedFolderNames: () => new Map(),
      },
      "./source-folder-copy": sourceFolderCopy,
      "./document-status-chip": {},
      "./knowledge-base-dialog": { KnowledgeBaseDialog: "KnowledgeBaseDialog" },
      "./source-file": {
        asViewerFile: (file: File) => file,
        fetchSourceFile: async () => null,
        isViewableSource: () => false,
      },
      "./staged-source": { EXPIRY_GRACE_MS: 30_000 },
      "./use-rag-documents": {
        uploadItemFromIntent: (intent: {
          path: { token: string };
          displayLabel: string;
        }) => ({
          kind: "native",
          token: intent.path.token,
          name: intent.displayLabel,
        }),
        useRagDocuments: (scope: unknown) => ({
          ...(scopes.push(scope), {}),
          documents: [],
          uploading: false,
          hasIndexing: false,
          loading: false,
          upload: async (
            items: Array<{ kind: "file"; file: File } | { kind: "native"; name: string }>,
            resolve: () => Promise<Scope>,
          ) => {
            try {
              uploads.push(await resolve());
              uploadedNames.push(...items.map((item) =>
                item.kind === "file" ? item.file.name : item.name,
              ));
            } catch (error) {
              errors.push((error as Error).message);
            }
          },
        }),
      },
    },
  );
  let tree: StubElement;
  function render(focused = true) {
    cursor = 0;
    tree = ThreadDocumentsBar({
      focused,
      threadId: options.propId === undefined ? ID : options.propId,
    });
    effects.splice(0).forEach((effect) => {
      const cleanup = (effect as () => unknown)();
      if (typeof cleanup === "function") cleanups.push(cleanup as () => void);
    });
  }
  function pick(files = [new File(["document"], "report.docx")]) {
    const addCard = findComponent(tree, "AddFilesCard")!;
    (addCard.props.onClick as () => void)();
    pickedFiles!(files);
  }
  return {
    render,
    pick,
    uploads,
    uploadedNames,
    get pickerAccept() {
      return pickerAccept;
    },
    errors,
    toasts,
    dismissed,
    adopted,
    get pendingCleared() { return pendingCleared; },
    unmount() {
      cleanups.splice(0).forEach((cleanup) => cleanup());
    },
    setRagSource(source: ragSourceUtils.RagSource) {
      state.ragSource = source;
    },
    get tree() {
      return tree;
    },
    drop() {
      nativePending = true;
      render();
    },
    get initializeCalls() {
      return initializeCalls;
    },
    get threadReads() {
      return threadReads;
    },
    get threadScope() { return scopes.at(-3); },
    get projectScopes() {
      return scopes.filter(
        (scope) => (scope as { type?: string } | null)?.type === "project",
      );
    },
    setActiveProjectId(projectId: string | null) {
      state.activeProjectId = projectId as never;
    },
    announce(thread: AnnouncedRow) {
      for (const listener of [...announce]) listener({ thread });
    },
  };
}

test("closing a saved pane leaves the pending draft's attachment destination alone", () => {
  for (const propId of [ID, null]) {
    const app = harness({ propId });
    app.render();
    app.unmount();
    assert.equal(app.pendingCleared, propId === null);
  }
});

for (const entry of ["picker", "native drop"] as const) {
  test(`${entry} initializes an empty chat even though it already has a local ID`, async () => {
    const app = harness();
    app.render();
    await flush();
    app.render(); // resolve the project lookup before native drops can drain
    if (entry === "picker") app.pick();
    else app.drop();
    await flush();
    assert.deepEqual(app.errors, []);
    assert.equal(app.initializeCalls, 1);
    assert.deepEqual(app.uploads, [{ type: "thread", threadId: ID }]);
    assert.deepEqual(app.adopted, [ID]);
  });
}

test("attachments still initialize a chat before its ID reaches the bar", async () => {
  const app = harness({ propId: null });
  app.render();
  app.pick();
  await flush();
  assert.deepEqual(app.errors, []);
  assert.equal(app.initializeCalls, 1);
  assert.equal(app.uploads[0]?.threadId, ID);
});

test("the chat RAG picker queues images and videos alongside documents", async () => {
  const app = harness({ propId: null });
  app.render();
  app.pick([
    new File(["image"], "PHOTO.PNG"),
    new File(["video"], "clip.mp4"),
    new File(["document"], "report.docx"),
    new File(["archive"], "archive.zip"),
  ]);
  await flush();
  assert.deepEqual(app.uploadedNames, ["PHOTO.PNG", "clip.mp4", "report.docx"]);
  assert.deepEqual(app.uploads, [{ type: "thread", threadId: ID }]);
  assert.deepEqual(app.errors, [`"archive.zip" can't be searched`]);
  for (const ext of sourceDropPolicy.RAG_MEDIA_SOURCE_EXTENSIONS) {
    assert.ok(app.pickerAccept.split(",").includes(ext), ext);
  }
});

test("a saved chat with a local ID is reused without initialization", async () => {
  const app = harness({ initialized: true });
  app.render();
  app.pick();
  await flush();
  assert.deepEqual(app.errors, []);
  assert.equal(app.initializeCalls, 0);
  assert.equal(app.uploads[0]?.threadId, ID);
});

test("navigation does not initialize the outgoing new item before a saved target switch lands", async () => {
  const app = harness({
    propId: SAVED_ID,
    itemId: OUTGOING_ID,
    storedIds: [SAVED_ID],
  });
  app.render();
  app.pick();
  await flush();
  assert.deepEqual(app.errors, []);
  assert.equal(app.initializeCalls, 0);
  assert.deepEqual(app.uploads, [{ type: "thread", threadId: SAVED_ID }]);
});

test("a missing initialized chat is still rejected instead of recreated", async () => {
  const app = harness({ initialized: true, missing: true });
  app.render();
  app.pick();
  await flush();
  assert.deepEqual(app.errors, [`Thread ${ID} was not persisted`]);
  assert.equal(app.initializeCalls, 0);
  assert.equal(app.uploads.length, 0);
});

test("overlapping attachments initialize once and wait for persistence", async () => {
  let persist!: () => void;
  const app = harness({
    persist: new Promise<void>((resolve) => {
      persist = resolve;
    }),
  });
  app.render();
  app.pick();
  app.pick();
  await flush();
  assert.equal(app.uploads.length, 0);
  assert.equal(app.initializeCalls, 1);
  persist();
  await flush();
  assert.deepEqual(app.errors, []);
  assert.equal(app.uploads.length, 2);
  assert.ok(app.uploads.every((scope) => scope.threadId === ID));
});

test("the chat's row is read once, however often the open project changes", async () => {
  const app = harness({ row: { id: ID, projectId: "p1" } });
  app.render();
  await flush();
  app.render();
  app.setActiveProjectId("p1");
  app.render();
  await flush();
  app.render();
  assert.equal(app.threadReads, 1);
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p1" });
});

test("a row announced on the history event moves the chat without another read", async () => {
  const app = harness({ row: { id: ID, projectId: "p1" } });
  app.render();
  await flush();
  app.render();
  app.announce({ id: ID, projectId: "p2" });
  app.render();
  assert.equal(app.threadReads, 1);
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p2" });
  app.announce({ id: "someone-else", projectId: "p3" });
  app.render();
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p2" });
});

test("announcements are ordered by the row's edit clock, not by message activity", async () => {
  const app = harness({ row: { id: ID, projectId: "p1", updatedAt: 9_000, modifiedAt: 100 } });
  app.render();
  await flush();
  app.render();
  app.announce({ id: ID, projectId: "p2", updatedAt: 5_000, modifiedAt: 200 });
  app.render();
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p2" }, "a move after a pruned message lowered updatedAt still lands");
  app.announce({ id: ID, projectId: "p1", updatedAt: 9_500, modifiedAt: 100 });
  app.render();
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p2" }, "a response written before the move cannot move it back");
  app.announce({ id: ID, projectId: "p3", modifiedAt: 300 });
  app.render();
  assert.deepEqual(app.projectScopes.at(-1), { type: "project", projectId: "p3" });
});

test("initialization tags a temporary chat before the persistence check", async () => {
  const app = harness({ temporary: true, missing: true });
  app.render();
  app.pick();
  await flush();
  assert.deepEqual(app.errors, []);
  assert.equal(app.initializeCalls, 1);
  assert.equal(app.uploads[0]?.threadId, ID);
});

function findElement(node: unknown, type: string): StubElement | undefined {
  if (Array.isArray(node)) {
    for (const child of node) {
      const hit = findElement(child, type);
      if (hit) return hit;
    }
    return undefined;
  }
  if (!node || typeof node !== "object" || !("props" in node)) return undefined;
  const element = node as StubElement;
  if (element.type === type) return element;
  return findElement(element.props.children, type);
}

function findComponent(node: unknown, name: string): StubElement | undefined {
  if (Array.isArray(node)) {
    for (const child of node) {
      const hit = findComponent(child, name);
      if (hit) return hit;
    }
    return undefined;
  }
  if (!node || typeof node !== "object" || !("props" in node)) return undefined;
  const element = node as StubElement;
  if (typeof element.type === "function" && element.type.name === name) return element;
  return findComponent(element.props.children, name);
}

function manageFiles(tree: StubElement): StubElement {
  const panel = findComponent(tree, "ChatFilesPanel")!;
  return panel.props.headerControls as StubElement;
}

function kbDialog(tree: StubElement): StubElement | undefined {
  return findElement(tree, "KnowledgeBaseDialog");
}

test("a parked document keeps indexing when its draft gets a saved id off focus", async () => {
  const options: { propId: string | null } = { propId: null };
  const app = harness(options);
  app.render();
  app.pick();
  await flush();
  app.render();
  options.propId = ID;
  app.render(false);
  assert.equal((app.threadScope as Scope | null)?.threadId, ID);
});

test("a pane never displays another chat's knowledge base before first focus", () => {
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render(false);
  assert.equal(findComponent(app.tree, "ChatFilesPanel"), undefined);
  app.render();
  assert.ok(findComponent(app.tree, "ChatFilesPanel"));
  app.render(false);
  assert.ok(findComponent(app.tree, "ChatFilesPanel"));
});

test("a native drop into a knowledge base chat offers to add the files to that knowledge base", async () => {
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render();
  await flush();
  app.render();
  app.drop();
  await flush();
  // Nothing goes to the thread: a thread upload would index somewhere this chat never reads.
  assert.deepEqual(app.uploads, []);
  assert.equal(app.initializeCalls, 0);
  assert.deepEqual(app.errors, []);
  assert.equal(kbDialog(app.tree)!.props.open, false);

  assert.equal(app.toasts.length, 1);
  const [{ title, data }] = app.toasts;
  assert.equal(title, 'Add "report.docx" to "Product docs"?');
  assert.equal(data.action?.label, "Add");
  assert.ok(data.duration! > 60_000, `duration ${data.duration}`);
  data.action!.onClick();
  app.render();
  const dialog = kbDialog(app.tree)!;
  assert.equal(dialog.props.open, true);
  assert.deepEqual(dialog.props.focus, {
    kbId: "kb-1",
    uploads: [{ kind: "native", token: "native-docx", name: "report.docx" }],
  });

  (dialog.props.onOpenChange as (open: boolean) => void)(false);
  app.render();
  assert.equal(kbDialog(app.tree)!.props.open, false);
});

test("the drop's Add still opens its knowledge base after the chat's source moves", async () => {
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render();
  await flush();
  app.render();
  app.drop();
  await flush();
  app.setRagSource({ type: "thread" });
  app.render();
  app.toasts[0].data.action!.onClick();
  app.render();
  const dialog = kbDialog(app.tree)!;
  assert.equal(dialog.props.open, true);
  assert.deepEqual(dialog.props.focus, {
    kbId: "kb-1",
    uploads: [{ kind: "native", token: "native-docx", name: "report.docx" }],
  });
  assert.deepEqual(app.uploads, []);
});

test("the knowledge base panel opens that knowledge base without uploading anything", () => {
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render();
  (manageFiles(app.tree).props.onClick as () => void)();
  app.render();
  const dialog = kbDialog(app.tree)!;
  assert.equal(dialog.props.open, true);
  assert.deepEqual(dialog.props.focus, { kbId: "kb-1" });
});

test("an open dialog keeps its place when deleting the active knowledge base moves the source", () => {
  // React keeps an instance only at the same type and position; moving the dialog would remount it.
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render();
  (manageFiles(app.tree).props.onClick as () => void)();
  app.render();
  const place = (tree: StubElement) => ({
    root: tree.type,
    first: (tree.props.children as StubElement[])[0]?.type,
  });
  const before = place(app.tree);
  app.setRagSource({ type: "thread" });
  app.render();
  assert.deepEqual(place(app.tree), before);
  assert.deepEqual(before, {
    root: Symbol.for("Fragment"),
    first: "KnowledgeBaseDialog",
  });
  assert.equal(kbDialog(app.tree)!.props.open, true);
});

test("leaving the chat dismisses a drop's offer, whose Add could no longer open anything", async () => {
  const app = harness({ ragSource: { type: "kb", kbId: "kb-1" } });
  app.render();
  await flush();
  app.render();
  app.drop();
  await flush();
  assert.equal(app.toasts.length, 1);
  assert.deepEqual(app.dismissed, []);
  app.unmount();
  assert.deepEqual(app.dismissed, [0]);
});
