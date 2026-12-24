// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as sourceFolderCopy from "../src/features/rag/components/source-folder-copy.ts";
import { isLinkedFolderManaged, terminalJobStatus } from "../src/features/rag/types/rag.ts";
import type {
  IndexJob,
  JobEvent,
  RagDocument,
} from "../src/features/rag/types/rag.ts";
import type { RagDocumentScope } from "../src/features/rag/components/use-rag-documents.ts";

globalThis.window ??= new EventTarget() as unknown as Window & typeof globalThis;

type ScopeOverride =
  | RagDocumentScope
  | Promise<RagDocumentScope | null>
  | (() => Promise<RagDocumentScope | null>);
type Hook = {
  documents: RagDocument[];
  uploading: boolean;
  hasIndexing: boolean;
  upload: (files: File[], scope?: ScopeOverride) => Promise<void>;
  retry: (documentId: string) => Promise<void>;
  canRetry: (documentId: string) => boolean;
  refresh: (opts?: { quiet?: boolean }) => Promise<boolean>;
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}
const flush = () => new Promise<void>((resolve) => setImmediate(resolve));

function harness(
  options: {
    filename?: string;
    events?: (jobId: string, signal?: AbortSignal) => AsyncGenerator<JobEvent>;
    getJob?: () => Promise<IndexJob>;
    list?: () => Promise<RagDocument[]>;
    /** This many uploads are refused before one goes through. */
    failUploads?: number;
    failDeletes?: boolean;
    scope?: RagDocumentScope;
    keepFailed?: boolean;
    api?: Record<string, unknown>;
  } = {},
) {
  let refusals = options.failUploads ?? 0;
  const slots: unknown[] = [];
  const effects: Array<() => void> = [];
  let cursor = 0;
  const errors: string[] = [];
  const infos: string[] = [];
  const uploads: string[] = [];
  const uploaded = {
    documentId: "doc",
    jobId: "job",
    filename: options.filename ?? "report.pdf",
  };
  const lister = options.list ?? (async () => []);
  let scope: RagDocumentScope | null = options.scope ?? {
    type: "thread",
    threadId: "thread",
  };
  const react = {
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
          slots[index] = typeof next === "function" ? next(slots[index]) : next;
        },
      ];
    },
    useCallback(fn: unknown) {
      return fn;
    },
    useEffect(effect: () => void | (() => void), deps: unknown[]) {
      const index = cursor++;
      const previous = slots[index] as
        { deps: unknown[]; cleanup?: () => void } | undefined;
      if (previous && deps.every((dep, i) => Object.is(dep, previous.deps[i])))
        return;
      effects.push(() => {
        previous?.cleanup?.();
        slots[index] = { deps, cleanup: effect() };
      });
    },
  };
  const { useRagDocuments: runHook } = loadWithStubs<{
    useRagDocuments: (
      scope: RagDocumentScope | null,
      lister: () => Promise<RagDocument[]>,
      options?: { keepFailed?: boolean },
    ) => Hook;
  }>(
    new URL(
      "../src/features/rag/components/use-rag-documents.ts",
      import.meta.url,
    ),
    {
      react,
      "@/features/native-intents": {},
      // No desktop update is running in these: every failure here is a real one and must report.
      "@/lib/desktop-update-activity": {
        isBackendDownForDesktopUpdate: () => false,
        isSilencedDesktopUpdateFailure: () => false,
      },
      "@/lib/toast": {
        toast: {
          error: (message: string) => errors.push(message),
          info: (message: string) => infos.push(message),
          warning: (message: string) => infos.push(message),
        },
      },
      "../types/rag": { isLinkedFolderManaged, terminalJobStatus },
      "./source-folder-copy": sourceFolderCopy,
      "../api/rag-availability": {
        useRagAvailabilityStore: {
          getState: () => ({ isUnavailable: () => false }),
        },
      },
      "./vision-overrides": { resolveVisionOverrides: async () => ({}) },
      "../api/rag-api": {
        uploadThreadDocument: async (threadId: string) => {
          if (refusals > 0) {
            refusals -= 1;
            throw new Error("Server busy");
          }
          uploads.push(threadId);
          return uploaded;
        },
        deleteDocument: async () => {
          if (options.failDeletes) throw new Error("Server busy");
        },
        noteProjectWork: () => undefined,
        streamJobEvents:
          options.events ??
          async function* () {
            yield { type: "complete", num_chunks: 10 } as JobEvent;
          },
        getJob:
          options.getJob ??
          (async () => ({ status: "completed", numChunks: 10 })),
        ...options.api,
      },
    },
  );
  return {
    errors,
    infos,
    uploads,
    setScope(next: RagDocumentScope | null) {
      scope = next;
    },
    render() {
      cursor = 0;
      const result = runHook(scope, lister, { keepFailed: options.keepFailed });
      for (const effect of effects.splice(0)) effect();
      return result;
    },
    dispose() {
      for (const slot of slots) (slot as { cleanup?: () => void })?.cleanup?.();
    },
  };
}

function report(filename = "report.pdf") {
  return new File(["report"], filename, { lastModified: 1 });
}

for (const extension of [
  "pdf",
  "txt",
  "md",
  "markdown",
  "docx",
  "html",
  "htm",
]) {
  const filename = `report.${extension}`;
  test(`reselecting an attached ${extension} skips chat creation and duplicate toasts`, async () => {
    const app = harness({ filename });
    try {
      let hook = app.render();
      await flush();
      await hook.upload([report(filename)]);
      await flush();
      hook = app.render();
      assert.equal(hook.documents[0]?.status, "completed");
      let initialized = 0;
      await hook.upload([report(filename)], async () => {
        initialized += 1;
        throw new Error("Thread was not persisted");
      });
      await flush();
      assert.equal(initialized, 0);
      assert.equal(app.uploads.length, 1);
      assert.deepEqual(app.errors, []);
      assert.deepEqual(app.infos, []);
      assert.equal(app.render().documents.length, 1);
    } finally {
      app.dispose();
    }
  });

  test(`chat initialization failure removes the ${extension} chip and reports once`, async () => {
    const app = harness({ filename });
    try {
      const hook = app.render();
      await flush();
      await hook.upload([report(filename)], async () => {
        throw new Error("Thread deleted");
      });
      assert.deepEqual(app.errors, ["Couldn't attach documents"]);
      assert.deepEqual(app.uploads, []);
      assert.deepEqual(app.render().documents, []);
      assert.equal(app.render().uploading, false);
    } finally {
      app.dispose();
    }
  });
}

test("failed scope resolution cannot upload into the previous chat", async () => {
  const app = harness();
  try {
    const hook = app.render();
    await flush();
    await hook.upload([report()], Promise.resolve(null));
    assert.deepEqual(app.uploads, []);
    assert.deepEqual(app.errors, ["Couldn't attach documents"]);
  } finally {
    app.dispose();
  }
});

test("an ended event stream keeps the file indexing until the job completes", async () => {
  const completion = deferred<IndexJob>();
  let reads = 0;
  const app = harness({
    events: async function* () {
      yield { type: "progress", progress: 0.4, stage: "captioning" };
    },
    getJob: async () => {
      reads += 1;
      return reads === 1
        ? { id: "job", documentId: "doc", status: "running", progress: 0.4 }
        : completion.promise;
    },
  });
  try {
    const hook = app.render();
    await flush();
    await hook.upload([report()]);
    await flush();
    assert.equal(app.render().documents[0]?.status, "running");
    assert.equal(app.render().hasIndexing, true);
    assert.equal(reads, 2);
    completion.resolve({
      id: "job",
      documentId: "doc",
      status: "completed",
      numChunks: 12,
    });
    await flush();
    assert.equal(app.render().documents[0]?.status, "completed");
    assert.equal(app.render().documents[0]?.numChunks, 12);
    assert.equal(app.render().hasIndexing, false);
  } finally {
    app.dispose();
  }
});

test("an original job failure is preserved after its event stream ends", async () => {
  let reads = 0;
  const app = harness({
    events: async function* () {},
    getJob: async () => ({
      id: "job",
      documentId: "doc",
      status: ++reads === 1 ? "running" : "failed",
      error: "Invalid PDF",
    }),
  });
  try {
    const hook = app.render();
    await flush();
    await hook.upload([report()]);
    await flush();
    // The failed row stays, with its reason, so it can be retried or removed.
    const after = app.render();
    assert.deepEqual(
      after.documents.map(({ id, status, error }) => ({ id, status, error })),
      [{ id: "doc", status: "failed", error: "Invalid PDF" }],
    );
    assert.equal(after.canRetry("doc"), true);
    assert.deepEqual(app.errors, ["Couldn't index report.pdf"]);
  } finally {
    app.dispose();
  }
});

test("a refresh that lists the failure first keeps the row retryable", async () => {
  let listed = false;
  let release = () => {};
  const polled = new Promise<void>((resolve) => {
    release = resolve;
  });
  const app = harness({
    events: async function* () {},
    // The job poll answers only after the list has already reported the failure.
    getJob: async () => {
      await polled;
      return { id: "job", documentId: "doc", status: "failed", error: "Invalid PDF" };
    },
    list: async () =>
      listed
        ? ([{ id: "doc", filename: "report.pdf", status: "failed", error: "Invalid PDF" }] as unknown as RagDocument[])
        : [],
  });
  try {
    let hook = app.render();
    await flush();
    const uploading = hook.upload([report()]);
    await flush();
    listed = true;
    await app.render().refresh({ quiet: true });
    await flush();
    release();
    await uploading;
    await flush();
    hook = app.render();
    assert.deepEqual(
      hook.documents.map(({ id, status }) => ({ id, status })),
      [{ id: "doc", status: "failed" }],
    );
    assert.equal(hook.canRetry("doc"), true);
  } finally {
    app.dispose();
  }
});

test("a refused upload stays as a failed chip and Retry sends the same file again", async () => {
  const app = harness({ failUploads: 1 });
  try {
    let hook = app.render();
    await flush();
    await hook.upload([report()]);
    await flush();
    hook = app.render();
    const failed = hook.documents[0];
    assert.equal(failed?.status, "failed");
    assert.equal(failed?.error, "Server busy");
    assert.equal(hook.canRetry(failed!.id), true);
    assert.deepEqual(app.errors, ["Couldn't upload report.pdf"]);

    await hook.retry(failed!.id);
    await flush();
    hook = app.render();
    assert.deepEqual(app.uploads, ["thread"]);
    assert.deepEqual(
      hook.documents.map(({ id, status }) => ({ id, status })),
      [{ id: "doc", status: "completed" }],
    );
  } finally {
    app.dispose();
  }
});

test("a retry whose delete fails keeps the failed row retryable and uploads nothing", async () => {
  let reads = 0;
  const app = harness({
    failDeletes: true,
    events: async function* () {},
    getJob: async () => ({
      id: "job",
      documentId: "doc",
      status: ++reads === 1 ? "running" : "failed",
      error: "Invalid PDF",
    }),
  });
  try {
    let hook = app.render();
    await flush();
    await hook.upload([report()]);
    await flush();
    hook = app.render();
    await hook.retry("doc");
    await flush();
    hook = app.render();
    assert.deepEqual(app.uploads, ["thread"], "no second upload beside the undeleted one");
    assert.equal(hook.documents[0]?.status, "failed");
    assert.equal(hook.canRetry("doc"), true);
  } finally {
    app.dispose();
  }
});

test("an upload begun without a scope stops at the chat the user left", async () => {
  const app = harness();
  try {
    app.setScope(null);
    let hook = app.render();
    await flush();
    const materialized = deferred<RagDocumentScope>();
    const pending = hook.upload([report()], async () => materialized.promise);
    await flush();
    app.setScope({ type: "thread", threadId: "other" });
    hook = app.render();
    await flush();
    materialized.resolve({ type: "thread", threadId: "abandoned" });
    await pending;
    await flush();
    assert.deepEqual(app.uploads, [], "posted into a chat the user had left");
    assert.deepEqual(app.render().documents, []);
  } finally {
    app.dispose();
  }
});

test("a new chat's id committed after its upload finished keeps tracking the job", async () => {
  const indexed = deferred<void>();
  let done = false;
  let signal: AbortSignal | undefined;
  const app = harness({
    list: async () => [
      {
        id: "doc",
        threadId: "thread",
        filename: "report.pdf",
        status: done ? "completed" : "running",
        managed: false,
        numChunks: done ? 10 : 0,
      },
    ],
    events: async function* (_jobId, streamSignal) {
      signal = streamSignal;
      yield { type: "progress", progress: 0.4, stage: "captioning" };
      await new Promise<void>((resolve, reject) => {
        indexed.promise.then(resolve);
        streamSignal?.addEventListener("abort", () =>
          reject(new DOMException("Fetch is aborted", "AbortError")),
        );
      });
      done = true;
      yield { type: "complete", num_chunks: 10 };
    },
  });
  try {
    app.setScope(null);
    let hook = app.render();
    await flush();
    // React commits the id late: the POST has returned before the scope change reaches the hook.
    await hook.upload([report()], async () => ({
      type: "thread",
      threadId: "thread",
    }));
    await flush();
    assert.equal(app.render().uploading, false);
    assert.equal(signal?.aborted, false, "the job was never tracked");
    app.setScope({ type: "thread", threadId: "thread" });
    hook = app.render();
    await flush();
    assert.equal(
      signal?.aborted,
      false,
      "the scope arriving for the new chat aborted its own upload's job",
    );
    indexed.resolve();
    await flush();
    await flush();
    hook = app.render();
    assert.equal(hook.documents[0]?.status, "completed");
    assert.equal(hook.hasIndexing, false);
    assert.deepEqual(app.errors, []);
  } finally {
    app.dispose();
  }
});

test("leaving a new chat for another one after its upload finished drops the job", async () => {
  let signal: AbortSignal | undefined;
  const app = harness({
    events: async function* (_jobId, streamSignal) {
      signal = streamSignal;
      yield { type: "progress", progress: 0.4, stage: "captioning" };
      await new Promise<void>((_resolve, reject) => {
        streamSignal?.addEventListener("abort", () =>
          reject(new DOMException("Fetch is aborted", "AbortError")),
        );
      });
    },
  });
  try {
    app.setScope(null);
    let hook = app.render();
    await flush();
    await hook.upload([report()], async () => ({
      type: "thread",
      threadId: "thread",
    }));
    await flush();
    assert.equal(signal?.aborted, false, "the job was never tracked");
    app.setScope({ type: "thread", threadId: "other" });
    hook = app.render();
    await flush();
    await flush();
    hook = app.render();
    assert.equal(
      signal?.aborted,
      true,
      "the new chat's job kept streaming into the chat the user opened",
    );
    assert.deepEqual(hook.documents, []);
    assert.equal(hook.hasIndexing, false);
    assert.deepEqual(app.errors, []);
  } finally {
    app.dispose();
  }
});

test("a scope passed to an unscoped hook keeps its job when that scope commits late", async () => {
  const indexed = deferred<void>();
  let signal: AbortSignal | undefined;
  const app = harness({
    events: async function* (_jobId, streamSignal) {
      signal = streamSignal;
      yield { type: "progress", progress: 0.4, stage: "captioning" };
      await new Promise<void>((resolve, reject) => {
        indexed.promise.then(resolve);
        streamSignal?.addEventListener("abort", () =>
          reject(new DOMException("Fetch is aborted", "AbortError")),
        );
      });
      yield { type: "complete", num_chunks: 10 };
    },
  });
  try {
    app.setScope(null);
    let hook = app.render();
    await flush();
    // The hook's own scope is still null on the render that starts the upload.
    await hook.upload([report()], { type: "thread", threadId: "thread" });
    await flush();
    assert.equal(signal?.aborted, false, "the job was never tracked");
    app.setScope({ type: "thread", threadId: "thread" });
    hook = app.render();
    await flush();
    assert.equal(
      signal?.aborted,
      false,
      "the passed scope committing late aborted its own upload's job",
    );
    indexed.resolve();
    await flush();
    await flush();
    assert.deepEqual(app.errors, []);
  } finally {
    app.dispose();
  }
});

function knowledgeBase(list: () => Promise<RagDocument[]>) {
  const counts = new Map<string, number>();
  const upload = deferred<{ documentId: string; jobId: string; filename: string }>();
  const api = {
    KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT: "kb-uploads",
    knowledgeBaseUploadCount: (kbId: string) => counts.get(kbId) ?? 0,
    noteKnowledgeBaseUpload(kbId: string, delta: number) {
      counts.set(kbId, (counts.get(kbId) ?? 0) + delta);
      window.dispatchEvent(new CustomEvent("kb-uploads", { detail: { kbId } }));
    },
    uploadKnowledgeBaseDocument: () => upload.promise,
  };
  const watch = (kbId: string) =>
    harness({ scope: { type: "kb", kbId }, list, api });
  return {
    watch,
    finishUpload: () =>
      upload.resolve({ documentId: "doc", jobId: "job", filename: "report.pdf" }),
  };
}

const kbRow = (status: RagDocument["status"]) =>
  [{ id: "doc", filename: "report.pdf", status }] as RagDocument[];

test("a knowledge base upload holds every composer on that KB until its row is listed", async () => {
  let list = deferred<RagDocument[]>();
  const kb = knowledgeBase(() => list.promise);
  const manager = kb.watch("kb-x");
  const chat = kb.watch("kb-x");
  const other = kb.watch("kb-y");
  try {
    for (const app of [manager, chat, other]) app.render();
    list.resolve([]);
    await flush();
    assert.equal(chat.render().hasIndexing, false);

    list = deferred();
    const upload = manager.render().upload([report()]);
    await flush();
    assert.equal(chat.render().hasIndexing, true, "no row yet");
    kb.finishUpload();
    await upload;
    await flush();
    assert.equal(chat.render().hasIndexing, true, "the list has not caught up");
    assert.equal(other.render().hasIndexing, false);

    list.resolve(kbRow("running"));
    await flush();
    assert.equal(chat.render().hasIndexing, true, "still indexing");
    list = deferred();
    list.resolve(kbRow("completed"));
    await chat.render().refresh({ quiet: true });
    assert.equal(chat.render().hasIndexing, false);
  } finally {
    for (const app of [manager, chat, other]) app.dispose();
  }
});

test("a knowledge base list that keeps failing after an upload stops holding the send", async (t) => {
  let fail = false;
  const kb = knowledgeBase(async () => {
    if (fail) throw new Error("backend unreachable");
    return [];
  });
  const manager = kb.watch("kb-x");
  const chat = kb.watch("kb-x");
  try {
    manager.render();
    chat.render();
    await flush();
    const upload = manager.render().upload([report()]);
    await flush();
    t.mock.timers.enable({ apis: ["setTimeout"] });
    fail = true;
    kb.finishUpload();
    await upload;
    await flush();
    assert.equal(chat.render().hasIndexing, true);
    for (let round = 0; round < 10; round += 1) {
      for (let i = 0; i < 5; i += 1) await flush();
      t.mock.timers.runAll();
    }
    assert.equal(chat.render().hasIndexing, false);
  } finally {
    manager.dispose();
    chat.dispose();
  }
});

const KB_SCOPE = { type: "kb", kbId: "kb" } as const;
const kbApi = {
  KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT: "kb-uploads",
  knowledgeBaseUploadCount: () => 0,
};
const row = (doc: Partial<RagDocument>) => ({ filename: "scan.pdf", managed: false, ...doc }) as RagDocument;

test("files that failed earlier are listed where files are managed, and only there", async () => {
  const list = async () => [
    row({ id: "bad", status: "failed", error: "No text could be extracted" }),
    // Its linked folder reports it.
    row({ id: "synced", status: "failed", linkedFolderId: "folder" }),
    row({ id: "good", status: "completed" }),
  ];
  for (const keepFailed of [true, false]) {
    const app = harness({ list, keepFailed, scope: KB_SCOPE, api: kbApi });
    try {
      app.render();
      await flush();
      const hook = app.render();
      assert.deepEqual(
        hook.documents.map((doc) => doc.id),
        keepFailed ? ["bad", "good"] : ["good"],
      );
      assert.equal(hook.canRetry("bad"), keepFailed);
      assert.equal(hook.canRetry("good"), false);
    } finally {
      app.dispose();
    }
  }
});

test("a file with unread pages is read again in place, and stays listed when that fails", async () => {
  const old = row({ id: "old", status: "completed", numChunks: 4, unreadPages: [2] });
  const second = deferred<IndexJob>();
  const retried: string[] = [];
  let listed = [old];
  const app = harness({
    keepFailed: true,
    scope: KB_SCOPE,
    list: async () => listed,
    events: async function* () {},
    getJob: async () => second.promise,
    api: {
      ...kbApi,
      retryDocument: async (id: string) => {
        retried.push(id);
        listed = [row({ id: "new", status: "running" }), old];
        return { documentId: "new", jobId: "job", filename: "scan.pdf" };
      },
    },
  });
  const ids = () => app.render().documents.map(({ id, status }) => [id, status]);
  try {
    app.render();
    await flush();
    assert.equal(app.render().canRetry("old"), true);
    await app.render().retry("old");
    await app.render().refresh({ quiet: true });
    assert.deepEqual(retried, ["old"]);
    assert.deepEqual(ids(), [["new", "running"]]);
    listed = [row({ id: "new", status: "failed", error: "gone" }), old];
    second.resolve({ id: "job", documentId: "new", status: "failed", error: "gone" });
    await flush();
    await flush();
    assert.deepEqual(ids(), [
      ["new", "failed"],
      ["old", "completed"],
    ]);
  } finally {
    app.dispose();
  }
});

test("a refused second read puts the file back as it was and says why", async () => {
  const app = harness({
    keepFailed: true,
    scope: KB_SCOPE,
    list: async () => [row({ id: "bad", status: "failed", error: "No text could be extracted" })],
    api: {
      ...kbApi,
      retryDocument: async () => {
        throw new Error("The uploaded copy is gone. Upload the file again.");
      },
    },
  });
  try {
    app.render();
    await flush();
    await app.render().retry("bad");
    const [doc] = app.render().documents;
    assert.equal(doc?.status, "failed");
    assert.equal(doc?.error, "No text could be extracted");
    assert.deepEqual(app.errors, ["Couldn't read scan.pdf again"]);
  } finally {
    app.dispose();
  }
});

test("pages left out of an indexed file are named once it is ready", async () => {
  const app = harness({
    events: async function* () {
      yield { type: "complete", num_chunks: 3, unread_pages: [1, 4] };
    },
  });
  try {
    const hook = app.render();
    await flush();
    await hook.upload([report()]);
    await flush();
    assert.deepEqual(app.render().documents[0]?.unreadPages, [1, 4]);
    assert.deepEqual(app.infos, ["report.pdf: Pages 1 and 4 are only pictures and were not read"]);
  } finally {
    app.dispose();
  }
});
