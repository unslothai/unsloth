// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { readSrc } from "./helpers/kit.ts";
import * as droppedFolders from "../src/lib/dropped-folders.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as sourceFolderCopy from "../src/features/rag/components/source-folder-copy.ts";
import * as documentFailures from "../src/features/rag/lib/document-failures.ts";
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
  remove: (documentId: string) => Promise<boolean>;
  removeMany: (documentIds: string[]) => Promise<void>;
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
    session?: () => number;
    failDeletes?: boolean;
    scope?: RagDocumentScope;
    keepFailed?: boolean;
    vision?: () => Promise<object>;
    api?: Record<string, unknown>;
  } = {},
) {
  let refusals = options.failUploads ?? 0;
  const slots: unknown[] = [];
  const effects: Array<() => void> = [];
  let cursor = 0;
  const errors: string[] = [];
  const failed: string[] = [];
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
      options?: { keepFailed?: boolean; onFailed?: (filename: string) => void },
    ) => Hook;
  }>(
    new URL(
      "../src/features/rag/components/use-rag-documents.ts",
      import.meta.url,
    ),
    {
      react,
      "@/lib/dropped-folders": droppedFolders,
      "@/features/auth": { getAuthSessionEpoch: options.session ?? (() => 0) },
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
      "../lib/document-failures": documentFailures,
      "./source-folder-copy": sourceFolderCopy,
      "../api/rag-availability": {
        useRagAvailabilityStore: {
          getState: () => ({ isUnavailable: () => false }),
        },
      },
      "./vision-overrides": { resolveVisionOverrides: options.vision ?? (async () => ({})) },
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
        KNOWLEDGE_BASE_UPLOADS_CHANGED_EVENT: "kb-uploads",
        knowledgeBaseUploadCount: () => 0,
        noteKnowledgeBaseUpload: () => undefined,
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
    failed,
    infos,
    uploads,
    setScope(next: RagDocumentScope | null) {
      scope = next;
    },
    render() {
      cursor = 0;
      const result = runHook(scope, lister, {
        keepFailed: options.keepFailed,
        onFailed: (filename) => failed.push(filename),
      });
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
    assert.deepEqual(app.failed, ["report.pdf"]);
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

test("behind the first eight files being read, the list has the news and each file asks once", async () => {
  const running = { status: "running", progress: 0.2, stage: "parsing", error: null as string | null };
  const jobs = Array.from({ length: 30 }, () => ({ ...running }));
  const asked: string[] = [];
  let sent = 0;
  let withJobs = true;
  const app = harness({
    events: () => {
      throw new Error("RAG stream capacity reached");
    },
    list: async () =>
      jobs.map(({ status, progress, stage }, i) => ({
        id: `doc${i + 1}`,
        filename: `${i + 1}.pdf`,
        status,
        managed: false,
        ...(withJobs && status === "running" && { job: { stage, progress } }),
      })) as unknown as RagDocument[],
    api: {
      uploadThreadDocument: async () => {
        sent += 1;
        return { documentId: `doc${sent}`, jobId: `job${sent}`, filename: `${sent}.pdf` };
      },
      getJob: async (jobId: string) => {
        asked.push(jobId);
        return { id: jobId, documentId: jobId.replace("job", "doc"), ...jobs[Number(jobId.slice(3)) - 1] };
      },
    },
  });
  const row = (id: string) =>
    app.render().documents.find((doc) => doc.id === id) as RagDocument & { progress?: number; stage?: string };
  const nextRound = () => new Promise((resolve) => setTimeout(resolve, 1600));
  try {
    const hook = app.render();
    await flush();
    await hook.upload(Array.from({ length: 30 }, (_, i) => report(`${i + 1}.pdf`)));
    await flush();
    assert.equal(new Set(asked).size, 30);
    assert.equal(row("doc30").progress, 0.2);
    await app.render().refresh();
    const before = app.render().documents;
    asked.length = 0;
    await nextRound();
    assert.deepEqual(asked, Array.from({ length: 8 }, (_, i) => `job${i + 1}`));
    assert.equal(app.render().documents, before, "unchanged answers draw nothing");

    jobs[29] = { ...running, progress: 0.7, stage: "embedding" };
    await app.render().refresh();
    assert.deepEqual([row("doc30").progress, row("doc30").stage], [0.7, "embedding"]);
    withJobs = false;
    await app.render().refresh();
    assert.equal(row("doc30").progress, 0.7, "an older server's list leaves what is known");

    jobs[28] = { ...running, status: "failed", error: "bad file" };
    asked.length = 0;
    await app.render().refresh();
    await flush();
    assert.deepEqual(asked, ["job29"]);
    assert.deepEqual(app.errors, ["Couldn't index 29.pdf"]);
  } finally {
    // Leaving the page goes on asking until each file is done.
    for (const job of jobs) job.status = "completed";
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
    assert.deepEqual(app.failed, ["report.pdf"]);
    assert.deepEqual(app.errors, ["Couldn't index report.pdf"]);
  } finally {
    app.dispose();
  }
});

test("a slow running snapshot cannot undo a job failure or cancel a second send", async () => {
  const failed = deferred<void>();
  const stale = deferred<RagDocument[]>();
  let reads = 0;
  const doc = { id: "doc", filename: "report.pdf" };
  const app = harness({
    events: async function* () {
      await failed.promise;
      yield { type: "error", error: "Invalid PDF" };
    },
    list: async () => {
      if (++reads === 1) return [];
      if (reads === 2) return stale.promise;
      return [row({ ...doc, status: "failed" })];
    },
  });
  try {
    const hook = app.render();
    await flush();
    await hook.upload([report()]);
    const pending = hook.refresh({ quiet: true });
    failed.resolve();
    await flush();
    stale.resolve([row({ ...doc, status: "running" })]);
    await pending;
    const after = app.render();
    await after.refresh();
    assert.deepEqual(app.failed, ["report.pdf"]);
    assert.equal(after.hasIndexing, false);
  } finally {
    app.dispose();
  }
});

for (const late of ["upload", "job poll"]) {
  test(`a failure listed before the ${late} response reports once and stays retryable`, async () => {
    const release = deferred<void>();
    let listed = false;
    const app = harness({
      api: {
        uploadThreadDocument: async () => {
          if (late === "upload") await release.promise;
          return { documentId: "doc", jobId: "job", filename: "report.pdf" };
        },
      },
      events: async function* () {
        if (late === "upload") yield { type: "error", error: "Invalid PDF" };
      },
      getJob: async () => {
        await release.promise;
        return { id: "job", documentId: "doc", status: "failed", error: "Invalid PDF" };
      },
      list: async () => listed ? [row({ id: "doc", filename: "report.pdf", status: "failed" })] : [],
    });
    try {
      const hook = app.render();
      await flush();
      const uploading = hook.upload([report()]);
      await flush();
      listed = true;
      await app.render().refresh({ quiet: true });
      assert.deepEqual(app.failed, ["report.pdf"]);
      release.resolve();
      await uploading;
      await flush();
      const after = app.render();
      assert.deepEqual(app.failed, ["report.pdf"]);
      assert.deepEqual(
        after.documents.map(({ id, status }) => ({ id, status })),
        [{ id: "doc", status: "failed" }],
      );
      assert.equal(after.canRetry("doc"), true);
    } finally {
      app.dispose();
    }
  });
}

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
    assert.deepEqual(app.failed, ["report.pdf"]);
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

type Sent = { documentId: string; jobId: string; filename: string };

const five = () =>
  Array.from({ length: 5 }, (_, i) => new File([`note ${i}`], `note-${i}.txt`, { lastModified: i }));

async function leaveDuringUpload(
  scope: RagDocumentScope,
  options: {
    leave?: "unmount" | "switch";
    answer?: (file: string, index: number) => Sent | Promise<Sent>;
    afterFirst?: () => void;
    session?: () => number;
    getJob?: (jobId: string) => Promise<IndexJob>;
  } = {},
) {
  const sent: string[] = [];
  const gates: Array<() => void> = [];
  const send = async (id: string, file: File) => {
    const index = sent.push(`${id}/${file.name}`) - 1;
    await new Promise<void>((resolve) => gates.push(resolve));
    const { name } = file;
    return options.answer?.(name, index) ?? { documentId: name, jobId: name, filename: name };
  };
  const app = harness({
    scope,
    session: options.session,
    events: async function* () {
      yield { type: "progress", progress: 0.1 } as JobEvent;
      await new Promise(() => {});
    },
    api: {
      ...(options.getJob ? { getJob: options.getJob } : {}),
      uploadProjectDocument: send,
      uploadKnowledgeBaseDocument: send,
      uploadThreadDocument: send,
      projectWorkCount: () => 0,
      reconcileProjectFolderJobs: async () => {},
      subscribeProjectSourcesBroadcast: () => {},
      PROJECT_SOURCES_CHANGED_EVENT: "sources",
      PROJECT_WORK_CHANGED_EVENT: "work",
    },
  });
  const hook = app.render();
  await flush();
  const uploaded = hook.upload(five());
  await flush();
  assert.equal(app.render().documents.length, 5, "all five are listed at once");
  if (options.leave === "switch") {
    app.setScope(
      scope.type === "project"
        ? { type: "project", projectId: "other" }
        : scope.type === "kb"
          ? { type: "kb", kbId: "other" }
          : { type: "thread", threadId: "other" },
    );
    app.render();
  } else {
    app.dispose();
  }
  for (let i = 0; i < 12; i += 1) {
    gates.shift()?.();
    await flush();
    if (i === 0) options.afterFirst?.();
  }
  await uploaded;
  for (let i = 0; i < 6; i += 1) await flush();
  const { documents, uploading } = app.render();
  app.dispose();
  return { sent, errors: app.errors, documents, uploading };
}

for (const [scope, id] of [
  [{ type: "project", projectId: "p" }, "p"],
  [{ type: "kb", kbId: "k" }, "k"],
  [{ type: "thread", threadId: "t" }, "t"],
] as Array<[RagDocumentScope, string]>) {
  for (const leave of ["unmount", "switch"] as const) {
    test(`files added to a ${scope.type} are all uploaded after its page is left by ${leave}`, async () => {
      const { sent, errors, documents, uploading } = await leaveDuringUpload(scope, { leave });
      assert.deepEqual(sent, five().map((file) => `${id}/${file.name}`));
      assert.deepEqual(errors, []);
      if (leave === "switch") {
        assert.deepEqual(documents, [], "listed where they were not added");
        assert.equal(uploading, false);
      }
    });
  }
}

test("a file that is refused after its page was left is named, and the rest still go", async () => {
  const { sent, errors } = await leaveDuringUpload(
    { type: "project", projectId: "p" },
    {
      answer(name, index) {
        if (index === 2) throw new Error("File too large");
        return { documentId: name, jobId: name, filename: name };
      },
    },
  );
  assert.equal(sent.length, 5);
  assert.deepEqual(errors, ["Couldn't upload note-2.txt"]);
});

test("files that can't be read are named after their page was left", async () => {
  const unreadable = ["note-0.txt", "note-3.txt"];
  const { errors } = await leaveDuringUpload(
    { type: "project", projectId: "p" },
    {
      getJob: async (jobId) =>
        ({ status: unreadable.includes(jobId) ? "failed" : "completed" }) as IndexJob,
    },
  );
  assert.deepEqual(errors, unreadable.map((name) => `Couldn't index ${name}`));
});

test("an upload stops when the chat, project or knowledge base it was for is deleted", async () => {
  for (const status of [404, 409]) {
    const { sent, errors } = await leaveDuringUpload(
      { type: "thread", threadId: "t" },
      {
        answer(name, index) {
          if (index === 1) throw Object.assign(new Error("Chat not found"), { status });
          return { documentId: name, jobId: name, filename: name };
        },
      },
    );
    assert.deepEqual(sent, ["t/note-0.txt", "t/note-1.txt"]);
    assert.deepEqual(errors, []);
  }
});

test("an upload stops at sign-out and says nothing to the next account", async () => {
  let session = 1;
  const asked: string[] = [];
  const { sent, errors } = await leaveDuringUpload(
    { type: "thread", threadId: "t" },
    {
      session: () => session,
      afterFirst: () => (session += 1),
      getJob: async (jobId) => {
        if (session > 1) asked.push(jobId);
        return { status: "completed" } as IndexJob;
      },
    },
  );
  assert.deepEqual(sent, ["t/note-0.txt", "t/note-1.txt"].slice(0, sent.length));
  assert.ok(sent.length <= 2, "a file already on its way may finish");
  assert.deepEqual(asked, []);
  assert.deepEqual(errors, []);
});

test("an upload to a temporary chat stops when the chat is left", async () => {
  const { sent } = await leaveDuringUpload({ type: "thread", threadId: "t", temporary: true });
  assert.deepEqual(sent, ["t/note-0.txt"]);
});

test("a temporary chat left while its file is prepared uploads nothing", async () => {
  for (const temporary of [true, false]) {
    for (const fails of [true, false]) {
      const vision = deferred<object>();
      const scope = { type: "thread", threadId: "t", temporary } as const;
      const app = harness({
        scope,
        vision: async () => {
          await vision.promise;
          if (fails) throw new Error("Server busy");
          return {};
        },
      });
      const uploaded = app.render().upload([report()]);
      await flush();
      app.dispose();
      vision.resolve({});
      await uploaded;
      assert.deepEqual(app.uploads, temporary || fails ? [] : ["t"]);
      assert.deepEqual(app.errors, !temporary && fails ? ["Couldn't upload report.pdf"] : []);
    }
  }
});

test("a retried file of a temporary chat is cancelled like its first upload", async () => {
  const vision = deferred<object>();
  let prepared = 0;
  const app = harness({
    scope: { type: "thread", threadId: "t", temporary: true },
    vision: async () => (prepared++ ? vision.promise : {}),
    failUploads: 1,
  });
  await app.render().upload([report()]);
  const sent = app.uploads.length;
  const hook = app.render();
  const retried = hook.retry(hook.documents[0]!.id);
  await flush();
  assert.equal(prepared, 2);
  app.dispose();
  vision.resolve({});
  await retried;
  assert.equal(app.uploads.length, sent);
  assert.match(
    readSrc("features/rag/components/thread-documents-bar.tsx"),
    /temporary: isThreadIncognito\(effectiveThreadId\)/,
  );
});

test("a job that answers after sign-out says nothing to the next account", async () => {
  let session = 1;
  const job = deferred<IndexJob>();
  let asked = 0;
  const { errors } = await leaveDuringUpload(
    { type: "project", projectId: "p" },
    {
      session: () => session,
      getJob: () => {
        asked += 1;
        return job.promise;
      },
    },
  );
  assert.equal(asked, 1);
  session += 1;
  job.resolve({ id: "job", documentId: "doc", status: "failed", error: "Invalid PDF" });
  await flush();
  assert.deepEqual(errors, []);
});

test("a chat reopened during its upload waits for the files still to come", async () => {
  const counts = new Map<string, number>();
  const upload = deferred<Sent>();
  const api = {
    knowledgeBaseUploadCount: (id: string) => counts.get(id) ?? 0,
    noteKnowledgeBaseUpload(id: string, delta: number) {
      counts.set(id, (counts.get(id) ?? 0) + delta);
      window.dispatchEvent(new CustomEvent("kb-uploads", { detail: { kbId: id } }));
    },
    uploadThreadDocument: () => upload.promise,
  };
  const scope = { type: "thread", threadId: "t" } as const;
  let listed: RagDocument[] = [];
  const left = harness({ scope, api });
  const reopened = harness({ scope, api, list: async () => listed });
  left.render();
  await flush();
  const uploaded = left.render().upload([report()], async () => scope);
  await flush();
  left.dispose();
  try {
    reopened.render();
    await flush();
    assert.equal(reopened.render().hasIndexing, true);
    listed = [{ id: "doc", filename: "report.pdf", status: "completed" }] as RagDocument[];
    upload.resolve({ documentId: "doc", jobId: "job", filename: "report.pdf" });
    await uploaded;
    await flush();
    const hook = reopened.render();
    assert.deepEqual(hook.documents.map((doc) => doc.id), ["doc"]);
    assert.equal(hook.hasIndexing, false);
  } finally {
    reopened.dispose();
  }
});

test("a file removed in a chat leaves the side chat's list too", async () => {
  let listed = [{ id: "doc", filename: "report.pdf", status: "completed" }] as RagDocument[];
  let removing = 0;
  const options = {
    list: async () => listed,
    api: {
      deleteDocument: async () => void (listed = []),
      knowledgeBaseUploadCount: () => removing,
      noteKnowledgeBaseUpload(kbId: string, delta: number) {
        removing += delta;
        window.dispatchEvent(new CustomEvent("kb-uploads", { detail: { kbId } }));
      },
    },
  };
  const chat = harness(options);
  const side = harness(options);
  try {
    for (const app of [chat, side]) app.render();
    await flush();
    assert.equal(side.render().documents.length, 1);
    await chat.render().remove("doc");
    await flush();
    const { documents, hasIndexing } = side.render();
    assert.deepEqual([documents, hasIndexing], [[], false]);
  } finally {
    for (const app of [chat, side]) app.dispose();
  }
});

const LINKED_NOTE = "Linked-folder documents are managed by folder synchronization";

/** A chat with one uploaded folder; each list and each delete counts as a request. */
function folderChat(
  refuse: (ids: string[]) => Array<{ id: string; status: number; detail: string }> = () => [],
) {
  let rows = Array.from({ length: 200 }, (_, i) => ({
    id: `doc${i}`,
    filename: `folder/${i}.txt`,
    status: "completed",
  })) as RagDocument[];
  let working = 0;
  const requests: string[] = [];
  const drop = (ids: string[]) => {
    rows = rows.filter((row) => !ids.includes(row.id));
  };
  const gate = { current: Promise.resolve() };
  const app = harness({
    list: async () => {
      requests.push("list");
      return rows;
    },
    api: {
      deleteDocument: async (id: string) => {
        requests.push("delete");
        drop([id]);
      },
      deleteDocuments: async (ids: string[]) => {
        requests.push("delete");
        await gate.current;
        const refused = refuse(ids);
        drop(ids.filter((id) => !refused.some((entry) => entry.id === id)));
        return refused;
      },
      knowledgeBaseUploadCount: () => working,
      noteKnowledgeBaseUpload(kbId: string, delta: number) {
        working += delta;
        window.dispatchEvent(new CustomEvent("kb-uploads", { detail: { kbId } }));
      },
    },
  });
  return { app, requests, gate, ids: rows.map(({ id }) => id) };
}

test("removing a folder asks once for all its files, not once per file", async () => {
  const { app, requests, ids } = folderChat();
  try {
    app.render();
    await flush();
    requests.length = 0;
    await app.render().removeMany(ids);
    await flush();
    assert.equal(requests.filter((name) => name === "delete").length, 1);
    assert.ok(requests.length <= 3, `${requests.length} requests`);
    assert.deepEqual(app.render().documents, []);
    assert.deepEqual(app.errors, []);
  } finally {
    app.dispose();
  }
});

test("a file the server keeps comes back alone, with one message", async () => {
  const { app, ids } = folderChat(() => [
    { id: "doc3", status: 404, detail: "Document not found" },
    { id: "doc7", status: 409, detail: LINKED_NOTE },
  ]);
  try {
    app.render();
    await flush();
    const removal = app.render().removeMany(ids.slice(0, 100));
    assert.equal(app.render().documents.length, 100);
    await removal;
    assert.deepEqual(app.errors, ["Delete failed"]);
    // The next list is the server's word on both.
    assert.deepEqual(
      app.render().documents.map(({ id }) => id),
      ["doc3", "doc7", ...ids.slice(100)],
    );
  } finally {
    app.dispose();
  }
});

test("a failed removal puts every file of the folder back", async () => {
  const { app, ids } = folderChat(() => {
    throw new Error("Server busy");
  });
  try {
    app.render();
    await flush();
    await app.render().removeMany(ids);
    assert.deepEqual(app.errors, ["Delete failed"]);
    assert.deepEqual(app.render().documents.map(({ id }) => id), ids);
  } finally {
    app.dispose();
  }
});

test("a list read while a folder is being removed does not bring it back", async () => {
  const { app, gate, ids } = folderChat();
  const running = deferred<void>();
  try {
    app.render();
    await flush();
    gate.current = running.promise;
    const hook = app.render();
    const removal = hook.removeMany(ids.slice(0, 150));
    await hook.refresh({ quiet: true });
    assert.equal(app.render().documents.length, 50);
    running.resolve();
    await removal;
    assert.equal(app.render().documents.length, 50);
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
