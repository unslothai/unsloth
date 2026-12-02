// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import ts from "@typescript/typescript6";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import { terminalJobStatus } from "../src/features/rag/types/rag.ts";
import type { RagDocument } from "../src/features/rag/types/rag.ts";
import type { RagDocumentScope } from "../src/features/rag/components/use-rag-documents.ts";

globalThis.window = new EventTarget() as unknown as Window & typeof globalThis;

const flush = async () => {
  for (let i = 0; i < 5; i += 1) {
    await new Promise<void>((resolve) => setImmediate(resolve));
  }
};

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

type RagApi = {
  uploadKnowledgeBaseDocument: (kbId: string, file: File) => Promise<unknown>;
  listKnowledgeBaseDocuments: (kbId: string) => Promise<RagDocument[]>;
  knowledgeBaseUploadCount: (kbId: string) => number;
  [name: string]: unknown;
};

function server() {
  const rows = new Map<string, RagDocument[]>();
  const uploads = new Map<string, ReturnType<typeof deferred<Response>>>();
  let heldLists: ReturnType<typeof deferred<void>> | null = null;
  let listsDown = false;
  const gone = new Set<string>();
  const api = loadWithStubs<RagApi>(
    new URL("../src/features/rag/api/rag-api.ts", import.meta.url),
    {
      "@/features/auth": {
        authFetch: async (url: string, init?: { method?: string }) => {
          const kbId = /knowledge-bases\/([^/]+)\/documents/.exec(url)?.[1];
          if (kbId && init?.method === "POST") {
            const upload = deferred<Response>();
            uploads.set(kbId, upload);
            return upload.promise;
          }
          if (kbId) {
            const documents = rows.get(kbId) ?? [];
            await heldLists?.promise;
            if (listsDown) {
              throw new Error("backend unreachable");
            }
            if (gone.has(kbId)) {
              return Response.json({ detail: "Knowledge base not found" }, { status: 404 });
            }
            return Response.json({ documents });
          }
          return Response.json({ documents: [] });
        },
      },
      "@/lib/api-base": { apiUrl: (path: string) => path },
      "@/lib/format-fastapi-error": { formatApiErrorBody: () => null },
      "@/lib/open-stream-response": {},
      "@/lib/sse-json-events": {},
      "./rag-availability": {
        noteRagAvailability() {},
        noteRagResponse() {},
      },
    },
  );
  return {
    api,
    setRows(kbId: string, status: RagDocument["status"]) {
      rows.set(kbId, [
        { id: `${kbId}-doc`, filename: "handbook.pdf", status } as RagDocument,
      ]);
    },
    holdLists() {
      const held = deferred<void>();
      heldLists = held;
      return () => {
        heldLists = null;
        held.resolve();
      };
    },
    removeKnowledgeBase(kbId: string) {
      gone.add(kbId);
    },
    setListsDown(down: boolean) {
      listsDown = down;
    },
    finishUpload(kbId: string) {
      uploads.get(kbId)!.resolve(
        Response.json({ documentId: `${kbId}-doc`, jobId: "job", filename: "handbook.pdf" }),
      );
    },
  };
}

function watchKnowledgeBase(
  api: RagApi,
  initialKbId: string,
  resolveVisionOverrides: () => Promise<object> = async () => ({}),
) {
  let kbId: string | null = initialKbId;
  const slots: unknown[] = [];
  const effects: Array<() => void> = [];
  let cursor = 0;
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
    ) => {
      hasIndexing: boolean;
      refresh: (opts?: { quiet?: boolean }) => Promise<boolean>;
      upload: (files: File[]) => Promise<void>;
    };
  }>(
    new URL("../src/features/rag/components/use-rag-documents.ts", import.meta.url),
    {
      react,
      "@/features/native-intents": {},
      "@/lib/desktop-update-activity": {
        isBackendDownForDesktopUpdate: () => false,
        isSilencedDesktopUpdateFailure: () => false,
      },
      "@/lib/toast": { toast: { error() {}, info() {} } },
      "../types/rag": { terminalJobStatus },
      "../api/rag-availability": {
        useRagAvailabilityStore: { getState: () => ({ isUnavailable: () => false }) },
      },
      "./vision-overrides": { resolveVisionOverrides },
      "../api/rag-api": api,
    },
  );
  const render = () => {
    cursor = 0;
    const scope: RagDocumentScope | null = kbId ? { type: "kb", kbId } : null;
    const watched = kbId;
    const hook = runHook(scope, () =>
      watched ? api.listKnowledgeBaseDocuments(watched) : Promise.resolve([]),
    );
    for (const effect of effects.splice(0)) effect();
    return hook;
  };
  return {
    async indexing() {
      await flush();
      render();
      await flush();
      return render().hasIndexing;
    },
    select(next: string | null) {
      kbId = next;
      render();
    },
    async poll() {
      await render().refresh({ quiet: true });
    },
    upload(files: File[]) {
      return render().upload(files);
    },
    dispose() {
      for (const slot of slots) (slot as { cleanup?: () => void })?.cleanup?.();
    },
  };
}

test("an upload from the knowledge base manager holds the chat watching that KB until it is indexed", async () => {
  const { api, setRows, holdLists, finishUpload } = server();
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);

    const upload = api.uploadKnowledgeBaseDocument("kb-x", new File(["fact"], "handbook.pdf"));
    assert.equal(await chat.indexing(), true, "the upload has no row yet but must hold the send");

    setRows("kb-x", "running");
    const releaseLists = holdLists();
    finishUpload("kb-x");
    await upload;
    assert.equal(await chat.indexing(), true, "the upload landed but the list has not caught up yet");
    releaseLists();
    assert.equal(await chat.indexing(), true, "the new document is still indexing");

    setRows("kb-x", "completed");
    await chat.poll();
    assert.equal(await chat.indexing(), false, "indexing finished, so the send goes");
  } finally {
    chat.dispose();
  }
});

test("a list read issued before the upload finished does not release the chat", async () => {
  const { api, setRows, holdLists, finishUpload } = server();
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);
    const releaseEarlyList = holdLists();
    const upload = api.uploadKnowledgeBaseDocument("kb-x", new File(["fact"], "handbook.pdf"));
    assert.equal(await chat.indexing(), true);

    setRows("kb-x", "pending");
    const releaseLists = holdLists();
    finishUpload("kb-x");
    await upload;
    releaseEarlyList();
    assert.equal(await chat.indexing(), true, "the list with the new row is still out");
    releaseLists();
    assert.equal(await chat.indexing(), true, "the new document is still indexing");
  } finally {
    chat.dispose();
  }
});

test("a failed list read after the upload keeps holding the chat and retries", async () => {
  const { api, setRows, setListsDown, finishUpload } = server();
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);
    const upload = api.uploadKnowledgeBaseDocument("kb-x", new File(["fact"], "handbook.pdf"));
    setRows("kb-x", "running");
    setListsDown(true);
    finishUpload("kb-x");
    await upload;
    assert.equal(await chat.indexing(), true, "the row was never read, so the send must wait");

    setListsDown(false);
    await new Promise((resolve) => setTimeout(resolve, 1200));
    assert.equal(await chat.indexing(), true, "the retried list shows it indexing");
    setRows("kb-x", "completed");
    await chat.poll();
    assert.equal(await chat.indexing(), false);
  } finally {
    chat.dispose();
  }
});

test("leaving the knowledge base mid-upload does not hold the chat", async () => {
  const { api, holdLists, finishUpload } = server();
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);
    const releaseLists = holdLists();
    const upload = api.uploadKnowledgeBaseDocument("kb-x", new File(["fact"], "handbook.pdf"));
    assert.equal(await chat.indexing(), true);

    chat.select(null);
    releaseLists();
    assert.equal(await chat.indexing(), false, "retrieval is off, nothing to wait for");
    finishUpload("kb-x");
    await upload;
    assert.equal(await chat.indexing(), false);
  } finally {
    chat.dispose();
  }
});

test("an upload to another knowledge base does not hold the chat", async () => {
  const { api, setRows, finishUpload } = server();
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);
    const upload = api.uploadKnowledgeBaseDocument("kb-y", new File(["other"], "notes.pdf"));
    assert.equal(await chat.indexing(), false);
    setRows("kb-y", "running");
    finishUpload("kb-y");
    await upload;
    assert.equal(await chat.indexing(), false);
  } finally {
    chat.dispose();
  }
});

test("a knowledge base batch holds the chat between its files", async () => {
  const { api, setRows, finishUpload } = server();
  const secondFileReady = deferred<void>();
  let prepared = 0;
  const manager = watchKnowledgeBase(api, "kb-x", async () => {
    prepared += 1;
    if (prepared === 2) await secondFileReady.promise;
    return {};
  });
  const chat = watchKnowledgeBase(api, "kb-x");
  try {
    assert.equal(await chat.indexing(), false);
    const batch = manager.upload([
      new File(["one"], "one.pdf"),
      new File(["two"], "two.pdf"),
    ]);
    await flush();
    setRows("kb-x", "completed");
    finishUpload("kb-x");
    assert.equal(
      await chat.indexing(),
      true,
      "the second file of the batch has not been sent yet",
    );
    secondFileReady.resolve();
    await flush();
    finishUpload("kb-x");
    await batch;
    assert.equal(await chat.indexing(), false, "the whole batch is indexed");
  } finally {
    manager.dispose();
    chat.dispose();
  }
});

const threadSource = ts.createSourceFile(
  "thread.tsx",
  readSrc("components/assistant-ui/thread.tsx"),
  ts.ScriptTarget.Latest,
  true,
  ts.ScriptKind.TSX,
);
const probeNode = threadSource.statements.find(
  (node) =>
    ts.isFunctionDeclaration(node) &&
    node.name?.text === "targetHasIndexingDocuments",
);
assert.ok(probeNode, "Missing production function targetHasIndexingDocuments");
const probeJs = ts.transpileModule(probeNode.getText(threadSource), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
}).outputText;

function queuedProbe(api: RagApi) {
  const deps = {
    ...api,
    indexingDocument: (doc: { status: string }) =>
      doc.status === "pending" || doc.status === "running",
    resolveProjectId: async () => null,
    useRagAvailabilityStore: { getState: () => ({ isUnavailable: () => false }) },
  };
  const probe = new Function(
    ...Object.keys(deps),
    `${probeJs}\nreturn targetHasIndexingDocuments;`,
  )(...Object.values(deps)) as (item: unknown) => Promise<boolean>;
  return (kbId: string | null) =>
    probe({
      target: {
        isIndexing: () => false,
        getDocumentThreadId: () => "thread",
        getQueueProjectId: () => null,
        usesThreadDocuments: false,
        knowledgeBaseId: kbId,
      },
    });
}

test("a queued prompt waits for the knowledge base it was queued with", async () => {
  const { api, setRows, finishUpload } = server();
  const indexing = queuedProbe(api);

  setRows("kb-x", "running");
  assert.equal(await indexing("kb-x"), true);
  setRows("kb-x", "completed");
  assert.equal(await indexing("kb-x"), false);

  const upload = api.uploadKnowledgeBaseDocument("kb-x", new File(["fact"], "handbook.pdf"));
  assert.equal(await indexing("kb-x"), true, "an upload in flight has no row yet");
  finishUpload("kb-x");
  await upload;
});

test("a queued prompt does not wait for an unselected knowledge base", async () => {
  const { api, setRows } = server();
  const indexing = queuedProbe(api);
  setRows("kb-x", "completed");
  setRows("kb-y", "running");
  assert.equal(await indexing("kb-x"), false);
  assert.equal(await indexing(null), false);
});

test("a queued prompt is not held by a failed document or a knowledge base that is gone", async () => {
  const { api, setRows, removeKnowledgeBase } = server();
  const indexing = queuedProbe(api);
  setRows("kb-x", "failed");
  assert.equal(await indexing("kb-x"), false);
  setRows("kb-x", "running");
  removeKnowledgeBase("kb-x");
  assert.equal(await indexing("kb-x"), false);
});

test("the live indexing gate only holds a queued prompt for the knowledge base it was queued with", () => {
  const helper = threadSource.statements.find(
    (node) =>
      ts.isFunctionDeclaration(node) &&
      node.name?.text === "liveIndexingCoversKnowledgeBase",
  );
  assert.ok(helper, "Missing production function liveIndexingCoversKnowledgeBase");
  let chat: { ragEnabled: boolean; ragSource: { type: string; kbId?: string } } = {
    ragEnabled: true,
    ragSource: { type: "kb", kbId: "kb-b" },
  };
  const covers = new Function(
    "useChatRuntimeStore",
    `${ts.transpileModule(helper.getText(threadSource), {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None },
    }).outputText}\nreturn liveIndexingCoversKnowledgeBase;`,
  )({ getState: () => chat }) as (kbId: string | null) => boolean;

  assert.equal(covers("kb-a"), false, "KB B indexing must not hold a prompt queued with KB A");
  assert.equal(covers(null), false, "KB B indexing must not hold a prompt queued without a KB");
  assert.equal(covers("kb-b"), true);
  chat = { ragEnabled: true, ragSource: { type: "thread" } };
  assert.equal(covers("kb-a"), true, "no KB is watched live, so the thread and project flags still apply");
  chat = { ragEnabled: false, ragSource: { type: "kb", kbId: "kb-b" } };
  assert.equal(covers("kb-a"), true);

  const isIndexing = /isIndexing: \(\) =>\s*promptQueueTargetMountedRef[^,]*,/.exec(
    readSrc("components/assistant-ui/thread.tsx"),
  )?.[0];
  assert.match(
    isIndexing ?? "",
    /liveIndexingCoversKnowledgeBase\(knowledgeBaseIdAtQueueStart\)/,
  );
});
