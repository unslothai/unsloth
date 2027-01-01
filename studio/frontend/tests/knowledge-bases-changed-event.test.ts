// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as droppedFolders from "../src/lib/dropped-folders.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import * as ragTypes from "../src/features/rag/types/rag.ts";

// Every KB list reader keeps its own copy, so every create, rename and delete must announce itself.

type RagApi = {
  createKnowledgeBase: (payload: { name: string }) => Promise<unknown>;
  updateKnowledgeBase: (kbId: string, payload: { name: string }) => Promise<unknown>;
  deleteKnowledgeBase: (kbId: string) => Promise<unknown>;
  listKnowledgeBases: () => Promise<unknown>;
  deleteDocuments: (ids: string[], projectId?: string) => Promise<unknown>;
  subscribeKnowledgeBasesChanged: (onChanged: () => void) => () => void;
};

function load(responses: Response[]) {
  const requests: string[] = [];
  const api = loadWithStubs<RagApi>(
    new URL("../src/features/rag/api/rag-api.ts", import.meta.url),
    {
      "@/lib/dropped-folders": droppedFolders,
      "@/features/auth": {
        authFetch: async (url: string, init?: { method?: string }) => {
          requests.push(`${init?.method ?? "GET"} ${url}`);
          return responses.shift()!;
        },
      },
      "@/lib/api-base": { apiUrl: (path: string) => path },
      "@/lib/format-fastapi-error": { formatApiErrorBody: () => null, formatFastApiDetail: () => null },
      "@/lib/open-stream-response": {},
      "@/lib/sse-json-events": {},
      "../types/rag": ragTypes,
      "./rag-availability": {
        noteRagAvailability() {},
        noteRagResponse() {},
      },
    },
  );
  return { api, requests };
}

globalThis.window = new EventTarget() as unknown as Window & typeof globalThis;

test("create, rename and delete announce the change; listing does not", async () => {
  const { api } = load([
    Response.json({ id: "kb-1", name: "Product docs" }),
    Response.json({ ok: true }),
    Response.json({ ok: true }),
    Response.json({ knowledgeBases: [], ragAvailable: true }),
  ]);
  let changes = 0;
  const unsubscribe = api.subscribeKnowledgeBasesChanged(() => changes++);

  await api.createKnowledgeBase({ name: "Product docs" });
  assert.equal(changes, 1);
  await api.updateKnowledgeBase("kb-1", { name: "Handbook" });
  assert.equal(changes, 2);
  await api.deleteKnowledgeBase("kb-1");
  assert.equal(changes, 3);
  await api.listKnowledgeBases();
  assert.equal(changes, 3);

  unsubscribe();
});

test("a delete that fails still announces, so readers refetch and see what is there", async () => {
  const { api } = load([Response.json({ detail: "Not found" }, { status: 404 })]);
  let changes = 0;
  const unsubscribe = api.subscribeKnowledgeBasesChanged(() => changes++);
  await assert.rejects(api.deleteKnowledgeBase("kb-gone"));
  assert.equal(changes, 1);
  unsubscribe();
});

test("an unsubscribed reader hears nothing more", async () => {
  const { api } = load([Response.json({ id: "kb-2", name: "Notes" })]);
  let changes = 0;
  api.subscribeKnowledgeBasesChanged(() => changes++)();
  await api.createKnowledgeBase({ name: "Notes" });
  assert.equal(changes, 0);
});

const DELETE_MANY = "POST /api/rag/documents/delete";

test("many files are deleted with one request and the refused ones are named", async () => {
  const failed = [{ id: "b", status: 409, detail: "Linked" }];
  const { api, requests } = load([Response.json({ failed })]);
  assert.deepEqual(await api.deleteDocuments(["a", "b"]), failed);
  assert.deepEqual(requests, [DELETE_MANY]);
});

for (const status of [404, 405]) {
  test(`a backend that answers ${status} gets one delete per file`, async () => {
    const { api, requests } = load([
      Response.json({ detail: "Not here" }, { status }),
      Response.json({ ok: true }),
      Response.json({ ok: true }),
    ]);
    assert.deepEqual(await api.deleteDocuments(["a", "b"]), []);
    assert.deepEqual(requests, [
      DELETE_MANY,
      "DELETE /api/rag/documents/a",
      "DELETE /api/rag/documents/b",
    ]);
  });
}

test("any other error of the request for many files is not retried file by file", async () => {
  const { api, requests } = load([Response.json({}, { status: 500 })]);
  await assert.rejects(api.deleteDocuments(["a", "b"]));
  assert.deepEqual(requests, [DELETE_MANY]);
});
