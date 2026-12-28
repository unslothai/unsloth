// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MessageRecord } from "../src/features/chat/types";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Storage = {
  getSettledReply: (
    threadId: string,
    messageId: string,
    signal?: AbortSignal,
  ) => Promise<MessageRecord | undefined>;
};

const reply = (generationSettled: boolean): MessageRecord => ({
  id: "assistant-1",
  threadId: "thread-1",
  role: "assistant",
  content: [{ type: "text", text: "the whole reply" }],
  metadata: { generationSettled },
  createdAt: 1,
});

const hung = () => new Promise<never>(() => {});

/** Pauses between tries pass at once; the read's own time limit passes only when `expire` is set. */
function load(
  t: test.TestContext,
  read: (call: number) => Promise<MessageRecord>,
  expire = false,
): Storage {
  t.mock.method(globalThis, "setTimeout", (run: () => void, ms: number) => {
    if (ms < 10_000 || expire) queueMicrotask(run);
    return 0;
  });
  let calls = 0;
  return loadWithStubs<Storage>(
    new URL("../src/features/chat/utils/chat-history-storage.ts", import.meta.url),
    {
      "../api/chat-api": {
        getChatMessage: () => read((calls += 1)),
      },
      "../db": { DEXIE_DB_NAME: "test", db: { messages: { get: async () => undefined } } },
      "./chat-thread-tombstones": { isChatThreadDeleted: () => false },
      "../stores/fork-boundary-store": { setForkBoundary: () => {} },
      "./incognito-threads": { isThreadIncognito: () => false },
      "./thread-record-write-coordinator": { ThreadRecordWriteCoordinator: class {} },
    },
  );
}

const failed = () => Promise.reject(new TypeError("Failed to fetch"));

test("a read that fails while the network comes back is tried again", async (t) => {
  const storage = load(t, (call) => (call <= 2 ? failed() : Promise.resolve(reply(true))));
  const saved = await storage.getSettledReply("thread-1", "assistant-1");
  assert.deepEqual(saved?.content, reply(true).content);
});

test("a read that keeps failing throws instead of reporting an unsaved reply", async (t) => {
  await assert.rejects(load(t, failed).getSettledReply("thread-1", "assistant-1"), /Failed to fetch/);
});

test("a read that hangs is given up on", async (t) => {
  await assert.rejects(load(t, hung, true).getSettledReply("thread-1", "assistant-1"), /Timed out/);
});

test("Stop ends a read that hangs", async (t) => {
  const stop = new AbortController();
  const read = load(t, hung).getSettledReply("thread-1", "assistant-1", stop.signal);
  setImmediate(() => stop.abort(new Error("stopped")));
  await assert.rejects(read, /stopped/);
});

test("a reply no client has finished saving is not taken", async (t) => {
  const storage = load(t, () => Promise.resolve(reply(false)));
  assert.equal(await storage.getSettledReply("thread-1", "assistant-1"), undefined);
});
