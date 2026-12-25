// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MessageRecord } from "../src/features/chat/types";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Storage = {
  getSettledReply: (threadId: string, messageId: string) => Promise<MessageRecord | undefined>;
};

const reply = (generationSettled: boolean): MessageRecord => ({
  id: "assistant-1",
  threadId: "thread-1",
  role: "assistant",
  content: [{ type: "text", text: "the whole reply" }],
  metadata: { generationSettled },
  createdAt: 1,
});

function load(t: test.TestContext, failures: number, settled = true): Storage {
  t.mock.method(globalThis, "setTimeout", (run: () => void) => {
    queueMicrotask(run);
    return 0;
  });
  let calls = 0;
  return loadWithStubs<Storage>(
    new URL("../src/features/chat/utils/chat-history-storage.ts", import.meta.url),
    {
      "../api/chat-api": {
        getChatMessage: async () => {
          calls += 1;
          if (calls <= failures) throw new TypeError("Failed to fetch");
          return reply(settled);
        },
      },
      "../db": { DEXIE_DB_NAME: "test", db: { messages: { get: async () => undefined } } },
      "./chat-thread-tombstones": { isChatThreadDeleted: () => false },
      "../stores/fork-boundary-store": { setForkBoundary: () => {} },
      "./thread-record-write-coordinator": { ThreadRecordWriteCoordinator: class {} },
    },
  );
}

test("a read that fails while the network comes back is tried again", async (t) => {
  const saved = await load(t, 2).getSettledReply("thread-1", "assistant-1");
  assert.deepEqual(saved?.content, reply(true).content);
});

test("a read that keeps failing throws instead of reporting an unsaved reply", async (t) => {
  await assert.rejects(
    load(t, Number.POSITIVE_INFINITY).getSettledReply("thread-1", "assistant-1"),
  );
});

test("a reply no client has finished saving is not taken", async (t) => {
  assert.equal(await load(t, 0, false).getSettledReply("thread-1", "assistant-1"), undefined);
});
