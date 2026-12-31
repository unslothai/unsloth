// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const settleEach = await import("../src/lib/settle-each.ts");

/** A browser that drops every request past its limit, as Chrome does. */
function setup(answering: Record<string, string[]>, limit = 1000) {
  const seen = {
    open: 0,
    peak: 0,
    dropped: 0,
    asked: 0,
    cancelled: [] as string[],
  };
  const request = async <T>(answer: () => T): Promise<T> => {
    if (seen.open >= limit) {
      seen.dropped += 1;
      throw new TypeError("Failed to fetch");
    }
    seen.open += 1;
    seen.peak = Math.max(seen.peak, seen.open);
    await new Promise((resolve) => setImmediate(resolve));
    seen.open -= 1;
    return answer();
  };
  const { stopChatThread } = loadWithStubs<{
    stopChatThread: (id: string) => boolean;
  }>(
    new URL("../src/features/chat/utils/stop-chat-thread.ts", import.meta.url),
    {
      "@/lib/settle-each": settleEach,
      "../api/chat-generation-api": {
        getActiveChatGenerationRuns: (id: string) =>
          request(() => {
            seen.asked += 1;
            if (id === "offline") throw new Error("offline");
            return (answering[id] ?? []).map((run) => ({ id: run }));
          }),
        cancelChatGenerationRun: (id: string) =>
          request(() => {
            if (id === "gone") throw new Error("404");
            seen.cancelled.push(id);
          }),
      },
      "../stores/chat-runtime-store": {
        useChatRuntimeStore: {
          getState: () => ({
            runningByThreadId: {},
            cancelByThreadId: {},
            serverCancelByThreadId: {},
          }),
        },
      },
    },
  );
  const settled = async (chats: number) => {
    for (let i = 0; i < 20_000 && seen.asked + seen.dropped < chats; i += 1)
      await new Promise((resolve) => setImmediate(resolve));
    for (let i = 0; i < 10; i += 1)
      await new Promise((resolve) => setImmediate(resolve));
  };
  return { seen, settled, stopChatThread };
}

test("with 2,400 chats the one that still answers is stopped", async () => {
  const { seen, settled, stopChatThread } = setup({ "chat-2399": ["run"] });
  for (let i = 0; i < 2400; i += 1)
    assert.equal(stopChatThread(`chat-${i}`), true);
  await settled(2400);
  assert.deepEqual([seen.asked, seen.dropped], [2400, 0]);
  assert.deepEqual(seen.cancelled, ["run"]);
  assert.ok(seen.peak <= 24, `${seen.peak} requests at once`);
});

test("a chat that cannot be asked, or a run that is gone, holds up no other", async () => {
  const { seen, settled, stopChatThread } = setup({
    a: ["gone", "one"],
    b: ["two"],
  });
  for (const id of ["offline", "a", "b"]) stopChatThread(id);
  await settled(3);
  assert.deepEqual(seen.cancelled.sort(), ["one", "two"]);
});
