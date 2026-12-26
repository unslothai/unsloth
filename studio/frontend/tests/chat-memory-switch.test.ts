// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./store-settings-resolver.mjs", import.meta.url);
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");

const store = () => useChatRuntimeStore.getState();

function memorySwitch(enabled = true, pair: string[] = []) {
  const account = { enabled, off: new Set<string | null>() };
  const memory = loadWithStubs<typeof import("../src/features/chat/utils/chat-memory-switch.ts")>(
    new URL("../src/features/chat/utils/chat-memory-switch.ts", import.meta.url),
    {
      "@/features/settings/api/learned-memory": {
        requestLearnedMemory: async (query: string, patch: { enabled?: boolean; thread_enabled?: boolean } = {}) => {
          const id = new URLSearchParams(query).get("thread_id");
          account.enabled = patch.enabled ?? account.enabled;
          if (patch.thread_enabled !== undefined) account.off[patch.thread_enabled ? "delete" : "add"](id);
          return { enabled: account.enabled, thread_enabled: !account.off.has(id) };
        },
      },
      "../stores/chat-runtime-store": { useChatRuntimeStore },
      "../stores/context-report-store": { useContextReportStore: { getState: () => ({ setBreakdown() {} }) } },
      "./chat-history-storage": {
        ensureStoredChatThread: async () => undefined,
        listStoredChatThreads: async () => pair.map((id) => ({ id })),
      },
      "./refresh-context-usage": { refreshContextUsage: async () => {} },
    },
  );
  return { ...memory, account };
}

test("off is for one chat, and on reaches every chat only when memory was off", async () => {
  const memory = memorySwitch();
  await memory.turnMemoryOffForChat({ threadId: "a" });
  assert.deepEqual([memory.account.enabled, ...memory.account.off], [true, "a"]);
  assert.equal(await memory.turnMemoryOn({ threadId: "a" }, { enabled: true, thread_enabled: false }), null);
  assert.equal(memory.account.off.size, 0);

  const off = memorySwitch(false);
  const undo = await off.turnMemoryOn({ threadId: "a" }, { enabled: false, thread_enabled: false });
  assert.equal(off.account.enabled, true);
  await undo?.();
  assert.deepEqual([off.account.enabled, ...off.account.off], [false, "a"]);
});

test("an unsent chat keeps its choice until it is created", async () => {
  await memorySwitch().turnMemoryOffForChat({});
  store().setActiveThreadId(null);
  assert.deepEqual(store().draftMemoryOff, [""]);
  store().setActiveThreadId("created");
  assert.deepEqual(store().draftMemoryOff, []);
});

test("a comparison switches the thread it has and the one still to come", async () => {
  const memory = memorySwitch(true, ["one"]);
  await memory.turnMemoryOffForChat({ pairId: "p" });
  store().setActiveThreadId("another chat");
  assert.deepEqual([[...memory.account.off], store().draftMemoryOff], [["one"], ["p"]]);
  assert.equal((await memory.loadChatMemory({ pairId: "p" }, null)).thread_enabled, false);
});
