// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { beforeEach, test } from "node:test";

import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./store-settings-resolver.mjs", import.meta.url);
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");
const { claimThreadCreation, readThreadCreationClaim } = await import(
  "../src/features/chat/utils/chat-thread-creation-claim.ts"
);

const store = () => useChatRuntimeStore.getState();
const draftOff = (pairId = "") => store().draftMemoryOff.includes(pairId);

beforeEach(() => useChatRuntimeStore.setState({ draftMemoryOff: [], activeThreadId: null }));

function memorySwitch({ enabled = true, off = [] as string[], pair = [] as string[] } = {}) {
  const account = { enabled, off: new Set(off) };
  const writes: string[] = [];
  const module = loadWithStubs<typeof import("../src/features/chat/utils/chat-memory-switch.ts")>(
    new URL("../src/features/chat/utils/chat-memory-switch.ts", import.meta.url),
    {
      "@/features/settings/api/learned-memory": {
        requestLearnedMemory: async (
          query: string,
          patch?: { enabled?: boolean; thread_enabled?: boolean },
        ) => {
          const id = new URLSearchParams(query).get("thread_id");
          if (patch) writes.push(`${id ?? "account"} ${JSON.stringify(patch)}`);
          if (patch?.enabled !== undefined) account.enabled = patch.enabled;
          if (id && patch?.thread_enabled === false) account.off.add(id);
          if (id && patch?.thread_enabled) account.off.delete(id);
          return { enabled: account.enabled, thread_enabled: !(id && account.off.has(id)) };
        },
      },
      "../stores/chat-runtime-store": { useChatRuntimeStore },
      "../stores/context-report-store": {
        useContextReportStore: { getState: () => ({ setBreakdown() {} }) },
      },
      "./chat-history-storage": {
        ensureStoredChatThread: async () => undefined,
        listStoredChatThreads: async () => pair.map((id) => ({ id })),
      },
      "./refresh-context-usage": { refreshContextUsage: async () => {} },
    },
  );
  return { ...module, account, writes };
}

test("off is for the open chat only, and on again leaves the account switch alone", async () => {
  const memory = memorySwitch();
  await memory.turnMemoryOffForChat({ threadId: "a" });
  assert.deepEqual(memory.writes, ['a {"thread_enabled":false}']);
  assert.equal(memory.account.enabled, true);
  assert.deepEqual(store().draftMemoryOff, []);
  const before = await memory.loadChatMemory({ threadId: "a" }, null);
  assert.equal(before.thread_enabled, false);
  assert.equal(await memory.turnMemoryOn({ threadId: "a" }, before), null);
  assert.equal((await memory.loadChatMemory({ threadId: "a" }, null)).thread_enabled, true);
});

test("on with memory off everywhere turns it on for every chat and can be undone", async () => {
  const memory = memorySwitch({ enabled: false });
  const before = await memory.loadChatMemory({ threadId: "a" }, null);
  const undo = await memory.turnMemoryOn({ threadId: "a" }, before);
  assert.equal(memory.account.enabled, true);
  assert.ok(undo);
  await undo();
  assert.equal(memory.account.enabled, false);
});

test("an unsent chat keeps its choice until it is created", async () => {
  const memory = memorySwitch();
  await memory.turnMemoryOffForChat({});
  assert.deepEqual(memory.writes, []);
  assert.equal((await memory.loadChatMemory({}, null)).thread_enabled, false);
  store().setActiveThreadId(null);
  assert.equal(draftOff(), true);

  claimThreadCreation(["draft"], {
    projectId: null,
    incognito: false,
    memoryOff: draftOff(),
    modelId: "m",
    modelGgufVariant: null,
    createdAt: 1,
  });
  store().setActiveThreadId("draft");
  assert.equal(draftOff(), false, "the next new chat starts fresh");
  assert.equal(readThreadCreationClaim("draft")?.memoryOff, true);
});

test("a comparison is one chat: both threads, and the one not created yet", async () => {
  const pair = ["one"];
  const memory = memorySwitch({ pair });
  await memory.turnMemoryOffForChat({ pairId: "p" });
  assert.deepEqual([...memory.account.off], ["one"]);
  store().setActiveThreadId("another chat");
  assert.equal(draftOff("p"), true, "opening another chat must not lose it");
  assert.equal(draftOff(), false);
  pair.push("two");
  await memory.turnMemoryOffForChat({ pairId: "p" });
  assert.deepEqual([...memory.account.off], ["one", "two"]);
  await memory.turnMemoryOn({ pairId: "p" }, { enabled: true, thread_enabled: false });
  assert.deepEqual([...memory.account.off], []);
  assert.equal((await memory.loadChatMemory({ pairId: "p" }, null)).thread_enabled, true);
});

test("creating the chat carries the choice, whichever way it was sent", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /claim && !pairId \? claim\.memoryOff : runtimeStateAtInit\.draftMemoryOff\.includes\(pairId \?\? ""\)/);
  assert.match(provider, /memoryOff: memoryOffAtInit,/);
  assert.match(provider, /\.\.\.\(memoryOff && \{ memoryOff \}\),/);
  const thread = readSrc("components/assistant-ui/thread.tsx");
  assert.match(thread, /memoryOff: chatStateAtSend\.draftMemoryOff\.includes\(""\),/);
  assert.match(thread, /memoryOff: memoryOffAtQueueStart,/);
});

test("the + menu holds the only quick switch", () => {
  assert.doesNotMatch(readSrc("components/context-memory-section.tsx"), /Switch/);
  assert.doesNotMatch(readSrc("features/chat/components/chat-summary.tsx"), /[Mm]emory/);
});
