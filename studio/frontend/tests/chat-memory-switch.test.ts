// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

register("./store-settings-resolver.mjs", import.meta.url);
const { useChatRuntimeStore } = await import("../src/features/chat/stores/chat-runtime-store.ts");

const splitStore = await import("../src/features/chat/stores/chat-split-store.ts");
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
      "../stores/chat-split-store": splitStore,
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

test("focusing a saved chat beside a draft does not reset the draft's memory choice", async () => {
  const { changeSplit, focusPane } = await import("../src/features/chat/stores/chat-split-store.ts");
  store().setActiveThreadId(null);
  await memorySwitch().turnMemoryOffForChat({});
  changeSplit(store(), { threadId: "saved", projectId: null, title: null });
  focusPane(store(), true);
  assert.equal(store().activeThreadId, "saved");
  changeSplit(store(), null);
  assert.equal(store().activeThreadId, null);
  assert.deepEqual(store().draftMemoryOff, [""]);
  store().setActiveThreadId("elsewhere");
  assert.deepEqual(store().draftMemoryOff, []);
});

test("Undo restores memory only on the same unsent draft behind a split", async () => {
  const { changeSplit, focusPane, retainSavedDraft } = splitStore;
  for (const action of ["park", "replace", "save"]) {
    store().setActiveThreadId(null);
    const memory = memorySwitch(false);
    await memory.turnMemoryOffForChat({});
    const undo = await memory.turnMemoryOn({}, { enabled: false, thread_enabled: false });
    changeSplit(store(), { threadId: "saved", projectId: null, title: null });
    focusPane(store(), true);
    if (action === "replace") store().giveUpDraft();
    if (action === "save") retainSavedDraft("saved", "materialized");
    await undo?.();
    assert.equal(memory.account.enabled, false);
    assert.equal(store().draftMemoryOff.includes(""), action === "park", action);
    changeSplit(store(), null);
    store().setActiveThreadId("elsewhere");
  }
});

test("a document can give a parked draft its first saved ID", async () => {
  const { changeSplit, focusPane, retainSavedDraft } = await import("../src/features/chat/stores/chat-split-store.ts");
  const runtime = await import("../src/features/chat/stores/chat-runtime-store.ts");
  store().setActiveThreadId(null);
  store().applyThreadScopedSettings(null, null);
  store().setCodexFastMode(true);
  store().setChatAutoCompactPercent(72);
  changeSplit(store(), { threadId: "B", projectId: null, title: null });
  focusPane(store(), true);
  store().applyThreadScopedSettings("B", { autoCompactPercent: 81 });
  const id = "__LOCALID_saved";
  if (retainSavedDraft("B", id)) runtime.promoteParkedDraft(id);
  changeSplit(store(), null);
  runtime.beginThreadScopedPairing(id);
  store().applyThreadScopedSettings(id, {});
  assert.deepEqual([store().codexFastMode, store().chatAutoCompactPercent], [true, 72]);
});

for (const owner of [null, "__LOCALID_draft"]) {
  test(`draft-only settings survive a split visit from ${owner} without carrying over`, async () => {
    const { changeSplit, focusPane } = await import("../src/features/chat/stores/chat-split-store.ts");
    store().setActiveThreadId(owner);
    store().applyThreadScopedSettings(null, null);
    store().setCodexFastMode(true);
    store().setChatAutoCompactPercent(72);
    changeSplit(store(), { threadId: "B", projectId: null, title: null });
    focusPane(store(), true);
    store().applyThreadScopedSettings(null, null);
    store().applyThreadScopedSettings("B", { autoCompactPercent: 81 });
    const settings = () => [store().codexFastMode, store().chatAutoCompactPercent];
    assert.deepEqual(settings(), [false, 81]);
    changeSplit(store(), null);
    store().applyThreadScopedSettings(null, null);
    assert.deepEqual(settings(), [true, 72]);
    store().setCodexFastMode(false);
    store().setChatAutoCompactPercent(null);
  });
}

test("a comparison switches the thread it has and the one still to come", async () => {
  const memory = memorySwitch(true, ["one"]);
  await memory.turnMemoryOffForChat({ pairId: "p" });
  store().setActiveThreadId("another chat");
  assert.deepEqual([[...memory.account.off], store().draftMemoryOff], [["one"], ["p"]]);
  assert.equal((await memory.loadChatMemory({ pairId: "p" }, null)).thread_enabled, false);
});

test("the control of an unsent chat shows and switches the choice that a send takes", async () => {
  store().setActiveThreadId(null);
  store().setDraftMemoryOff(false);
  const memory = memorySwitch();
  let answer = Promise.resolve();
  const { useChatMemorySwitch } = loadWithStubs<typeof import("../src/features/chat/hooks/use-chat-memory-switch.ts")>(
    new URL("../src/features/chat/hooks/use-chat-memory-switch.ts", import.meta.url),
    {
      react,
      "@/i18n": { useT: () => (key: string) => key },
      "@/lib/toast": { toast: {} },
      "../stores/chat-runtime-store": { useChatRuntimeStore: Object.assign((select: (state: object) => unknown) => select(store()), useChatRuntimeStore) },
      "../utils/chat-memory-switch": { ...memory, loadChatMemory: async (...args: Parameters<typeof memory.loadChatMemory>) => (await answer, memory.loadChatMemory(...args)) },
    },
  );
  const chat: { threadId?: string } = {};
  let control!: ReturnType<typeof useChatMemorySwitch>;
  const view = open(() => ((control = useChatMemorySwitch(chat)), null));
  await view.settle();
  assert.equal(control.on, true);
  answer = new Promise(() => {});
  for (const off of [true, false, true]) {
    store().setDraftMemoryOff(off);
    await view.settle();
    assert.deepEqual([control.on, control.offHere], [!off, off]);
  }
  control.toggle();
  await view.settle();
  assert.deepEqual([control.on, store().draftMemoryOff.includes("")], [true, false]);
  answer = Promise.resolve();
  memory.account.off.add("saved");
  chat.threadId = "saved";
  await view.settle();
  assert.equal(control.on, false, "a saved chat has its own");
});
