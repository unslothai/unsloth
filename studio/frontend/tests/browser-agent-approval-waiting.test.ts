// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A question in the browser agent's bar waits on Allow / Deny as a tool card does, so the store
// reports it to approval-waiting.ts (stubbed here; its calls collect in __approvalSyncs).

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { adoptAgentChat, answerQuestion, askUser, useBrowserAgentStore, waitingAgentQuestions } =
  await import("../src/features/browser/agent/agent-store.ts");

type Sync = { waiting: Record<string, { threadId: string }>; source: string };
const globals = globalThis as { __approvalSyncs?: Sync[] };
const question = { ask: "open", host: "example.com", name: "", detail: "" } as const;

function lastSync(): Sync | undefined {
  return globals.__approvalSyncs?.at(-1);
}

test("an agent question is reported as a browser approval for its chat's row, and cleared once answered", async () => {
  globals.__approvalSyncs = [];
  const answer = askUser("single:thread-a", question);
  const id = useBrowserAgentStore.getState().chats["single:thread-a"]?.question?.id;
  assert.ok(id);
  assert.deepEqual(lastSync(), { waiting: { [String(id)]: { threadId: "thread-a" } }, source: "browser" });

  answerQuestion(id, true);
  assert.equal(await answer, "once");
  assert.deepEqual(lastSync(), { waiting: {}, source: "browser" });
});

test("a question that ends with its run stops counting as well", async () => {
  globals.__approvalSyncs = [];
  const controller = new AbortController();
  const answer = askUser("single:thread-b", question, controller.signal);
  assert.equal(Object.keys(lastSync()?.waiting ?? {}).length, 1);
  controller.abort();
  assert.equal(await answer, false);
  assert.deepEqual(lastSync()?.waiting, {});
});

test("a chat saved while its question waits keeps the question's id, so its park time carries over", async () => {
  globals.__approvalSyncs = [];
  const answer = askUser("single:nonce-1", question);
  const before = lastSync()?.waiting ?? {};
  const [id] = Object.keys(before);
  assert.deepEqual(before, { [id]: { threadId: "nonce-1" } });

  adoptAgentChat("single:nonce-1", "single:saved-1");
  assert.deepEqual(lastSync()?.waiting, { [id]: { threadId: "saved-1" } });

  answerQuestion(Number(id), false);
  assert.equal(await answer, false);
});

test("compare chats map to their pair's row; every chat's question is listed", () => {
  const idle = { question: null };
  const ask = (id: number) => ({ question: { ...question, id, always: false } });
  assert.deepEqual(
    waitingAgentQuestions({
      "single:t1": ask(4),
      "compare:pair-9": ask(5),
      "single:t2": idle,
    } as unknown as Parameters<typeof waitingAgentQuestions>[0]),
    { "4": { threadId: "t1" }, "5": { threadId: "pair-9" } },
  );
});
