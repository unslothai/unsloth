// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A question in the browser agent's bar waits on Allow / Deny as a tool card does, so the store
// reports it to approval-waiting.ts (stubbed here; its calls collect in __approvalSyncs).

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-executor-resolver.mjs", import.meta.url);
const { runBrowserAction } = await import("../src/features/browser/agent/executor.ts");
const { adoptAgentChat, answerQuestion, askUser, useBrowserAgentStore, waitingAgentQuestions } =
  await import("../src/features/browser/agent/agent-store.ts");
const { useBrowserStore } = await import("../src/features/browser/store.ts");

type Sync = { waiting: Record<string, { threadId: string }>; source: string };
const globals = globalThis as { __approvalSyncs?: Sync[] } & Record<string, unknown>;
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

test("a question is marked on the thread that asked, else on its chat key's thread", () => {
  const idle = { question: null };
  const ask = (id: number, thread?: string) => ({ question: { ...question, id, always: false, thread } });
  assert.deepEqual(
    waitingAgentQuestions({
      "single:t1": ask(4),
      // A compare row matches its panes' threads, not the pair id (getSidebarItemThreadIds).
      "compare:pair-9": ask(5, "pane-b"),
      "single:t2": idle,
    } as unknown as Parameters<typeof waitingAgentQuestions>[0]),
    { "4": { threadId: "t1" }, "5": { threadId: "pane-b" } },
  );
});

test("a compare pane's run asks under the pair's agent bar, marked on the pane's thread", async () => {
  // The stub page loads at once; a click on a Buy button is asked about (as in browser-agent-always-allow).
  const unsubscribe = useBrowserStore.subscribe(({ tabs }) => {
    for (const tab of tabs) if (tab.loading) queueMicrotask(() => useBrowserStore.getState().updateTab(tab.id, { loading: false }));
  });
  globals.__authFetch = async () => new Response(null, { status: 200 });
  const buy = { role: "button", name: "Buy now", tag: "button", href: "", formMethod: "", formAction: "", formHasPassword: false, submits: false };
  globals.__frameAgent = async (_tabId: string, op: Record<string, unknown>) =>
    op.op === "status"
      ? { installed: true, result: { ok: true, quietMs: 1000, doc: "r1" } }
      : op.op === "describe"
        ? { installed: true, result: { ok: true, info: buy, hit: "r5", sig: "s" } }
        : { installed: true, result: { ok: true, text: "page", links: [] } };
  globals.__approvalSyncs = [];
  useBrowserStore.getState().showChat("compare:pair-1");
  try {
    const run = { runKey: "run-pane-a", scope: "pane-a", chat: "compare:pair-1", userText: "open https://shop.example.com/" };
    const policy = { allowedDomains: [], blockedDomains: [] };
    await runBrowserAction({ id: "q0", sessionId: "s", op: "navigate", url: "https://shop.example.com/", direction: "down", policy }, run);
    const action = runBrowserAction({ id: "q1", sessionId: "s", op: "click", x: 40, y: 20, direction: "down", policy }, run);
    const deadline = performance.now() + 10_000;
    let asked = useBrowserAgentStore.getState().chats["compare:pair-1"]?.question ?? null;
    while (!asked && performance.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 10));
      asked = useBrowserAgentStore.getState().chats["compare:pair-1"]?.question ?? null;
    }
    assert.ok(asked, "the Buy click asks");
    assert.deepEqual(lastSync(), { waiting: { [String(asked.id)]: { threadId: "pane-a" } }, source: "browser" });
    answerQuestion(asked.id, false);
    await action;
  } finally {
    unsubscribe();
  }
});
