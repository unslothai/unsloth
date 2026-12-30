// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A browser drops requests past about a thousand, so an action on many chats sends a few at a time.

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";
import vm from "node:vm";

import { readSrc } from "./helpers/kit.ts";
import { nameFailures } from "../src/lib/name-failures.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";
import ts from "./helpers/typescript.mjs";

register("./sidebar-items-resolver.mjs", import.meta.url);

const { recorder, resetRecorder, updateStoredChatThread } = await import(
  "./helpers/store-stubs/sidebar-items-deps.ts"
);
const chats = await import("../src/features/chat/hooks/use-chat-sidebar-items.ts");

const ids = Array.from({ length: 1500 }, (_, i) => `t${i}`);
const items = ids.map((id) => ({ type: "single" as const, id, title: id, createdAt: 1, updatedAt: 1 }));
const AT_MOST = 16;

const ACTIONS: [string, () => Promise<unknown>][] = [
  ["Archive all", () => chats.archiveAllChatItems()],
  ["archive", () => chats.archiveChatItems(items, undefined, () => {})],
  ["sleep", () => chats.sleepChatItems(items, { until: 9 }, undefined, () => {})],
  ["wake", () => chats.wakeChatItems(items)],
  [
    "move to a project",
    () => {
      const page = readSrc("features/library/chats/chats-library.tsx");
      const handler = page.slice(page.indexOf("const moveToProject ="), page.indexOf("const fileInSection ="));
      return new Promise((resolve, reject) => {
        vm.runInNewContext(ts.transpile(`${handler}\nmoveToProject;`, { target: ts.ScriptTarget.ES2022 }), {
          Promise,
          setSelection() {},
          run: (action: () => Promise<unknown>) => void action().then(resolve, reject),
          writeEachChat: chats.writeEachChat,
          moveChatItemToProject: ({ id }: { id: string }) => updateStoredChatThread(id, {}, { notify: false }),
          notifyChatHistoryUpdated() {},
          projectNames: new Map(),
          t: String,
        })(items, "project");
      });
    },
  ],
];

for (const [action, run] of ACTIONS) {
  test(`${action}: every one of 1,500 chats is written, a few at a time`, async () => {
    resetRecorder(ids.map((id) => ({ id })));
    await run();
    assert.deepEqual(recorder.patched, ids);
    assert.ok(recorder.peak <= AT_MOST, `${recorder.peak} at once`);
  });
}

test("one chat that fails does not stop the others and is named", async () => {
  resetRecorder(ids.map((id) => ({ id })), ["t3"]);
  await assert.rejects(() => chats.sleepChatItems(items, { until: 9 }, undefined, () => {}), {
    message: "t3: PATCH failed for t3",
  });
  assert.equal(recorder.patched.length, ids.length - 1);
  assert.equal(recorder.notifications, 1, "the sidebar shows the ones that sleep");
});

test("a chat still waiting at sign-out is not written for the next account", async () => {
  resetRecorder(ids.map((id) => ({ id })));
  const done = chats.wakeChatItems(items);
  while (recorder.patched.length === 0) await Promise.resolve();
  recorder.epoch += 1;
  const open = recorder.open;
  const before = recorder.patched.length;
  // The sign-in page must not show the titles of the account that left.
  await assert.rejects(done, { message: "Signed out before the change was saved." });
  assert.ok(recorder.patched.length <= before + open, `${recorder.patched.length} written`);
});

test("chats handled one after the other also stop at a sign-out", async () => {
  resetRecorder([]);
  const sent: string[] = [];
  const { done, error } = await chats.eachChat(
    items,
    async ({ id }) => {
      sent.push(id);
      if (id === "t2") recorder.epoch += 1;
    },
    1,
  );
  assert.deepEqual(sent, ["t0", "t1", "t2"]);
  assert.equal(done.length, 3);
  assert.equal(error?.message, "Signed out before the change was saved.");
});

test("the failure text names a few chats for each reason", () => {
  const because = (name: string, reason: string) => ({ name, reason: new Error(reason) });
  assert.equal(
    nameFailures([
      ...["a", "b", "c", "d", "e"].map((name) => because(name, "In use.")),
      because("f", "Gone."),
    ]),
    "a, b, c, +2: In use.\nf: Gone.",
  );
});

/** The given functions, and one that does nothing for every other name. */
const quiet = (own: Record<string, unknown>) =>
  new Proxy(own, { get: (_, name) => own[name as string] ?? (() => undefined) });

function storage(getChatThread: (id: string) => Promise<object | null>) {
  const none = { get: async () => undefined, toArray: async () => [] };
  const url = (name: string) => new URL(`../src/features/chat/utils/${name}.ts`, import.meta.url);
  return loadWithStubs<typeof import("../src/features/chat/utils/chat-history-storage.ts")>(
    url("chat-history-storage"),
    {
      "../api/chat-api": {
        ChatThreadDeletedError: class extends Error {},
        isChatNotArchived: () => false,
        deleteChatThreads: async () => {
          throw new Error("the answer was lost");
        },
        getChatThread,
      },
      "../db": { DEXIE_DB_NAME: "unsloth-chat", db: { threads: none, messages: none } },
      "./chat-thread-tombstones": quiet({ isChatThreadDeleted: () => false }),
      "./incognito-threads": quiet({ isThreadIncognito: () => false }),
      "./thread-record-write-coordinator": loadWithStubs(url("thread-record-write-coordinator"), {}),
      "../stores/fork-boundary-store": { setForkBoundary: () => {} },
    },
  );
}

test("a chat deleted elsewhere is an error only for an action the user asked for", async () => {
  const { updateStoredChatThread: write } = storage(async () => null);
  assert.equal(await write("t0", { archived: true }), undefined);
  await assert.rejects(() => write("t0", { archived: true }, { ifDeleted: "That chat has been deleted." }), /has been deleted/);
});

test("a delete of many whose answer was lost is checked a few chats at a time", async () => {
  let open = 0;
  let peak = 0;
  let asked = 0;
  const answer = (left: string | null) => async (id: string) => {
    asked += 1;
    open += 1;
    peak = Math.max(peak, open);
    await Promise.resolve();
    open -= 1;
    return id === left ? { id } : null;
  };
  await storage(answer(null)).deleteStoredChatThreads(ids);
  assert.equal(asked, ids.length);
  assert.ok(peak <= AT_MOST, `${peak} at once`);
  await assert.rejects(() => storage(answer("t1400")).deleteStoredChatThreads(ids), /the answer was lost/);
});
