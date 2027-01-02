// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { beforeEach, mock } from "node:test";
import * as React from "react";
import type * as RowPages from "../src/features/chat/hooks/use-sidebar-row-pages.ts";
import type * as Storage from "../src/features/chat/utils/chat-history-storage.ts";
import type * as Tombstones from "../src/features/chat/utils/chat-thread-tombstones.ts";
import { sidebarRowQuery } from "../src/features/chat/utils/sidebar-row-query.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const KEY = "unsloth_chat_deleted_thread_ids";
const stored = new Map<string, string>();
Object.assign(globalThis, {
  window: globalThis,
  localStorage: {
    getItem: (key: string) => stored.get(key) ?? null,
    setItem: (key: string, value: string) => void stored.set(key, value),
  },
  indexedDB: { databases: async () => [] },
});
mock.timers.enable({ apis: ["Date"], now: 1_000_000 });
const later = (ms = 1000) => mock.timers.tick(ms);

let onServer: string[] = [];
let duringRequest = () => {};
let requests = 0;
beforeEach(() => {
  stored.clear();
  onServer = ["chat"];
  duringRequest = () => {};
  requests = 0;
});

async function answer<T>(read: (ids: string[]) => T): Promise<T> {
  requests += 1;
  const result = read([...onServer]);
  later();
  duringRequest();
  return result;
}

const thread = (id: string) => ({ id, title: id, modelType: "base", archived: false, createdAt: 1 });
const src = (path: string) => new URL(`../src/features/chat/${path}`, import.meta.url);
const emptyTable = {
  get: async () => undefined,
  toArray: async () => [],
  toCollection: () => emptyTable,
  where: () => ({ equals: () => emptyTable, anyOf: () => emptyTable }),
};

/** One page load: everything in memory is new, the browser's storage is not. */
function openPage() {
  const tombstones = loadWithStubs<typeof Tombstones>(src("utils/chat-thread-tombstones.ts"), {});
  const storage = loadWithStubs<typeof Storage>(src("utils/chat-history-storage.ts"), {
    "../api/chat-api": {
      ChatThreadDeletedError: class extends Error {},
      getChatThread: (id: string) => answer((ids) => (ids.includes(id) ? thread(id) : null)),
      buildBackendChatExport: () =>
        answer((ids) => ({ threads: ids.map(thread), messages: ids.map((id) => ({ id: `${id}-1`, threadId: id })) })),
      listChatThreads: () => answer((ids) => ids.map(thread)),
      listChatImportLedger: async () => new Set(),
    },
    "../db": { DEXIE_DB_NAME: "unsloth-chat", db: { threads: emptyTable, messages: emptyTable } },
    "./chat-thread-tombstones": tombstones,
    "./incognito-threads": { isThreadIncognito: () => false },
    "./thread-record-write-coordinator": { ThreadRecordWriteCoordinator: class {} },
    "../stores/fork-boundary-store": { setForkBoundary: () => {} },
  });
  const pages = loadWithStubs<typeof RowPages>(src("hooks/use-sidebar-row-pages.ts"), {
    react: React,
    "@/features/auth": { getAuthSessionEpoch: () => 0 },
    "../api/chat-api": {
      fetchSidebarRows: () =>
        answer((ids) => ({
          rows: ids.length ? [{ id: "row", type: "compare", threadIds: ids, title: "row", createdAt: 1, updatedAt: 1 }] : [],
          nextCursor: null,
          hasMore: false,
        })),
    },
    "../utils/chat-history-storage": { settleLegacyChatImport: async () => true },
    "../utils/chat-thread-tombstones": tombstones,
    "../utils/remote-history-watch": {},
    "../utils/repair-legacy-chat-titles": { repairLegacyChatTitles: async () => {} },
    "../utils/sidebar-row-pager": {},
    "../utils/sidebar-row-query": {},
    "./use-chat-sidebar-items": {},
  });
  const reads: Record<string, () => Promise<string[]>> = {
    sidebar: async () =>
      (await pages.fetchSidebarRowPage(sidebarRowQuery({}), 20, null)).rows.flatMap((row) => row.threadIds ?? []),
    "full list": async () => (await storage.listStoredChatThreads()).map(({ id }) => id),
    address: async () => {
      const found = await storage.getStoredChatThread("chat");
      return found ? [found.id] : [];
    },
    export: async () => {
      const { threads, messages } = await storage.buildStoredChatExport();
      assert.equal(messages.length, threads.length);
      return (threads as { id: string }[]).map(({ id }) => id);
    },
  };
  return { ...tombstones, reads };
}

for (const name of Object.keys(openPage().reads)) {
  test(`${name}: a deleted chat the server has again after a restore is shown`, async () => {
    openPage().markChatThreadsDeleted(["chat"]);
    later();
    assert.deepEqual(await openPage().reads[name](), ["chat"]);
    assert.equal(stored.get(KEY), "[]");
  });

  test(`${name}: a chat stays hidden while its delete is on the way, also after a reload`, async () => {
    const page = openPage();
    page.markChatThreadsDeleted(["chat"], { quiet: true });
    later(60_000);
    assert.deepEqual(await page.reads[name](), []);
    assert.deepEqual(await openPage().reads[name](), []);
  });

  test(`${name}: an answer from before the delete does not bring the chat back`, async () => {
    const page = openPage();
    page.markChatThreadsDeleted(["chat"]);
    later();
    duringRequest = () => page.markChatThreadsDeleted(["chat"]);
    await page.reads[name]();
    assert.equal(page.isChatThreadDeleted("chat"), true);
    onServer = [];
    later();
    assert.deepEqual(await page.reads[name](), []);
  });
}

test("a delete that never got its answer hides the chat only until the server must have decided", async () => {
  openPage().markChatThreadDeleted("chat");
  later(10 * 60_000);
  assert.deepEqual(await openPage().reads.sidebar(), ["chat"]);
});

test("both chats of a restored comparison come back in one row", async () => {
  onServer = ["left", "right"];
  openPage().markChatThreadsDeleted(onServer);
  later();
  assert.deepEqual(await openPage().reads.sidebar(), ["left", "right"]);
});

test("a chat whose delete is on the way is answered without asking the server", async () => {
  const page = openPage();
  page.markChatThreadsDeleted(["chat"], { quiet: true });
  assert.deepEqual(await page.reads.address(), []);
  assert.equal(requests, 0);
});
