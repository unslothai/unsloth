// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { MessageRecord } from "../src/features/chat/types";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Storage = {
  readStoredChatMessages: (
    threadId: string,
  ) => Promise<{
    messages: MessageRecord[];
    fromBackend: boolean;
    backendMessages?: MessageRecord[];
    revision?: number;
    source?: string;
  }>;
};

class StubWriteCoordinator {
  closeAdmission(): () => void {
    return () => {};
  }
  confirmFinalState(): void {}
  idsRequiringFence(): string[] {
    return [];
  }
}

const legacyRow: MessageRecord = {
  id: "assistant-1",
  threadId: "thread-1",
  parentId: "user-1",
  role: "assistant",
  content: [{ type: "text", text: "Obsolete browser copy" }],
  createdAt: 1,
};

function loadStorage(backend: {
  getChatThread: () => Promise<unknown>;
  listChatMessages: (
    threadId: string,
    options: { onRevision?: (revision: number, source: string) => void },
  ) => Promise<MessageRecord[]>;
}, legacy: MessageRecord[] = [legacyRow]): Storage {
  return loadWithStubs<Storage>(
    new URL(
      "../src/features/chat/utils/chat-history-storage.ts",
      import.meta.url,
    ),
    {
      "../api/chat-api": {
        ChatThreadDeletedError: class extends Error {},
        getChatThread: backend.getChatThread,
        listChatMessages: backend.listChatMessages,
        syncChatMessages: async (_threadId: string, messages: MessageRecord[]) => messages,
        notifyChatHistoryUpdated: () => {},
      },
      "../db": {
        DEXIE_DB_NAME: "unsloth-chat",
        db: {
          threads: {},
          messages: {
            where: () => ({ equals: () => ({ toArray: async () => legacy }) }),
          },
          transaction: async () => undefined,
        },
      },
      "./chat-thread-tombstones": {
        isChatThreadDeleted: () => false,
        markChatThreadDeleted: () => {},
        markChatThreadsDeleted: () => {},
      },
      "./incognito-threads": { isThreadIncognito: () => false },
      "./thread-record-write-coordinator": {
        ThreadRecordWriteCoordinator: StubWriteCoordinator,
      },
      "../stores/fork-boundary-store": { setForkBoundary: () => {} },
    },
  );
}

test("a failed backend read served from the legacy copy is not a backend read", async () => {
  const storage = loadStorage({
    getChatThread: async () => {
      throw new Error("offline");
    },
    listChatMessages: async () => {
      throw new Error("offline");
    },
  });
  const { messages, fromBackend } = await storage.readStoredChatMessages("thread-1");
  assert.deepEqual(messages.map((m) => m.id), ["assistant-1"]);
  assert.equal(fromBackend, false);
});

test("a successful backend read is a backend read", async () => {
  const storage = loadStorage({
    getChatThread: async () => ({ id: "thread-1" }),
    listChatMessages: async () => [
      { ...legacyRow, content: [{ type: "text", text: "Server copy" }] },
    ],
  });
  const { messages, fromBackend } = await storage.readStoredChatMessages("thread-1");
  assert.equal(fromBackend, true);
  assert.equal(
    (messages[0].content as unknown as { text: string }[])[0].text,
    "Server copy",
  );
});

test("a failed thread lookup still hands back the listed rows for deletion checks", async () => {
  const serverRow = { ...legacyRow, content: [{ type: "text", text: "Server copy" }] };
  const storage = loadStorage({
    getChatThread: async () => {
      throw new Error("timeout");
    },
    listChatMessages: async () => [serverRow] as MessageRecord[],
  });
  const { fromBackend, backendMessages } = await storage.readStoredChatMessages("thread-1");
  assert.equal(fromBackend, true);
  assert.deepEqual(backendMessages?.map((m) => m.id), ["assistant-1"]);
});

test("an empty backend thread still shows the legacy copy after the import hint is set", async () => {
  const storage = loadStorage({
    getChatThread: async () => ({ id: "thread-1" }),
    listChatMessages: async () => [],
  });
  const { messages, fromBackend } = await storage.readStoredChatMessages("thread-1");
  assert.equal(fromBackend, true);
  assert.deepEqual(messages.map((m) => m.id), ["assistant-1"]);
});

test("an empty list with a failed thread lookup still reports the deletion", async () => {
  const storage = loadStorage({
    getChatThread: async () => {
      throw new Error("timeout");
    },
    listChatMessages: async () => [],
  }, []);
  const { messages, fromBackend, backendMessages } = await storage.readStoredChatMessages("thread-1");
  assert.equal(fromBackend, true);
  assert.deepEqual(messages, []);
  assert.deepEqual(backendMessages, []);
});

test("only a read of the server's rows alone carries their revision", async () => {
  const backend = {
    getChatThread: async () => ({ id: "thread-1" }),
    listChatMessages: async (
      _threadId: string,
      options: { onRevision?: (revision: number, source: string) => void },
    ) => {
      options.onRevision?.(7, "db");
      return [legacyRow];
    },
  };
  const alone = await loadStorage(backend, []).readStoredChatMessages("thread-1");
  assert.equal(alone.revision, 7);
  assert.equal(alone.source, "db");
  const partial = loadStorage({ ...backend, getChatThread: async () => undefined }, []);
  assert.equal((await partial.readStoredChatMessages("thread-1")).revision, undefined);
  const merged = await loadStorage(backend).readStoredChatMessages("thread-1");
  assert.equal(merged.revision, undefined);
});
