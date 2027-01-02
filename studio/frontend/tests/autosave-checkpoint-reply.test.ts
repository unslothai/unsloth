// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { MessageRepository } from "@assistant-ui/core/internal";
import * as researchSync from "../src/features/chat/utils/research-message-sync.ts";
import * as savedUsage from "../src/features/chat/utils/saved-context-usage.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Exported = {
  headId: string | null;
  messages: { parentId: string | null; message: Record<string, unknown> & { id: string } }[];
};

type Note = (remoteId: string, items: Exported["messages"]) => void;

type Sync = (
  remoteId: string,
  exp: Exported,
  options?: { replyOnly?: boolean; pruneMissing?: boolean },
) => Promise<void>;

class ChatMessagesMissingError extends Error {}

function harness() {
  const saved: Record<string, unknown>[] = [];
  const synced: Record<string, unknown>[][] = [];
  const leftOut: string[][] = [];
  const fail: Error[] = [];
  const temporary = new Set<string>();
  const stored = new Map<string, Record<string, unknown>>();
  const reads: string[] = [];
  const module = loadWithStubs<{ syncExportedRepositoryToBackend: Sync; noteMessagesStored: Note }>(
    new URL("../src/features/chat/utils/delete-thread-message.ts", import.meta.url),
    {
      "@assistant-ui/core/internal": { MessageRepository },
      "../api/chat-api": {
        ChatMessagesMissingError,
        listChatMessages: async () => {
          reads.push("all");
          return [...stored.values()];
        },
        getChatMessage: async (_thread: string, id: string) => {
          reads.push(id);
          return stored.get(id) ?? null;
        },
      },
      "./chat-history-storage": {
        ensureStoredChatThread: async () => {},
        isThreadIncognito: (id: string) => temporary.has(id),
        saveStoredChatMessage: async (record: Record<string, unknown>) => {
          saved.push(record);
          return record;
        },
        syncStoredChatMessages: async (
          _id: string,
          records: Record<string, unknown>[],
          options: { storedMessageIds: string[] },
        ) => {
          synced.push(records);
          leftOut.push(options.storedMessageIds);
          const error = fail.shift();
          if (error) throw error;
          return records;
        },
      },
      "./research-message-sync": researchSync,
      "./saved-context-usage": savedUsage,
    },
  );
  const sent = () => synced.map((records) => records.map((record) => record.id));
  const { syncExportedRepositoryToBackend: sync, noteMessagesStored: note } = module;
  return { sync, note, saved, synced, sent, leftOut, fail, temporary, stored, reads };
}

const image = { type: "image", image: `data:image/png;base64,${"A".repeat(400_000)}` };

function chat(headRole: "user" | "assistant"): Exported {
  const messages: Exported["messages"] = [
    {
      parentId: null,
      message: {
        id: "u0",
        role: "user",
        content: [image, { type: "text", text: "what is this" }],
        createdAt: new Date(1000),
      },
    },
    {
      parentId: "u0",
      message: {
        id: "a0",
        role: "assistant",
        content: [{ type: "text", text: "a cat" }],
        createdAt: new Date(2000),
      },
    },
    {
      parentId: "a0",
      message: {
        id: "u1",
        role: "user",
        content: [{ type: "text", text: "and now?" }],
        createdAt: new Date(3000),
      },
    },
  ];
  if (headRole === "assistant") {
    messages.push({
      parentId: "u1",
      message: {
        id: "a1",
        role: "assistant",
        content: [{ type: "text", text: "still stream" }],
        createdAt: new Date(4000),
      },
    });
  }
  return { headId: headRole === "assistant" ? "a1" : "u1", messages };
}

test("a mid-run checkpoint saves only the reply being written, not the earlier image", async () => {
  const h = harness();
  await h.sync("remote-1", chat("assistant"), { replyOnly: true });
  assert.deepEqual(h.synced, []);
  assert.equal(h.saved.length, 1);
  assert.equal(h.saved[0].id, "a1");
  assert.equal(h.saved[0].parentId, "u1");
  assert.equal(h.saved[0].threadId, "remote-1");
  assert.deepEqual(h.saved[0].content, [{ type: "text", text: "still stream" }]);
  assert.ok(JSON.stringify(h.saved).length < 1_000);
});

test("a checkpoint with no reply yet still saves the whole thread", async () => {
  const h = harness();
  await h.sync("remote-1", chat("user"), { replyOnly: true });
  assert.deepEqual(h.saved, []);
  assert.deepEqual(h.synced[0].map((r) => r.id), ["u0", "a0", "u1"]);
});

test("the first save of a chat sends all of it, later ones only what changed", async () => {
  const h = harness();
  const exp = chat("user");
  await h.sync("remote-1", exp);
  const asked = { ...exp, messages: [...exp.messages, chat("assistant").messages[3]], headId: "a1" };
  await h.sync("remote-1", asked);
  const [first, ...rest] = asked.messages;
  const edited = { ...asked, messages: [{ ...first, message: { ...first.message } }, ...rest] };
  await h.sync("remote-1", edited);
  await h.sync("remote-1", edited);
  assert.deepEqual(h.sent(), [["u0", "a0", "u1"], ["a1"], ["u0"], []]);
  assert.deepEqual(h.leftOut, [[], ["u0", "a0", "u1"], ["a0", "u1", "a1"], ["u0", "a0", "u1", "a1"]]);
  assert.deepEqual(h.saved, []);
});

test("a chat opened from the backend sends only the new message and any parent it repaired", async () => {
  const h = harness();
  const exp = chat("user");
  h.note("remote-1", [exp.messages[0]]);
  await h.sync("remote-1", exp);
  assert.deepEqual(h.sent(), [["a0", "u1"]]);
  assert.deepEqual(h.leftOut, [["u0"]]);
  assert.match(
    readSrc("features/chat/runtime-provider.tsx"),
    /messages\.filter\(\(\{ parentId \}, i\) => parentId === \(ordered\[i\]\.record\.parentId \?\? null\)\)/,
  );
});

test("a message the chat has just saved is left out of the autosave that follows", async () => {
  const h = harness();
  const exp = chat("user");
  h.note("remote-1", [exp.messages[2]]);
  await h.sync("remote-1", exp);
  assert.deepEqual(h.sent(), [["u0", "a0"]]);
  assert.deepEqual(h.leftOut, [["u1"]]);
  const provider = readSrc("features/chat/runtime-provider.tsx");
  const append = provider.slice(provider.indexOf("append({ parentId, message }"), provider.indexOf("return trackHistoryAppend(message.id, write)"));
  assert.match(
    append,
    /const stored = await saveStoredChatMessage\(record, thread\);[\s\S]*if \(message\.role === "user" && stored !== record\)\s*noteMessagesStored\(remoteId, \[\s*\{ parentId: parentId \?\? null, message \},/,
  );
  const autosave = provider.slice(provider.indexOf("function ThreadBackendAutosave("));
  assert.ok(
    autosave.indexOf("pendingHistoryAppendByMessageId.get(message.id)") <
      autosave.indexOf("await syncExportedRepositoryToBackend("),
    "the autosave starts with the run: it has to wait for the message on its way up",
  );
});

test("a message under another parent or in another chat is sent again", async () => {
  const h = harness();
  const exp = chat("user");
  await h.sync("remote-1", exp);
  const moved = { ...exp, messages: exp.messages.map((m, i) => (i === 2 ? { ...m, parentId: "u0" } : m)) };
  await h.sync("remote-1", moved);
  await h.sync("remote-2", moved);
  assert.deepEqual(h.sent().slice(1), [["u1"], ["u0", "a0", "u1"]]);
});

test("a save that failed, and a checkpoint of the reply, leave their messages to be sent", async () => {
  const h = harness();
  const exp = chat("assistant");
  h.fail.push(new Error("offline"));
  await assert.rejects(h.sync("remote-1", exp), /offline/);
  await h.sync("remote-1", exp, { replyOnly: true });
  await h.sync("remote-1", exp);
  assert.deepEqual(h.sent()[1], ["u0", "a0", "u1", "a1"]);
});

test("a chat the backend lost messages of is saved whole, then and from then on", async () => {
  const h = harness();
  const exp = chat("assistant");
  await h.sync("remote-1", exp);
  h.fail.push(new ChatMessagesMissingError());
  await h.sync("remote-1", exp);
  await h.sync("remote-1", exp);
  const all = ["u0", "a0", "u1", "a1"];
  assert.deepEqual(h.sent(), [all, [], all, all]);
  assert.deepEqual(h.leftOut, [[], all, [], []]);
});

test("a temporary chat's messages are all sent once it is kept", async () => {
  const h = harness();
  const exp = chat("assistant");
  h.temporary.add("remote-1");
  const during = h.sync("remote-1", exp);
  await Promise.resolve();
  h.temporary.delete("remote-1");
  await during;
  await h.sync("remote-1", exp);
  assert.deepEqual(h.sent()[1], ["u0", "a0", "u1", "a1"]);
});

test("a reply the server ran is read back alone, with the rest of the chat left out", async () => {
  const h = harness();
  const exp = chat("assistant");
  for (const id of ["a0", "a1"]) {
    const item = exp.messages.find(({ message }) => message.id === id)!;
    (item.message as { metadata?: unknown }).metadata = { custom: { generationRunId: id, serverManaged: true } };
  }
  for (const { message, parentId } of exp.messages) {
    const metadata = message.role === "assistant" ? { serverManaged: true } : undefined;
    h.stored.set(message.id, { id: message.id, role: message.role, parentId, content: `stored ${message.id}`, metadata });
  }
  h.note("remote-1", exp.messages.slice(0, 3));
  await h.sync("remote-1", exp);
  assert.deepEqual(h.reads, ["a1", "u1"]);
  assert.deepEqual([h.sent()[0], h.synced[0][0].content, h.leftOut[0]], [["a1"], "stored a1", ["u0", "a0", "u1"]]);

  const prompt = { ...exp.messages[0].message };
  await h.sync("remote-1", { ...exp, messages: [{ parentId: null, message: prompt }, ...exp.messages.slice(1)] });
  assert.deepEqual(h.reads.slice(2), ["a0", "u0"]);
  assert.deepEqual([h.sent()[1], h.synced[1][0].content], [["u0"], "stored u0"]);

  await h.sync("remote-1", exp, { pruneMissing: true });
  assert.deepEqual(h.reads.slice(4), ["all"]);
});

test("a save that prunes still sends the whole chat", async () => {
  const h = harness();
  const exp = chat("assistant");
  await h.sync("remote-1", exp);
  await h.sync("remote-1", exp, { pruneMissing: true });
  assert.deepEqual(h.sent()[1], ["u0", "a0", "u1", "a1"]);
});

test("a failed whole-chat save keeps later checkpoints whole until one lands", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(
    provider,
    /const partial = replyOnly && !fullSaveDueRef\.current\.has\(threadId\);\s*if \(!partial\) fullSaveDueRef\.current\.add\(threadId\);\s*await syncExportedRepositoryToBackend\(remoteId, exported, \{\s*replyOnly: partial,\s*\}\);\s*if \(!partial\) fullSaveDueRef\.current\.delete\(threadId\);/,
  );
});
