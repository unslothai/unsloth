// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Message = { id: string; text: string; metadata?: object };
type ApiModule = {
  listChatMessages: (threadId: string, options?: { onRevision: (revision: number, source: string) => void }) => Promise<Message[]>;
  deleteChatThreads: (threadIds: string[]) => Promise<string[]>;
  syncChatMessages: (threadId: string, messages: Message[], options?: object) => Promise<Message[]>;
  confirmedChatMessageIds: (threadId: string) => Set<string>;
};

/** A server with `perPage` messages to a page; `old` is one from before pages. */
function harness(perPage: number, { old = false } = {}) {
  const server = {
    messages: [] as Message[],
    revision: 1,
    session: 0,
    /** What the read said about the chat's revision. */
    readAt: null as string | null,
    exists: true,
    knowsChanged: true,
    asked: [] as string[],
    sent: 0,
    beforeAnswer: undefined as ((request: string) => void) | undefined,
    /** Holds back answers already made. */
    slow: undefined as Promise<void> | undefined,
  };
  const digest = (message: Message) => JSON.stringify(message);
  const answer = (body: { messages: Message[] } | null, dated = !old) => {
    server.sent += body?.messages.length ?? 0;
    // What crosses the network is a copy.
    const text = JSON.stringify(body);
    const headers: Record<string, string> = {
      "X-Unsloth-Chat-Revision": String(server.revision),
      "X-Unsloth-Chat-Source": "db",
    };
    return {
      status: body ? 200 : 404,
      ok: Boolean(body),
      headers: { get: (name: string) => (dated ? headers[name] ?? null : null) },
      json: async () => JSON.parse(text),
    };
  };
  const page = (rows: Message[]) => ({
    messages: rows.slice(0, perPage),
    digests: rows.slice(0, perPage).map(digest),
    more: rows.length > perPage,
  });
  const authFetch = async (url: string, init?: RequestInit) => {
    const { slow } = server;
    const made = respond(url, init);
    await slow;
    return made;
  };
  const respond = (url: string, init?: RequestInit) => {
    if (init?.method === "DELETE") {
      server.exists = false;
      return answer({ messages: [] });
    }
    const { pathname, searchParams } = new URL(url, "http://studio");
    if (init?.method === "PUT") {
      const { deletedMessageIds } = JSON.parse(String(init.body)) as { deletedMessageIds: string[] };
      server.messages = server.messages.filter(({ id }) => !deletedMessageIds.includes(id));
      const echo = searchParams.get("echoMessages") !== "false";
      server.asked.push(echo ? "save with echo" : "save");
      return answer({ messages: echo ? server.messages : [] });
    }
    const after = searchParams.get("after");
    const request = init?.method === "POST" ? "changed" : after === null ? "read" : `after ${after}`;
    server.asked.push(request);
    server.beforeAnswer?.(request);
    if (!server.exists) return answer(null);
    if (pathname.endsWith("/messages:changed")) {
      if (!server.knowsChanged) return answer(null);
      const { known } = JSON.parse(String(init?.body)) as { known: Record<string, string> };
      const ids = server.messages.map(({ id }) => id);
      return answer({ ...page(server.messages.filter((m) => known[m.id] !== digest(m))), ids } as never);
    }
    if (old || !searchParams.has("pageBytes")) return answer({ messages: server.messages });
    const from = after === null ? 0 : server.messages.findIndex(({ id }) => id === after) + 1;
    return answer(page(server.messages.slice(from)));
  };
  const anything = new Proxy({}, { get: () => () => {} });
  const module = loadWithStubs<ApiModule>(
    new URL("../src/features/chat/api/chat-api.ts", import.meta.url),
    {
      "./chat-generation-api": {},
      "./thread-read-cache.ts": anything,
      "@/lib/sse-framing": {},
      "@/features/auth": { authFetch, getAuthSessionEpoch: () => server.session },
      "@/lib/format-fastapi-error": { formatApiErrorBody: () => null },
      "../types": {},
      "../types/api": {},
      "../utils/chat-history-revision": anything,
      "../utils/openapi-support": {},
      "../utils/load-warning-toast": {},
      "../lib/load-request": {},
      "./generation-length.ts": {},
      "./gguf-variants-request": {},
      "./padded-response": {},
      "../utils/chat-edited-sampling-keys": {},
      "@/features/hf-auth": {},
      "@/features/igpu-carveout": {},
      "@/features/hub/lib/abort-signals": {
        disposableTimeoutSignal: () => ({ signal: new AbortController().signal, dispose: () => {} }),
      },
      "@/features/hub/lib/hub-token-header": {},
      "@/features/hub/lib/network": {},
      "@/features/native-intents/api": {},
      "@/features/settings/low-disk-check": {},
      "@/lib/model-lifecycle-events": {},
    },
  );
  const read = async () => {
    server.asked.length = 0;
    server.sent = 0;
    server.readAt = null;
    return module.listChatMessages("t1", {
      onRevision: (revision, source) => { server.readAt = `${source} ${revision}`; },
    });
  };
  return { server, read, module };
}

const chat = (n: number): Message[] => Array.from({ length: n }, (_, i) => ({ id: `m${i}`, text: `text ${i}` }));

test("a chat that fits one page is read with one request, every time", async () => {
  const { server, read } = harness(5);
  server.messages = chat(5);
  for (let i = 0; i < 2; i += 1) {
    assert.deepEqual(await read(), server.messages);
    assert.deepEqual(server.asked, ["read"]);
  }
});

test("a long chat arrives in pages, and a later read brings only what changed", async () => {
  const { server, read, module } = harness(2);
  server.messages = chat(5);
  assert.deepEqual(await read(), server.messages);
  assert.deepEqual(server.asked, ["read", "after m1", "after m3"]);
  assert.deepEqual([...module.confirmedChatMessageIds("t1")], ["m0", "m1", "m2", "m3", "m4"]);

  assert.deepEqual(await read(), server.messages);
  assert.deepEqual([server.asked, server.sent], [["changed"], 0]);

  // Edited, deleted, added and reordered.
  server.messages = [server.messages[2], { id: "m0", text: "edited" }, ...server.messages.slice(3), { id: "m9", text: "new" }];
  assert.deepEqual(await read(), server.messages);
  assert.deepEqual([server.asked, server.sent], [["changed"], 2]);

  // More changes than one page holds.
  server.messages = server.messages.map((message) => ({ ...message, text: `${message.text}!` }));
  assert.deepEqual(await read(), server.messages);
  assert.deepEqual([server.asked, server.sent], [["changed", "changed", "changed"], 5]);
});

test("a write while the pages arrive is caught up with", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  server.beforeAnswer = (request) => {
    if (request !== "after m1") return;
    server.revision += 1;
    server.messages = [{ id: "m0", text: "edited" }, ...server.messages.slice(2)];
    server.beforeAnswer = undefined;
  };
  assert.deepEqual(await read(), server.messages);
  assert.equal(server.asked.at(-1), "changed");
  assert.equal(server.messages[0].text, "edited");
});

test("a write that touched no message costs no second read of the pages", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  server.beforeAnswer = () => { server.revision += 1; };
  assert.deepEqual(await read(), server.messages);
  assert.deepEqual([server.asked, server.sent], [["read", "after m1", "after m3", "changed"], 5]);
});

test("callers own the records they get", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  const first = await read();
  first[0].metadata = { shown: true };
  first.reverse();
  assert.deepEqual(await read(), server.messages);
});

test("two reads at once both get the chat", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  await read();
  server.messages = [...server.messages.slice(1), { id: "m9", text: "new" }];
  const [one, two] = await Promise.all([read(), read()]);
  assert.deepEqual([one, two], [server.messages, server.messages]);
});

test("a slower read at the same time leaves the later one with what is stored", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  await read();
  server.messages = [{ id: "m0", text: "edited" }, ...server.messages.slice(1)];
  server.revision += 1;
  let release = () => {};
  server.slow = new Promise((resolve) => { release = resolve; });
  const early = read();
  server.messages = chat(5);
  server.revision += 1;
  const late = read();
  release();
  assert.equal((await early)[0].text, "edited");
  assert.deepEqual(await late, chat(5));
  server.slow = undefined;
  assert.deepEqual(await read(), chat(5));
});

test("only the long chats read last are kept", async () => {
  const { server, read, module } = harness(2);
  server.messages = chat(5);
  await read();
  for (const id of ["t2", "t3", "t4"]) await module.listChatMessages(id);
  await read();
  assert.deepEqual(server.asked, ["changed"]);
  for (const id of ["t5", "t6", "t7", "t8"]) await module.listChatMessages(id);
  assert.deepEqual(await read(), chat(5));
  assert.deepEqual(server.asked, ["read", "after m1", "after m3"]);
});

test("a server without pages, or one that lost the second route, still gives the whole chat", async () => {
  const before = harness(2, { old: true });
  before.server.messages = chat(5);
  assert.deepEqual(await before.read(), before.server.messages);
  assert.deepEqual(before.server.asked, ["read"]);

  const { server, read } = harness(2);
  server.messages = chat(5);
  await read();
  server.knowsChanged = false;
  assert.deepEqual(await read(), server.messages);
  assert.deepEqual(server.asked, ["changed", "read", "after m1", "after m3"]);
  server.beforeAnswer = () => { server.revision += 1; };
  assert.deepEqual(await read(), server.messages);
  assert.equal(server.asked.at(-1), "read");
});

test("a deleted chat reads as empty and leaves nothing behind", async () => {
  const { server, read, module } = harness(2);
  server.messages = chat(5);
  await read();
  await module.deleteChatThreads(["t1"]);
  assert.deepEqual(await read(), []);
  assert.deepEqual(server.asked, ["read"]);
});

test("deleting from a long chat reads back what is stored, not all of it", async () => {
  const { server, read, module } = harness(2);
  const remove = async (id: string) => {
    server.asked.length = 0;
    server.sent = 0;
    return module.syncChatMessages("t1", [], { pruneMissing: true, deletedMessageIds: [id] });
  };
  server.messages = chat(5);
  await read();
  assert.deepEqual(await remove("m4"), chat(4));
  assert.deepEqual([server.asked, server.sent], [["save", "changed"], 0]);

  const short = harness(9);
  short.server.messages = chat(5);
  await short.read();
  short.server.asked.length = 0;
  const stored = await short.module.syncChatMessages("t1", [], { deletedMessageIds: ["m4"] });
  assert.deepEqual(stored, chat(4));
  assert.deepEqual(short.server.asked, ["save with echo"]);
});

test("a chat kept for one account is not used for the next", async () => {
  const { server, read } = harness(2);
  server.messages = chat(5);
  await read();
  server.session = 1;
  assert.deepEqual(await read(), chat(5));
  assert.ok(!server.asked.includes("changed"));
});

test("every kind of read says at which revision the chat was", async () => {
  for (const messages of [2, 5]) {
    const { server, read } = harness(2);
    server.messages = chat(messages);
    for (server.revision = 7; server.revision < 9; server.revision += 1) {
      await read();
      assert.equal(server.readAt, `db ${server.revision}`);
    }
    // Caught up with a write: the revision after it.
    server.beforeAnswer = (request) => { if (request === "after m1") server.revision += 1; };
    server.session += 1;
    await read();
    assert.equal(server.readAt, `db ${server.revision}`);
  }
  const { server, read } = harness(2, { old: true });
  server.messages = chat(5);
  await read();
  assert.equal(server.readAt, null);
});
