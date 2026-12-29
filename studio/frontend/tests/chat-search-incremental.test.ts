// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { installLocalStorageFake } from "./helpers/kit.ts";

register("./chat-search-server-resolver.mjs", import.meta.url);
const { fireWindowEvent } = installLocalStorageFake();
Object.assign(window, { dispatchEvent: () => true });

const HOOK = new URL(
  "../src/features/chat/hooks/use-chat-search-index.ts",
  import.meta.url,
).href;
type Hook = typeof import("../src/features/chat/hooks/use-chat-search-index.ts");
const index = (await import(HOOK)) as Hook;
// A separate module copy; fullBuild() sends no revisions, so it never keeps a text.
const full = (await import(`${HOOK}?full`)) as Hook;
const { searchChatMessages } = await import("../src/features/chat/api/chat-api.ts");
const { searchUntilAnswered } = await import("../src/features/chat/hooks/use-unloaded-chat-matches.ts");
const { selectVisibleChats, serverTerms } = await import("../src/features/chat/utils/chat-search-tabs.ts");
const {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_MARK_KEY,
  setAuthSessionEpochForTest,
} = await import("./helpers/store-stubs/chat-search-auth.ts");

interface Message {
  id: string;
  threadId: string;
  role: string;
  content: unknown;
  attachments?: unknown;
  createdAt: number;
}
interface Thread {
  id: string;
  title: string;
  pairId?: string;
  projectId?: string | null;
  forkedFromThreadId?: string;
  archived: boolean;
  createdAt: number;
  updatedAt?: number;
}

/** Counts like the triggers in storage/studio_db.py and answers like routes/chat_history.py. */
class Server {
  threads = new Map<string, Thread>();
  messages = new Map<string, Message[]>();
  revisions = new Map<string, number>();
  history = 0;
  run = 1;
  sendsRevisions = true;
  /** Messages in one answer, for a page that asks for no more than some bytes. */
  perPage: number | null = null;
  failing = new Set<string>();
  afterRead: (() => void) | null = null;
  readThreads: string[] = [];
  bytes = 0;
  batches = 0;
  searchFailures = 0;
  searches: number[] = [];

  saveThread(thread: Thread) {
    this.history++;
    const at = this.revisions.get(thread.id);
    this.revisions.set(
      thread.id,
      at !== undefined
        ? at + 1
        : this.threads.has(thread.id)
          ? 1
          : this.history,
    );
    this.threads.set(thread.id, thread);
    if (!this.messages.has(thread.id)) this.messages.set(thread.id, []);
  }
  setMessages(id: string, messages: Message[]) {
    this.history++;
    this.revisions.set(id, (this.revisions.get(id) ?? 0) + 1);
    this.messages.set(id, messages);
  }
  deleteThread(id: string) {
    this.history++;
    this.threads.delete(id);
    this.messages.delete(id);
    this.revisions.delete(id);
  }
  /** An older copy of the database, whose counters run again from lower numbers. */
  copy() {
    const [threads, messages, revisions, history] = [
      new Map(this.threads),
      new Map(this.messages),
      new Map(this.revisions),
      this.history,
    ];
    return () => {
      this.threads = new Map(threads);
      this.messages = new Map(messages);
      this.revisions = new Map(revisions);
      this.history = history;
      this.run++;
    };
  }

  answer(url: string, init?: RequestInit): Response {
    if (url.startsWith("/api/chat/threads?")) {
      return Response.json({ threads: [...this.threads.values()] });
    }
    const one = /^\/api\/chat\/threads\/([^/]+)(\/messages)?(?:\?pageBytes=\d+)?$/.exec(url);
    if (one) {
      const thread = this.threads.get(decodeURIComponent(one[1]));
      if (!thread) return Response.json({}, { status: 404 });
      return Response.json(
        one[2] ? { messages: this.messages.get(thread.id) } : thread,
      );
    }
    if (url === "/api/chat/messages:search") {
      const { terms, threadIds } = JSON.parse(String(init?.body)) as { terms: string[]; threadIds?: string[] };
      this.searches.push(terms.length);
      if (this.searchFailures > 0) {
        this.searchFailures -= 1;
        throw new TypeError("Failed to fetch");
      }
      const holding = (term: string, role: string) =>
        [...this.messages]
          .filter(([id]) => !threadIds || threadIds.includes(id))
          .filter(([, list]) => list.some((m) => m.role === role && JSON.stringify(m.content).toLowerCase().includes(term)))
          .map(([id]) => id);
      return Response.json({
        matches: terms.map((term) => ({
          userThreadIds: holding(term, "user"),
          otherThreadIds: holding(term, "assistant"),
        })),
      });
    }
    assert.equal(url, "/api/chat/messages:batch");
    this.batches++;
    const { threadIds, knownRevisions, pageBytes, after } = JSON.parse(String(init?.body)) as {
      threadIds: string[];
      knownRevisions?: Record<string, string>;
      pageBytes?: number;
      after?: string | null;
    };
    let room = pageBytes && this.sendsRevisions ? (this.perPage ?? Infinity) : Infinity;
    let rest: { rest?: string[]; after?: string | null } = room === Infinity ? {} : { rest: [], after: null };
    if (threadIds.some((id) => this.failing.has(id))) {
      return Response.json({ detail: "locked" }, { status: 503 });
    }
    const revisions: Record<string, string> = {};
    const messagesByThreadId: Record<string, Message[]> = {};
    for (const id of threadIds) {
      const revision = `run${this.run}.${this.revisions.get(id) ?? 0}`;
      if (this.threads.has(id)) revisions[id] = revision;
      if (
        this.sendsRevisions &&
        this.threads.has(id) &&
        knownRevisions?.[id] === revision
      ) {
        continue;
      }
      if (rest.rest?.length) {
        rest.rest.push(id);
        continue;
      }
      const all = this.messages.get(id) ?? [];
      const from = after && id === threadIds[0] ? all.findIndex((m) => m.id === after) + 1 || all.length : 0;
      const list = all.slice(from, from + room);
      room -= list.length;
      if (from + list.length < all.length) rest = { rest: [id], after: list.at(-1)?.id ?? null };
      if (list.length > 0 || all.length === from) messagesByThreadId[id] = list;
      if (from === 0) this.readThreads.push(id);
    }
    const body = JSON.stringify(
      this.sendsRevisions && knownRevisions
        ? { messagesByThreadId, revisions, ...rest }
        : { messagesByThreadId },
    );
    this.bytes += body.length;
    this.afterRead?.();
    return new Response(body);
  }
}

let server = new Server();
globalThis.fetch = (async (input: string, init?: RequestInit) =>
  server.answer(input, init)) as typeof fetch;

function message(threadId: string, n: number, text: string, role = "user") {
  return {
    id: `${threadId}-m${n}`,
    threadId,
    role,
    content: [{ type: "text", text }],
    createdAt: n,
  };
}

function thread(id: string, createdAt: number, extra: Partial<Thread> = {}) {
  return { id, title: `Chat ${id}`, archived: false, createdAt, ...extra };
}

async function fullBuild() {
  const { sendsRevisions, readThreads, bytes, afterRead } = server;
  Object.assign(server, { sendsRevisions: false, afterRead: null, readThreads: [] });
  const build = await full.buildChatSearchIndex();
  Object.assign(server, { sendsRevisions, readThreads, bytes, afterRead });
  return build;
}

function newServer(chats: number): Server {
  fireWindowEvent(AUTH_SESSION_CLEARED_EVENT, {});
  server = new Server();
  for (let i = 0; i < chats; i++) {
    server.saveThread(thread(`t${i}`, i));
    server.setMessages(`t${i}`, [
      message(`t${i}`, 1, `Question ${i}`),
      message(`t${i}`, 2, `Réponse ${i} `.repeat(50), "assistant"),
    ]);
  }
  return server;
}

test("after one new message the next open reads that chat only", async () => {
  newServer(200);
  await index.buildChatSearchIndex();
  assert.equal(server.readThreads.length, 200);
  const firstBytes = server.bytes;

  server.readThreads = [];
  server.bytes = 0;
  const seventh = server.messages.get("t7") ?? [];
  server.setMessages("t7", [...seventh, message("t7", 3, "Où est Quokka?")]);
  const build = await index.buildChatSearchIndex();
  assert.deepEqual(server.readThreads, ["t7"]);
  assert.ok(server.bytes < firstBytes / 10);
  assert.deepEqual(build, await fullBuild());
  assert.ok(
    build.items.some((i) => i.id === "t7" && i.searchText.includes("quokka")),
  );
});

test("words in chats past the newest 200 are found without downloading those chats", async () => {
  newServer(260);
  server.setMessages("t3", [message("t3", 1, "Where do quokkas live?")]);
  server.setMessages("t4", [message("t4", 1, "Hello"), message("t4", 2, "Ask a quokka", "assistant")]);
  server.setMessages("t250", [message("t250", 1, "A newer quokka")]);
  const { items } = await index.buildChatSearchIndex();
  assert.equal(server.readThreads.length, 200);
  assert.deepEqual(
    items.flatMap((i) => i.unloadedThreadIds ?? []),
    Array.from({ length: 60 }, (_, i) => `t${59 - i}`),
  );

  const terms = serverTerms("chat QUOKKA");
  const matches = await searchChatMessages(terms, new AbortController().signal);
  const byTerm = matches.map((m) => ({ user: new Set(m.userThreadIds), other: new Set(m.otherThreadIds) }));
  const tiers = selectVisibleChats(items, "chat QUOKKA", { terms, byTerm });
  assert.deepEqual(tiers.map((tier) => tier.map((i) => i.id)), [["t250", "t3"], ["t4"]]);
});

test("a pasted query requires every word, even across request boundaries", async () => {
  newServer(2);
  const words = Array.from({ length: 64 }, (_, i) => `word${i}`).join(" ");
  server.setMessages("t0", [message("t0", 1, words)]);
  server.setMessages("t1", [message("t1", 1, words)]);
  const query = words + " absent";
  const terms = serverTerms(query);
  const matches = await searchChatMessages(terms, new AbortController().signal, ["t0"]);
  assert.deepEqual(server.searches, [64, 1]);
  assert.deepEqual(matches[0].userThreadIds, ["t0"]);
  const byTerm = matches.map((m) => ({ user: new Set(m.userThreadIds), other: new Set(m.otherThreadIds) }));
  const chat = { userSearchText: "", searchText: "", unloadedThreadIds: ["t0"] };
  assert.deepEqual(selectVisibleChats([chat], query, { terms, byTerm }), [[], []]);
});

test("a search that gets no answer is asked again until it does, or is given up", async (t) => {
  newServer(1);
  server.setMessages("t0", [message("t0", 1, "quokka")]);
  server.searchFailures = 2;
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const pass = async (ms: number) => {
    t.mock.timers.tick(ms);
    await new Promise(setImmediate);
  };
  let answer: unknown;
  void searchUntilAnswered(["quokka"], new AbortController().signal).then((a) => (answer = a));
  await pass(150);
  await pass(3000);
  assert.equal(server.searchFailures, 0);
  assert.equal(answer, undefined);
  await pass(3000);
  assert.deepEqual(answer, [{ userThreadIds: ["t0"], otherThreadIds: [] }]);

  server.searchFailures = 1;
  const left = new AbortController();
  void searchUntilAnswered(["quokka"], left.signal).then((a) => (answer = a));
  await pass(150);
  left.abort();
  await pass(3000);
  assert.equal(answer, null);
});

test("a compare chat split at the newest 200 keeps its loaded side here", async () => {
  newServer(199);
  server.saveThread(thread("right", 500, { pairId: "pair" }));
  server.saveThread(thread("left", -1, { pairId: "pair" }));
  for (const side of ["left", "right"]) server.setMessages(side, [message(side, 1, `${side} words`)]);
  const { items } = await index.buildChatSearchIndex();
  const pair = items.find((i) => i.id === "pair");
  assert.equal(pair?.searchText, "chat right right words");
  assert.deepEqual(pair?.unloadedThreadIds, ["left"]);
});

test("a rename keeps no old title, whichever read saw it first", async () => {
  newServer(3);
  server.afterRead = null;
  const list = server.answer.bind(server);
  server.answer = (url, init) => {
    const response = list(url, init);
    if (url.startsWith("/api/chat/threads?")) {
      server.saveThread(thread("t1", 1, { title: "Renamed" }));
      server.answer = list;
    }
    return response;
  };
  const before = await index.buildChatSearchIndex();
  assert.equal(before.items.find((i) => i.id === "t1")?.title, "Chat t1");
  const after = await index.buildChatSearchIndex();
  assert.deepEqual(after, await fullBuild());
  assert.ok(
    after.items.find((i) => i.id === "t1")?.searchText.startsWith("renamed "),
  );
});

test("a message saved while an answer is on its way is read by the next build", async () => {
  newServer(3);
  server.afterRead = () => {
    server.afterRead = null;
    server.setMessages("t1", [message("t1", 1, "Saved late")]);
  };
  await index.buildChatSearchIndex();
  const build = await index.buildChatSearchIndex();
  assert.deepEqual(build, await fullBuild());
  assert.equal(
    build.items.find((i) => i.id === "t1")?.searchText,
    "chat t1 saved late",
  );
});

test("a compare chat with one changed side is built from both", async () => {
  newServer(0);
  for (const side of ["left", "right"]) {
    server.saveThread(thread(side, 5, { pairId: "pair", title: "Compare" }));
    server.setMessages(side, [message(side, 1, `${side} one`)]);
  }
  await index.buildChatSearchIndex();
  server.setMessages("left", [message("left", 1, "left two")]);
  const build = await index.buildChatSearchIndex();
  assert.deepEqual(build, await fullBuild());
  assert.equal(build.items[0].searchText, "compare left two right one");

  // The unchanged side cannot be read again in one batch: its own read answers.
  server.setMessages("right", [message("right", 1, "right two")]);
  let batches = 0;
  server.afterRead = () => {
    if (++batches === 1) server.failing.add("left");
  };
  const fallback = await index.buildChatSearchIndex();
  server.failing.clear();
  assert.equal(fallback.complete, true);
  assert.deepEqual(fallback, await fullBuild());
});

test("a chat that returns after as many writes with other words matches no kept text", async () => {
  newServer(3);
  const older = server.copy();
  server.setMessages("t1", [message("t1", 1, "newest words")]);
  await index.buildChatSearchIndex();
  server.deleteThread("t0");
  server.saveThread(thread("t0", 0));
  server.setMessages("t0", [message("t0", 1, "imported")]);
  server.setMessages("t0", [message("t0", 1, "imported again")]);
  assert.deepEqual(await index.buildChatSearchIndex(), await fullBuild());

  older();
  server.setMessages("t1", [message("t1", 1, "older words")]);
  assert.deepEqual(await index.buildChatSearchIndex(), await fullBuild());
});

test("signing out, here or in another tab, forgets every text", async () => {
  newServer(5);
  for (const signOut of [
    () => fireWindowEvent(AUTH_SESSION_CLEARED_EVENT, {}),
    () => fireWindowEvent("storage", { key: AUTH_SESSION_MARK_KEY, newValue: "x" }),
    () => setAuthSessionEpochForTest(7),
  ]) {
    await index.buildChatSearchIndex();
    server.readThreads = [];
    await index.buildChatSearchIndex();
    assert.deepEqual(server.readThreads, []);
    signOut();
    await index.buildChatSearchIndex();
    assert.equal(server.readThreads.length, 5);
  }

  // A build that began before the sign-out stores nothing for the next account.
  server.afterRead = () => setAuthSessionEpochForTest(8);
  server.setMessages("t1", [message("t1", 1, "changed")]);
  await index.buildChatSearchIndex();
  server.afterRead = null;
  server.readThreads = [];
  await index.buildChatSearchIndex();
  assert.equal(server.readThreads.length, 5);
});

test("a closed dialog keeps the newest chats up to its cap", async () => {
  newServer(0);
  for (let i = 0; i < 6; i++) {
    server.saveThread(thread(`big${i}`, i));
    server.setMessages(`big${i}`, [
      message(`big${i}`, 1, "word ".repeat(1_000_000)),
      message(`big${i}`, 2, "x", "assistant"),
    ]);
  }
  await index.buildChatSearchIndex();
  server.readThreads = [];
  await index.buildChatSearchIndex();
  assert.deepEqual(server.readThreads, [], "an open dialog keeps all of them");
  index.trimItemTexts();
  const build = await index.buildChatSearchIndex();
  assert.deepEqual(server.readThreads, ["big4", "big3", "big2", "big1", "big0"]);
  assert.deepEqual(build, await fullBuild());

  server.saveThread(thread("big3", 3));
  server.setMessages("big3", [message("big3", 1, "short")]);
  await index.buildChatSearchIndex();
  index.trimItemTexts(4_000_000);
  server.readThreads = [];
  await index.buildChatSearchIndex();
  assert.ok(!server.readThreads.includes("big3"));
  assert.equal(server.readThreads.length, 5);
});

test("a server that sends no revisions is read in full each time", async () => {
  newServer(30);
  server.sendsRevisions = false;
  await index.buildChatSearchIndex();
  server.readThreads = [];
  assert.deepEqual(await index.buildChatSearchIndex(), await fullBuild());
  assert.equal(server.readThreads.length, 30);
});

test("a chat written to between its pages is read again, not patched together", async () => {
  newServer(3);
  server.perPage = 2;
  const texts = (prefix: string) => [1, 2, 3, 4, 5].map((n) => message("t1", n, `${prefix}${n}`));
  server.setMessages("t1", texts("old"));
  server.afterRead = () => {
    if (server.batches !== 2) return; // t0 fills the first page, t1 starts on the second
    server.setMessages("t1", texts("new"));
  };
  const { items, complete } = await index.buildChatSearchIndex();
  assert.equal(complete, true);
  assert.equal(items.find((i) => i.id === "t1")?.searchText, "chat t1 new5 new4 new3 new2 new1");
  assert.equal(items.length, 3);
  assert.equal(server.batches, 4);
  assert.deepEqual(await index.buildChatSearchIndex(), await fullBuild());
});

test("a chat deleted between its pages leaves the others whole", async () => {
  newServer(3);
  server.perPage = 2;
  server.setMessages("t1", [1, 2, 3, 4, 5].map((n) => message("t1", n, `w${n}`)));
  server.afterRead = () => {
    if (server.batches !== 2) return;
    server.deleteThread("t1");
  };
  const { items } = await index.buildChatSearchIndex();
  assert.deepEqual(items.map((i) => i.id).sort(), ["t0", "t2"]);
  assert.equal(server.batches, 3);
  assert.deepEqual(await index.buildChatSearchIndex(), await fullBuild());
});

test("a search box closed between two pages asks for no more of them", async () => {
  newServer(3);
  server.perPage = 1;
  let closed = false;
  server.afterRead = () => {
    closed = true;
  };
  assert.deepEqual(await index.buildChatSearchIndex(() => closed), { items: [], complete: false });
  assert.equal(server.batches, 1);
});

for (const perPage of [null, 1, 3]) test(`random edits: every build equals a full one (${perPage ?? "all"} messages an answer)`, async () => {
  let seed = 4242;
  const rand = (n: number) => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return (seed >> 8) % n;
  };
  const words = ["Alpha", "Bêta", "ｆｕｌｌ", "  gap  ", "東京", "x".repeat(130), "İ"];
  const text = () => Array.from({ length: 1 + rand(5) }, () => words[rand(words.length)]).join(" ");
  const randomMessage = (id: string, n: number): Message => ({
    ...message(id, rand(6), text(), rand(2) ? "user" : "assistant"),
    id: `${id}-m${n}`,
    ...(rand(4) === 0
      ? {
          content: [
            { type: "reasoning", text: text() },
            { type: "tool-call", toolName: "web", args: { q: text() }, result: text() },
          ],
        }
      : {}),
    ...(rand(6) === 0
      ? { attachments: [{ content: [{ type: "text", text: `<pasted_text name=a.txt>\n${text()}\n</pasted_text>` }] }] }
      : {}),
  });

  newServer(0);
  server.perPage = perPage;
  let clock = 1000;
  const deleted: Thread[] = [];
  let restoreCopy: (() => void) | null = null;
  const pick = () => [...server.threads.keys()][rand(server.threads.size)];
  let kept = 0;
  let loaded = 0;
  for (let step = 0; step < (perPage ? 300 : 1200); step++) {
    for (let n = rand(4); n >= 0; n--) {
      const op = server.threads.size < 8 ? 0 : rand(18);
      const id = pick();
      const current = server.threads.get(id);
      if (op === 0) {
        const next = `n${step}-${n}`;
        const pairId = rand(3) === 0 ? `p${rand(12)}` : undefined;
        server.saveThread(thread(next, rand(40), { pairId, title: text(), projectId: rand(3) ? null : "p" }));
        for (let m = rand(3); m > 0; m--) {
          server.setMessages(next, [...(server.messages.get(next) ?? []), randomMessage(next, m)]);
        }
      } else if (op <= 5) {
        const list = server.messages.get(id) ?? [];
        server.setMessages(id, [...list, randomMessage(id, 100 + clock++)]);
        server.saveThread({ ...(current as Thread), updatedAt: clock });
      } else if (op === 6) {
        const list = server.messages.get(id) ?? [];
        server.setMessages(id, list.map((m, i) => (i === 0 ? { ...m, content: [{ type: "text", text: text() }] } : m)));
      } else if (op === 7) {
        server.setMessages(id, (server.messages.get(id) ?? []).slice(1));
      } else if (op === 8) {
        server.saveThread({ ...(current as Thread), title: text() });
      } else if (op === 9) {
        server.saveThread({ ...(current as Thread), archived: !current?.archived });
      } else if (op === 10) {
        server.saveThread({ ...(current as Thread), projectId: "moved", forkedFromThreadId: "z" });
      } else if (op === 11) {
        deleted.push(current as Thread);
        server.deleteThread(id);
      } else if (op === 12 && deleted.length > 0) {
        // Same id again, other words: its revision must not repeat an older one.
        const back = deleted.splice(rand(deleted.length), 1)[0];
        if (!server.threads.has(back.id)) {
          server.saveThread(back);
          for (let m = rand(3); m > 0; m--) {
            server.setMessages(back.id, [...(server.messages.get(back.id) ?? []), randomMessage(back.id, m)]);
          }
        }
      } else if (op === 13 && rand(8) === 0) {
        restoreCopy = server.copy();
      } else if (op === 14 && rand(12) === 0) {
        restoreCopy?.();
      } else if (op === 15 && rand(40) === 0) {
        for (const all of [...server.threads.keys()]) server.deleteThread(all);
      } else if (op === 16 && rand(30) === 0) {
        setAuthSessionEpochForTest(100 + step);
      } else if (op === 17 && rand(4) === 0) {
        index.trimItemTexts();
      }
    }
    if (server.threads.size > 60) {
      for (const id of [...server.threads.keys()].slice(0, 25)) server.deleteThread(id);
    }
    if (rand(10) === 0 && server.threads.size > 0) server.failing.add(pick());
    server.readThreads = [];
    const build = await index.buildChatSearchIndex();
    kept += [...server.threads.values()].filter((t) => !t.archived).length - server.readThreads.length;
    loaded += server.readThreads.length;
    server.failing.clear();
    assert.deepEqual(build, await fullBuild(), `step ${step}`);
  }
  assert.ok(kept > loaded, `${kept} kept, ${loaded} read`);
});
