// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { TEMPORARY_CHAT_PREFIX, transitionBrowserAccount } from "../src/lib/account-transition.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Page = {
  holdTemporaryChat: (id: string) => void;
  keepTemporaryChat: (id: string) => void;
  endTemporaryChat: (id: string | undefined) => void;
  endLeftTemporaryChats: () => void;
  saved: Set<string>;
  hide: (persisted?: boolean) => void;
  die: () => void;
};

function browser(t: { mock: typeof test.mock }, { locks = true } = {}) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const data = new Map<string, string>();
  const storage = new Proxy(
    {
      setItem: (k: string, v: string) => void data.set(k, v),
      removeItem: (k: string) => void data.delete(k),
      getItem: (k: string) => data.get(k) ?? null,
    },
    { ownKeys: () => [...data.keys()], getOwnPropertyDescriptor: () => ({ enumerable: true, configurable: true }) },
  );
  const held = new Map<string, object>();
  const state = { account: "owner", kept: [] as string[], ok: true, token: true, replying: {} as Record<string, unknown> };
  const asked: string[][] = [];
  const define = (name: string, value: unknown) =>
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
  define("localStorage", storage);

  const open = (): Page => {
    const page = {};
    let onHide: (event: { persisted: boolean }) => void = () => undefined;
    const request = async (name: string, options: unknown, run?: (lock: object | null) => unknown) => {
      const work = (run ?? options) as (lock: object | null) => unknown;
      if (held.has(name)) return run ? work(null) : undefined;
      held.set(name, page);
      try {
        return await work({ name });
      } finally {
        if (held.get(name) === page) held.delete(name);
      }
    };
    define("navigator", locks ? { locks: { request } } : {});
    define("window", { addEventListener: (_: string, run: typeof onHide) => (onHide = run) });
    const saved = new Set<string>();
    const api = loadWithStubs<Page>(new URL("../src/features/chat/utils/temporary-chat-end.ts", import.meta.url), {
      "@/features/auth": {
        hasAuthToken: () => state.token,
        authFetch: async (_url: string, init: { body: string; keepalive: boolean }) => {
          assert.equal(init.keepalive, true);
          asked.push(JSON.parse(init.body).ids);
          return { ok: state.ok, json: async () => ({ kept: state.kept }) };
        },
      },
      "@/lib/account-transition": { TEMPORARY_CHAT_PREFIX, browserAccountKey: () => state.account },
      "../stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => ({ cancelByThreadId: state.replying }) } },
      "./chat-history-storage": { isThreadIncognito: (id: string) => !saved.has(id) },
    });
    return {
      ...api,
      saved,
      hide: (persisted = false) => onHide({ persisted }),
      die: () => held.forEach((owner, name) => owner === page && held.delete(name)),
    };
  };
  const settle = async () => {
    for (let i = 0; i < 20; i++) await Promise.resolve();
  };
  return { open, state, asked, data, settle, storage };
}

const only = "unsloth_temporary_chat:owner:a";

test("a chat that is over is ended once, and its record goes", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  assert.deepEqual([...b.data.keys()], [only]);
  page.endTemporaryChat("a");
  await b.settle();
  page.endTemporaryChat("a");
  page.endTemporaryChat(undefined);
  page.endTemporaryChat("never-temporary");
  page.hide();
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
  assert.equal(b.data.size, 0);
});

test("a chat left before its reply reached the server is ended after the reply", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  b.state.replying = { a: () => undefined };
  page.endTemporaryChat("a");
  t.mock.timers.tick(60_000);
  await b.settle();
  assert.deepEqual(b.asked, []);
  b.state.replying = {};
  t.mock.timers.tick(1000);
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
});

test("a chat left before it was held is ended after the reply, one saved meanwhile is not", async (t) => {
  const b = browser(t);
  const page = b.open();
  b.state.replying = { a: () => undefined, b: () => undefined };
  page.endTemporaryChat("a");
  page.endTemporaryChat("b");
  page.holdTemporaryChat("a");
  page.holdTemporaryChat("b");
  t.mock.timers.tick(5000);
  await b.settle();
  page.saved.add("b");
  b.state.replying = {};
  t.mock.timers.tick(1000);
  await b.settle();
  t.mock.timers.tick(10 ** 7);
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
});

test("a closed or reloaded page ends its chats, one the browser may bring back does not", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  page.hide(true);
  await b.settle();
  assert.deepEqual(b.asked, []);
  page.hide();
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
});

test("a chat still open in another window is left alone, after a crash it is ended at the next start", async (t) => {
  const b = browser(t);
  const crashed = b.open();
  crashed.holdTemporaryChat("a");
  await b.settle();
  const next = b.open();
  next.endLeftTemporaryChats();
  await b.settle();
  assert.deepEqual(b.asked, []);
  crashed.die();
  next.endLeftTemporaryChats();
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
  assert.equal(b.data.size, 0);
});

test("a browser without locks cannot tell, so the next start ends nothing", async (t) => {
  const b = browser(t, { locks: false });
  const page = b.open();
  page.holdTemporaryChat("a");
  b.open().endLeftTemporaryChats();
  await b.settle();
  assert.deepEqual(b.asked, []);
  page.hide();
  await b.settle();
  assert.deepEqual(b.asked, [["a"]]);
});

test("a chat being saved, or saved, is never ended", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  page.saved.add("a");
  page.endTemporaryChat("a");
  page.hide();
  page.keepTemporaryChat("a");
  page.die();
  b.open().endLeftTemporaryChats();
  await b.settle();
  assert.deepEqual(b.asked, []);
  assert.equal(b.data.size, 0);
});

test("a kept chat is asked for again later, and stays on record until it is gone", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  b.state.kept = ["a"];
  page.endTemporaryChat("a");
  await b.settle();
  t.mock.timers.tick(15_000);
  await b.settle();
  assert.equal(b.asked.length, 2);
  assert.equal(b.data.size, 1);
  b.state.kept = [];
  t.mock.timers.tick(30_000);
  await b.settle();
  t.mock.timers.tick(10 ** 7);
  await b.settle();
  assert.equal(b.asked.length, 3);
  assert.equal(b.data.size, 0);
});

test("a chat whose reply outlives its page is asked for again by the next page, once per round", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  page.holdTemporaryChat("b");
  await b.settle();
  b.state.kept = ["a", "b"];
  page.die();
  const next = b.open();
  next.endLeftTemporaryChats();
  next.endLeftTemporaryChats();
  await b.settle();
  b.asked.length = 0;
  t.mock.timers.tick(15_000);
  await b.settle();
  assert.deepEqual(b.asked, [["a"], ["b"]]);
  b.state.kept = [];
  t.mock.timers.tick(30_000);
  await b.settle();
  t.mock.timers.tick(10 ** 7);
  await b.settle();
  assert.equal(b.asked.length, 4);
  assert.equal(b.data.size, 0);
});

test("a failed request or a signed-out page keeps the record for the next start", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  b.state.ok = false;
  page.hide();
  await b.settle();
  b.state.token = false;
  page.hide();
  await b.settle();
  assert.equal(b.asked.length, 1);
  assert.equal(b.data.size, 1);
});

test("another account neither ends nor forgets the first account's chat", async (t) => {
  const b = browser(t);
  const page = b.open();
  page.holdTemporaryChat("a");
  await b.settle();
  page.die();
  b.state.account = "bob";
  b.open().endLeftTemporaryChats();
  await b.settle();
  assert.deepEqual(b.asked, []);
  const kept = new Map([[only, ""], ["unsloth_other", ""]]);
  const storage = {
    get length() { return kept.size; },
    key: (i: number) => [...kept.keys()][i],
    getItem: (k: string) => kept.get(k) ?? null,
    setItem: (k: string, v: string) => void kept.set(k, v),
    removeItem: (k: string) => void kept.delete(k),
  };
  const request = () => {
    const r: { onsuccess?: () => void } = {};
    queueMicrotask(() => r.onsuccess?.());
    return r;
  };
  await transitionBrowserAccount("bob", "/chat", () => undefined, {
    localStorage: storage, sessionStorage: { length: 0 }, indexedDB: { deleteDatabase: request }, location: { replace: () => undefined },
  } as never, async () => undefined);
  assert.ok(kept.has(only) && !kept.has("unsloth_other"));
});

test("saving keeps a chat, a start cleans up, and side chats are not held", () => {
  const provider = readSrc("features/chat/runtime-provider.tsx");
  assert.match(provider, /await syncStoredChatMessages\(threadId, records, \{ pruneMissing: false \}\);\s*temporaryThreadCreation\.delete\(threadId\);\s*keepTemporaryChat\(threadId\);/);
  assert.match(provider, /useEffect\(endLeftTemporaryChats, \[\]\);/);
  assert.match(
    readSrc("features/chat/api/chat-adapter.ts"),
    /if \(resolvedThreadId && temporaryChatField\.temporary_chat\) holdTemporaryChat\(resolvedThreadId\);/,
  );
});
