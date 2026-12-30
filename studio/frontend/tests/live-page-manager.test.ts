// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LivePageChanges, LivePageRow } from "../src/features/chat/api/live-pages-api.ts";
import type { BuiltPage } from "../src/features/chat/live/build-page.ts";
import type { FrameMessage } from "../src/features/chat/live/frame-message.ts";
import { createLivePagesStore } from "../src/features/chat/live/live-pages-store.ts";
import { createPageManager } from "../src/features/chat/live/page-manager.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const START_MS = 200;

function world(row?: Partial<LivePageRow>) {
  let time = 0;
  let ids = 0;
  const timers = new Map<number, { at: number; run: () => void }>();
  const setTimeout = (run: () => void, ms: number) => {
    timers.set(++ids, { at: time + ms, run });
    return ids;
  };
  const clearTimeout = (id: number) => void timers.delete(id);
  const settle = () => new Promise<void>((resolve) => void setImmediate(resolve));
  const pass = async (ms: number) => {
    const end = time + ms;
    for (;;) {
      await settle();
      const [due] = [...timers].filter(([, { at }]) => at <= end).sort(([, a], [, b]) => a.at - b.at);
      if (!due) break;
      timers.delete(due[0]);
      time = Math.max(time, due[1].at);
      due[1].run();
    }
    time = end;
    await settle();
  };

  const blank = { messageId: "reply", startMark: false, height: null, data: null };
  const server = {
    rows: new Map<string, LivePageRow>(row ? [["a", { ...blank, pageKey: "a", ...row }]] : []),
    saves: [] as { page: string; changes: LivePageChanges; keepalive: boolean }[],
    reads: true,
    answers: true,
    delay: 0,
  };
  const store = createLivePagesStore({
    prepare: async () => undefined,
    read: async () => {
      if (!server.reads) throw new Error("offline");
      return [...server.rows.values()];
    },
    save: async (_chatId, _messageId, pageKey, changes, { keepalive = false }) => {
      server.saves.push({ page: pageKey, changes, keepalive });
      if (server.delay) await new Promise<void>((resolve) => void setTimeout(resolve, server.delay));
      if (!server.answers) return "noAnswer";
      const row = { ...blank, pageKey, ...server.rows.get(pageKey), ...changes };
      server.rows.set(pageKey, row);
      return row;
    },
    isLocal: () => false,
    setTimeout,
    clearTimeout,
  });

  let network = false;
  let onNetwork = () => undefined as void;
  const given: { page: string; data: Record<string, string>; network: boolean }[] = [];
  const manager = createPageManager({
    store,
    build: async ({ title }, { data, network }) => {
      given.push({ page: title, data, network });
      return { html: title, light: false, missing: [], added: 0, lines: 1 } satisfies BuiltPage;
    },
    network: { allowed: () => network, subscribe: (listener) => void (onNetwork = listener) },
    window: { shown: () => true, subscribe: () => undefined },
    nextPaint: (run) => void setTimeout(run, 16),
    now: () => time,
    setTimeout,
    clearTimeout,
  });

  const open = (name: string, { startsItself = true, file = "", onScreen = true, occurrence = 1 } = {}) => {
    const page = manager.add({
      chatId: "chat",
      messageId: "reply",
      hash: name,
      occurrence,
      block: { source: name, lang: "html", title: name },
      startsItself,
      clicked: false,
      python: file ? { sessionId: "chat", file } : undefined,
    });
    const state = { hung: false, frame: 0, starts: 0 };
    const say = (message: FrameMessage, frame = state.frame) => page.hear(frame, message);
    const beat = (frame: number) => {
      if (page.view().frame?.id !== frame) return;
      if (!state.hung) say({ event: "alive" }, frame);
      setTimeout(() => beat(frame), 1000);
    };
    const look = () => {
      const { frame } = page.view();
      if (!frame || frame.id === state.frame) return;
      state.frame = frame.id;
      setTimeout(() => {
        page.frameLoaded(frame.id, () => {
          state.starts += 1;
          setTimeout(() => {
            if (!state.hung) say({ event: "loaded" }, frame.id);
            beat(frame.id);
          }, 100);
        });
      }, 20);
    };
    page.subscribe(look);
    look();
    if (onScreen) page.setOnScreen(true);
    const shows = () => {
      const { state, line } = page.view();
      return line ? `${state}: ${line.line}` : state;
    };
    return Object.assign(state, { page, say, shows });
  };
  return {
    pass,
    server,
    store,
    manager,
    given,
    open,
    marked: (page: string) => server.rows.get(page)?.startMark ?? false,
    allowNetwork: (allowed = true) => {
      network = allowed;
      onNetwork();
    },
  };
}

test("a page waits for the screen, then starts with its mark saved before it gets its code", async () => {
  const w = world({ height: 220, data: { best: "7" } });
  const a = w.open("a", { onScreen: false });
  await w.pass(60_000);
  assert.deepEqual([a.shows(), a.starts, a.page.view().height], ["loading", 0, 220]);
  w.server.delay = 300;
  a.page.setOnScreen(true);
  await w.pass(220);
  assert.deepEqual([w.server.saves[0].changes, a.starts], [{ startMark: true }, 0], "the mark is on its way");
  await w.pass(300);
  assert.deepEqual([a.shows(), a.starts], ["running", 1]);
  assert.deepEqual(w.given, [{ page: "a", data: { best: "7" }, network: false }]);
});

const NEEDS_CLICK: Record<string, [(w: ReturnType<typeof world>) => unknown, string, boolean?]> = {
  "with its mark": [(w) => w.server.rows.set("a", { messageId: "reply", pageKey: "a", startMark: true, height: null, data: null }), "stoppedBefore"],
  "in a chat that froze": [(w) => w.store.hold("chat"), "stoppedBefore"],
  "in a reply without the mark for pages": [() => undefined, "pressRun", false],
  "in a chat whose rows can't be read": [(w) => (w.server.reads = false), "pressRun"],
};
for (const [name, [arrange, line, startsItself]] of Object.entries(NEEDS_CLICK)) {
  test(`a page ${name} needs a click, and one is enough`, async () => {
    const w = world();
    arrange(w);
    const a = w.open("a", { startsItself });
    await w.pass(6000);
    assert.deepEqual([a.shows(), a.starts], [`stopped: ${line}`, 0]);
    a.page.run();
    await w.pass(START_MS);
    assert.equal(a.shows(), "running");
  });
}

test("an online page awaiting Run cannot evict a running page", async () => {
  const w = world();
  w.allowNetwork();
  const pages = ["a", "b", "c"].map((name) => w.open(name));
  await w.pass(START_MS);
  for (const page of pages) {
    page.page.run();
    await w.pass(START_MS);
  }
  pages[0].page.setOnScreen(false);
  const fourth = w.open("d");
  await w.pass(START_MS);
  assert.equal(fourth.shows(), "stopped: pressRun");
  assert.deepEqual(pages.map((page) => page.shows()), ["running", "running", "running"]);
});

test("three pages run at once, and Run on a fourth stops the first", async () => {
  const w = world();
  const pages = ["a", "b", "c", "d"].map((name) => w.open(name));
  const shows = () => pages.map((page) => page.shows());
  await w.pass(3 * START_MS);
  assert.deepEqual(shows(), ["running", "running", "running", "stopped: threeRunning"]);
  pages[3].page.run();
  await w.pass(START_MS);
  assert.deepEqual(shows(), ["stopped: threeRunning", "running", "running", "running"]);
});

for (const [when, ms] of [["before it loads", 0], ["just after loading", 5000]] as const) {
  test(`a page that hangs ${when} is stopped after 20 seconds and keeps its mark`, async () => {
    const w = world();
    const a = w.open("a");
    a.hung = !ms;
    await w.pass(ms + START_MS);
    a.hung = true;
    await w.pass(18_000);
    assert.notEqual(a.shows(), "stopped: noAnswer");
    await w.pass(4000);
    assert.deepEqual([a.shows(), w.marked("a")], ["stopped: noAnswer", true]);
  });
}

test("repeated pages keep their message order even when the second one loads first", () => {
  const w = world();
  const second = w.open("a", { occurrence: 2 });
  const first = w.open("a");
  assert.deepEqual([first.page.id.pageKey, second.page.id.pageKey], ["a", "a-2"]);
});

test("an older response does not overwrite a closing save in memory", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.delay = 500;
  const old = w.store.save(a.page.id, { data: { hours: "8" } });
  w.server.delay = 0;
  await w.store.save(a.page.id, { data: { hours: "10" } }, true);
  await w.pass(600);
  await old;
  assert.deepEqual(w.store.row(a.page.id)?.data, { hours: "10" });
});

test("progress whose save fails isn't lost", async () => {
  const w = world({ data: { best: "1" } });
  const a = w.open("a");
  await w.pass(15_000);
  w.server.answers = false;
  a.say({ event: "storage", data: { best: "9" } });
  a.page.stop();
  await w.pass(6000);
  w.server.answers = true;
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual([w.given.at(-1)?.data, w.server.rows.get("a")?.data], [{ best: "9" }, { best: "9" }]);
});

test("a page that starts without its progress doesn't replace the good copy", async () => {
  const w = world({ data: { best: "7" } });
  w.server.reads = w.server.answers = false;
  const a = w.open("a");
  await w.pass(10);
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), w.given[0].data], ["running", {}]);
  w.server.answers = true;
  a.say({ event: "storage", data: { best: "0" } });
  await w.pass(15_000);
  assert.deepEqual(w.server.rows.get("a")?.data, { best: "7" });
});

test("a window that closes sends what waits, in one request that outlives it", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  a.say({ event: "storage", data: { best: "2" } });
  a.say({ event: "height", height: 80 });
  w.server.saves.length = 0;
  w.manager.close();
  assert.deepEqual(w.server.saves, [
    { page: "a", changes: { data: { best: "2" }, height: 80, startMark: false }, keepalive: true },
  ]);
});

test("closing after leaving a chat protects its last in-flight save", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.delay = 500;
  a.say({ event: "storage", data: { best: "6" } });
  a.page.remove();
  w.manager.close();
  const last = w.server.saves.at(-1);
  assert.equal(last?.keepalive, true);
  assert.deepEqual(last?.changes.data, { best: "6" });
});

test("deleting a reply discards late writes without blocking a fork", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.answers = false;
  a.say({ event: "storage", data: { best: "9" } });
  void w.store.save({ chatId: "chat", messageId: "reply", pageKey: "a" }, { height: 200 });
  w.store.discard("chat", ["question", "reply"]);
  a.page.remove();
  await w.pass(10);
  await w.store.settle("chat");
  assert.equal(w.store.row({ chatId: "chat", messageId: "reply", pageKey: "a" }), undefined);
});

test("a copy of the chat waits for the progress that isn't saved yet", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  a.say({ event: "storage", data: { best: "2" } });
  w.server.delay = 500;
  let settled = false;
  void w.store.settle("other").then(() => (settled = true));
  await w.pass(0);
  assert.ok(settled);
  assert.equal(w.server.rows.get("a")?.data, null);

  settled = false;
  void w.store.settle("chat").then(() => (settled = true));
  await w.pass(400);
  assert.ok(!settled);
  await w.pass(200);
  assert.ok(settled);
  assert.deepEqual(w.server.rows.get("a")?.data, { best: "2" });
});

test("a failed save with a newer change in flight cannot release a fork", async () => {
  const w = world({ data: { best: "2" } });
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.delay = 2500;
  w.server.answers = false;
  a.say({ event: "storage", data: { best: "3" } });
  let copied = false;
  const fork = w.store.settle("chat").then(() => { copied = true; });
  a.say({ event: "storage", data: { best: "4" } });
  await w.pass(2600);
  assert.equal(copied, false);
  w.server.answers = true;
  await w.pass(2500);
  await fork;
  assert.deepEqual(w.server.rows.get("a")?.data, { best: "4" });
});

test("both backup modes wait for progress and reject stale copies only for included chats", async () => {
  const w = world({ data: { best: "1" } });
  const a = w.open("a");
  await w.pass(START_MS);
  const { buildChatExport } = loadWithStubs<{ buildChatExport: (archived?: boolean) => Promise<{ best: string }> }>(
    new URL("../src/features/chat/utils/export-chat-history.ts", import.meta.url),
    {
      "@/lib/native-files": {},
      "../attachment-originals": {},
      "../live/live-pages": { livePages: w.store },
      "./archived-chat-export": {},
      "./branch-head": {},
      "./chat-history-storage": {
        buildStoredChatExport: async (archived: boolean) => ({
          threads: [{ id: "chat", archived }],
          best: w.server.rows.get("a")?.data?.best,
        }),
      },
    },
  );
  for (const archived of [false, true]) {
    const best = archived ? "3" : "2";
    a.say({ event: "storage", data: { best } });
    assert.equal((await buildChatExport(archived)).best, best);
  }
  w.server.answers = false;
  a.say({ event: "storage", data: { best: "4" } });
  await assert.rejects(buildChatExport(), /save page changes/);
  w.store.discard("chat", ["reply"]);
  await buildChatExport();
});

test("forking waits for confirmed progress, even after the page is gone", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.answers = false;
  a.say({ event: "storage", data: { best: "9" } });
  await assert.rejects(w.store.settle("chat"));
  a.page.remove();
  await w.pass(10);
  await w.store.settle("other");
  w.server.answers = true;
  await w.store.settle("chat");
  assert.deepEqual(w.server.rows.get("a")?.data, { best: "9" });
});

test("a page that keeps saving on a slow server doesn't hold up a copy of the chat", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.delay = 2500;
  for (let best = 0; best < 20; best++) {
    a.say({ event: "storage", data: { best: `${best}` } });
    await w.pass(250);
  }
  let settled = false;
  void w.store.settle("chat").then(() => (settled = true));
  for (let best = 20; best < 60; best++) {
    a.say({ event: "storage", data: { best: `${best}` } });
    await w.pass(250);
  }
  assert.ok(settled);
  assert.ok(Number(w.server.rows.get("a")?.data?.best) >= 19);
});

test("enabling the network never starts a page online without Run", async () => {
  const w = world();
  const [a, b] = [w.open("a"), w.open("b", { file: "beam.html" })];
  await w.pass(2 * START_MS);
  w.allowNetwork();
  await w.pass(2 * START_MS);
  assert.deepEqual([a.starts, a.shows(), b.starts], [1, "stopped: pressRun", 1]);
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual([a, b].map(({ page }) => page.view().frame?.network), [true, false]);
  w.allowNetwork(false);
  await w.pass(START_MS);
  assert.equal(a.page.view().frame?.network, false);
});

test("neither a remembered preference nor a queued offline Run starts an online page", async () => {
  const w = world();
  const a = w.open("a");
  const b = w.open("b", { startsItself: false });
  await w.pass(10);
  b.page.run();
  w.allowNetwork();
  const c = w.open("c");
  await w.pass(3 * START_MS);
  for (const page of [a, b, c]) assert.equal(page.shows(), "stopped: pressRun");
  assert.deepEqual(w.given, []);
  b.page.run();
  await w.pass(START_MS);
  assert.deepEqual(w.given, [{ page: "b", data: {}, network: true }]);
});
