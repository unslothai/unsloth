// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LivePageChanges, LivePageRow } from "../src/features/chat/api/live-pages-api.ts";
import type { BuiltPage, NoPage } from "../src/features/chat/live/build-page.ts";
import type { FrameMessage } from "../src/features/chat/live/frame-message.ts";
import { createLivePagesStore } from "../src/features/chat/live/live-pages-store.ts";
import { createPageManager } from "../src/features/chat/live/page-manager.ts";

type Save = { page: string; changes: LivePageChanges; keepalive: boolean };
type Answer = "ok" | "notSaved" | "tooLarge" | "noAnswer" | "never";

const FRAME_MS = 20;
const LOAD_MS = 100;

function world({ rows = [], network = false }: { rows?: Partial<LivePageRow>[]; network?: boolean } = {}) {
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

  const server = {
    rows: new Map(
      rows.map((row) => {
        const whole = { messageId: "reply", pageKey: "a", startMark: false, height: null, data: null, ...row };
        return [`${whole.messageId} ${whole.pageKey}`, whole as LivePageRow];
      }),
    ),
    reads: [] as string[],
    saves: [] as Save[],
    read: "ok" as "ok" | "fails" | "never",
    save: "ok" as Answer,
    delay: 0,
    readDelay: 0,
  };
  const local = new Set<string>();
  const before = { runs: 0, prepare: async () => undefined as void };
  const store = createLivePagesStore({
    prepare: () => {
      before.runs += 1;
      return before.prepare();
    },
    read: async (chatId) => {
      server.reads.push(chatId);
      if (server.read === "never") return new Promise(() => undefined);
      if (server.read === "fails") throw new Error("offline");
      const rows = [...server.rows.values()];
      if (server.readDelay) await new Promise<void>((resolve) => void setTimeout(resolve, server.readDelay));
      return rows;
    },
    save: async (_chatId, messageId, pageKey, changes, { keepalive = false }) => {
      server.saves.push({ page: pageKey, changes, keepalive });
      const answer = server.save;
      if (server.delay) await new Promise<void>((resolve) => void setTimeout(resolve, server.delay));
      if (answer === "never") return new Promise(() => undefined);
      if (answer !== "ok") return answer;
      const key = `${messageId} ${pageKey}`;
      const row = { messageId, pageKey, startMark: false, height: null, data: null, ...server.rows.get(key), ...changes };
      server.rows.set(key, row);
      return row;
    },
    isLocal: (chatId) => local.has(chatId),
    setTimeout,
    clearTimeout,
  });

  const browser = {
    framesLoad: true,
    shown: true,
    network,
    build: null as ((signal: AbortSignal) => Promise<NoPage>) | null,
  };
  let onShown = () => undefined as void;
  let onNetwork = () => undefined as void;
  const given: { page: string; data: Record<string, string>; network: boolean; file?: string }[] = [];
  const manager = createPageManager({
    store,
    build: async ({ title }, { data, network, signal, python }) => {
      if (browser.build) return browser.build(signal);
      given.push({ page: title, data, network, ...(python && { file: python.file }) });
      return { html: title, light: false, missing: [], added: 0, lines: 1 } satisfies BuiltPage;
    },
    network: { allowed: () => browser.network, subscribe: (listener) => void (onNetwork = listener) },
    window: { shown: () => browser.shown, subscribe: (listener) => void (onShown = listener) },
    nextPaint: (run) => void setTimeout(run, 16),
    now: () => time,
    setTimeout,
    clearTimeout,
  });

  const open = (
    name: string,
    { chatId = "chat", startsItself = true, clicked = false, file = "", onScreen = true, order = ids++ } = {},
  ) => {
    const place = {
      order,
      compareDocumentPosition: (other: unknown) => ((other as { order: number }).order > order ? 4 : 2),
    };
    const page = manager.add({
      chatId,
      messageId: "reply",
      hash: name,
      block: { source: name, lang: "html", title: name },
      startsItself,
      clicked,
      python: file ? { sessionId: chatId, file } : undefined,
      place,
    });
    const state = { hung: false, loads: true, frame: 0, frames: 0, starts: 0 };
    const say = (message: FrameMessage, frame = state.frame) => page.hear(frame, message);
    const beat = (frame: number) => {
      if (page.view().frame?.id !== frame) return;
      if (!state.hung) say({ event: "alive" }, frame);
      setTimeout(() => beat(frame), 1000);
    };
    const load = (frame: number) =>
      page.frameLoaded(frame, () => {
        state.starts += 1;
        setTimeout(() => {
          if (!state.hung && state.loads) say({ event: "loaded" }, frame);
          beat(frame);
        }, LOAD_MS);
      });
    const look = () => {
      const { frame } = page.view();
      if (!frame || frame.id === state.frame) return;
      state.frame = frame.id;
      state.frames += 1;
      if (browser.framesLoad) setTimeout(() => load(frame.id), FRAME_MS);
    };
    page.subscribe(look);
    look();
    if (onScreen) page.setOnScreen(true);
    return Object.assign(state, {
      page,
      say,
      loadFrame: () => load(state.frame),
      shows: () => {
        const { state, line } = page.view();
        return line ? `${state}: ${line.line}` : state;
      },
    });
  };
  const marks = (page: string) =>
    server.saves.filter((save) => save.page === page && "startMark" in save.changes).map(({ changes }) => changes.startMark);
  return {
    pass,
    server,
    store,
    before,
    local,
    browser,
    manager,
    given,
    open,
    marks,
    saved: (page: string) => server.rows.get(`reply ${page}`)?.startMark ?? false,
    show: (shown: boolean) => {
      browser.shown = shown;
      onShown();
    },
    sleep: (ms: number) => void (time += ms),
    allowNetwork: (allowed: boolean) => {
      browser.network = allowed;
      onNetwork();
    },
  };
}

const START_MS = FRAME_MS + LOAD_MS + 10;

test("a page waits for the screen, then starts with its mark saved before it gets its code", async () => {
  const w = world({ rows: [{ height: 220, data: { best: "7" } }] });
  const a = w.open("a", { onScreen: false });
  await w.pass(60_000);
  assert.deepEqual([a.shows(), a.starts, a.page.view().height], ["loading", 0, 220]);
  assert.deepEqual(w.server.reads, ["chat"]);

  w.server.delay = 300;
  a.page.setOnScreen(true);
  await w.pass(FRAME_MS + 200);
  assert.deepEqual([w.marks("a"), a.starts], [[true], 0], "the mark is on its way");
  await w.pass(200 + LOAD_MS);
  assert.deepEqual([a.shows(), a.starts], ["running", 1]);
  assert.deepEqual(w.given, [{ page: "a", data: { best: "7" }, network: false }]);
});

test("a page whose Run was pressed before its file was there starts without another click", async () => {
  const w = world();
  const a = w.open("a", { startsItself: false, clicked: true });
  await w.pass(START_MS);
  assert.equal(a.shows(), "running");
});

const NEEDS_CLICK: Record<string, [(w: ReturnType<typeof world>) => object, string]> = {
  "with its mark": [(w) => (w.server.rows.set("reply a", { messageId: "reply", pageKey: "a", startMark: true, height: null, data: null }), {}), "stoppedBefore"],
  "with its mark, whose file had to load again": [(w) => (w.store.hold("chat"), { clicked: true }), "stoppedBefore"],
  "in a chat that froze": [(w) => (w.store.hold("chat"), {}), "stoppedBefore"],
  "in any chat, if nobody knows which one froze": [(w) => (w.store.hold(), {}), "stoppedBefore"],
  "in a reply without the mark for pages": [() => ({ startsItself: false }), "pressRun"],
  "in a temporary or side chat": [(w) => (w.local.add("chat"), {}), "pressRun"],
  "in a chat whose rows can't be read": [(w) => ((w.server.read = "fails"), {}), "pressRun"],
  "in a chat whose rows never come": [(w) => ((w.server.read = "never"), {}), "pressRun"],
};
for (const [name, [arrange, line]] of Object.entries(NEEDS_CLICK)) {
  test(`a page ${name} needs a click, and one is enough`, async () => {
    const w = world();
    const a = w.open("a", { ...arrange(w), onScreen: false });
    await w.pass(6000);
    assert.deepEqual([a.shows(), a.starts, a.page.view().ran], [`stopped: ${line}`, 0, false]);
    a.page.run();
    await w.pass(START_MS);
    assert.equal(a.shows(), "running");
  });
}

test("pages start one at a time, and the next one when the last has loaded", async () => {
  const w = world();
  const [a, b] = [w.open("a"), w.open("b")];
  a.loads = false;
  await w.pass(5000);
  assert.deepEqual([a.starts, b.starts, b.page.view().frame], [1, 0, null]);
  a.say({ event: "loaded" });
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), b.shows()], ["running", "running"]);
});

test("three pages run at once, and those in the queue count", async () => {
  const w = world();
  const pages = ["a", "b", "c", "d"].map((name) => w.open(name));
  await w.pass(10);
  assert.deepEqual(pages.map((page) => page.shows()), ["loading", "loading", "loading", "stopped: threeRunning"]);
  await w.pass(3 * START_MS);
  assert.deepEqual(pages.map((page) => page.shows()), ["running", "running", "running", "stopped: threeRunning"]);
});

test("Run stops the page that started first when all three are on screen", async () => {
  const w = world();
  const [a, b, c, d] = ["a", "b", "c", "d"].map((name) => w.open(name));
  await w.pass(3 * START_MS);
  d.page.run();
  await w.pass(START_MS);
  assert.deepEqual(
    [a, b, c, d].map((page) => page.shows()),
    ["stopped: threeRunning", "running", "running", "running"],
  );
  assert.equal(w.saved("a"), false);

  d.page.setOnScreen(false);
  a.page.run();
  await w.pass(START_MS);
  d.page.setOnScreen(true);
  assert.deepEqual(
    [a, b, c, d].map((page) => page.shows()),
    ["running", "running", "running", "stopped: threeRunning"],
  );
});

test("a page that makes room while it may be stuck keeps its mark and waits for a click", async () => {
  const w = world();
  const a = w.open("a");
  a.hung = true;
  const [b, c] = [w.open("b"), w.open("c")];
  await w.pass(START_MS);
  a.page.setOnScreen(false);
  const d = w.open("d");
  await w.pass(3 * START_MS);
  assert.deepEqual([a, b, c, d].map((page) => page.shows()), ["stopped: stoppedBefore", "running", "running", "running"]);
  assert.equal(w.saved("a"), true);
});

for (const [answer, ms] of [["notSaved", 7600], ["noAnswer", 100], ["never", 5100]] as const) {
  test(`a page whose mark can't be saved (${answer}) needs a click, and the next one starts`, async () => {
    const w = world();
    w.server.save = answer;
    const a = w.open("a");
    await w.pass(ms);
    assert.deepEqual([a.shows(), a.starts], ["stopped: pressRun", 0]);
    w.server.save = "ok";
    const b = w.open("b");
    await w.pass(5000 + START_MS);
    assert.equal(b.shows(), "running");
  });
}

for (const answer of ["noAnswer", "notSaved"] as const) {
  test(`Run starts a page at once whose mark can't be saved (${answer}), with the progress that was read`, async () => {
    const w = world({ rows: [{ startMark: true, data: { best: "7" } }] });
    const a = w.open("a");
    await w.pass(10);
    w.server.save = answer;
    a.page.run();
    await w.pass(START_MS);
    assert.deepEqual([a.shows(), w.given[0].data], ["running", { best: "7" }]);
  });
}

for (const answer of ["noAnswer", "never", "notSaved"] as const) {
  test(`the last progress of a page isn't lost when its save fails (${answer})`, async () => {
    const w = world({ rows: [{ data: { best: "1" } }] });
    const a = w.open("a");
    await w.pass(15_000);
    w.server.save = answer;
    a.say({ event: "storage", data: { best: "9" } });
    a.page.stop();
    await w.pass(6000);
    await w.store.read("chat");
    assert.deepEqual(w.store.row(a.page.id)?.data, { best: "9" });
    assert.equal(w.store.row(a.page.id)?.startMark, true, "nor that the reader stopped it");

    w.server.save = "ok";
    a.page.run();
    await w.pass(START_MS);
    assert.deepEqual([w.given.at(-1)?.data, w.server.rows.get("reply a")?.data], [{ best: "9" }, { best: "9" }]);
    w.server.saves.length = 0;
    a.say({ event: "height", height: 80 });
    await w.pass(2000);
    assert.deepEqual(w.server.saves.map(({ changes }) => changes), [{ height: 80 }], "it is sent once");
  });
}

test("a window that closes sends what an ended page couldn't save", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(15_000);
  w.server.save = "noAnswer";
  a.say({ event: "storage", data: { best: "9" } });
  a.page.stop();
  await w.pass(100);
  w.server.save = "ok";
  w.server.saves.length = 0;
  w.manager.close();
  assert.deepEqual(w.server.saves, [{ page: "a", changes: { data: { best: "9" }, startMark: true }, keepalive: true }]);
});

test("a window that the browser brings back doesn't send its last save again", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(15_000);
  a.say({ event: "storage", data: { best: "1" } });
  w.manager.close();
  await w.pass(100);
  w.server.saves.length = 0;
  await w.store.save(a.page.id, { startMark: true });
  assert.deepEqual(w.server.saves.map(({ changes }) => changes), [{ startMark: true }]);
});

test("progress saved while its chat is read again stays", async () => {
  const w = world({ rows: [{ data: { best: "1" } }] });
  const a = w.open("a");
  await w.pass(15_000);
  w.server.save = "noAnswer";
  await w.store.save(a.page.id, { data: { best: "9" } });
  w.server.save = "ok";
  w.server.readDelay = 1000;
  const reading = w.store.read("chat");
  await w.pass(0);
  await w.store.save(a.page.id, { height: 80 });
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "9" });
  await w.pass(1000);
  await reading;
  assert.deepEqual(w.store.row(a.page.id)?.data, { best: "9" });
});

test("progress that the server refuses isn't sent again, and no other save brings an old mark", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.save = "tooLarge";
  a.say({ event: "storage", data: { best: "9" } });
  await w.pass(1600);
  w.server.save = "noAnswer";
  await w.pass(9000);
  assert.equal(w.marks("a").at(-1), false, "its mark couldn't be cleared");
  w.server.save = "ok";
  w.server.saves.length = 0;
  a.say({ event: "height", height: 80 });
  await w.pass(1600);
  assert.deepEqual(w.server.saves.map(({ changes }) => changes), [{ height: 80 }]);
});

test("a page that starts without its progress doesn't replace the good copy", async () => {
  const w = world({ rows: [{ data: { best: "7" } }] });
  w.server.read = "fails";
  w.server.save = "noAnswer";
  const a = w.open("a");
  await w.pass(10);
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), w.given[0].data], ["running", {}]);
  w.server.save = "ok";
  a.say({ event: "storage", data: { best: "0" } });
  a.say({ event: "height", height: 90 });
  await w.pass(15_000);
  assert.deepEqual(w.server.rows.get("reply a"), {
    messageId: "reply",
    pageKey: "a",
    startMark: false,
    height: 90,
    data: { best: "7" },
  });
  a.page.stop();
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual(w.given.at(-1)?.data, { best: "7" }, "the next start brings it");
});

for (const [when, hangAt] of [["before it loads", 0], ["just after loading", 5000]] as const) {
  test(`a page that hangs ${when} is stopped after 20 seconds, with its mark`, async () => {
    const w = world();
    const a = w.open("a");
    if (!hangAt) a.hung = true;
    await w.pass(hangAt + START_MS);
    a.hung = true;
    await w.pass(18_000);
    assert.notEqual(a.shows(), "stopped: noAnswer");
    const b = w.open("b");
    await w.pass(4000);
    assert.deepEqual([a.shows(), a.page.view().ran, b.shows()], ["stopped: noAnswer", true, "running"]);
    assert.equal(w.saved("a"), true);
  });
}

test("a page that hangs later gets its mark back and stays, and loses it when it answers", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(15_000);
  assert.equal(w.saved("a"), false);
  a.hung = true;
  await w.pass(18_000);
  assert.equal(w.saved("a"), false);
  await w.pass(4000);
  assert.deepEqual([a.shows(), w.saved("a")], ["running", true]);
  await w.pass(120_000);
  assert.deepEqual([a.shows(), w.marks("a")], ["running", [true, false, true]]);
  a.hung = false;
  await w.pass(1000);
  assert.deepEqual([a.shows(), w.saved("a")], ["running", false]);
});

test("Stop, and a page that opens another address, set the mark", async () => {
  const w = world();
  const [a, b, c] = [w.open("a"), w.open("b"), w.open("c")];
  await w.pass(15_000);
  a.page.stop();
  b.say({ event: "navigated", address: "https://example.com" });
  await w.pass(100);
  assert.deepEqual([a.shows(), w.saved("a"), a.page.view().ran], ["stopped: pressRun", true, true]);
  assert.deepEqual(b.page.view().line, { line: "leftAddress", address: "https://example.com" });
  assert.deepEqual([w.saved("b"), c.shows()], [true, "running"]);
  b.page.run();
  await w.pass(START_MS);
  assert.equal(b.shows(), "running");
});

test("a window that closes sends everything that waits, in one request for each page", async () => {
  const w = world();
  const [a, b] = [w.open("a"), w.open("b")];
  await w.pass(2 * START_MS);
  w.server.delay = 10_000;
  for (const page of [a, b]) page.say({ event: "storage", data: { best: "1" } });
  await w.pass(1600);
  for (const page of [a, b]) page.say({ event: "storage", data: { best: "2" } });
  await w.pass(1600);
  a.say({ event: "height", height: 80 });
  b.page.remove();
  w.server.saves.length = 0;
  w.manager.close();
  assert.deepEqual(w.server.saves, [
    { page: "a", changes: { data: { best: "2" }, height: 80, startMark: false }, keepalive: true },
    { page: "b", changes: { data: { best: "2" }, startMark: false }, keepalive: true },
  ]);
  await w.pass(30_000);
  assert.equal(a.shows(), "running");
  a.say({ event: "storage", data: { best: "3" } });
  await w.pass(20_000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "3" });

  a.say({ event: "storage", data: { best: "4" } });
  await w.pass(1600);
  a.page.startOver();
  await w.pass(100);
  assert.equal(a.shows(), "loading", "its mark waits for that save");
  w.manager.close();
  await w.pass(12_000);
  assert.equal(a.shows(), "running");
});

test("the network setting restarts the pages that run or start, except those from Python", async () => {
  const w = world();
  const [a, b, c] = [w.open("a"), w.open("b", { file: "beam.html" }), w.open("c")];
  await w.pass(3 * START_MS);
  c.page.setOnScreen(false);
  a.say({ event: "storage", data: { best: "1" } });
  w.allowNetwork(true);
  await w.pass(3 * START_MS);
  assert.deepEqual([a.starts, b.starts, c.starts], [2, 1, 1]);
  assert.deepEqual([a, b, c].map((page) => page.shows()), ["running", "running", "loading"]);
  assert.deepEqual(w.given.at(-1), { page: "a", data: { best: "1" }, network: true });
  assert.deepEqual([a, b].map(({ page }) => page.view().frame?.network), [true, false]);
  c.page.setOnScreen(true);
  await w.pass(START_MS);
  assert.deepEqual(w.given.at(-1), { page: "c", data: {}, network: true });
  b.page.startOver();
  await w.pass(START_MS);
  assert.deepEqual(w.given.at(-1), { page: "b", data: {}, network: false, file: "beam.html" });
  assert.equal(w.manager.find("reply", { file: "beam.html" }), b.page);

  c.hung = true;
  await w.pass(4000);
  w.allowNetwork(false);
  await w.pass(3 * START_MS);
  assert.deepEqual([a, b, c].map((page) => page.shows()), ["running", "running", "stopped: stoppedBefore"]);
  assert.equal(w.given.at(-1)?.network, false);
});
