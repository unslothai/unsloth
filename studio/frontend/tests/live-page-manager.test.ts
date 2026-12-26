// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Every rule for starting and ending pages, with a clock, a server and a browser of the test's own.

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
  /** Lets time pass, timer by timer. */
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
    /** How long a save and a read take. */
    delay: 0,
    readDelay: 0,
  };
  const local = new Set<string>();
  /** What runs before the first read. */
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
    /** Instead of the page builder. */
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

  /** A page in a reply, with a browser around it that loads its frames and lets it speak. */
  const open = (
    name: string,
    { chatId = "chat", marked = true, file = "", onScreen = true, order = ids++ } = {},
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
      marked,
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
      /** What the reader sees. */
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
    /** The mark as a chat that opens next would find it. */
    saved: (page: string) => server.rows.get(`reply ${page}`)?.startMark ?? false,
    show: (shown: boolean) => {
      browser.shown = shown;
      onShown();
    },
    /** The computer sleeps, or all of Studio is stuck: time passes and no timer runs. */
    sleep: (ms: number) => void (time += ms),
    allowNetwork: (allowed: boolean) => {
      browser.network = allowed;
      onNetwork();
    },
  };
}

/** Until a page that just appeared runs. */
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

test("a page's own background is gone once the page is", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  assert.equal(a.page.view().ground, null);
  a.say({ event: "ground", color: "#070b26" });
  await w.pass(100);
  assert.equal(a.page.view().ground, "#070b26");
  a.page.stop();
  await w.pass(100);
  assert.equal(a.page.view().ground, null);
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), a.page.view().ground], ["running", null]);
});

const NEEDS_CLICK: Record<string, [(w: ReturnType<typeof world>) => object, string]> = {
  "with its mark": [(w) => (w.server.rows.set("reply a", { messageId: "reply", pageKey: "a", startMark: true, height: null, data: null }), {}), "stoppedBefore"],
  "in a chat that froze": [(w) => (w.store.hold("chat"), {}), "stoppedBefore"],
  "in any chat, if nobody knows which one froze": [(w) => (w.store.hold(), {}), "stoppedBefore"],
  "in a reply without the mark for pages": [() => ({ marked: false }), "pressRun"],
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

test("no chat's rows are read before the one that froze has its marks, and that runs once", async () => {
  const w = world();
  let finish = () => undefined as void;
  w.before.prepare = () => new Promise((resolve) => (finish = resolve));
  const a = w.open("a");
  const other = w.open("b", { chatId: "other" });
  await w.pass(4000);
  assert.deepEqual([w.server.reads, a.shows(), a.frames], [[], "loading", 0]);
  w.store.hold("chat");
  finish();
  await w.pass(START_MS);
  assert.deepEqual([w.server.reads.sort(), w.before.runs], [["chat", "other"], 1]);
  assert.deepEqual([a.shows(), other.shows()], ["stopped: stoppedBefore", "running"]);
  await w.store.read("chat");
  assert.equal(w.before.runs, 1);
});

test("a page that goes before its chat's rows were read never starts", async () => {
  const w = world();
  const a = w.open("a");
  a.page.remove();
  await w.pass(5000);
  assert.deepEqual([a.frames, w.server.saves], [0, []]);
});

test("a frame that loads again isn't given its page again", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  a.loadFrame();
  await w.pass(START_MS);
  assert.deepEqual([a.starts, w.marks("a")], [1, [true]]);
});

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

test("a page that still waits for a file after 20 seconds doesn't hold up the others", async () => {
  const w = world();
  const [a, b] = [w.open("a"), w.open("b")];
  a.loads = false;
  await w.pass(19_000);
  assert.deepEqual([a.shows(), b.starts], ["loading", 0]);
  await w.pass(3000);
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

test("a fourth page takes the place of the one that is off screen longest", async () => {
  const w = world();
  const [a, b, c] = ["a", "b", "c"].map((name) => w.open(name));
  await w.pass(12_000);
  b.say({ event: "storage", data: { best: "3" } });
  b.page.setOnScreen(false);
  await w.pass(500);
  a.page.setOnScreen(false);
  const d = w.open("d");
  await w.pass(START_MS);
  assert.deepEqual([a, b, c, d].map((page) => page.shows()), ["running", "loading", "running", "running"]);
  assert.deepEqual(w.server.rows.get("reply b")?.data, { best: "3" }, "what it kept is saved");

  // On screen again it starts by itself, and now only one of the others is off screen.
  b.page.setOnScreen(true);
  await w.pass(START_MS);
  assert.deepEqual([a, b, c, d].map((page) => page.shows()), ["loading", "running", "running", "running"]);
  assert.deepEqual(w.given.at(-1), { page: "b", data: { best: "3" }, network: false });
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

  // The click counted once: when the page comes back, it doesn't push out another one.
  d.page.setOnScreen(false);
  a.page.run();
  await w.pass(START_MS);
  d.page.setOnScreen(true);
  assert.deepEqual(
    [a, b, c, d].map((page) => page.shows()),
    ["running", "running", "running", "stopped: threeRunning"],
  );
});

test("a page that makes room while it starts keeps no mark, and starts again on screen", async () => {
  const w = world();
  w.server.delay = 400;
  const [a, b, c] = [w.open("a"), w.open("b"), w.open("c")];
  await w.pass(FRAME_MS + 10);
  a.page.setOnScreen(false);
  const d = w.open("d");
  await w.pass(10_000);
  assert.deepEqual([a, b, c, d].map((page) => page.shows()), ["loading", "running", "running", "running"]);
  assert.deepEqual([a.starts, w.marks("a"), w.saved("a")], [0, [true, false], false]);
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

test("a queued page that leaves the screen waits again", async () => {
  const w = world();
  const [a, b, c] = [w.open("a"), w.open("b"), w.open("c")];
  await w.pass(10);
  b.page.setOnScreen(false);
  await w.pass(3 * START_MS);
  assert.deepEqual([a, b, c].map((page) => page.shows()), ["running", "loading", "running"]);
  assert.equal(b.starts, 0);
  b.page.setOnScreen(true);
  await w.pass(START_MS);
  assert.equal(b.shows(), "running");
});

test("an empty frame that doesn't load holds up the queue until it does", async () => {
  const w = world();
  w.browser.framesLoad = false;
  const [a, b] = [w.open("a"), w.open("b")];
  await w.pass(4000);
  assert.deepEqual([a.shows(), b.shows()], ["loading", "loading"]);
  await w.pass(60_000);
  assert.deepEqual([a.shows(), b.shows()], ["loading: cantStart", "loading: cantStart"]);
  assert.deepEqual(w.server.saves, [], "no page was started, so none has a mark");
  w.browser.framesLoad = true;
  a.loadFrame();
  await w.pass(2 * START_MS);
  assert.deepEqual([a.shows(), b.shows()], ["running", "running"]);
});

test("an empty frame that goes away lets the next page try", async () => {
  const w = world();
  w.browser.framesLoad = false;
  const [a, b] = [w.open("a"), w.open("b")];
  await w.pass(6000);
  w.browser.framesLoad = true;
  a.page.remove();
  assert.equal(b.shows(), "loading");
  await w.pass(START_MS);
  assert.equal(b.shows(), "running");
});

test("a reply that isn't saved yet is asked for again after 0.5, 1, 2 and 4 seconds", async () => {
  const w = world();
  w.server.save = "notSaved";
  const a = w.open("a");
  const tries = () => w.marks("a").filter(Boolean).length;
  await w.pass(FRAME_MS);
  const seen = [tries()];
  for (const wait of [500, 1000, 2000]) {
    await w.pass(wait);
    seen.push(tries());
  }
  assert.deepEqual([seen, a.shows()], [[1, 2, 3, 4], "loading"]);
  w.server.save = "ok";
  await w.pass(4000 + START_MS);
  assert.equal(a.shows(), "running");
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

test("a page with nothing to show clears its mark and gives the reason, and the next one starts", async () => {
  for (const [reason, build] of [
    ["node_missing", async () => ({ reason: "node_missing" }) as const],
    ["failed", () => Promise.reject(new Error("no file"))],
  ] as const) {
    const w = world();
    w.browser.build = build;
    const a = w.open("a");
    await w.pass(START_MS);
    assert.deepEqual(a.page.view().line, { line: "unavailable", reason });
    assert.equal(w.saved("a"), false);
    w.browser.build = null;
    const b = w.open("b");
    await w.pass(START_MS);
    assert.equal(b.shows(), "running");
  }
});

test("a page that goes while it is built stops the builder", async () => {
  const w = world();
  let signal: AbortSignal | undefined;
  w.browser.build = (given) => {
    signal = given;
    return new Promise(() => undefined);
  };
  const a = w.open("a");
  await w.pass(START_MS);
  assert.equal(signal?.aborted, false);
  a.page.remove();
  assert.equal(signal?.aborted, true);
});

test("the first sign of life ten seconds after loading clears the mark", async () => {
  const w = world();
  w.open("a");
  await w.pass(START_MS + 9500);
  assert.deepEqual([w.marks("a"), w.saved("a")], [[true], true]);
  await w.pass(1500);
  assert.deepEqual([w.marks("a"), w.saved("a")], [[true, false], false]);
  await w.pass(60_000);
  assert.deepEqual(w.marks("a"), [true, false], "and nothing more is sent");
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

test("a mark that couldn't be saved is saved again", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS + 9500);
  w.server.save = "noAnswer";
  await w.pass(2000);
  assert.deepEqual([w.marks("a"), w.saved("a")], [[true, false], true]);
  w.server.save = "ok";
  await w.pass(12_000);
  assert.deepEqual([w.marks("a"), w.saved("a")], [[true, false, false], false]);

  a.hung = true;
  w.server.save = "noAnswer";
  await w.pass(22_000);
  w.server.save = "ok";
  assert.equal(w.saved("a"), false);
  await w.pass(12_000);
  assert.deepEqual([a.shows(), w.saved("a")], ["running", true]);
  const sent = w.server.saves.length;
  await w.pass(60_000);
  assert.equal(w.server.saves.length, sent, "and then no more");
});

test("time that nobody sees doesn't count", async () => {
  const w = world();
  const a = w.open("a");
  a.hung = true;
  await w.pass(START_MS + 5000);
  w.show(false);
  await w.pass(600_000);
  w.show(true);
  await w.pass(14_000);
  assert.equal(a.shows(), "loading");
  await w.pass(3000);
  assert.equal(a.shows(), "stopped: noAnswer");
});

test("after the computer slept a page has five more seconds to answer", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(5000);
  a.hung = true;
  w.sleep(3_600_000);
  await w.pass(4000);
  assert.equal(a.shows(), "running");
  a.hung = false;
  await w.pass(30_000);
  assert.equal(a.shows(), "running");
  a.hung = true;
  w.sleep(3_600_000);
  await w.pass(7000);
  assert.equal(a.shows(), "running", "its mark was cleared before, so it stays");
  assert.equal(w.saved("a"), true);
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

test("leaving a chat clears the mark of a page that is alive, and keeps the one of a page that isn't", async () => {
  const w = world();
  const [alive, stuck] = [w.open("a"), w.open("b")];
  await w.pass(4 * START_MS);
  const queued = w.open("c");
  queued.hung = true;
  await w.pass(START_MS);
  stuck.hung = true;
  await w.pass(4000);
  for (const { page } of [alive, stuck, queued]) page.remove();
  await w.pass(100);
  assert.deepEqual([w.saved("a"), w.saved("b"), w.saved("c")], [false, true, true]);
});

test("a page that settled and then hangs is marked when its chat is left within the 20 seconds", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(15_000);
  a.hung = true;
  await w.pass(5000);
  a.page.remove();
  await w.pass(100);
  assert.equal(w.saved("a"), true);
});

test("a page with a mark that isn't started keeps it when its chat is left", async () => {
  const w = world({ rows: [{ startMark: true }] });
  const a = w.open("a");
  await w.pass(100);
  a.page.remove();
  w.browser.framesLoad = false;
  const again = w.open("a");
  await w.pass(100);
  again.page.run();
  await w.pass(100);
  w.allowNetwork(true);
  assert.equal(again.shows(), "stopped: stoppedBefore");
  again.page.run();
  await w.pass(100);
  again.page.remove();
  await w.pass(100);
  assert.deepEqual([w.saved("a"), w.marks("a")], [true, []]);
});

test("coming straight back waits for what is still being saved, and reads again", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  a.hung = true;
  await w.pass(4000);
  w.server.delay = 300;
  a.page.remove();
  const read = w.store.read("chat");
  const back = w.open("a");
  await w.pass(100);
  assert.deepEqual([w.server.reads.length, back.shows()], [1, "loading"]);
  await w.pass(300);
  await read;
  assert.deepEqual([w.server.reads.length, back.shows(), back.starts], [2, "stopped: stoppedBefore", 0]);
});

test("a late message from the frame before counts for nothing", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  const { frame } = a;
  a.page.stop();
  a.page.run();
  await w.pass(START_MS);
  assert.notEqual(a.frame, frame);
  a.say({ event: "navigated", address: "https://example.com" }, frame);
  a.say({ event: "storage", data: { old: "1" } }, frame);
  await w.pass(3000);
  assert.deepEqual([a.shows(), w.server.rows.get("reply a")?.data], ["running", null]);
});

test("progress and height are saved together within two seconds, one save at a time", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.saves.length = 0;
  w.server.delay = 4000;
  a.say({ event: "storage", data: { best: "1" } });
  a.say({ event: "height", height: 300 });
  a.say({ event: "storage", data: { best: "2" } });
  await w.pass(1500);
  assert.deepEqual(w.server.saves, [{ page: "a", changes: { data: { best: "2" }, height: 300 }, keepalive: false }]);
  a.say({ event: "storage", data: { best: "3" } });
  await w.pass(1600);
  a.say({ event: "storage", data: { best: "4" } });
  await w.pass(800);
  assert.equal(w.server.saves.length, 1, "the first is still on its way");
  await w.pass(9000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "4" });
  assert.equal(a.page.view().height, 300);
  await w.pass(5000);
  const sent = w.server.saves.length;
  a.say({ event: "height", height: 300 });
  await w.pass(5000);
  assert.equal(w.server.saves.length, sent, "the same height again is nothing new");
});

test("progress that didn't reach the server is sent again, but never what the server refuses", async () => {
  const w = world({ rows: [{ data: { best: "1" } }] });
  const a = w.open("a");
  await w.pass(START_MS);
  w.server.save = "noAnswer";
  a.say({ event: "storage", data: { best: "2" } });
  await w.pass(2000);
  w.server.save = "ok";
  await w.pass(10_000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "2" });
  w.server.save = "tooLarge";
  a.say({ event: "storage", data: { best: "3" } });
  await w.pass(2000);
  w.server.save = "ok";
  await w.pass(30_000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "2" });

  w.server.save = "notSaved";
  w.server.delay = 1000;
  a.say({ event: "storage", data: { best: "4" } });
  await w.pass(1600);
  a.page.remove();
  const sent = w.server.saves.length;
  await w.pass(60_000);
  assert.equal(w.server.saves.length, sent + 1, "its reply may be deleted, so nothing asks for ever");
});

test("a save that fails late doesn't bring old progress back", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  const failLate = async (best: string) => {
    w.server.save = "noAnswer";
    w.server.delay = 3000;
    a.say({ event: "storage", data: { best } });
    await w.pass(1600);
    w.server.save = "ok";
    w.server.delay = 0;
  };
  await failLate("1");
  a.say({ event: "storage", data: { best: "2" } });
  await w.pass(20_000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "2" }, "newer progress was waiting behind it");

  await failLate("3");
  a.page.startOver();
  await w.pass(4000);
  a.say({ event: "storage", data: { best: "0" } });
  await w.pass(20_000);
  assert.deepEqual(w.server.rows.get("reply a")?.data, { best: "0" }, "the page has started again since");
});

test("what is left when a page goes waits for the save on its way, and only a closing window sends it on top", async () => {
  for (const closing of [false, true]) {
    const w = world();
    const a = w.open("a");
    await w.pass(START_MS);
    w.server.saves.length = 0;
    w.server.delay = 1000;
    a.say({ event: "storage", data: { best: "1" } });
    await w.pass(1600);
    a.say({ event: "storage", data: { best: "2" } });
    if (closing) w.manager.close();
    else a.page.remove();
    const rest = { page: "a", changes: { data: { best: "2" }, startMark: false }, keepalive: closing };
    assert.deepEqual(w.server.saves.slice(1), closing ? [rest] : []);
    await w.pass(3000);
    assert.deepEqual(w.server.saves.slice(1, 2), [rest]);
  }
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
  // It can come back as it was, and then goes on.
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

test("Start over drops the progress, saved or not, and starts like Run", async () => {
  const w = world({ rows: [{ data: { best: "7" } }] });
  const a = w.open("a");
  await w.pass(START_MS);
  a.say({ event: "storage", data: { best: "8" } });
  a.page.startOver();
  await w.pass(1);
  assert.equal(w.server.rows.get("reply a")?.data, null);
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), a.starts, w.given.at(-1)?.data], ["running", 2, {}]);
  await w.pass(5000);
  assert.equal(w.server.rows.get("reply a")?.data, null);

  // The first request for it gets no answer.
  w.server.rows.set("reply a", { ...(w.server.rows.get("reply a") as LivePageRow), data: { best: "9" } });
  w.server.save = "noAnswer";
  a.page.startOver();
  await w.pass(10);
  w.server.save = "ok";
  await w.pass(START_MS);
  assert.deepEqual([a.shows(), w.given.at(-1)?.data, w.server.rows.get("reply a")?.data], ["running", {}, null]);
});

test("Start over needs no answer: there is no good copy left to protect", async () => {
  const w = world({ rows: [{ data: { best: "7" } }] });
  w.server.read = "fails";
  const a = w.open("a");
  await w.pass(10);
  a.page.run();
  await w.pass(START_MS);
  assert.deepEqual(w.given.at(-1)?.data, { best: "7" });
  w.server.save = "noAnswer";
  a.page.startOver();
  await w.pass(START_MS);
  w.server.save = "ok";
  a.say({ event: "storage", data: { best: "1" } });
  await w.pass(3000);
  assert.deepEqual([w.given.at(-1)?.data, w.server.rows.get("reply a")?.data], [{}, { best: "1" }]);
});

test("a temporary or side chat keeps everything here, and saving the chat saves its pages", async () => {
  const w = world();
  w.local.add("chat");
  const a = w.open("a");
  await w.pass(10);
  a.page.run();
  await w.pass(START_MS);
  a.say({ event: "storage", data: { best: "1" } });
  a.say({ event: "height", height: 250 });
  await w.pass(15_000);
  a.page.remove();
  const [again, other] = [w.open("a"), w.open("b")];
  await w.pass(10);
  other.page.run();
  await w.pass(START_MS);
  again.page.run();
  await w.pass(START_MS);
  assert.deepEqual([again.shows(), again.page.view().height, w.given.at(-1)?.data], ["running", 250, { best: "1" }]);
  again.hung = true;
  await w.pass(25_000);
  assert.equal(again.shows(), "stopped: noAnswer");
  assert.deepEqual([w.server.reads, w.server.saves], [[], []]);

  w.local.delete("chat");
  w.store.keep("chat");
  await w.pass(100);
  const changes = { startMark: true, height: 250, data: { best: "1" } };
  assert.deepEqual(w.server.saves, [{ page: "a", changes, keepalive: false }], "with the mark of the page that hung");
  const next = w.open("c");
  await w.pass(START_MS);
  assert.deepEqual([next.shows(), w.server.reads], ["running", []], "nothing here is unknown");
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

test("a page that starts while the network setting changes isn't started twice", async () => {
  const w = world();
  const [a, b] = [w.open("a"), w.open("b")];
  await w.pass(10);
  w.allowNetwork(true);
  await w.pass(3 * START_MS);
  assert.deepEqual([a.shows(), b.shows(), a.frames, b.frames], ["running", "running", 2, 1]);
});

test("equal pages in one reply are kept apart by their place", () => {
  const w = world();
  const open = (order: number, name = "a") => w.open(name, { order }).page;
  const [first, second] = [open(10), open(20)];
  assert.deepEqual([first.id.pageKey, second.id.pageKey, open(40, "b").id.pageKey], ["a", "a-2", "b"]);
  first.remove();
  const third = open(30);
  assert.deepEqual([third.id.pageKey, open(10).id.pageKey], ["a-3", "a"]);
  assert.equal(w.manager.find("reply", { key: "a-3" }), third);
  second.remove();
  third.remove();
  assert.equal(w.manager.find("reply", { key: "a-3" }), undefined);
  assert.equal(open(5).id.pageKey, "a-2", "no two share a key, even when they come in the wrong order");
});

test("errors, blocked addresses and heights are drawn together, each one once, and a new start has none", async () => {
  const w = world();
  const a = w.open("a");
  await w.pass(START_MS);
  let drawn = 0;
  a.page.subscribe(() => (drawn += 1));
  const error = (text: string, line = 1): FrameMessage => ({
    event: "error",
    error: { kind: "error", level: "error", text, line, column: 0, stack: "", prompt: false },
  });
  for (const message of [error("x"), error("x"), error("x", 2), error("y")]) a.say(message);
  for (const host of ["a.org", "a.org", "b.org"]) a.say({ event: "blocked", host, site: false });
  a.say({ event: "blocked", host: "c.org", site: true });
  for (let height = 1; height <= 200; height += 1) a.say({ event: "height", height });
  assert.equal(drawn, 0);
  await w.pass(20);
  const view = a.page.view();
  assert.equal(view.height, 200);
  assert.deepEqual([drawn, view.errors.map(({ text, line }) => text + line)], [1, ["x1", "x2", "y1"]]);
  assert.deepEqual([view.hosts, view.sites], [["a.org", "b.org"], ["c.org"]]);
  for (let i = 0; i < 300; i += 1) a.say(error(`e${i}`));
  await w.pass(20);
  assert.equal(a.page.view().errors.length, 100);
  a.page.startOver();
  await w.pass(START_MS);
  assert.deepEqual([a.page.view().errors, a.page.view().hosts], [[], []]);
});

test("a change during a read, or behind a save, is newer than the answer", async () => {
  const w = world({ rows: [{ height: 100, data: { best: "1" } }] });
  const id = { chatId: "chat", messageId: "reply", pageKey: "a" };
  w.server.readDelay = 500;
  const read = w.store.read("chat");
  await w.pass(200);
  assert.equal(w.store.isRead("chat"), false);
  w.server.save = "noAnswer";
  void w.store.save(id, { height: 120 });
  await w.pass(400);
  assert.equal(await read, true);
  assert.deepEqual([w.store.row(id)?.height, w.store.row(id)?.data], [120, { best: "1" }]);
  await w.pass(1000);
  w.server.save = "ok";

  w.server.delay = 1000;
  void w.store.save(id, { height: 130 });
  const last = w.store.save(id, { height: 140 });
  // Another window saved meanwhile.
  w.server.rows.set("reply a", { ...(w.server.rows.get("reply a") as LivePageRow), data: { best: "5" } });
  await w.pass(1500);
  assert.deepEqual([w.store.row(id)?.height, w.store.row(id)?.data], [140, { best: "5" }]);
  await w.pass(1000);
  assert.equal(((await last) as LivePageRow).height, 140);
});
