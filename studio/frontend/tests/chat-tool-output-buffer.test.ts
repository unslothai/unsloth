// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc, registerBundlerResolver } from "./helpers/kit.ts";

registerBundlerResolver();
const { createToolOutputBuffer } = await import(
  "../src/features/chat/utils/tool-output-buffer.ts"
);

const ADAPTER = readSrc("features/chat/api/chat-adapter.ts");

function installFrames() {
  const frames = new Map<number, () => void>();
  const timers = new Map<number, () => void>();
  let next = 1;
  const add = (map: Map<number, () => void>) => (run: () => void) => {
    map.set(next, run);
    return next++;
  };
  const fire = (map: Map<number, () => void>) => () => {
    const due = [...map.values()];
    map.clear();
    for (const run of due) run();
  };
  Object.assign(globalThis, {
    requestAnimationFrame: add(frames),
    cancelAnimationFrame: (id: number) => frames.delete(id),
    setTimeout: add(timers),
    clearTimeout: (id: number) => timers.delete(id),
  });
  return { frame: fire(frames), timer: fire(timers), pending: () => frames.size + timers.size };
}

function fakeStore() {
  const live: Record<string, string> = {};
  let writes = 0;
  return {
    live,
    writes: () => writes,
    has: (key: string) => key in live,
    append(key: string, text: string) {
      writes += 1;
      live[key] = (live[key] ?? "") + text;
    },
  };
}

const realSetTimeout = globalThis.setTimeout;
const realClearTimeout = globalThis.clearTimeout;
test.afterEach(() => {
  Object.assign(globalThis, { setTimeout: realSetTimeout, clearTimeout: realClearTimeout });
});

test("the first text is written at once, the rest once per frame", () => {
  const frames = installFrames();
  const store = fakeStore();
  const buffer = createToolOutputBuffer(store);
  buffer.append("a", "0\n");
  assert.equal(store.live.a, "0\n");
  for (let i = 1; i <= 20; i += 1) buffer.append("a", `${i}\n`);
  assert.equal(store.writes(), 1);
  frames.frame();
  assert.equal(store.writes(), 2);
  assert.equal(store.live.a, Array.from({ length: 21 }, (_, i) => `${i}\n`).join(""));
  assert.equal(frames.pending(), 0, "the frame's timer must go with it");
});

test("a hidden tab, which paints no frame, still writes on the timer", () => {
  const frames = installFrames();
  const store = fakeStore();
  const buffer = createToolOutputBuffer(store);
  buffer.append("a", "1");
  buffer.append("a", "2");
  frames.timer();
  assert.equal(store.live.a, "12");
  assert.equal(frames.pending(), 0);
});

test("text held when the store was cleared does not come back", () => {
  const frames = installFrames();
  const store = fakeStore();
  const buffer = createToolOutputBuffer(store);
  buffer.append("a", "old");
  buffer.append("a", " held");
  delete store.live.a;
  frames.frame();
  assert.ok(!("a" in store.live));

  buffer.append("a", "old");
  buffer.append("a", " held");
  delete store.live.a;
  buffer.append("a", "new");
  frames.frame();
  assert.equal(store.live.a, "new");
});

test("at every flush the store matches one write per event", () => {
  const frames = installFrames();
  let seed = 7;
  const random = (n: number) => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return (seed >> 8) % n;
  };
  for (let round = 0; round < 300; round += 1) {
    const store = fakeStore();
    const direct = fakeStore();
    const buffer = createToolOutputBuffer(store);
    for (let step = 0; step < 60; step += 1) {
      const key = `k${random(3)}`;
      const action = random(12);
      if (action < 8) {
        buffer.append(key, `${step},`);
        direct.append(key, `${step},`);
        // The pane and its group open on the key, so it must appear on the same event.
        assert.deepEqual(Object.keys(store.live).sort(), Object.keys(direct.live).sort());
        continue;
      }
      if (action === 8) {
        delete store.live[key];
        delete direct.live[key];
        continue;
      }
      if (action === 9) frames.frame();
      else if (action === 10) frames.timer();
      else buffer.flush();
      assert.deepEqual(store.live, direct.live);
    }
    buffer.flush();
    assert.deepEqual(store.live, direct.live);
    assert.equal(frames.pending(), 0);
  }
});

test("the run flushes before tool_end and its cleanup read the store", () => {
  const between = (start: string, end: string) => {
    const from = ADAPTER.indexOf(start);
    const to = ADAPTER.indexOf(end, from);
    assert.ok(from >= 0 && to > from, `region ${start} .. ${end} moved`);
    return ADAPTER.slice(from, to);
  };
  assert.match(
    between('if (toolEvent.type === "tool_output") {', "continue;"),
    /toolOutputBuffer\.append\(liveKey, liveText\)/,
  );
  assert.match(
    between('} else if (toolEvent.type === "tool_end") {', ".clearToolLiveOutput(liveKey)"),
    /toolOutputBuffer\.flush\(\);\s*const liveOutput =/,
  );
  assert.match(
    ADAPTER,
    /toolOutputBuffer\.flush\(\);\s*for \(const liveKey of runToolLiveOutputKeys\)/,
  );
  assert.equal(ADAPTER.match(/\.appendToolLiveOutput\(/g)?.length, 1, "only the buffer writes live output");
});
