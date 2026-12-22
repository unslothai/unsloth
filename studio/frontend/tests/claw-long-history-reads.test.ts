// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  FULL_TOOL_RESULT_CACHE_BYTES,
  fullToolResult,
  loadFullToolResult,
  retainFullToolResult,
  trimmedToolResultOf,
} from "../src/components/assistant-ui/trimmed-tool-result-store.ts";
import {
  DELTA_THREAD_MAX_CHARS,
  deltaSnapshot,
  forgetDelta,
  knownDigests,
  mergeDelta,
  rememberDelta,
} from "../src/features/chat/api/message-delta-cache.ts";

type Row = { id: string; text: string };
const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

test("a delta answer merged with the kept rows is the full list, for one auth session", () => {
  forgetDelta(null);
  const [a, b, c] = ["a", "b", "c"].map((id) => ({ id, text: id }));
  const digests = { a: "da", b: "db", c: "dc" };
  const first = mergeDelta<Row>(new Map(), { ids: ["a", "b", "c"], messages: [a, b, c], digests }, 300);
  assert.ok(first);
  assert.ok(rememberDelta("t", "display", 1, first.kept, first.chars));
  const snapshot = deltaSnapshot<Row>("t", "display", 1);
  assert.deepEqual(knownDigests(snapshot), digests);
  assert.equal(deltaSnapshot("t", "display", 2).size, 0);
  assert.equal(deltaSnapshot("t", "other", 1).size, 0);

  const edited = { id: "b", text: "edited" };
  const added = { id: "d", text: "d" };
  const next = mergeDelta<Row>(
    snapshot,
    { ids: ["a", "b", "d"], messages: [edited, added], digests: { b: "db2", d: "dd" } },
    200,
  );
  assert.deepEqual(next?.rows, [a, edited, added]);
  assert.deepEqual(knownDigests(next.kept), { a: "da", b: "db2", d: "dd" });

  assert.equal(rememberDelta("t", "display", 1, first.kept, DELTA_THREAD_MAX_CHARS + 1), false);
  assert.equal(deltaSnapshot("t", "display", 1).size, 0, "a huge read drops the old copy too");
});

test("an answer naming a row the reader never had, or one without a digest, asks again", () => {
  for (const messages of [[], [{ id: "x", text: "" }]]) {
    assert.equal(mergeDelta<Row>(new Map(), { ids: ["x"], messages, digests: {} }, 0), null);
  }
});

test("the server's mark is read strictly", () => {
  for (const args of [{ result: "x" }, { resultTrimmed: { size: "1" } }, { resultTrimmed: { size: -1 } }]) {
    assert.equal(trimmedToolResultOf(args), null);
  }
  const mark = { size: 9, media: true };
  assert.deepEqual(trimmedToolResultOf({ resultTrimmed: mark }), mark);
});

test("a card's full result is fetched once, and again only after a failure", async () => {
  let calls = 0;
  const load = (answer: () => Promise<string>) =>
    loadFullToolResult("k1", 5, () => {
      calls += 1;
      return answer();
    });
  const offline = () => Promise.reject(new Error("offline"));
  load(offline);
  load(offline);
  assert.equal(calls, 1);
  await settled();
  assert.equal(fullToolResult("k1")?.status, "failed");
  load(() => Promise.resolve("whole"));
  await settled();
  load(offline);
  assert.equal(calls, 2);
  assert.deepEqual(fullToolResult("k1"), { status: "loaded", result: "whole", size: 5 });
});

test("old loaded results are dropped past the cap, except one an open card shows", async () => {
  const release = retainFullToolResult("open");
  for (const key of ["open", "old", "new"]) {
    loadFullToolResult(key, FULL_TOOL_RESULT_CACHE_BYTES / 2 + 1, () => Promise.resolve(key));
    await settled();
  }
  assert.equal(fullToolResult("open")?.status, "loaded");
  assert.equal(fullToolResult("old"), undefined);
  assert.equal(fullToolResult("new")?.status, "loaded");
  release();
});
