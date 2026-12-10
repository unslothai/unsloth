// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  KEEP_GROUPS,
  emptySamples,
  keepNewest,
  newestSeq,
  oneAtATime,
  samplesReducer,
  shownIndex,
} from "../src/features/studio/sections/charts/rl-sample-groups.ts";

const range = (from: number, to: number) =>
  Array.from({ length: to - from + 1 }, (_, i) => ({ seq: from + i }));
const seqs = (groups: { seq: number }[]) => groups.map((g) => g.seq);
const empty = () => emptySamples<{ seq: number }>();

test("past the cap the oldest groups go, and a browsed old one stays put", () => {
  const prev = range(1, KEEP_GROUPS);
  const fresh = range(KEEP_GROUPS + 1, KEEP_GROUPS + 3);
  assert.deepEqual(seqs(keepNewest(prev, fresh)), seqs(range(4, KEEP_GROUPS + 3)));
  const browsed = keepNewest(prev, fresh, 2);
  assert.deepEqual(seqs(browsed), [2, ...seqs(range(4, KEEP_GROUPS + 3))]);
  assert.equal(browsed[shownIndex(browsed, 2)].seq, 2);
});

test("no selection follows the newest group; a trimmed one falls to the oldest kept", () => {
  const groups = keepNewest(
    range(1, KEEP_GROUPS),
    range(KEEP_GROUPS + 1, KEEP_GROUPS + 3),
  );
  assert.equal(shownIndex(groups, null), groups.length - 1);
  assert.equal(shownIndex(groups, 1), 0);
});

test("a browsed sample stays put across many polls that each trim", () => {
  // Replays a long run: the user parks on seq 5, then every poll adds two groups.
  let groups = range(1, KEEP_GROUPS);
  const selected = 5;
  for (let poll = 0; poll < 40; poll++) {
    const next = groups[groups.length - 1].seq + 1;
    groups = keepNewest(groups, range(next, next + 1), selected);
    assert.equal(
      groups[shownIndex(groups, selected)].seq,
      selected,
      `poll ${poll}`,
    );
    assert.ok(groups.length <= KEEP_GROUPS + 1);
  }
  // Back to following the newest: the parked group is let go on the next trim.
  groups = keepNewest(groups, range(1000, 1001), null);
  assert.ok(!groups.some((g) => g.seq === selected));
});

test("overlapping and out-of-order poll responses add no duplicates and nothing stale", () => {
  // Two polls sent with after=2 answer with 3..4 and 3..5; a third, late, with 3 alone.
  let groups = keepNewest(range(1, 2), range(3, 4));
  groups = keepNewest(groups, range(3, 5));
  groups = keepNewest(groups, range(3, 3));
  assert.deepEqual(seqs(groups), [1, 2, 3, 4, 5]);
  // The seq a poll asks after never moves backwards on a late response.
  assert.equal(newestSeq(range(3, 3), 5), 5);
  assert.equal(newestSeq(range(6, 7), 5), 7);
});

test("a run ending keeps the sample being read; only a new run clears the card", () => {
  let view = samplesReducer(empty(), { type: "polled", fresh: range(1, 4) });
  view = samplesReducer(view, { type: "select", seq: 2 });
  // The last poll after training stops finds nothing new.
  view = samplesReducer(view, { type: "polled", fresh: [] });
  assert.equal(view.selectedSeq, 2);
  assert.deepEqual(seqs(view.groups), [1, 2, 3, 4]);
  view = samplesReducer(view, { type: "failed", error: "offline" });
  assert.equal(view.selectedSeq, 2);
  assert.equal(view.error, "offline");
  view = samplesReducer(view, { type: "newRun" });
  assert.deepEqual(view, empty());
  // Seqs restart with the new run.
  view = samplesReducer(view, { type: "polled", fresh: range(1, 1) });
  assert.deepEqual(seqs(view.groups), [1]);
});

test("a poll tick is skipped while the last request is still out", async () => {
  let calls = 0;
  let release = () => {};
  const poll = oneAtATime(async () => {
    calls++;
    await new Promise<void>((resolve) => {
      release = resolve;
    });
  });
  const first = poll();
  await poll();
  assert.equal(calls, 1);
  release();
  await first;
  const second = poll();
  assert.equal(calls, 2);
  release();
  await second;
});
