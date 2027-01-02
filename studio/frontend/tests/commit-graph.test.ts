// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { ageStep, commitGraph, shortDate } from "../src/features/chat/lib/commit-graph.ts";

const draw = (commits: string) =>
  commitGraph(commits.split(" ").map((commit) => ({ sha: commit[0], parents: commit.slice(2).split(",").filter(Boolean) })));

test("a merge opens a lane that closes where the branches meet", () => {
  const { rows, lanes } = draw("m:x,y y:a x:a a");
  const drawn = rows.map(({ lane, edges }) => `${lane} | ${edges.map(({ from, to, part }) => `${from}>${to} ${part}`).join(", ")}`);
  assert.equal(lanes, 2);
  assert.deepEqual(drawn, [
    "0 | 0>0 bottom, 0>1 bottom",
    "1 | 0>0 whole, 1>1 top, 1>1 bottom",
    "0 | 0>0 top, 1>1 whole, 0>0 bottom",
    "0 | 0>0 top, 1>0 top",
  ]);
});

test("another branch's tip takes a free lane and a color of its own", () => {
  assert.deepEqual(draw("p:a q:a a z").rows.map(({ lane, color }) => `${lane} ${color}`), ["0 0", "1 1", "0 0", "0 2"]);
});

test("a commit's date is short, and never empty", () => {
  const now = new Date(2026, 11, 22, 12).getTime();
  const dates = [0, 1 / 16, 5, 20, 400].map((days) => shortDate("en", now - days * 86_400_000, now));
  assert.deepEqual(dates, ["1m", "1h", "5d", "Dec 2", "Nov 17, 2025"]);
});

test("a commit's age moves on whenever its date reads differently", () => {
  const at = new Date(2026, 5, 1, 12).getTime();
  const seen = new Map<number, string>();
  for (let minutes = 0; minutes < 10 * 24 * 60; minutes += 1) {
    const now = at + minutes * 60_000;
    const age = ageStep(at, now);
    const reads = shortDate("en", at, now);
    assert.equal(seen.get(age) ?? reads, reads);
    seen.set(age, reads);
  }
  assert.equal(seen.size, 60 + 23 + 9);
});
