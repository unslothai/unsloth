// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { commitGraph, shortDate } from "../src/features/chat/lib/commit-graph.ts";

/** "merge:left,right" is a commit and its parents. A row is "lane color | from>to part". */
const draw = (commits: string) =>
  commitGraph(
    commits.split(" ").map((commit) => {
      const [sha, parents] = commit.split(":");
      return { sha, parents: parents?.split(",") ?? [] };
    }),
  ).rows.map(
    ({ lane, color, edges }) => `${lane} ${color} | ${edges.map(({ from, to, part }) => `${from}>${to} ${part}`).join(", ")}`,
  );

test("a merge opens a lane that closes where the branches meet", () => {
  assert.deepEqual(draw("m:x,y y:a x:a a"), [
    "0 0 | 0>0 bottom, 0>1 bottom",
    "1 1 | 0>0 whole, 1>1 top, 1>1 bottom",
    "0 0 | 0>0 top, 1>1 whole, 0>0 bottom",
    "0 0 | 0>0 top, 1>0 top",
  ]);
  assert.equal(commitGraph([{ sha: "m", parents: ["x", "y"] }]).lanes, 2);
});

test("another branch's tip takes a free lane and a color of its own", () => {
  assert.deepEqual(draw("p:a q:a a z").map((row) => row.slice(0, 3)), ["0 0", "1 1", "0 0", "0 2"]);
});

test("a commit's date is short, and never empty", () => {
  const now = new Date(2026, 11, 22, 12).getTime();
  const dates = [0, 90, 5 * 1440, 20 * 1440, 400 * 1440].map((minutes) => shortDate("en", now - minutes * 60_000, now));
  assert.deepEqual(dates, ["1m", "1h", "5d", "Dec 2", "Nov 17, 2025"]);
});
