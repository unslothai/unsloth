// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { commitGraph, shortDate } from "../src/features/chat/lib/commit-graph.ts";

/** "merge:left,right" is a commit and its parents. Rows read "lane | from>to part". */
const draw = (...commits: string[]) => {
  const { rows, lanes } = commitGraph(
    commits.map((commit) => {
      const [sha, parents] = commit.split(":");
      return { sha, parents: parents ? parents.split(",") : [] };
    }),
  );
  return {
    lanes,
    rows: rows.map(
      ({ lane, edges }) => `${lane} | ${edges.map(({ from, to, part }) => `${from}>${to} ${part}`).join(", ")}`,
    ),
    colors: rows.map(({ color }) => color),
  };
};

test("a straight line stays in one lane", () => {
  assert.deepEqual(draw("b:a", "a"), { lanes: 1, rows: ["0 | 0>0 bottom", "0 | 0>0 top"], colors: [0, 0] });
});

test("a merge opens a lane that closes where the branches meet", () => {
  assert.deepEqual(draw("m:x,y", "y:a", "x:a", "a"), {
    lanes: 2,
    rows: [
      "0 | 0>0 bottom, 0>1 bottom",
      "1 | 0>0 whole, 1>1 top, 1>1 bottom",
      "0 | 0>0 top, 1>1 whole, 0>0 bottom",
      "0 | 0>0 top, 1>0 top",
    ],
    colors: [0, 1, 0, 0],
  });
});

test("another branch's tip takes a free lane and a color of its own", () => {
  assert.deepEqual(draw("p:a", "q:a", "a", "z").rows.map((row) => row[0]), ["0", "1", "0", "0"]);
  assert.deepEqual(draw("p:a", "q:a", "a", "z").colors, [0, 1, 0, 2]);
});

test("a commit's date is short, and never empty", () => {
  const now = new Date(2026, 11, 22, 12).getTime();
  const ago = (minutes: number) => shortDate("en", now - minutes * 60_000, now);
  assert.deepEqual([ago(0), ago(90), ago(5 * 1440), ago(20 * 1440), ago(400 * 1440)], [
    "1m",
    "1h",
    "5d",
    "Dec 2",
    "Nov 17, 2025",
  ]);
});
