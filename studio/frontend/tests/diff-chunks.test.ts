// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { CHUNK_ROWS, type DiffChunk, diffChunks, widestLines } from "../src/lib/diff-chunks.ts";
import { type DiffRow, diffRows, sourceLines } from "../src/lib/diff-rows.ts";
import { wordRanges } from "../src/lib/word-diff.ts";

const file = Array.from({ length: 300 }, (_, line) => `line ${line + 1}`);
const hunk = (at: number) => [`@@ -${at},3 +${at},3 @@ part ${at}`, ` line ${at}`, `-old ${at}`, `+line ${at + 1}`, ` line ${at + 2}`].join("\n");
const rows = diffRows([hunk(40), hunk(200)].join("\n"));
const lines = sourceLines(rows, file.join("\n"));
const texts = (chunks: DiffChunk[]) =>
  chunks.flatMap(({ entries }) => entries.map((entry) => (entry.kind === "line" ? (entry.cells[0] ?? entry.cells[1])?.row.text : `${entry.kind}${entry.kind === "gap" ? entry.count : ""}`)));

test("every row is drawn once and in order, in chunks of a bounded size", () => {
  const long = diffRows(["@@ -1,200 +1,200 @@", ...file.slice(0, 200).map((line) => ` ${line}`)].join("\n"));
  for (const split of [false, true]) {
    const chunks = diffChunks(long, split, null, [], false);
    assert.deepEqual(texts(chunks), file.slice(0, 200));
    assert.ok(chunks.every(({ entries }) => entries.length <= CHUNK_ROWS));
    assert.equal(new Set(chunks.map(({ key }) => key)).size, chunks.length);
  }
});

test("opening a gap fills in its lines and leaves the chunks around it alone", () => {
  const closed = diffChunks(rows, false, lines, [], false);
  assert.deepEqual(texts(closed), ["gap39", "line 40", "old 40", "line 41", "line 42", "gap157", "line 200", "old 200", "line 201", "line 202", "gap98"]);
  const open = diffChunks(rows, false, lines, [5], false);
  assert.deepEqual(texts(open).slice(5, 162), file.slice(42, 199));
  assert.equal(open[0]?.key, closed[0]?.key);
  assert.equal(open.at(-1)?.key, closed.at(-1)?.key);
  const [first] = open[1]?.entries ?? [];
  assert.deepEqual(first?.kind === "line" && first.cells[0]?.row, { kind: "same", text: "line 43", before: 43, after: 43 });
});

test("nothing under a cut-off diff reads as unmodified", () => {
  const noted: DiffRow[] = [...rows, { kind: "note", text: "cut" }];
  for (const chunks of [diffChunks(rows, false, lines, [], true), diffChunks(noted, false, lines, [], false), diffChunks(rows, false, null, [], false)])
    assert.ok(!texts(chunks).includes("gap98"));
});

test("a chunk's height counts its lines and the spacing of the rows between them", () => {
  const [chunk] = diffChunks([...diffRows(`${hunk(40)}\n@@ edit 2 @@\n+new`), { kind: "note", text: "end" }], false, null, [], false);
  assert.equal(chunk?.lines, 4 + 1 + 1 + 1);
  assert.equal(chunk?.spacing, 8 + 3 + 2);
});

test("the widest line is found among tabs and wide letters too", () => {
  const widest = (...code: string[]) => widestLines(diffChunks(diffRows(["@@ -1 +1 @@", ...code.map((line) => `+${line}`)].join("\n")), false, null, [], false));
  assert.equal(widest("short", "the longest line", "mid"), "the longest line");
  assert.equal(widest("\t\t\tx", "123456"), "123456\n\t\t\tx");
  assert.equal(widest("你好世界", "12345"), "12345\n你好世界");
});

test("changed words are the same whichever row is asked for first, and only compared as far as asked", () => {
  const changed = diffRows(["@@ -1,40 +1,40 @@", ...file.slice(0, 40).map((line) => `-${line} was here`), ...file.slice(0, 40).map((line) => `+${line} is here`), " same", "-gone"].join("\n"));
  const [down, up] = [wordRanges(changed), wordRanges(changed)];
  const all = changed.map((_, index) => down(index));
  assert.deepEqual(changed.map((_, index) => up(changed.length - 1 - index)).reverse(), all);
  assert.equal(all.filter(Boolean).length, 80);
  let read = 0;
  const counted = changed.map((row) => ({ ...row, get text() { read++; return row.kind === "hunk" ? "" : row.text; } }));
  wordRanges(counted as DiffRow[])(1);
  assert.ok(read <= 16, `read ${read} rows for the first`);
});
