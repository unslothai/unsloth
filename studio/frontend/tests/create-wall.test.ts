// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import {
  acrossRows,
  balancedRows,
  gridRows,
  justifiedRows,
  visibleRows,
} from "../src/features/create/wall-layout.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { finishedItem, pastPromptItems, tileMembers, tileMoves, wallItems, wallPrompt, wallRatio, wallStacks } =
  await import("../src/features/create/wall-items.ts");

const item = (id: string, extra: Partial<LibraryItem> = {}) =>
  ({
    id,
    name: `${id}.png`,
    source: "generated",
    archived: false,
    createdAt: 0,
    ...extra,
  }) as LibraryItem;
const media = (extra: object) =>
  ({ media: { prompt: "", ...extra } }) as Partial<LibraryItem>;
const song = (id: string, extra: Partial<LibraryItem> = {}) =>
  item(id, { audio: { groupId: "song" } as LibraryItem["audio"], ...extra });
const ids = (items: LibraryItem[]) => items.map(({ id }) => id);

test("every full row fills the width and keeps its shapes; the last row keeps the asked height", () => {
  const ratios = [1, 16 / 9, 2 / 3, 1, 3 / 2, 1, 1, 2, 1];
  const rows = justifiedRows(ratios, 900, 240, 8);
  assert.deepEqual(
    rows.flatMap(({ from, to }) => ratios.slice(from, to)),
    ratios,
  );
  for (const { from, widths, height } of rows.slice(0, -1)) {
    const used =
      widths.reduce((sum, width) => sum + width, 0) + 8 * (widths.length - 1);
    assert.ok(Math.abs(used - 900) < 0.01 && height <= 240);
    widths.forEach((width, i) =>
      assert.ok(Math.abs(width / height - ratios[from + i]) < 0.01),
    );
  }
  assert.equal(justifiedRows([1], 900, 240, 8)[0].height, 240);
  assert.ok(
    justifiedRows([40], 300, 240, 8)[0].widths[0] <= 300,
    "an extreme panorama stays on the page",
  );
  assert.deepEqual(justifiedRows(ratios, 0, 240, 8), []);
});

test("only the rows near the viewport render", () => {
  const rows = justifiedRows(Array(400).fill(1), 800, 200, 0);
  const shown = visibleRows(rows, 10_000, 600);
  assert.ok(shown.length < 12 && shown.some(({ top, height }) => top <= 10_000 && top + height > 10_000));
});

test("up and down go to the tile most nearly above or below", () => {
  const row = (from: number, widths: number[]) =>
    ({ from, to: from + widths.length, top: 0, height: 100, widths });
  const rows = [row(0, [100, 100, 400]), row(3, [300, 300]), row(5, [100])];
  for (const [index, step, expected] of [
    [0, 1, 3],
    [2, 1, 4],
    [3, -1, 1],
    [1, -1, null],
    [5, 1, null],
  ] as const)
    assert.equal(acrossRows(rows, index, step), expected);
});

test("sounds sit in even cells", () => {
  const rows = gridRows(5, 1000, 300, 130, 8);
  assert.deepEqual(
    rows.map(({ from, to, top }) => [from, to, top]),
    [[0, 3, 0], [3, 5, 138]],
  );
  assert.equal(rows[0].widths[0] * 3 + 16, 1000);
});

test("the wall shows generated media, newest first, with a split song as one tile", () => {
  const library = [
    item("image:a", { createdAt: 1, ...media({ width: 1024, height: 512, prompt: "A red fox" }) }),
    item("video:b", { createdAt: 3 }),
    song("audio:c", { createdAt: 2 }),
    song("audio:d", { createdAt: 2 }),
    item("image:upload", { source: "uploaded" as LibraryItem["source"] }),
    item("image:old", { archived: true }),
    item("file:notes"),
  ];
  for (const [filter, expected] of [
    [undefined, ["video:b", "audio:c", "image:a"]],
    [{ kind: "audio" }, ["audio:c"]],
    [{ starred: new Set(["video:b"]) }, ["video:b"]],
    [{ query: " FOX red" }, ["image:a"]],
    [{ query: "blue" }, []],
  ] as [Parameters<typeof wallItems>[1], string[]][])
    assert.deepEqual(ids(wallItems(library, filter)), expected);
  assert.deepEqual([wallRatio(library[0]), wallRatio(library[1])], [2, 16 / 9]);
});

test("results follow their dragged or saved place, and nothing is pinned ahead", () => {
  const library = [
    item("image:new", media({ orderAt: 30 })),
    item("video:dragged", media({ orderAt: 40 })),
    item("audio:old", media({ orderAt: 10 })),
  ];
  assert.deepEqual(ids(wallItems(library)), [
    "video:dragged",
    "image:new",
    "audio:old",
  ]);
});

test("an edit stacks on its original, and the filters tell the two apart", () => {
  const edit = (id: string, createdAt: number, sourceId?: string) =>
    item(id, { createdAt, ...media({ edited: true, sourceId }) });
  const library = [
    edit("image:c", 3, "b"),
    edit("image:b", 2, "a"),
    edit("image:upload-edit", 1.5),
    item("image:a", { createdAt: 1, ...media({}) }),
    item("video:v"),
  ];
  const wall = wallItems(library);
  assert.deepEqual(
    wallStacks(wall, true).map(({ versions }) => ids(versions)),
    [["image:c", "image:b", "image:a"], ["image:upload-edit"], ["video:v"]],
  );
  assert.equal(wallStacks(wall, false).length, 5);
  assert.deepEqual(ids(wallItems(library, { origin: "created" })), ["image:a"]);
  assert.equal(wallItems(library, { origin: "edits" }).length, 3);
});

test("a song's tile acts on every stem that is still there", () => {
  const library = [song("audio:1"), song("audio:2"), song("audio:3", { archived: true }), item("audio:x")];
  assert.deepEqual(ids(tileMembers(library[0], library)), ["audio:1", "audio:2"]);
  assert.deepEqual(ids(tileMembers(library[3], library)), ["audio:x"]);
});

test("dragging a song down takes the stems it would leave in front", () => {
  const library = [
    song("audio:1", { createdAt: 5 }),
    song("audio:2", { createdAt: 4 }),
    item("audio:x", { createdAt: 3 }),
    item("audio:y", { createdAt: 2 }),
    song("audio:3", { createdAt: 1 }),
  ];
  const [tile] = wallStacks(wallItems(library), true);
  assert.deepEqual(tileMoves(tile, "audio:y", library), [
    ["audio:1", "audio:y"],
    ["audio:2", "audio:1"],
  ]);
  assert.deepEqual(tileMoves(tile, null, library), [["audio:1", null]]);
});

test("up in an empty prompt walks back through what was made, each prompt once", () => {
  const made = (id: string, prompt: string, createdAt: number, extra = {}) =>
    item(id, { createdAt, ...media({ prompt }), ...extra });
  const library = [
    made("image:1", "a fox", 1),
    made("image:3", " a fox ", 3),
    made("image:2", "a barn", 2),
    made("video:4", "a wave", 4),
    item("image:5", { createdAt: 5 }),
    made("image:6", "not made here", 6, { source: "uploaded" }),
  ];
  assert.deepEqual(
    pastPromptItems(library, "image").map((one) => wallPrompt(one).trim()),
    ["a fox", "a barn"],
  );
});

test("a recording picked in the prompt bar goes to a card that exists", () => {
  const audio = readSrc("features/audio/audio-page.tsx");
  const cards = [...audio.matchAll(/addRecording\("(\w+)", "([\w-]+)"/g)];
  assert.equal(cards.length, 5);
  for (const [, tool, card] of cards)
    assert.match(
      readSrc(`features/audio/pages/${tool}-page.tsx`),
      new RegExp(`id="${card}"`),
    );
});

test("the examples fill every row to its end", () => {
  const ratios = [1.33, 0.75, 1.75, 0.75, 1.75, 1, 1, 0.75, 0.75, 1.75, 1];
  for (const width of [360, 900, 1400, 2400]) {
    const rows = balancedRows(ratios, width, 240, 8);
    assert.deepEqual([rows[0].from, rows.at(-1)?.to], [0, ratios.length]);
    for (const { widths, height } of rows) {
      const across = widths.reduce((a, b) => a + b, 8 * (widths.length - 1));
      assert.ok(Math.abs(across - width) < 0.01);
      assert.ok(height > 120 && height < 480, `${height} at ${width}`);
    }
  }
});

test("a run opened large turns into its own picture, not one that was there, archived or of another kind", () => {
  const items = [
    item("image:old", { createdAt: 9 }),
    item("video:new", { createdAt: 8 }),
    item("image:gone", { createdAt: 7, archived: true }),
    item("image:first", { createdAt: 5 }),
    item("image:second", { createdAt: 6 }),
  ];
  assert.equal(finishedItem(items, new Set(["image:old"]), "image")?.id, "image:second");
  assert.equal(finishedItem(items.slice(0, 3), new Set(["image:old"]), "image"), undefined);
});
