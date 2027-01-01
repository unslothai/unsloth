// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { columnCount, columnSpots, nearView, spotBeside, spotInColumn, tabStop, wallHeight } =
  await import("../src/features/create/wall-layout.ts");
const { finishedItem, leaving, originOn, pastPromptItems, starredGroups, tileMembers, tileMoves, wallItems, wallPrompt, wallRatio, wallStacks } =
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

test("pictures keep their shapes in four equal columns, each under the shortest", () => {
  const ratios = [1, 2, 0.5, 1, 1, 1];
  const spots = columnSpots(ratios, 824, 4, 8);
  assert.deepEqual(spots.map(({ left, top }) => [left, top]), [[0, 0], [208, 0], [416, 0], [624, 0], [208, 108], [0, 208]]);
  spots.forEach(({ width, height }, i) => assert.deepEqual([width, height], [200, 200 / ratios[i]]));
  assert.equal(wallHeight(spots), 408);
  assert.equal(wallHeight([]), 0);
  assert.deepEqual(columnSpots(ratios, 0, 4, 8), []);
  assert.deepEqual([140, 250, 260, 270, 440].map((size) => columnCount(size, 260, 1112)), [7, 4, 4, 4, 2]);
  assert.equal(columnCount(260, 260, 592), 4, "the narrowest wall beside the tool menu");
  assert.equal(columnCount(260, 260, 374), 2, "a phone shows half as many");
});

test("only the tiles near the viewport render", () => {
  const spots = columnSpots(Array(400).fill(1), 800, 4, 0);
  const shown = spots.filter((spot) => nearView(spot, 10_000, 600));
  assert.ok(shown.length < 48 && shown.some(({ top, height }) => top <= 10_000 && top + height > 10_000));
});

test("arrow keys go along the column and to the tile most level beside it", () => {
  const spots = columnSpots([1, 2, 0.5, 1, 1, 1], 824, 4, 8);
  assert.deepEqual([spotInColumn(spots, 0, 1), spotInColumn(spots, 4, -1), spotInColumn(spots, 2, 1)], [5, 1, null]);
  assert.deepEqual([spotBeside(spots, 0, 1), spotBeside(spots, 5, 1), spotBeside(spots, 4, 1), spotBeside(spots, 3, 1)], [1, 4, 2, null]);
});

test("Tab stops at one tile: the last used while it is drawn, else the first in view", () => {
  const spots = columnSpots(Array(400).fill(1), 800, 4, 0);
  assert.equal(tabStop(spots, 10_000, 600, 203), 203);
  assert.equal(tabStop(spots, 10_000, 600, 0), 200, "scrolled far away");
  assert.equal(tabStop(spots, 10_000, 600, -1), 200, "nothing used yet");
  assert.equal(tabStop([], 0, 600, -1), -1);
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

test("history keeps distinct endings but only the latest copy of a whole prompt", () => {
  const prompt = "x".repeat(500);
  const cut = (id: string, createdAt: number, promptKey?: string) =>
    item(`image:${id}`, { createdAt, ...media({ prompt, promptCut: true, promptKey }) });
  const library = [
    item("image:exact", media({ prompt })),
    cut("red", 1, "red"),
    cut("blue", 2, "blue"),
    cut("new-blue", 3, "blue"),
    cut("yellow", 4, "yellow"),
    cut("unknown", 5),
    item("image:lines", { createdAt: 6, ...media({ prompt: "a fox", promptCut: true }) }),
    item("image:line", { createdAt: 0, ...media({ prompt: "a fox" }) }),
  ];
  assert.deepEqual(ids(pastPromptItems(library, "image")), [
    "image:lines", "image:unknown", "image:yellow", "image:new-blue", "image:red", "image:exact",
  ]);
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

test("a split song counts as starred when one of its stems is", () => {
  const stems = [song("audio:drums"), song("audio:voice"), item("audio:other")];
  const starred = (...stars: string[]) => [...starredGroups(stems, new Set(stars))];
  assert.deepEqual(starred("audio:voice"), ["song"]);
  assert.deepEqual(starred("audio:other"), []);
});

test("deleting an open take keeps the other; a split song goes whole", () => {
  const all = [
    song("audio:a"),
    song("audio:b"),
    song("audio:old", { archived: true }),
    ...["audio:drums", "audio:voice"].map((id) =>
      item(id, { audio: { groupId: "split", workflow: "separate" } as LibraryItem["audio"] }),
    ),
  ];
  const left = (index: number) => {
    const { gone, next } = leaving(all[index], all);
    return [ids(gone), next];
  };
  assert.deepEqual(left(0), [["audio:a"], "audio:b"]);
  assert.deepEqual(left(1), [["audio:b"], "audio:a"]);
  assert.deepEqual(left(3), [["audio:drums", "audio:voice"], null]);
  assert.deepEqual(leaving(item("image:cat"), all).next, null);
});

test("Audio can show one tool's clips, and another page drops that choice", () => {
  const clip = (id: string, workflow: string) =>
    item(id, { audio: { workflow } as LibraryItem["audio"] });
  const items = [clip("audio:said", "speak"), clip("audio:tune", "music"), item("image:cat")];
  const shown = ids(wallItems(items, { kind: "audio", origin: originOn("audio", "music") }));
  assert.deepEqual(shown, ["audio:tune"]);
  assert.deepEqual(
    [originOn("image", "music"), originOn("video", "music"), originOn("audio", "edits")],
    ["all", "all", "all"],
  );
  assert.equal(originOn("image", "edits"), "edits");
});
