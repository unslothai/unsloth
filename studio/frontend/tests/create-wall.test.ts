// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import {
  wallItems,
  wallPrompt,
  wallRatio,
} from "../src/features/create/wall-items.ts";
import {
  justifiedRows,
  visibleRows,
} from "../src/features/create/wall-layout.ts";
import type { LibraryItem } from "../src/features/library/api.ts";

const item = (id: string, extra: Partial<LibraryItem> = {}) =>
  ({
    id,
    name: `${id}.png`,
    source: "generated",
    archived: false,
    createdAt: 0,
    ...extra,
  }) as LibraryItem;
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
  const rows = justifiedRows(
    Array.from({ length: 400 }, () => 1),
    800,
    200,
    0,
  );
  const shown = visibleRows(rows, 10_000, 600);
  assert.ok(
    shown.length < 12 &&
      shown.some((row) => row.top <= 10_000 && row.top + row.height > 10_000),
  );
});

test("the wall shows generated media, newest first, with a split song as one tile", () => {
  const library = [
    item("image:a", {
      createdAt: 1,
      media: {
        width: 1024,
        height: 512,
        prompt: "A red fox",
        durationS: null,
        draft: false,
      },
    }),
    item("video:b", { createdAt: 3 }),
    item("audio:c", {
      createdAt: 2,
      audio: { groupId: "song" } as LibraryItem["audio"],
    }),
    item("audio:d", {
      createdAt: 2,
      audio: { groupId: "song" } as LibraryItem["audio"],
    }),
    item("image:upload", { source: "uploaded" as LibraryItem["source"] }),
    item("image:old", { archived: true }),
    item("file:notes"),
  ];
  const none = new Set<string>();
  assert.deepEqual(ids(wallItems(library, "all", "", none)), [
    "video:b",
    "audio:c",
    "image:a",
  ]);
  assert.deepEqual(ids(wallItems(library, "audio", "", none)), ["audio:c"]);
  assert.deepEqual(
    ids(wallItems(library, "favorites", "", new Set(["video:b"]))),
    ["video:b"],
  );
  assert.deepEqual(ids(wallItems(library, "all", " FOX red", none)), [
    "image:a",
  ]);
  assert.equal(wallRatio(library[0]), 2);
  assert.equal(wallRatio(library[1]), 16 / 9);
  assert.equal(wallPrompt(library[1]), "video:b");
});
