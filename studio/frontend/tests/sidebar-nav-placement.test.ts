// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

const { placeNavRows } = await import("../src/components/nav-row-state.ts");

type Row = { id: string; place: "sidebar" | "more" | "hidden" };

const SHIPPED: Row[] = [
  { id: "hub", place: "sidebar" },
  { id: "projects", place: "sidebar" },
  { id: "library", place: "sidebar" },
  { id: "images", place: "sidebar" },
  { id: "video", place: "more" },
  { id: "audio", place: "more" },
  { id: "train", place: "sidebar" },
  { id: "recipes", place: "more" },
  { id: "export", place: "more" },
  { id: "api", place: "more" },
];

function onlyUnpinned(...ids: string[]): Row[] {
  return SHIPPED.map((row) => ({
    id: row.id,
    place: ids.includes(row.id) ? "more" : "sidebar",
  }));
}

test("with nothing surfaced, pinned rows stay inline and the rest go to More", () => {
  assert.deepEqual(placeNavRows(SHIPPED, null), {
    inline: ["hub", "projects", "library", "images", "train"],
    overflow: ["video", "audio", "recipes", "export", "api"],
  });
});

test("a surfaced row takes its own slot and leaves More", () => {
  assert.deepEqual(placeNavRows(SHIPPED, "audio"), {
    inline: ["hub", "projects", "library", "images", "audio", "train"],
    overflow: ["video", "recipes", "export", "api"],
  });
});

test("surfacing a pinned row changes nothing", () => {
  const pinned = SHIPPED.map(
    (row): Row => (row.id === "audio" ? { ...row, place: "sidebar" } : row),
  );
  assert.deepEqual(placeNavRows(pinned, "audio"), placeNavRows(pinned, null));
});

test("surfacing never hides the row it shared More with", () => {
  const rows = onlyUnpinned("video", "audio");
  assert.deepEqual(placeNavRows(rows, null).overflow, ["video", "audio"]);
  assert.deepEqual(placeNavRows(rows, "audio").overflow, ["video"]);
});

test("a lone unpinned row is still dropped with More, unless its page surfaces it", () => {
  const rows = onlyUnpinned("audio");
  const away = placeNavRows(rows, null);
  assert.deepEqual(away.overflow, []);
  assert.ok(!away.inline.includes("audio"));
  const here = placeNavRows(rows, "audio");
  assert.deepEqual(here.overflow, []);
  assert.deepEqual(
    here.inline,
    SHIPPED.map((row) => row.id),
  );
});

test("a lone unpinned row of another page stays dropped on Audio", () => {
  const rows = onlyUnpinned("video");
  for (const shown of [null, "audio"]) {
    const placed = placeNavRows(rows, shown);
    assert.deepEqual(placed.overflow, []);
    assert.ok(!placed.inline.includes("video"));
  }
});

test("a hidden row is in neither place, and does not keep a lone row in More", () => {
  const rows = onlyUnpinned("video", "audio").map(
    (row): Row => (row.id === "audio" ? { ...row, place: "hidden" } : row),
  );
  const placed = placeNavRows(rows, null);
  assert.ok(!placed.inline.includes("audio"));
  assert.deepEqual(placed.overflow, []);
  assert.ok(
    placeNavRows(rows, "audio").inline.includes("audio"),
    "its own page still shows its list",
  );
});
