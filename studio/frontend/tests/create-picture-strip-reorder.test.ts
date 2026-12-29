// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { tileMoves, wallItems, wallStacks } = await import(
  "../src/features/create/wall-items.ts"
);

const picture = (id: string, createdAt: number, sourceId?: string) =>
  ({
    id,
    name: `${id}.png`,
    source: "generated",
    archived: false,
    createdAt,
    media: { prompt: "", ...(sourceId ? { sourceId } : {}) },
  }) as LibraryItem;

test("a picture moved down the strip takes its edits along, like on the wall", () => {
  const library = [
    picture("image:a", 3000),
    picture("image:b", 2000),
    picture("image:b-edit", 1500, "b"),
    picture("image:c", 1000),
  ];
  // The strip lists the same stacks as the wall in its own order.
  const stacks = wallStacks(wallItems(library, { kind: "image" }), true);
  const b = stacks.find(({ item }) => item.id === "image:b");
  assert.ok(b && b.versions.length === 2);
  assert.deepEqual(tileMoves(b, "image:c", library), [
    ["image:b", "image:c"],
    ["image:b-edit", "image:b"],
  ]);
  assert.deepEqual(tileMoves(b, null, library), [["image:b", null]]);
});

test("the picture strip can be reordered by drag and by Alt+Up or Alt+Down", () => {
  const strip = readSrc("features/create/picture-thumbs.tsx");
  assert.match(strip, /useStripReorder\(/);
  assert.match(strip, /\{ axis: "y", dragData: fileIdOf \}/);
  assert.match(strip, /moveOnWall\(tileMoves\(stack, afterId, items\)\)/);
  assert.match(strip, /if \(moving\.current\) return;[\s\S]*?onReorder\?\.\(\);/);
  assert.match(strip, /moving\.current = true;\s*void moveOnWall\([^\n]+\s*\.then\(refresh\)\s*\.finally\(\(\) => \{\s*moving\.current = false;/);
  assert.match(strip, /aria-label="Pictures"\s*\{\.\.\.reorder\.stripProps\}/);
  // Both a plain tile and the open stack of versions carry the reorder props.
  assert.match(strip, /<fieldset\s+key=\{item\.id\}\s+\{\.\.\.tile\}/);
  assert.match(strip, /<ItemStripTile[^>]*tile=\{tile\}/);
  const tile = readSrc("features/create/strip-tile.tsx");
  assert.match(tile, /<div\s+\{\.\.\.tile\}/);
});

test("a strip tile dropped on an image picker hands over the gallery file id", () => {
  const hook = readSrc("hooks/use-strip-reorder.ts");
  assert.match(readSrc("features/create/picture-thumbs.tsx"), /"data-drag-id": version.id/);
  assert.match(hook, /dataset.dragId \?\? id/);
  assert.match(hook, /dragType = GALLERY_ITEM_DRAG_TYPE/);
  assert.match(hook, /setData\(dragType, dragData\(source\)\)/);
  assert.equal(hook.match(/!event\.dataTransfer\.types\.includes\(dragType\)/g)?.length, 2);
  assert.match(hook, /dragData = \(id\) => id/);
});

test("a move in the strip keeps the picture on the stage, not the new first one", () => {
  const strip = readSrc("features/create/picture-thumbs.tsx");
  assert.match(strip, /onReorder\?\.\(\);\s*const \{ items \}/);
  const page = readSrc("features/images/images-page.tsx");
  assert.ok(!page.includes("setOlderVersion(selected)"));
  assert.match(
    page,
    /onReorder=\{\(\) => \{[\s\S]{0,200}if \(selected && selected\.id !== selectedId\) \{\s*galleryCache\.selectedId = selected\.id;\s*setSelectedId\(selected\.id\);/,
  );
});

test("the strip beside one large picture or clip can be dragged and reordered too", () => {
  const stage = readSrc("features/create/single-stage.tsx");
  assert.match(stage, /const axis = flat \? "x" : "y";/);
  assert.match(stage, /noun === "images" \? GALLERY_ITEM_DRAG_TYPE : GALLERY_CLIP_DRAG_TYPE/);
  assert.match(stage, /\{\.\.\.\(onMove && reorder\.stripProps\)\}/);
  assert.match(stage, /<fieldset\s+key=\{stack\.item\.id\}\s+\{\.\.\.tile\}/);
  assert.match(stage, /"data-drag-id": version\.id/);
  const wall = readSrc("features/create/media-wall.tsx");
  // New functions on each draw would redraw every thumbnail while a prompt is typed or a picture is made.
  assert.match(wall, /const move = useCallback\(/);
  assert.match(stage, /tile: kept\(tiles, id, \(\) => reorder\.tileProps\(id\)\)/);
  assert.match(wall, /onMove=\{sortable \? move : null\}/);
  assert.match(wall, /if \(!stack \|\| moving\.current\) return;/);
});
