// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a right-click on an Images strip tile opens the tile's actions menu", () => {
  const page = readSrc("features/images/images-page.tsx");
  const tile = page.slice(page.indexOf("const GalleryStripTile = memo("));
  const handler = /onContextMenu=\{\(event\) => \{([^}]*)\}\}/.exec(tile)?.[1] ?? "";
  // Portalled dialog events bubble to the tile; check DOM containment
  assert.match(
    handler,
    /^\s*if \(!isTauri \|\| !event\.currentTarget\.contains\(event\.target as Node\)\) return;\s*event\.preventDefault\(\)/,
  );
  assert.match(handler, /actions\.get\(\)\.setMenuId\(id\)/);
  assert.match(tile, /open=\{menuOpen\}/);
  assert.match(tile, /onOpenChange=\{\(open\) => actions\.get\(\)\.setMenuId\(open \? id : null\)\}/);
  assert.ok(page.includes("menuOpen={tileMenuId === image.id}"));
  assert.ok(page.includes("setMenuId: setTileMenuId,"));
  assert.match(page, /if \(tileMenuId && \(!active \|\| !images\.some\(/);
});

test("the gallery item menu can be opened from outside and still closes off-tab", () => {
  const menu = readSrc("components/gallery-item-menu.tsx");
  assert.match(menu, /const open = openProp \?\? ownOpen;/);
  assert.match(menu, /onOpenChange\?\.\(next\)/);
  assert.match(menu, /open=\{active && open\}/);
});
