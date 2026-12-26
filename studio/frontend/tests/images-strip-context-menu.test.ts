// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("a right-click on a wall tile opens its menu once the button is up, and only from the tile itself", () => {
  const tile = readSrc("features/create/media-wall.tsx");
  const start = tile.indexOf("function openOnRightClick(");
  const handler = tile.slice(start, tile.indexOf("\n}\n", start));
  assert.equal(tile.match(/openOnRightClick\(event, setMenuOpen\)/g)?.length, 2);
  assert.match(handler, /!event\.currentTarget\.contains\(event\.target as Node\)/);
  assert.match(handler, /event\.buttons === 0[\s\S]*"pointerup"/);
  assert.match(tile, /open=\{menuOpen\}\s*onOpenChange=\{setMenuOpen\}/);
});

test("the gallery item menu can be opened from outside and still closes off-tab", () => {
  const menu = readSrc("components/gallery-item-menu.tsx");
  assert.match(menu, /const open = openProp \?\? ownOpen;/);
  assert.match(menu, /onOpenChange\?\.\(next\)/);
  assert.match(menu, /open=\{active && open\}/);
});
