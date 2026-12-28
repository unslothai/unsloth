// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { wallRatio } = await import("../src/features/create/wall-items.ts");

const layout = readSrc("features/create/create-layout.tsx");
const store = readSrc("features/create/create-store.ts");

test("all favorites together are only a wall: no tools, composer or settings", () => {
  assert.match(store, /s\.favorites && s\.favoriteKind === null/);
  assert.match(readSrc("features/create/create-tools.tsx"), /const none = useOnlyFavorites\(\);[\s\S]*?if \(none\) return null;/);
  assert.match(layout, /none && "hidden"/);
  assert.match(layout, /\{mixed \? null : settings \?/);
  assert.match(layout, /panelOpen\) && !\(empty \|\| mixed\)/);
});

test("one kind of favorites opens on its own page and stays favorites there", () => {
  assert.match(layout, /carryFavorites\(\);\s*void navigate\(\{ to: to\.to \}\)\.then\(\(\) => setFavoriteKind\(value\)\)/);
  assert.match(store, /if \(!carried\) useCreateView\.getState\(\)\.setFavorites\(false\);\s*carried = false;/);
  assert.match(readSrc("features/audio/audio-page.tsx"), /favorite=\{favoritesOpen\}/);
});

test("a clip on the wall is a card with its soundwave", () => {
  const wall = readSrc("features/create/media-wall.tsx");
  assert.match(wall, /function SoundTile[\s\S]*?<Wave/);
  assert.equal(wallRatio({ id: "audio:one" } as Parameters<typeof wallRatio>[0]), 4 / 3);
});

test("the strip's pictures have a star and a menu, and the way back to all of them", () => {
  const tile = readSrc("features/create/strip-tile.tsx");
  assert.match(tile, /!favorite && ON_HOVER/);
  assert.match(tile, /<WallTileMenu/);
  assert.match(tile, /<GalleryItemMenu/);
  for (const file of ["single-stage.tsx", "picture-thumbs.tsx"]) {
    const strip = readSrc(`features/create/${file}`);
    assert.match(strip, /<ItemStripTile/, file);
    assert.match(strip, /<ExampleStripTile/, file);
  }
  assert.match(readSrc("features/create/single-stage.tsx"), /`Show all \$\{noun\}`/);
});

test("the mini player can be turned off, and is on again after a reset", () => {
  const key = /MINI_PLAYER_KEY = "([^"]+)"/.exec(readSrc("features/settings/stores/mini-player-store.ts"))?.[1];
  assert.equal(key, "unsloth_mini_player");
  assert.match(readSrc("features/library/now-playing-mount.tsx"), /track && shown \?/);
  const general = readSrc("features/settings/tabs/general-tab.tsx");
  assert.match(general, /^ {2}MINI_PLAYER_KEY,$/m);
  assert.match(general, /<Switch checked=\{miniPlayer\} onCheckedChange=\{setMiniPlayer\}/);
  assert.match(readSrc("features/settings/settings-search.ts"), /notifications\.showMiniPlayer"/);
});

test("what a list shows is one row that opens, under Sort by", () => {
  const menu = readSrc("components/gallery-strip-parts.tsx");
  const at = (words: string) => menu.indexOf(words);
  assert.ok(at("{sort}") > 0 && at("{sort}") < at("icon={ViewIcon}"));
  assert.match(menu, /<DropdownMenuSubTrigger>\s*<MenuIcon icon=\{ViewIcon\} \/>\s*Show/);
  assert.equal(menu.match(/filters\.map\(/g)?.length, 1);
  assert.match(layout, /value: "created", label: "Original images"/);
});

test("with all favorites open the sidebar points at the Library, and a page's row leads back to it", () => {
  const sidebar = readSrc("components/app-sidebar.tsx");
  assert.match(sidebar, /active: pathname === "\/library" \|\| allFavorites/);
  for (const page of ["images", "video", "audio"]) {
    assert.ok(sidebar.includes(`active: onPage("${page}") && !allFavorites,`), page);
    assert.match(sidebar, new RegExp(`setFavorites\\(false\\);\\s*navigateFromRow\\(\\{ to: "/${page}" \\}\\)`));
  }
});

test("both players stand on the page as the composer does", () => {
  assert.match(readSrc("features/audio/records/now-playing.css"), /box-shadow: var\(--composer-shadow\);/);
  assert.match(readSrc("features/audio/simple/player.tsx"), /bg-card p-2\.5 shadow-\[var\(--composer-shadow\)\]"/);
});

test("the tools stand between the top row and the composer, and typing does not move them", () => {
  const css = readSrc("features/create/create.css");
  const rule = /\.create-rail-clear \{([^}]*)\}/.exec(css)?.[1] ?? "";
  assert.match(rule, /--dock: calc\(\d+px \* var\(--ui-space-scale, 1\)\);\s*bottom: var\(--dock\);/);
  assert.doesNotMatch(rule, /create-dock-height/);
  assert.doesNotMatch(readSrc("features/create/create-tools.tsx"), /RAIL_TALL/);
});
