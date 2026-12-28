// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test from "node:test";

import { open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";
import { passed } from "./helpers/page-code.ts";

register("./bundler-resolver.mjs", import.meta.url);
const { wallRatio } = await import("../src/features/create/wall-items.ts");

const layout = readSrc("features/create/create-layout.tsx");

type Component = (props: Record<string, unknown>) => unknown;

test("all favorites together are only a wall: no tools, composer or settings", async () => {
  const { view, load } = createShell();
  const { CreateDock, CreatePanel, WallControls } = load<Record<string, Component>>("create-layout.tsx");
  const { ToolRail } = load<Record<string, Component>>("create-tools.tsx");
  const page = open(() => [
    { type: ToolRail, props: { label: "Tools", tools: [], value: "create" } },
    { type: WallControls, props: { kind: "images" } },
    { type: CreateDock, props: {} },
  ]);
  const panel = open(CreatePanel, () => ({ kind: "images", title: "Image settings" }));
  const shown = async () => {
    await page.settle();
    await panel.settle();
    return {
      tools: page.find("div", { role: "toolbar" }).length > 0,
      composer: page.find("div").some(({ props }) => /create-dock(?!.*(^| )hidden)/.test(props.className)),
      button: page.find("button", { "aria-label": "Show settings" }).length > 0,
      panel: panel.find("aside", { hidden: false }).length > 0,
    };
  };
  const none = { tools: false, composer: false, button: false, panel: false };
  view.getState().setFavorites(true);
  assert.deepEqual(await shown(), none);
  view.getState().setPanelOpen(true);
  assert.deepEqual(await shown(), none);
  const all = { tools: true, composer: true, button: false, panel: true };
  view.getState().setFavoriteKind("image");
  assert.deepEqual(await shown(), all);
  view.getState().setFavorites(false);
  assert.deepEqual(await shown(), all);
  view.getState().setPanelOpen(false);
  assert.deepEqual(await shown(), { ...all, button: true, panel: false });
});

test("Favorites opens from Train too, whatever tool was open before; Images leads back to that tool", () => {
  const { view } = createShell();
  const opened: string[] = [];
  const home = (stageShown: boolean, pageMode: string) =>
    passed<(() => void) | undefined>("features/images/images-page.tsx", "CreateHeader", "onHome", {
      pageMode,
      stageShown,
      useCreateView: view,
      showWall: () => opened.push("wall"),
      setPageMode: (mode: string) => opened.push(mode),
    });
  view.getState().setFavorites(true);
  home(true, "train")?.();
  view.getState().setFavorites(false);
  home(true, "train")?.();
  home(true, "create")?.();
  assert.deepEqual(opened, ["wall", "create", "wall"]);
  assert.equal(home(false, "create"), undefined);
});

test("one kind of favorites opens on its own page and stays favorites there, until that page is left", async () => {
  let page = "/images";
  const { store, view, load } = createShell({
    "@tanstack/react-router": {
      useNavigate: () => async ({ to }: { to: string }) => {
        page = to;
      },
    },
  });
  const { WallControls } = load<Record<string, Component>>("create-layout.tsx");
  const app = open(() => {
    for (const path of ["/images", "/video"]) store.useLeaveFavorites(page === path);
    return { type: WallControls, props: { kind: "images" } };
  });
  view.getState().setFavorites(true);
  await app.settle();
  app.find("StripMenu")[0].props.onFilter("video");
  await app.settle();
  const { favorites, favoriteKind } = view.getState();
  assert.deepEqual([page, favorites, favoriteKind], ["/video", true, "video"]);
  page = "/chat";
  await app.settle();
  assert.equal(view.getState().favorites, false);
  assert.match(readSrc("features/audio/audio-page.tsx"), /favorite=\{favoritesOpen\}/);
});

test("showing everything leaves Favorites and its kind", () => {
  const { view } = createShell();
  view.getState().setFavorites(true);
  view.getState().setFavoriteKind("image");
  view.getState().showNew();
  // Or an empty "Edited images" says there are no favorite pictures.
  assert.deepEqual([view.getState().favorites, view.getState().favoriteKind], [false, null]);
});

test("a selection made in Favorites ends with it, and one made before it does not come along", () => {
  const { view } = createShell();
  const pick = () => view.getState().setPicked({ on: true, ids: new Set(["image:a"]), anchor: "image:a" });
  for (const open of [true, false]) {
    pick();
    view.getState().setFavorites(open);
    assert.deepEqual([view.getState().picked.on, view.getState().picked.ids.size], [false, 0]);
  }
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
});
