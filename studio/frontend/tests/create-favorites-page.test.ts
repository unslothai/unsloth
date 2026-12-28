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

test("a selection made in Favorites ends with it, and one made before it does not come along", () => {
  const { view } = createShell();
  const pick = () => view.getState().setPicked({ on: true, ids: new Set(["image:a"]), anchor: "image:a" });
  for (const open of [true, false]) {
    pick();
    view.getState().setFavorites(open);
    assert.deepEqual([view.getState().picked.on, view.getState().picked.ids.size], [false, 0]);
  }
});
