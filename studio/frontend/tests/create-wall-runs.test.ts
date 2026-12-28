// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { handler } from "./helpers/page-code.ts";

const { wallItems, wallStacks } = await import(
  "../src/features/create/wall-items.ts"
);

const picture = (id: string, createdAt: number) =>
  ({
    id: `image:${id}`,
    name: id,
    source: "generated",
    createdAt,
    media: { prompt: id, width: 1, height: 1 },
  }) as LibraryItem;

const BOX = {
  offsetWidth: 800,
  clientWidth: 800,
  clientHeight: 600,
  scrollTop: 0,
  style: { setProperty: () => undefined },
  closest: () => null,
};

/** The Images wall with a library of its own; `run` is how many tiles are being made. */
async function wall() {
  const world = {
    made: [picture("a", 1), picture("b", 2)],
    items: [] as LibraryItem[],
    run: 0,
    scrolled: 0,
  };
  const library = {
    get items() {
      return world.items;
    },
    status: "ready",
    refresh: async () => {
      world.items = [...world.made];
    },
  };
  const useLibraryStore = Object.assign(
    (select: (state: typeof library) => unknown) => select(library),
    { getState: () => library },
  );
  const ignore = () => undefined;
  Object.assign(globalThis, {
    window: globalThis,
    addEventListener: ignore,
    removeEventListener: ignore,
    getComputedStyle: () => ({ paddingLeft: "0", paddingRight: "0" }),
    ResizeObserver: class {
      observe = ignore;
      disconnect = ignore;
    },
  });
  const { view, load, stubs } = createShell({
    "@/features/library/store": { useLibraryStore },
    "@/features/library/hooks": {
      useLibraryThumbnail: () => ({}),
      useLibraryPreviewUrl: () => ({}),
    },
    "@/hooks/use-gallery-keys": { useGalleryKeys: () => undefined },
    "@/lib/gallery-flags": { subscribeGalleryChanged: () => () => undefined },
    "./example-marks": {
      useLoadedExampleMarks: () => ({ marks: {}, loaded: true }),
    },
    "./example-viewer": { exampleOf: () => undefined },
    "./use-wall-stacks": {
      useWallStacks: () =>
        wallStacks(wallItems(world.items, { kind: "image" }), true),
    },
    "./wall-actions": { finishDeletes: () => undefined },
    "./picture-thumbs": { thumbClass: () => "", useNearThumbnail: () => ({}) },
    "./run-viewer": { previewBlur: () => ({}) },
  });
  stubs["./single-stage"] = load("single-stage.tsx");
  const { MediaWall } = load<{ MediaWall: (props: Props) => unknown }>(
    "media-wall.tsx",
  );
  let pending: { id: string; ratio: number; label: string; progress: null }[] =
    [];
  const page = open(MediaWall, () => ({
    active: true,
    kind: "image",
    pending,
    empty: null,
  }));
  const settle = async (run = world.run) => {
    if (run !== world.run)
      pending = Array.from({ length: run }, (_, at) => ({
        id: `pending-${at}`,
        ratio: 1,
        label: "",
        progress: null,
      }));
    world.run = run;
    await page.settle();
    for (const box of page.find("div", { "data-testid": "media-wall" }))
      box.props.ref.current ??= {
        ...BOX,
        scrollTo: () => {
          world.scrolled += 1;
        },
      };
  };
  await settle();
  await settle();
  /** The one picture shown, in "Focus on one image". */
  const shown = () =>
    page.find("div").find(({ props }) => props["data-wall-id"])?.props[
      "data-wall-id"
    ];
  return { world, view, settle, shown };
}

test("a queued job that starts leaves the search, Favorites and the place on the wall alone", async () => {
  const { world, view, settle } = await wall();
  view.getState().setFavorites(true);
  view.getState().setQuery("boat");
  await settle(1);
  await settle(0);
  await settle(4);
  assert.deepEqual(
    [view.getState().favorites, view.getState().query, world.scrolled],
    [true, "boat", 0],
  );
});

test("a press of Generate shows everything from the top, once", async () => {
  const { world, view, settle } = await wall();
  view.getState().setQuery("boat");
  view.getState().startRun("image");
  await settle(1);
  assert.deepEqual([view.getState().query, world.scrolled], ["", 1]);
  view.getState().setQuery("cat");
  await settle(3);
  assert.deepEqual([view.getState().query, world.scrolled], ["cat", 1]);
});

test("one picture: a finished one stays when the next job starts, and a press of Generate leads to the new one", async () => {
  const { world, view, settle, shown } = await wall();
  view.getState().setSingle("image", true);
  await settle();
  assert.equal(shown(), "image:b");
  view.getState().startRun("image");
  await settle(1);
  assert.equal(shown(), "pending-0");
  world.made.push(picture("c", 3));
  await settle(0);
  assert.equal(shown(), "image:c");
  await settle(1);
  assert.equal(shown(), "image:c");
  world.made.push(picture("d", 4));
  await settle(0);
  assert.equal(shown(), "image:c");
  view.getState().startRun("image");
  await settle(1);
  assert.equal(shown(), "pending-0");
});

test("one picture: a job from elsewhere does not take its place, and one watched in the strip ends on its picture", async () => {
  const { world, view, settle, shown } = await wall();
  view.getState().setSingle("image", true);
  await settle();
  await settle(1);
  assert.equal(shown(), "image:b");
  view.getState().setSubject("image", "pending-0");
  world.made.push(picture("c", 3));
  await settle(0);
  await settle(1);
  assert.equal(shown(), "image:c");
});

test("the pages say so when Generate is pressed, and not when a job is added to the queue", () => {
  const press = (busy: string | null, action: string) => {
    let runs = 0;
    const scope = {
      ideas: { writing: false },
      noModel: false,
      busy,
      canQueue: true,
      compareRun: null,
      generateButton: { disabled: false, action },
      starting: { current: false },
      startedAt: { current: 0 },
      useCreateView: { getState: () => ({ dictating: false }) },
      startRun: () => {
        runs += 1;
      },
    };
    handler<() => void>(
      "features/images/images-page.tsx",
      "generateNow",
      scope,
    )();
    return runs;
  };
  assert.equal(press(null, "generate"), 1);
  assert.equal(press(null, "queue"), 0);
  assert.equal(press("generating", "generate"), 0);
});

test("sorted by name, the wall goes to the picture just made, and not to a queued one", async () => {
  const { world, view, settle } = await wall();
  view.getState().setSingle("image", true);
  await settle();
  view.getState().setSingle("image", false);
  view.getState().setSort("image", { by: "name", ascending: true });
  await settle();
  view.getState().startRun("image");
  await settle(1);
  assert.equal(world.scrolled, 1);
  world.made.push(picture("c", 3));
  await settle(0);
  assert.equal(world.scrolled, 2);
  await settle(1);
  world.made.push(picture("d", 4));
  await settle(0);
  assert.equal(world.scrolled, 2);
});
