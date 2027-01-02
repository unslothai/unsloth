// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { type Element, type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";
import { readSrc } from "./helpers/kit.ts";

const picture = (id: string, createdAt: number) =>
  ({
    id: `image:${id}`,
    name: `${id}.png`,
    source: "generated",
    archived: false,
    createdAt,
    media: { prompt: id },
  }) as LibraryItem;

/** The real strip over a library that knows only what its last read brought. */
function strip(saved: LibraryItem[]) {
  const world = {
    saved,
    reads: 0,
    page: {
      made: [] as { id: string }[],
      current: null as string | null,
      active: true,
    },
  };
  const library = {
    items: [...saved],
    status: "ready",
    refresh: async () => {
      world.reads += 1;
      library.items = [...world.saved];
    },
  };
  const useLibraryStore = Object.assign(
    (select: (state: typeof library) => unknown) => select(library),
    { getState: () => library },
  );
  const { load, stubs } = createShell({
    "@/features/library/store": { useLibraryStore },
    "@/features/library/hooks": { useLibraryThumbnail: () => ({}) },
    "@/components/gallery-strip-reorder": { StripDropLine: "StripDropLine" },
    "@/hooks/use-strip-reorder": {
      useStripReorder: () => ({ stripProps: {}, tileProps: () => ({}) }),
    },
    "./example-marks": {
      keptExamples: () => [],
      useLoadedExampleMarks: () => ({ marks: {}, loaded: true }),
    },
    "./strip-tile": {
      ItemStripTile: "ItemStripTile",
      ExampleStripTile: "ExampleStripTile",
    },
    "./wall-actions": {
      fileIdOf: (id: string) => id,
      moveOnWall: async () => undefined,
    },
  });
  stubs["./use-wall-stacks"] = load<object>("use-wall-stacks.ts");
  const { PictureStrip } = load<{ PictureStrip: (props: Props) => unknown }>(
    "picture-thumbs.tsx",
  );
  const nothing = () => undefined;
  const view = open(PictureStrip, () => ({
    ...world.page,
    examples: [],
    onFile: nothing,
    onPick: nothing,
    onExample: nothing,
  }));
  const shown = () =>
    view
      .find("ItemStripTile")
      .map(({ props }: Element) =>
        (props.item as LibraryItem).id.replace("image:", ""),
      );
  return { world, library, view, shown };
}

const first = picture("first", 2000);
const second = picture("second", 3000);
const old = picture("old", 1000);

test("the last picture of a batch is in the strip while the stage shows the first one", async () => {
  const { world, view, shown } = strip([old, first]);
  // The library was read when the first one was ready. The answer of the run brings both.
  world.saved = [old, first, second];
  world.page = {
    ...world.page,
    made: [{ id: "second" }, { id: "first" }, { id: "old" }],
    current: "image:first",
  };
  await view.settle();
  assert.deepEqual(shown(), ["second", "first", "old"]);
  assert.equal(world.reads, 1);
});

test("the rest of a batch is in the strip after the first picture was deleted, with an upload on the stage", async () => {
  const { world, library, view, shown } = strip([old, first]);
  library.items = [old, { ...first, archived: true }];
  world.saved = [old, { ...first, archived: true }, second];
  world.page = {
    ...world.page,
    made: [{ id: "second" }, { id: "old" }],
    current: null,
  };
  await view.settle();
  assert.deepEqual(shown(), ["second", "old"]);
});

test("the strip reads the library once for a picture that it does not get, and not at all out of sight", async () => {
  const { world, view } = strip([old]);
  world.page = { ...world.page, made: [{ id: "elsewhere" }, { id: "old" }] };
  await view.settle();
  await view.settle();
  assert.equal(world.reads, 1);
  world.page = {
    ...world.page,
    active: false,
    made: [{ id: "another" }, { id: "old" }],
  };
  await view.settle();
  assert.equal(world.reads, 1);
});

test("the Images page gives the strip the pictures that it has loaded", () => {
  assert.match(
    readSrc("features/images/images-page.tsx"),
    /<PictureStrip[\s\S]*?made=\{images\}/,
  );
});
