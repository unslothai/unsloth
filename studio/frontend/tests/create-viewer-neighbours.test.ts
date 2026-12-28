// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";

const picture = (id: string) =>
  ({ id: `image:${id}`, archived: false }) as LibraryItem;

/** The viewer over Favorites, which hold a to d. */
async function viewer() {
  const world = {
    items: ["a", "b", "c", "d", "e"].map(picture),
    starred: ["a", "b", "c", "d"],
  };
  const library = () => ({
    items: world.items,
    refresh: async () => undefined,
  });
  const { view, load } = createShell({
    "@/features/library/store": {
      useLibraryStore: Object.assign(
        (select: (state: object) => unknown) => select(library()),
        { getState: library },
      ),
    },
    "@/features/images/workflows": { WORKFLOW_TABS: [] },
    "./example-viewer": { isExampleKey: () => false },
    "./use-wall-stacks": {
      useWallStacks: () =>
        world.items
          .filter(
            ({ id, archived }) =>
              !archived && world.starred.includes(id.slice("image:".length)),
          )
          .map((item) => ({ item, versions: [item] })),
    },
  });
  const { WallViewer } = load<{ WallViewer: (props: Props) => unknown }>(
    "wall-viewer.tsx",
  );
  const page = open(WallViewer, () => ({ active: true, kind: "image" }));
  const show = async (id: string | null) => {
    view.getState().setViewing(id && `image:${id}`);
    await page.settle();
  };
  const strip = () =>
    (page.find("LibraryItemViewer")[0].props.pictures as LibraryItem[])
      .map(({ id }) => id.slice("image:".length))
      .join("");
  return { world, page, show, strip };
}

test("a picture that is no longer a favorite keeps its place among the others while it is open", async () => {
  const { world, page, show, strip } = await viewer();
  await show("b");
  world.starred = ["a", "c", "d"];
  await page.settle();
  assert.equal(strip(), "abcd");
  await show("c");
  assert.equal(strip(), "acd");
});

test("a picture just made from the open one has the others beside it, without a deleted one", async () => {
  const { world, page, show, strip } = await viewer();
  await show("b");
  world.items = [picture("new"), ...world.items].map((item) =>
    item.id === "image:d" ? { ...item, archived: true } : item,
  );
  await show("new");
  assert.equal(strip(), "newabc");
  await show("a");
  assert.equal(strip(), "abc");
  await show(null);
  await page.settle();
  await show("e");
  assert.equal(strip(), "");
});
