// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";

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

const HIDDEN: never[] = [];

async function wall(extra: Props = {}, made = [picture("a", 1), picture("b", 2)]) {
  const world = {
    made,
    items: [] as LibraryItem[],
    run: 0,
    scrolled: 0,
    active: true,
    moves: [] as [string, string | null][],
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
    "./example-viewer": {
      exampleOf: () => undefined,
      exampleKey: ({ id }: { id: string }) => `example:${id}`,
      useExampleStar: () => ({ favorite: false, toggle: () => undefined }),
    },
    "./wall-actions": {
      finishDeletes: ignore,
      fileIdOf: (id: string) => id.split(":")[1],
      moveOnWall: async (moves: [string, string | null][]) => world.moves.push(...moves),
    },
    "./picture-thumbs": { thumbClass: () => "", useNearThumbnail: () => ({}) },
    "./run-viewer": { previewBlur: () => ({}), runText: () => "" },
  });
  stubs["./use-wall-stacks"] = {
    ...load<object>("use-wall-stacks.ts"),
    useWallStacks: (active: boolean) =>
      active ? wallStacks(wallItems(world.items, { kind: "image" }), true) : HIDDEN,
  };
  stubs["@/hooks/use-strip-reorder"] = load("../../hooks/use-strip-reorder.ts");
  stubs["./single-stage"] = load("single-stage.tsx");
  const { MediaWall } = load<{ MediaWall: (props: Props) => unknown }>(
    "media-wall.tsx",
  );
  let pending: { id: string; ratio: number; label: string; progress: null }[] =
    [];
  const page = open(MediaWall, () => ({
    active: world.active,
    kind: "image",
    pending,
    empty: null,
    ...extra,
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
  const shown = () =>
    page.find("div").find(({ props }) => props["data-wall-id"])?.props[
      "data-wall-id"
    ];
  const ids = () =>
    page.find("li").map(({ props }) => props["data-wall-id"] ?? props.key);
  const stage = () =>
    JSON.stringify(
      page.find("div", { "data-testid": "media-wall" }).map(({ props }) => props.children),
      (key, value) => (key === "ref" || key === "_owner" ? undefined : value),
    );
  return { world, view, settle, shown, page, ids, stage };
}

const SAMPLE = { id: "poppy", name: "Poppy", src: "poppy.webp", size: [1, 1], bytes: 1 };

test("one picture: dragging moves the tile, and sorting disables manual moves", async () => {
  const { world, view, settle, page } = await wall();
  view.getState().setSingle("image", true);
  await settle();
  const strip = () => page.find("div", { role: "toolbar" })[0].props;
  const tiles = page.find("ItemStripTile").map(({ props }) => props.tile);
  const nodes = tiles.map((tile, i) => ({
    dataset: { reorderId: tile["data-reorder-id"] },
    getBoundingClientRect: () => ({ top: 60 * i, height: 50 }),
  }));
  const parentElement = { querySelectorAll: () => nodes };
  const currentTarget = { contains: () => true, parentElement };
  const setData = (type: string, id: string) => {
    assert.equal(type, "application/x-unsloth-gallery-item");
    assert.equal(id, "a");
  };
  tiles[1].onDragStart({ currentTarget, target: nodes[1], dataTransfer: { setData } });
  strip().onDrop({
    currentTarget: parentElement, clientY: 0, preventDefault() {},
    dataTransfer: { types: ["application/x-unsloth-gallery-item"] },
  });
  assert.deepEqual(world.moves, [["image:a", null]]);
  view.getState().setSort("image", { by: "name", ascending: true });
  await settle();
  assert.equal(strip().onDrop, undefined);
  tiles[1].onKeyDown({ currentTarget, altKey: true, key: "ArrowUp", preventDefault: assert.fail });
  assert.equal(world.moves.length, 1);
});

test("a wall with pictures of its own draws nothing while it is out of sight, also not the examples", async () => {
  const { world, view, settle, ids, stage } = await wall({
    examples: [SAMPLE],
    onExample: () => undefined,
    empty: "starter cards",
  });
  // The wall measures its box when it comes into sight.
  world.active = false;
  await settle();
  world.active = true;
  await settle();
  assert.deepEqual(ids(), ["image:b", "image:a"]);
  world.active = false;
  await settle();
  assert.deepEqual([ids(), stage().includes("starter cards")], [[], false]);
  view.getState().setSingle("image", true);
  await settle();
  assert.deepEqual([ids(), stage().includes("starter cards")], [[], false]);
  view.getState().setSingle("image", false);
  world.made = [picture("a", 1), picture("c", 3)];
  world.items = [...world.made];
  world.active = true;
  await settle();
  assert.deepEqual(ids(), ["image:c", "image:a"]);
});

test("a wall that shows the examples keeps them while it is out of sight", async () => {
  const { world, settle, ids, stage } = await wall(
    { examples: [SAMPLE], onExample: () => undefined, empty: "starter cards" },
    [],
  );
  world.active = false;
  await settle();
  world.active = true;
  await settle();
  const seen = [ids(), stage().includes("starter cards")];
  assert.deepEqual(seen, [["example:poppy"], true]);
  world.active = false;
  await settle();
  assert.deepEqual([ids(), stage().includes("starter cards")], seen);
});

test("a redraw of the page hands an example the same things, and a click still reaches the newest handler", async () => {
  const icon: never[] = [];
  const calls: string[] = [];
  let draw = 0;
  const { world, settle, page } = await wall(
    {
      examples: [SAMPLE],
      empty: null,
      get onExample() {
        const at = ++draw;
        return () => calls.push(`use ${at}`);
      },
      get toolStart() {
        const at = draw;
        return { label: "Edit", icon, onPick: () => calls.push(`tool ${at}`) };
      },
    },
    [],
  );
  world.active = false;
  await settle();
  world.active = true;
  await settle();
  const tile = () => {
    const { children } = page.find("li")[0].props;
    return (children as { props: Props }).props;
  };
  const first = tile();
  const before = draw;
  await settle();
  const later = tile();
  assert.ok(draw > before);
  assert.notEqual(later, first);
  assert.deepEqual(Object.keys(later), Object.keys(first));
  for (const [name, value] of Object.entries(later)) {
    assert.ok(Object.is(value, first[name]), `${name} is new on each redraw`);
  }
  (first.onUse as (...given: unknown[]) => void)(SAMPLE, "prompt");
  (first.toolStart as { onPick: (one: unknown) => void }).onPick(SAMPLE);
  assert.deepEqual(calls, [`use ${draw}`, `tool ${draw}`]);
});

test("an example opens on a click on every tool's page, and only its button hands it to the tool", async () => {
  const { load, view } = createShell({
    "./example-viewer": {
      exampleKey: ({ id }: { id: string }) => `example:${id}`,
      useExampleStar: () => ({ favorite: false, toggle: () => undefined }),
    },
  });
  const { ExampleTile } = load<{ ExampleTile: (props: Props) => unknown }>("media-wall.tsx");
  const taken: unknown[] = [];
  const toolStart = { label: "Upscale", icon: [], onPick: (one: unknown) => taken.push(one) };
  const page = open(ExampleTile, () => ({ example: SAMPLE, active: true, onUse: assert.fail, toolStart }));
  await page.settle();
  page.find("button", { "data-open": "" })[0].props.onClick({});
  assert.deepEqual([view.getState().viewing, taken], ["example:poppy", []]);
  page.find("button", { "aria-label": "Upscale" })[0].props.onClick({ stopPropagation() {} });
  assert.deepEqual(taken, [SAMPLE]);
});

test("the glow of a running picture stands still once a preview covers it", async () => {
  const { load } = createShell({
    "./run-viewer": { previewBlur: () => ({}), runText: () => "" },
    "./wall-items": { wallMedia: () => "image" },
  });
  const { PendingTile } = load<{ PendingTile: (props: Props) => unknown }>(
    "media-wall.tsx",
  );
  const covered = async (preview?: string) => {
    const page = open(PendingTile, () => ({
      tile: { id: "1", ratio: 1, label: "", progress: 0.2, preview },
    }));
    await page.settle();
    return page.find("div", { "data-testid": "wall-pending" })[0].props["data-covered"];
  };
  assert.equal(await covered(), undefined);
  assert.equal(await covered("data:image/png;base64,"), "");
});

test("a running picture shows its step large, and the time left under it once there is one", async () => {
  const { load } = createShell({
    "./run-viewer": { previewBlur: () => ({}), runText: () => "" },
    "./wall-items": { wallMedia: () => "image" },
  });
  const { PendingTile } = load<{ PendingTile: (props: Props) => unknown }>("media-wall.tsx");
  const shown = async (tile: object) => {
    const page = open(PendingTile, () => ({ tile: { id: "1", ratio: 1, label: "", progress: 0.4, ...tile } }));
    await page.settle();
    const lines = page.find("div", { "data-testid": "run-status" })[0].props.children.slice(1);
    const text = (node: any): string =>
      typeof node === "string" ? node : node?.props ? `${node.props.style?.["--count"] ?? ""}${text(node.props.children)}` : "";
    return lines.filter(Boolean).map(text);
  };
  assert.deepEqual(await shown({ steps: [8, 20], left: "41s left" }), ["8/20", "41s left"]);
  assert.deepEqual(await shown({ steps: [1, 20] }), ["1/20"]);
  assert.deepEqual(await shown({ steps: [1, 3], run: "Cell 1/2: Steps: 3" }), ["Cell 1/2: Steps: 3", "1/3"]);
  assert.deepEqual(await shown({ label: "Decoding… \u2022 40%", left: "3s left" }), ["40%", "3s left"]);
  assert.deepEqual(await shown({ label: "Starting…", progress: null }), ["Starting…"]);
});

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
