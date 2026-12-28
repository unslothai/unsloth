// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { type Props, open } from "./helpers/component-view.ts";
import { createShell } from "./helpers/create-shell.ts";

const stack = (id: string) => {
  const item = { id: `image:${id}`, name: id } as LibraryItem;
  return { item, versions: [item] };
};

test("the strip goes back to the open picture when a search is cleared, and stays put when a new one comes in", async () => {
  const { view, load } = createShell({
    "@/hooks/use-gallery-keys": { useGalleryKeys: () => undefined },
    "./picture-thumbs": { thumbClass: () => "", useNearThumbnail: () => ({}) },
  });
  const { SingleStage } = load<{ SingleStage: (props: Props) => unknown }>(
    "single-stage.tsx",
  );
  view.getState().setQuery("old");
  let found = ["old"];
  const stage = open(SingleStage, () => ({
    active: true,
    kind: "image",
    subject: "image:old",
    ratio: 1,
    entries: { pending: [], stacks: found.map(stack), examples: [] },
  }));
  await stage.settle();
  let followed = 0;
  stage.find("div", { "aria-label": "Images" })[0].props.ref.current = {
    querySelector: () => ({
      scrollIntoView: () => {
        followed += 1;
      },
    }),
    contains: () => false,
  };
  Object.assign(globalThis, { document: { activeElement: null } });
  await stage.settle();
  assert.equal(followed, 0);
  view.getState().setQuery("");
  found = ["new", "old"];
  await stage.settle();
  assert.equal(followed, 1);
  found = ["newer", "new", "old"];
  await stage.settle();
  assert.equal(followed, 1);
});

test("both strips go to the open picture, not to a favorite whose star is pressed", async () => {
  const stacks = ["starred", "open", "other"].map(stack);
  const { load, stubs } = createShell({
    "@/features/library/favorites-store": {
      useLibraryFavoritesStore: (select: (state: object) => unknown) =>
        select({ ids: new Set(["image:starred"]) }),
    },
    "@/features/library/hooks": { useLibraryThumbnail: () => ({}) },
    "@/features/library/store": {
      useLibraryStore: (select: (state: object) => unknown) =>
        select({ status: "ready", refresh: async () => undefined }),
    },
    "@/hooks/use-gallery-keys": { useGalleryKeys: () => undefined },
    "./use-wall-stacks": { usePictures: () => stacks },
  });
  stubs["./strip-tile"] = load("strip-tile.tsx");
  const { PictureStrip } =
    load<Record<string, (props: Props) => unknown>>("picture-thumbs.tsx");
  stubs["./picture-thumbs"] = {
    thumbClass: () => "",
    useNearThumbnail: () => ({}),
  };
  const { SingleStage } =
    load<Record<string, (props: Props) => unknown>>("single-stage.tsx");
  let current = "image:open";
  const entries = { pending: [], stacks, examples: [] };
  for (const strip of [
    open(PictureStrip, () => ({ active: true, current, examples: [] })),
    open(SingleStage, () => ({
      active: true,
      kind: "image",
      subject: current,
      ratio: 1,
      entries,
    })),
  ]) {
    const gone: string[] = [];
    current = "image:open";
    await strip.settle();
    strip.find("div", { role: "toolbar" })[0].props.ref.current = {
      querySelector: (selector: string) => {
        const [, name, value] =
          /^\[([\w-]+)(?:=(\w+))?\]$/.exec(selector) ?? [];
        const found = strip
          .find("button")
          .find(({ props }) =>
            value ? String(props[name]) === value : props[name] !== undefined,
          );
        return { scrollIntoView: () => gone.push(found?.props["aria-label"]) };
      },
      contains: () => false,
    };
    current = "image:other";
    await strip.settle();
    assert.deepEqual(gone, ["other"]);
  }
});
