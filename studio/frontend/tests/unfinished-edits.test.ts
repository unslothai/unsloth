// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import * as geometry from "../src/features/images/edit-bar/edit-geometry.ts";
import * as stacks from "../src/features/images/lib/edit-stacks.ts";
import { readSrc } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Edit = { key: string; at: number; name: string; from: object; step: object; left?: boolean };
type Unfinished = {
  rememberEdit: (edit: Edit) => void;
  forgetEdit: (key: string) => void;
  leavePage: () => void;
  stayOnPage: () => void;
  hasUnfinishedEdits: () => boolean;
  editsToFinish: (now?: number) => Edit[];
  unfinishedKey: () => string;
};

const page = () =>
  loadWithStubs<Unfinished>(new URL("../src/features/images/edit-bar/edit-unfinished.ts", import.meta.url), {});
const tab = (from?: Map<string, string>) => {
  const store = new Map(from);
  Object.assign(globalThis, {
    sessionStorage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => store.set(key, value),
      removeItem: (key: string) => store.delete(key),
    },
  });
  return store;
};
const edit = (key: string): Edit => ({
  key,
  at: Date.now(),
  name: "a fox",
  from: { galleryId: "original" },
  step: { tool: "cutout", color: 1 },
});

test("a reload hands its running edit over once, and a request it breaks off does not end it", () => {
  tab();
  const before = page();
  before.rememberEdit(edit("a"));
  before.leavePage();
  before.forgetEdit("a");
  const after = page();
  assert.ok(after.hasUnfinishedEdits());
  assert.deepEqual(after.editsToFinish().map(({ key }) => key), ["a"]);
  assert.deepEqual(after.editsToFinish(), []);
  after.forgetEdit("a");
  assert.equal(after.hasUnfinishedEdits(), false);
});

test("a duplicated tab leaves the edit to the page that ordered it", () => {
  const store = tab();
  page().rememberEdit(edit("a"));
  tab(store);
  assert.deepEqual(page().editsToFinish(), []);
});

test("staying on the page after all ends the edit as usual, and an old one is let go", () => {
  tab();
  const now = page();
  now.rememberEdit(edit("a"));
  now.leavePage();
  now.stayOnPage();
  now.forgetEdit("a");
  assert.equal(now.hasUnfinishedEdits(), false);
  now.rememberEdit(edit("b"));
  now.leavePage();
  assert.deepEqual(page().editsToFinish(Date.now() + 2 * 60 * 60 * 1000), []);
  assert.match(now.unfinishedKey(), /^[A-Za-z0-9_-]{8,64}$/);
});

test("the page that comes back finishes the picture, also one that arrives later, and drops the raw one", async () => {
  const calls: unknown[] = [];
  let asked = 0;
  const raw = { id: "raw", url: "/raw", sources: { init: { id: "original" } } };
  const real = globalThis.setTimeout;
  Object.assign(globalThis, { setTimeout: (run: () => void) => real(run, 0) });
  const run = async (images: () => object[], source = true) => {
    calls.length = 0;
    const ended = new Promise<void>((resolve) => {
      loadWithStubs<{ finishEarlierEdits: () => void }>(
        new URL("../src/features/images/edit-bar/edit-finish.ts", import.meta.url),
        {
          "@/i18n": { translate: (key: string) => key },
          "@/lib/gallery-flags": { notifyGalleryChanged: (kind: string) => calls.push(["changed", kind]) },
          "@/lib/toast": { toast: { info: (text: string) => calls.push(["said", text]) } },
          "../api": {
            getUnfinishedImages: async () => images(),
            fetchGalleryBlob: async (url: string) => url,
            deleteGalleryImage: async (id: string) => calls.push(["deleted", id]),
          },
          "./edit-canvas": {
            openPicture: async (blob: unknown) => blob,
            cutKeyBackground: (from: unknown, drawn: unknown, key: { name: string }) => ({ picture: `${from} ${drawn} ${key.name}`, redrawn: true }),
            toPng: (canvas: unknown) => canvas,
          },
          "./edit-geometry": geometry,
          "./edit-job": {
            originalOf: () => (source ? async () => "source" : undefined),
            saveCopy: async (copy: object) => (calls.push(["saved", copy]), { id: "done" }),
            deliver: (key: string, image: { id: string }) => calls.push(["delivered", key, image.id]),
          },
          "./edit-unfinished": { editsToFinish: () => [edit("a")], forgetEdit: () => resolve() },
        },
      ).finishEarlierEdits();
    });
    await ended;
    return calls;
  };
  try {
    assert.deepEqual(await run(() => ((asked += 1) > 2 ? [raw] : [])), [
      [
        "saved",
        {
          image: `source /raw ${geometry.KEY_COLORS[1].name}`,
          workflow: "cutout",
          prompt: "a fox",
          from: { galleryId: "original", original: undefined },
        },
      ],
      ["deleted", "raw"],
      ["said", "imageEdit.redrawn"],
      ["changed", "images"],
      ["delivered", "image:original", "done"],
    ]);
    asked = 0;
    assert.deepEqual(await run(() => ((asked += 1) === 1 ? [raw] : [])), [], "deleted meanwhile, or finished in another tab");
    assert.deepEqual(await run(() => [raw], false), [], "without its original it stays, marked");
  } finally {
    Object.assign(globalThis, { setTimeout: real });
  }
});

test("an unfinished picture is never the face of its original's stack", () => {
  const original = { id: "a", sources: null };
  const raw = { id: "b", sources: { init: { id: "a" } }, unfinished: "k" };
  assert.deepEqual(
    stacks.editStacks([raw, original] as never, true).map(({ versions }) => versions.map(({ id }: { id: string }) => id)),
    [["b"], ["a"]],
  );
});


test("the wall shows an unfinished picture as its own tile and says so", () => {
  const item = (id: string, media: object, more = {}) =>
    ({ id: `image:${id}`, name: "a.png", source: "generated", createdAt: 1, media, ...more }) as never;
  const { wallStacks } = loadWithStubs<{ wallStacks: (items: never[], stacked: boolean) => { versions: unknown[] }[] }>(
    new URL("../src/features/create/wall-items.ts", import.meta.url),
    { "@/features/images/lib/edit-stacks": stacks, "@/lib/search-match": {} },
  );
  const tiles = wallStacks([item("b", { sourceId: "a" }, { unfinished: true }), item("a", {})], true);
  assert.deepEqual(tiles.map(({ versions }) => versions.length), [1, 1]);
  assert.match(readSrc("features/create/media-wall.tsx"), /item\.unfinished && \(\s*<span className=\{TILE_NOTE\}>\{t\("imageEdit\.unfinished"\)\}/);
});
