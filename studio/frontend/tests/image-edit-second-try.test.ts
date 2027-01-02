// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { create } from "zustand";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Made = { id: string };
type Jobs = {
  NotDrawn: new () => Error;
  startEdit: (ask: object) => Promise<boolean>;
};

function page(kind: "loaded" | "connected") {
  const seen = { seeds: [] as number[], deleted: [] as string[], errors: [] as string[], orders: 0 };
  const draw = (body: { seed: number }) => {
    seen.seeds.push(body.seed);
    return { id: `made-${++seen.orders}`, status: "done", image_ids: [`made-${seen.orders}`] };
  };
  const jobs = loadWithStubs<Jobs>(new URL("../src/features/images/edit-bar/edit-job.ts", import.meta.url), {
    zustand: { create },
    "@/features/media-catalog/saved-model-settings": { loadSavedModelSettings: async () => {} },
    "@/components/image-viewer": { placeEdit: async () => {}, retainPhoto: () => {} },
    "@/features/auth": {
      AUTH_SESSION_CLEARED_EVENT: "x",
      getAuthSessionEpoch: () => 1,
      authFetch: async (url: string) => ({ images: [{ id: /gallery\/([^/]+)/.exec(url)?.[1] }] }),
    },
    "@/i18n": { translate: (key: string) => key },
    "@/lib/gallery-flags": { notifyGalleryChanged: () => {} },
    "@/lib/toast": { toast: { error: (_: string, more: { description: string }) => seen.errors.push(more.description), success: () => undefined } },
    "../api": {
      enqueueDiffusionImage: async (body: { seed: number }) => draw(body),
      generateDiffusionImage: async (body: { seed: number }) => ({ images: [draw(body)] }),
      deleteGalleryImage: async (id: string) => void seen.deleted.push(id),
      parseJson: async (value: unknown) => value,
    },
    "../connection-cancel": {},
    "../connection-run": { followOrder: (result: unknown) => ({ result }) },
    "./edit-download": { useEditDownload: create(() => ({ now: null })), patchEditDownload: () => undefined },
    "@/lib/diffusion-pipeline-load-target": {},
    "./edit-unfinished": { unfinishedKey: () => "key", rememberEdit: () => undefined, forgetEdit: () => undefined },
    "./edit-models": {},
  });
  let seed = 0;
  const start = (grayTimes: number) =>
    jobs.startEdit({
      key: "image:a",
      tool: "extend",
      model: { kind, source: {} },
      request: () => ({ seed: (seed += 1) }),
      finish: {
        later: {},
        run: async (made: Made) => {
          if (seen.orders <= grayTimes) throw new jobs.NotDrawn();
          return made;
        },
      },
    });
  return { seen, start };
}

test("an extension that stayed gray is drawn once more with another seed", async () => {
  const { seen, start } = page("loaded");
  assert.equal(await start(1), true);
  assert.equal(seen.orders, 2);
  assert.notEqual(seen.seeds[1], seen.seeds[0]);
  assert.deepEqual([seen.deleted, seen.errors], [["made-1"], []]);
});

test("gray twice is said and leaves nothing behind", async () => {
  const { seen, start } = page("loaded");
  assert.equal(await start(9), false);
  assert.deepEqual([seen.orders, seen.deleted, seen.errors], [2, ["made-1", "made-2"], ["imageEdit.notExtendedHint"]]);
});

test("a paid model is never ordered a second time by itself", async () => {
  const { seen, start } = page("connected");
  assert.equal(await start(9), false);
  assert.deepEqual([seen.orders, seen.deleted, seen.errors], [1, [], ["imageEdit.notExtendedPaid"]]);
});
