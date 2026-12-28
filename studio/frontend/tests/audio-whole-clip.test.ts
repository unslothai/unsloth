// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioGalleryClip } from "../src/features/audio/api.ts";
import type { useClip } from "../src/features/audio/components/with-clip.tsx";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const LINES = [{ text: "Hello.", speaker: "Iris", start_s: 0, end_s: 1 }];
const clip = (id: string, settings: object = {}) =>
  ({ id, prompt: id, settings }) as AudioGalleryClip;

/** What the page has of the opened item, and what it asked the server for. */
async function opened(
  itemId: string | null,
  clips: AudioGalleryClip[],
  server: AudioGalleryClip[] = [],
) {
  const asked: string[] = [];
  const { useClip: use } = loadWithStubs<{ useClip: typeof useClip }>(
    new URL("../src/features/audio/components/with-clip.tsx", import.meta.url),
    {
      react,
      "../api": {
        getAudioClip: async (id: string) => {
          asked.push(id);
          return server.find((one) => one.id === id) ?? null;
        },
      },
    },
  );
  let shown: AudioGalleryClip | null = null;
  const view = open(() => {
    shown = use(itemId, clips);
    return null;
  });
  await view.settle();
  return { shown: shown as AudioGalleryClip | null, asked };
}

test("a long story opens with the lines its list leaves out", async () => {
  const { shown, asked } = await opened(
    "audio:s",
    [clip("s", { lines: null })],
    [clip("s", { lines: LINES })],
  );
  assert.deepEqual(asked, ["s"]);
  assert.deepEqual(shown?.settings?.lines, LINES);
});

test("a clip past the list is asked for by its id, once", async () => {
  const { shown, asked } = await opened(
    "audio:old",
    [clip("new")],
    [clip("old")],
  );
  assert.deepEqual([shown?.id, asked], ["old", ["old"]]);
});

test("a listed clip is not asked for again, nor is anything but a clip", async () => {
  for (const settings of [{}, { lines: LINES }]) {
    const listed = clip("a", settings);
    const { shown, asked } = await opened("audio:a", [listed]);
    assert.equal(shown, listed);
    assert.deepEqual(asked, []);
  }
  for (const id of [null, "upload:a"])
    assert.deepEqual(await opened(id, [clip("a")]), { shown: null, asked: [] });
});

test("a long story that cannot be read again still shows what the list has", async () => {
  const listed = clip("s", { lines: null });
  assert.equal((await opened("audio:s", [listed])).shown, listed);
});
