// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioGalleryClip } from "../src/features/audio/api.ts";
import type { useAudioGallery } from "../src/features/audio/hooks/use-audio-gallery.tsx";
import { voicePart } from "../src/features/audio/separation-stems.ts";
import { keepUnchanged } from "../src/lib/keep-unchanged.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Gallery = ReturnType<typeof useAudioGallery>;
type Cursor = { mtime: number; id: string } | null;

const clip = (id: string, more: Partial<AudioGalleryClip> = {}) =>
  ({ id, prompt: id, workflow: "speak", ...more }) as AudioGalleryClip;

async function gallery(kept: AudioGalleryClip[], active = false) {
  const server = { kept, asked: [] as number[] };
  const { useAudioGallery: use } = loadWithStubs<{ useAudioGallery: (host: unknown) => Gallery }>(
    new URL("../src/features/audio/hooks/use-audio-gallery.tsx", import.meta.url),
    {
      react,
      "@/lib/copy-to-clipboard": {},
      "@/lib/gallery-flags": { subscribeGalleryChanged: () => () => {} },
      "@/lib/keep-unchanged": { keepUnchanged },
      "@/lib/toast": {},
      "../api": {
        audioGalleryCursor: (page: { next: Cursor }) => page.next,
        listAudioGallery: async (_offset: number, limit: number, before: Cursor) => {
          server.asked.push(limit);
          const from = before ? server.kept.findIndex(({ id }) => id === before.id) + 1 : 0;
          const audio = server.kept.slice(from, from + limit);
          const has_more = from + limit < server.kept.length;
          return { audio, has_more, next: has_more ? { mtime: 0, id: audio[audio.length - 1].id } : null };
        },
      },
      "../audio-workspace-constants": { PAGE_SIZE: 50 },
      "../clip-file-name": {},
      "../save-audio": {},
      "../workflows": {},
    },
  );
  let shown = {} as Gallery;
  const view = open(() => {
    shown = use({ active });
    return null;
  });
  await view.settle();
  const refresh = async () => {
    const first = await shown.refreshGallery();
    await view.settle();
    return first;
  };
  return { server, view, refresh, ids: () => shown.clips.map(({ id }) => id), clips: () => shown.clips };
}

const many = (count: number, from = 0) => Array.from({ length: count }, (_, i) => clip(`c${from + i}`));

test("clips past the first page are there to open, send on and add", async () => {
  const { refresh, ids } = await gallery(many(320));
  assert.equal((await refresh()).length, 50);
  assert.deepEqual(ids(), many(320).map(({ id }) => id));
});

test("a new clip comes first, once, and a deleted one goes", async () => {
  const { server, refresh, ids } = await gallery(many(120));
  await refresh();
  server.kept = [clip("new"), ...many(120).filter(({ id }) => id !== "c90")];
  await refresh();
  assert.equal(ids()[0], "new");
  assert.equal(ids().length, 120);
  assert.equal(new Set(ids()).size, 120);
  assert.ok(!ids().includes("c90"));
});

test("coming back to the window leaves the list alone when nothing changed", async () => {
  const { server, refresh, clips } = await gallery(many(120));
  await refresh();
  const before = clips();
  server.kept = many(120);
  await refresh();
  assert.equal(clips(), before);
  server.kept = [clip("new"), ...many(120)];
  await refresh();
  assert.notEqual(clips(), before);
  assert.equal(clips()[1], before[0]);
});

test("what is done with a split song is done with its voice", () => {
  const part = (role: string, group_id = "song") => clip(role, { role, group_id, workflow: "separate" });
  const parts = ["other", "bass", "drums", "vocals"].map((role) => part(role));
  const elsewhere = part("vocals", "another song");
  assert.equal(voicePart(parts[0], [elsewhere, ...parts]), parts[3]);
  assert.equal(voicePart(parts[1], [parts[1], parts[2], elsewhere]), parts[1]);
  const take = clip("take", { group_id: "song", role: "variation" });
  assert.equal(voicePart(take, [take, ...parts]), take);
});

test("coming back to the tab reads the list once, though the browser sends two events", async (t) => {
  let now = 10_000;
  t.mock.method(performance, "now", () => now);
  const page = Object.assign(new EventTarget(), { hidden: false });
  const before = { window: globalThis.window, document: globalThis.document };
  Object.assign(globalThis, { window: new EventTarget(), document: page });
  t.after(() => Object.assign(globalThis, before));
  const { server, view } = await gallery(many(120), true);
  const back = async () => {
    page.dispatchEvent(new Event("visibilitychange"));
    now += 8;
    globalThis.window.dispatchEvent(new Event("focus"));
    await view.settle();
  };
  await back();
  assert.deepEqual(server.asked, [50, 200]);
  now += 1000;
  await back();
  assert.deepEqual(server.asked, [50, 200, 50, 200]);
  page.hidden = true;
  now += 1000;
  await back();
  assert.equal(server.asked.length, 4);
  view.close();
});
