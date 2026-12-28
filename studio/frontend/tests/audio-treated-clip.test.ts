// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { AudioGalleryClip } from "../src/features/audio/api.ts";
import type { LibraryItem } from "../src/features/library/api.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { useBefore } = loadWithStubs<
  typeof import("../src/features/audio/records/record-page.ts")
>(new URL("../src/features/audio/records/record-page.ts", import.meta.url), {
  react,
  "@/features/library/api": {},
  "@/features/library/audio-playback": {
    libraryTrack: () => ({}),
    usePlayback: () => ({}),
  },
  "@/lib/object-url-cache": {},
  "../api": {},
  "./record-sound": {
    useBlobSound: () => null,
    useItemSound: () => ({ seconds: 3 }),
  },
});

const item = (id: string, role: string, workflow = "speak") =>
  ({ id: `audio:${id}`, audio: { role, workflow } }) as LibraryItem;
const items = [item("source", "story")];

function hasBefore(of: LibraryItem, clip: Partial<AudioGalleryClip>) {
  let before: unknown;
  const view = open(() => {
    before = useBefore(of, items, clip as AudioGalleryClip);
    return null;
  });
  return view.settle().then(() => before !== null);
}

test("a clip whose sound was changed is heard beside what it was, a story too", async () => {
  const settings = { process: { effect: "hall" } };
  for (const role of ["effect", "story", "talk", "long"])
    assert.equal(
      await hasBefore(item("made", role), {
        source_clip_id: "source",
        settings,
      }),
      true,
      role,
    );
  assert.equal(
    await hasBefore(item("made", "output", "edit"), {
      source_clip_id: "source",
    }),
    true,
  );
  // A cloned line names the clip its voice came from, which is no Before.
  assert.equal(
    await hasBefore(item("made", "output", "clone"), {
      source_clip_id: "source",
      settings: {},
    }),
    false,
  );
});
