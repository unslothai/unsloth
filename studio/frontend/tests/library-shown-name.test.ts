// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { LibraryItem } from "../src/features/library/api.ts";
import { react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const at = (path: string) =>
  new URL(`../src/features/${path}`, import.meta.url);
const real = (path: string) => import(at(path).href);

const { DESIGN_LINE, isDesigned } = await real("audio/simple/jobs.ts");
const useRecord = loadWithStubs<
  typeof import("../src/features/audio/records/use-record.ts")
>(at("audio/records/use-record.ts"), {
  react,
  "@/features/library/audio-items": await real("library/audio-items.ts"),
  "@/features/library/audio-playback": {},
  "@/features/library/file-kind": await real("library/file-kind.ts"),
  "@/features/library/file-name": await real("library/file-name.ts"),
  "../audio-options": {},
  "../components/waveform-peaks": {},
  "../separation-stems": {},
  "../simple/jobs": { isDesigned },
  "./record-name": await real("audio/records/record-name.ts"),
  "./record-sound": {},
});
const { searchNames, shownName } = loadWithStubs<
  typeof import("../src/features/library/shown-name.ts")
>(at("library/shown-name.ts"), {
  "@/features/audio/records/use-record": useRecord,
});
const { SORT_STATES, compareBySort } = await real("library/settings-store.ts");
const { createHaystackCache, haystackHasTerms, searchTerms } = await import(
  "../src/lib/search-match.ts"
);

const sound = (name: string, prompt: string, audio: object): LibraryItem =>
  ({
    id: `audio:${name}`,
    name,
    fileName: name,
    contentType: "audio/wav",
    audio,
    media: { prompt },
  }) as never;

const described = sound(
  "Hello there. This is how I sound when I talk, when I tell a.wav",
  DESIGN_LINE,
  {
    workflow: "speak",
    style: "A tired sea captain",
  },
);
const song = sound(
  "[Verse] Hang the lanterns low.wav",
  "[Verse]\nHang the lanterns low\n\n[Chorus]\nPaper boats, carry me",
  { workflow: "music", mode: "song" },
);
const bass = sound("Golden Hour - Bass.wav", "Golden Hour.wav", {
  workflow: "separate",
  role: "bass",
});
const picture = {
  id: "image:1",
  name: "Boat.png",
  contentType: "image/png",
} as LibraryItem;

const haystack = createHaystackCache(searchNames);
const found = (words: string) =>
  [described, song, bass, picture, { name: "Boats" }]
    .filter((entry) => haystackHasTerms(haystack(entry), searchTerms(words)))
    .map(({ name }) => name);

test("a sound is found by the title on its card and by the name of its file", () => {
  assert.deepEqual(found("sea captain"), [described.name]);
  assert.deepEqual(found("how I sound"), [described.name]);
  assert.deepEqual(found("carry me"), [song.name]);
  assert.deepEqual(found("lanterns low"), [song.name]);
  assert.deepEqual(found("golden bass"), [bass.name]);
  assert.deepEqual(found("boat"), [song.name, picture.name, "Boats"]);
});

test("files are sorted by the names they are shown with", () => {
  const shown = [song, picture, described]
    .sort(compareBySort(SORT_STATES.name, shownName))
    .map(shownName);
  assert.deepEqual(shown, [
    "A tired sea captain",
    "Boat.png",
    "Paper boats, carry me",
  ]);
});

test("the parts of a song keep the file names that tell them apart", () => {
  assert.equal(shownName(bass), "Golden Hour - Bass.wav");
});

test("a clip keeps the whole name it was given, without its file's ending", () => {
  const renamed = (name: string) => shownName({ ...described, name });
  assert.equal(renamed("Interview 12.05"), "Interview 12.05");
  assert.equal(renamed("Mix 2.10"), "Mix 2.10");
  assert.equal(renamed("Harbour.wav"), "Harbour");
});
