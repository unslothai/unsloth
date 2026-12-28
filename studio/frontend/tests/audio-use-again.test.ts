// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { songRecipe } from "../src/features/audio/records/record-name.ts";
import { convertRecipe, editRecipe } from "../src/features/audio/reuse-clip.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";
import { loose } from "./helpers/loose-stubs.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

installLocalStorageFake();
registerBundlerResolver();
const { useAudioConvertStore } = await import(
  "../src/features/audio/stores/audio-convert-store.ts"
);
const { useAudioEditStore } = await import(
  "../src/features/audio/stores/audio-edit-store.ts"
);

const LYRICS = "[Verse]\nThe harbour lights are low\n\n[Chorus]\nCarry me home";

test("a song gives back its lyrics, its description and its length", () => {
  assert.deepEqual(
    songRecipe({
      prompt: "Slow cumbia, brass",
      settings: { mode: "song", lyrics: LYRICS, duration_s: 42 },
    }),
    { lyrics: LYRICS, about: "Slow cumbia, brass", durationS: 42 },
  );
  // Without a description the server keeps the start of the lyrics as the prompt.
  const start = LYRICS.split(/\s+/).join(" ").slice(0, 30);
  assert.deepEqual(
    songRecipe({ prompt: start, settings: { lyrics: LYRICS } }),
    {
      lyrics: LYRICS,
      about: "",
      durationS: null,
    },
  );
  assert.deepEqual(songRecipe({ prompt: "Warm lo-fi piano", settings: {} }), {
    lyrics: "",
    about: "Warm lo-fi piano",
    durationS: null,
  });
  // Saved before its settings were.
  assert.deepEqual(songRecipe({ prompt: LYRICS }), {
    lyrics: LYRICS,
    about: "",
    durationS: null,
  });
});

test("an opened song shows its lyrics, whatever its description", async () => {
  const item = { id: "audio:s", audio: { workflow: "music" } };
  const { ClipDetails } = loadWithStubs<{
    ClipDetails: (props: unknown) => unknown;
  }>(
    new URL("../src/features/audio/simple/clip-details.tsx", import.meta.url),
    loose({
      react,
      "react/jsx-runtime": jsxRuntime,
      "@/features/library/store": { useLibraryStore: () => [] },
      "@/features/library/favorites-store": {
        useLibraryFavoritesStore: () => false,
      },
      "../records/record-name": { songRecipe },
      "../records/record-page": {
        useBefore: () => null,
        useFullText: () => "Slow cumbia, brass",
      },
      "../records/record-download": { useRecordDownloads: () => [] },
      "../records/use-record": {
        useRecord: () => ({ split: false, members: [item], title: "Harbour" }),
      },
    }),
  );
  const view = open(ClipDetails, () => ({
    item,
    clip: {
      id: "s",
      prompt: "Slow cumbia, brass",
      settings: { mode: "song", lyrics: LYRICS },
    },
    page: { steps: () => [] },
  }));
  await view.settle();
  const [words] = view.find("RecordWords");
  assert.equal(words.props.text, LYRICS);
  assert.equal(words.props.sung, true);
  assert.equal(view.find("p", { title: "Slow cumbia, brass" }).length, 1);
});

test("an edited recording comes back with the recording, what it said and what it was to say", () => {
  const edit = useAudioEditStore.getState;
  edit().setSource({ kind: "clip", id: "other", name: "Other", durationS: 3 });
  edit().setTranscript("Something else", "other");
  const clip = {
    prompt: "I love old dogs",
    source_clip_id: "before",
    reference_name: "kettle.wav",
    settings: { mode: "words", original_text: "I like old cats" },
  };
  useAudioEditStore.setState(editRecipe(clip));
  assert.equal(edit().source?.id, "before");
  assert.equal(edit().source?.name, "kettle.wav");
  assert.equal(edit().transcript, "I like old cats");
  assert.equal(edit().transcriptFor, "before");
  assert.equal(edit().edited, "I love old dogs");
  // Its words may still be put right without losing the new ones.
  edit().setTranscript("I like cold cats", "before");
  assert.equal(edit().edited, "I love old dogs");

  useAudioEditStore.setState(
    editRecipe({
      ...clip,
      settings: { mode: "delivery", speed: 1.2, pitch_steps: 2 },
    }),
  );
  assert.equal(edit().mode, "delivery");
  assert.deepEqual(edit().delivery, { speed: 1.2, pitchSteps: 2 });
  // Nobody kept what it said, so it is listened to again.
  assert.equal(edit().transcriptFor, null);
  // Its recording was not kept: the one that is there stays.
  useAudioEditStore.setState(editRecipe({ prompt: "Hello", settings: {} }));
  assert.equal(edit().source?.id, "before");
  assert.equal(edit().edited, "Hello");
});

test("a changed voice comes back as high and in the way it was made", () => {
  const convert = useAudioConvertStore.getState;
  convert().setPitch(7);
  const again = (settings: Record<string, unknown>) => {
    useAudioConvertStore.setState(convertRecipe({ settings }));
    const { mode, pitch, pitchAuto } = convert();
    return { mode, pitch, pitchAuto };
  };
  // Saved before these were kept: nothing moves.
  assert.deepEqual(again({}), { mode: "speech", pitch: 7, pitchAuto: true });
  assert.deepEqual(again({ mode: "singing", pitch: -3, pitch_auto: false }), {
    mode: "singing",
    pitch: -3,
    pitchAuto: false,
  });
  // No pitch is sent while it follows the new voice.
  assert.deepEqual(again({ mode: "speech", pitch: null, pitch_auto: true }), {
    mode: "speech",
    pitch: 0,
    pitchAuto: true,
  });
});
