// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { songRecipe } from "../src/features/audio/records/record-name.ts";
import { clipRecipe, convertRecipe, editRecipe } from "../src/features/audio/reuse-clip.ts";
import {
  installLocalStorageFake,
  registerBundlerResolver,
} from "./helpers/kit.ts";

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
  assert.deepEqual(songRecipe({ prompt: LYRICS }), {
    lyrics: LYRICS,
    about: "",
    durationS: null,
  });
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
  assert.equal(edit().transcriptFor, null);
  for (const [cut, said, of] of [[undefined, "I love old dogs", "before"], [true, "", null]] as const) {
    useAudioEditStore.setState(editRecipe({ ...clip, settings: { ...clip.settings, process: { effect: "warm" }, cut } }));
    assert.deepEqual([edit().transcript, edit().transcriptFor], [said, of]);
  }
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
  assert.deepEqual(again({}), { mode: "speech", pitch: 7, pitchAuto: true });
  assert.deepEqual(again({ mode: "singing", pitch: -3, pitch_auto: false }), {
    mode: "singing",
    pitch: -3,
    pitchAuto: false,
  });
  assert.deepEqual(again({ mode: "speech", pitch: null, pitch_auto: true }), {
    mode: "speech",
    pitch: 0,
    pitchAuto: true,
  });
});

test("an older speech clip keeps the ready-made voice that it was made with", () => {
  const builtin = (settings: Record<string, unknown>, option: string | null = "voice") =>
    clipRecipe({ settings: { seed: 7, ...settings } }, option)?.voice;
  const dave = { source: "builtin", voiceId: null, builtin: "dave" };
  assert.deepEqual(builtin({ options: { voice_id: "dave", emotion: "happy" } }), dave);
  assert.deepEqual(builtin({ options: { speaker: "dave" } }), dave);
  assert.deepEqual(builtin({ voice: "dave", options: { voice: "dave" } }), dave);
  assert.equal(builtin({ options: { voice: "emily", voice_id: "dave" } })?.builtin, "emily");
  assert.equal(builtin({ options: { voice_id: "dave" } }, null)?.builtin, null);
  assert.equal(builtin({ options: { emotion: "happy" } })?.builtin, null);
  assert.deepEqual(
    clipRecipe({ voice_id: "mine", settings: { options: { voice_id: "dave" } } }, "voice")?.voice,
    { source: "saved", voiceId: "mine", builtin: null },
  );
});
