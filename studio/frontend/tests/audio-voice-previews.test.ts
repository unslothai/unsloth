// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type { Track } from "../src/features/library/audio-playback.ts";
import type {
  VoiceCard,
  useVoicePlay,
} from "../src/features/audio/records/voice-cards.ts";
import type { useBefore } from "../src/features/audio/records/record-page.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const settle = () => new Promise((done) => setTimeout(done));

/** Two saved voices whose recordings come when they are let through. */
async function voices() {
  const played: string[] = [];
  const state = { track: null as Track | null, playing: false };
  const through = new Map<string, () => void>();
  let reads = 0;
  Object.assign(globalThis, {
    URL: Object.assign(URL, { createObjectURL: (from: string) => from }),
  });
  const { useVoicePlay: use } = loadWithStubs<{
    useVoicePlay: typeof useVoicePlay;
  }>(new URL("../src/features/audio/records/voice-cards.ts", import.meta.url), {
    react,
    "@/features/library/audio-playback": {
      getPlayback: () => state,
      usePlayback: () => ({ ...state }),
      playTrack: async (track: Track) => {
        state.track = track;
        state.playing = true;
        played.push(track.name);
      },
      toggleTrack: () => {
        state.playing = !state.playing;
      },
    },
    "@/lib/toast": { toast: { error: assert.fail } },
    "../api": {
      fetchAudioBlob: (name: string) => {
        reads += 1;
        return new Promise((done) => through.set(name, () => done(name)));
      },
    },
    "./voice-gender": { genderOf: () => null },
  });
  let play = {} as ReturnType<typeof useVoicePlay>;
  const view = open(() => {
    play = use({ model: "m", voiceOption: null, clones: true }, "");
    return null;
  });
  await view.settle();
  const voice = (name: string) =>
    ({ id: name, name, saved: { url: name } }) as unknown as VoiceCard;
  return {
    state,
    played,
    reads: () => reads,
    press: async (name: string) => {
      void play.toggle(voice(name));
      await view.settle();
    },
    waiting: () => play.waiting,
    comes: async (name: string) => {
      through.get(name)?.();
      await settle();
      await view.settle();
    },
  };
}

test("only the last voice pressed is played, however late the first one is", async () => {
  const v = await voices();
  await v.press("slow");
  await v.press("fast");
  await v.comes("fast");
  assert.deepEqual(v.played, ["fast"]);
  await v.comes("slow");
  assert.deepEqual(v.played, ["fast"]);
  assert.equal(v.waiting(), null);
});

test("a voice does not cut into a clip started while it was made", async () => {
  const v = await voices();
  await v.press("slow");
  v.state.track = { id: "clip", name: "clip", url: async () => "" };
  await v.comes("slow");
  assert.deepEqual(v.played, []);
  assert.equal(v.waiting(), null);
});

test("pressing a voice again while it is made asks for it once", async () => {
  const v = await voices();
  await v.press("slow");
  await v.press("slow");
  assert.equal(v.reads(), 1);
  await v.comes("slow");
  assert.deepEqual(v.played, ["slow"]);
});

test("Before reads the recording once, and lets it go for the next clip's", async () => {
  const held: string[] = [];
  const { useBefore: use } = loadWithStubs<{ useBefore: typeof useBefore }>(
    new URL("../src/features/audio/records/record-page.ts", import.meta.url),
    {
      react,
      "@/features/library/api": {},
      "@/features/library/audio-playback": {
        usePlayback: () => ({ track: null }),
      },
      "@/lib/object-url-cache": {
        acquireObjectUrl: (key: string) => {
          held.push(key);
          return {
            url: Promise.resolve(key),
            release: () => held.splice(held.indexOf(key), 1),
          };
        },
      },
      "../api": {},
      "./record-sound": { useBlobSound: () => null, useItemSound: () => null },
    },
  );
  const trackOf = (id: string) => {
    let track: Track | undefined;
    const view = open(() => {
      track = use(
        { id: `audio:${id}`, audio: { workflow: "edit" } } as never,
        [],
        { source_saved: true } as never,
      )?.track;
      return null;
    });
    return view.settle().then(() => track as Track);
  };
  const [one, two] = [await trackOf("one"), await trackOf("two")];
  assert.equal(await one.url(), await one.url());
  assert.equal(held.length, 1);
  await two.url();
  assert.deepEqual(held, [await two.url()]);
});
