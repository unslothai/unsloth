// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Player from "../src/features/library/audio-playback.ts";
import { joinParts } from "../src/features/library/song-parts.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const settle = () => new Promise((resolve) => setTimeout(resolve, 5));

class FakeAudio extends EventTarget {
  static made: FakeAudio[] = [];
  src = "";
  paused = true;
  ended = false;
  seeking = false;
  readyState = 1;
  duration = 60;
  muted = false;
  volume = 1;
  playbackRate = 1;
  sought: number[] = [];
  plays = 0;
  onplay?: () => void;
  onpause?: () => void;
  onloadedmetadata?: () => void;
  ontimeupdate?: (() => void) | null;
  #at = 0;
  constructor() {
    super();
    FakeAudio.made.push(this);
  }
  get currentTime() {
    return this.#at;
  }
  set currentTime(at: number) {
    this.#at = at;
    this.sought.push(at);
  }
  moveTo(at: number) {
    this.#at = at;
  }
  canPlay() {
    this.readyState = 4;
    this.dispatchEvent(new Event("canplay"));
  }
  async play() {
    this.plays += 1;
    this.paused = false;
    this.onplay?.();
  }
  pause() {
    if (this.paused) return;
    this.paused = true;
    this.onpause?.();
  }
  load = () => undefined;
  removeAttribute = () => undefined;
}

function player(mixer?: object, join = async () => new Blob()) {
  FakeAudio.made = [];
  const levels = new Map<string, { gain: { value: number } }>();
  Object.assign(globalThis, {
    Audio: FakeAudio,
    AudioContext:
      mixer &&
      function AudioContext() {
        return mixer;
      },
    document: { querySelectorAll: () => [], addEventListener: () => undefined },
  });
  const module = loadWithStubs<typeof Player>(
    new URL("../src/features/library/audio-playback.ts", import.meta.url),
    {
      "@/i18n": { translate: (key: string) => key },
      "@/lib/toast": {
        toast: { error: (title: unknown) => assert.fail(String(title)) },
      },
      "@/lib/object-url-cache": {},
      react: {},
      "./api": {},
      "./file-name": {},
      "./song-parts": {
        joinParts: join,
        levelsFor: (_source: object, ids: string[]) => {
          levels.clear();
          for (const id of ids) levels.set(id, { gain: { value: 1 } });
          return levels;
        },
      },
    },
  );
  return { ...module, levels };
}

const part = (id: string) => ({ id, url: async () => id });
const song = {
  ...part("voice"),
  id: "split:1",
  name: "Song",
  first: "voice",
  layers: [part("drums"), part("bass")],
};
const clip = { ...part("clip"), name: "Clip" };

test("parts in players of their own begin together, once all of them can play", async () => {
  const p = player();
  await p.playTrack(song, 20);
  const [main, drums, bass] = FakeAudio.made;
  main.onloadedmetadata?.();
  main.canPlay();
  drums.canPlay();
  await settle();
  assert.deepEqual(
    [main, drums, bass].map(({ plays }) => plays),
    [0, 0, 0],
  );
  bass.canPlay();
  await settle();
  assert.deepEqual(
    [main, drums, bass].map(({ plays }) => plays),
    [1, 1, 1],
  );
  assert.deepEqual(
    [main, drums, bass].map(({ currentTime }) => currentTime),
    [20, 20, 20],
  );
  p.stopLibraryAudio();
});

test("a part is only sought again when it is really lost, and a jump takes them all along", async () => {
  const p = player();
  await p.playTrack(song);
  const all = FakeAudio.made;
  all[0].onloadedmetadata?.();
  for (const audio of all) audio.canPlay();
  await settle();
  const [main, drums, bass] = all;
  for (const audio of all) audio.sought = [];
  main.moveTo(10);
  drums.moveTo(9.9);
  bass.moveTo(9.5);
  main.ontimeupdate?.();
  assert.deepEqual([drums.sought, bass.sought], [[], [10]]);
  p.seekTo(30);
  await settle();
  assert.deepEqual(
    all.map(({ currentTime }) => currentTime),
    [30, 30, 30],
  );
  assert.deepEqual(
    all.map(({ paused }) => paused),
    [false, false, false],
  );
  assert.equal(p.getPlayback().playing, true);
  p.pausePlayback();
  assert.deepEqual(
    all.map(({ paused }) => paused),
    [true, true, true],
  );
  p.stopLibraryAudio();
});

const running = () => {
  const mixer = {
    state: "suspended",
    createMediaElementSource: () => ({}),
    resume: async () => {
      mixer.state = "running";
    },
    suspend: async () => {
      mixer.state = "suspended";
    },
  };
  return mixer;
};

test("a split song is one sound with a level for each part, and other clips keep their own player", async () => {
  const mixer = running();
  const p = player(mixer);
  await p.playTrack(song);
  const [whole, alone] = FakeAudio.made;
  assert.equal(alone.plays, 0);
  assert.match(whole.src, /^blob:/);
  assert.equal(whole.paused, false);
  p.setQuiet(new Set(["drums"]));
  p.setLevel("bass", 0.4);
  assert.deepEqual(
    [...p.levels].map(([id, { gain }]) => [id, gain.value]),
    [
      ["voice", 1],
      ["drums", 0],
      ["bass", 0.4],
    ],
  );
  assert.deepEqual([whole.muted, whole.volume], [false, 1]);
  whole.onloadedmetadata?.();
  p.pausePlayback();
  assert.equal(mixer.state, "suspended");
  p.resumePlayback();
  assert.equal(mixer.state, "running");
  await p.playTrack(clip);
  assert.deepEqual(
    [whole.paused, alone.src, alone.paused],
    [true, "clip", false],
  );
  assert.equal(mixer.state, "suspended");
  p.stopLibraryAudio();
});

test("when the parts cannot be joined they still play", async () => {
  const p = player(running(), async () => {
    throw new Error("too long");
  });
  await p.playTrack(song);
  assert.deepEqual(FakeAudio.made.map(({ src }) => src).slice(1), [
    "voice",
    "",
    "",
  ]);
  for (const audio of FakeAudio.made.slice(1)) audio.canPlay();
  await settle();
  assert.deepEqual(
    FakeAudio.made.slice(1).map(({ plays }) => plays),
    [1, 1, 1],
  );
  p.stopLibraryAudio();
});

test("joined parts keep their order, their sides and their time", async () => {
  const sounds: Record<string, number[][]> = {
    voice: [
      [0.5, 0, 0],
      [-0.5, 0, 0],
    ],
    drums: [[0, 1, 0, 1]],
  };
  Object.assign(globalThis, {
    fetch: async (url: string) => ({ ok: true, arrayBuffer: async () => url }),
  });
  const decode = async (data: unknown) => {
    const sides = sounds[data as string];
    return {
      length: sides[0].length,
      numberOfChannels: sides.length,
      sampleRate: 48000,
      getChannelData: (i: number) => sides[i],
    };
  };
  const blob = await joinParts(
    ["voice", "drums"],
    decode as never,
    new AbortController().signal,
  );
  const view = new DataView(await blob.arrayBuffer());
  assert.deepEqual(
    [
      view.getUint16(22, true),
      view.getUint32(24, true),
      view.getUint32(64, true),
    ],
    [4, 48000, 3 * 4 * 2],
  );
  const samples = Array.from(
    { length: 12 },
    (_, i) => Math.round((view.getInt16(68 + i * 2, true) / 32767) * 10) / 10,
  );
  assert.deepEqual(samples, [0.5, -0.5, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0]);
});
