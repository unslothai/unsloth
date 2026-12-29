// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Sound from "../src/features/audio/records/record-sound.ts";
import { jsxRuntime, open, react } from "./helpers/component-view.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const names = await import("../src/features/library/file-name.ts");
const shape = await import("../src/features/audio/records/sound-shape.ts");

const MB = 1024 * 1024;

type Item = { id: string; sizeBytes: number; updatedAt?: number; media?: { durationS: number } };

function sounds(item: Item, seconds: number | null, outline = true) {
  const did: string[] = [];
  (globalThis as { OfflineAudioContext?: unknown }).OfflineAudioContext = class {
    async decodeAudioData() {
      did.push("decode");
      return { numberOfChannels: 1, sampleRate: 100, getChannelData: () => new Float32Array(200) };
    }
  };
  const records = loadWithStubs<typeof Sound>(
    new URL("../src/features/audio/records/record-sound.ts", import.meta.url),
    {
      react,
      "@/features/library/api": {
        fetchLibraryBlob: async () => {
          did.push("download");
          return { size: item.sizeBytes, arrayBuffer: async () => new ArrayBuffer(0) };
        },
        fetchLibraryPeaks: async () => {
          did.push("outline");
          if (!outline) throw new Error("429");
          return { peaks: [0.1, 0.8, 0.3], seconds: 3601 };
        },
      },
      "@/features/library/file-name": names,
      "../components/waveform-decode": {
        UNKNOWN_BYTES_PER_SECOND: 16_000,
        secondsOf: async () => seconds,
      },
      "./sound-shape": shape,
    },
  );
  const full = { contentType: "audio/mpeg", audio: null, updatedAt: 1, ...item } as never;
  return { did, records, full };
}

async function read(item: Item, seconds: number | null) {
  const { did, records, full } = sounds(item, seconds);
  const sound = await records.readItemSound(full);
  return { did, seconds: sound.seconds };
}

test("a long upload is never decoded in the page", async () => {
  assert.deepEqual(await read({ id: "upload:hour", sizeBytes: 58 * MB }, 3600), {
    did: ["outline"],
    seconds: 3601,
  });
  assert.deepEqual(await read({ id: "upload:quiet", sizeBytes: 8 * MB }, 3600), {
    did: ["download", "outline"],
    seconds: 3600,
  });
});

test("short ones are decoded, and a clip that says its length may be large", async () => {
  assert.deepEqual((await read({ id: "upload:note", sizeBytes: MB }, 40)).did, ["download", "decode"]);
  const song = { id: "audio:song", sizeBytes: 50 * MB, media: { durationS: 240 } };
  assert.deepEqual((await read(song, null)).did, ["download", "decode"]);
});

async function player(item: Item, outline = true) {
  const { did, records, full } = sounds(item, 40, outline);
  const { useTrackSound } = loadWithStubs<{
    useTrackSound: (track: object, item: unknown) => Sound.RecordSound | null;
  }>(
    new URL("../src/features/audio/simple/player.tsx", import.meta.url),
    new Proxy({ react, "react/jsx-runtime": jsxRuntime, "../records/record-sound": records } as Record<string, unknown>, {
      has: () => true,
      get: (from, name) => from[String(name)] ?? {},
    }),
  );
  let sound: Sound.RecordSound | null = null;
  const drawn = open(() => {
    sound = useTrackSound({ id: item.id }, full);
    return null;
  });
  await drawn.settle();
  return { did, sound: sound as Sound.RecordSound | null };
}

test("the player draws the outline and downloads the clip only without one", async () => {
  const clip = { id: "audio:song", sizeBytes: 50 * MB, media: { durationS: 240 } };
  const drawn = await player(clip);
  assert.deepEqual(drawn.did, ["outline"]);
  assert.equal(drawn.sound?.seconds, 240);
  assert.equal(drawn.sound?.fine.length, 3);
  assert.deepEqual((await player(clip, false)).did, ["outline", "download", "decode"]);
});

test("a clip whose length nobody stored still says it in the player", async () => {
  assert.equal((await player({ id: "upload:note", sizeBytes: MB })).sound?.seconds, 3601);
});
