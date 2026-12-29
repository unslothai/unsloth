// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import type * as Sound from "../src/features/audio/records/record-sound.ts";
import { registerBundlerResolver } from "./helpers/kit.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

registerBundlerResolver();
const names = await import("../src/features/library/file-name.ts");
const shape = await import("../src/features/audio/records/sound-shape.ts");

const MB = 1024 * 1024;

async function read(
  item: { id: string; sizeBytes: number; media?: { durationS: number } },
  seconds: number | null,
) {
  const did: string[] = [];
  (globalThis as { OfflineAudioContext?: unknown }).OfflineAudioContext = class {
    async decodeAudioData() {
      did.push("decode");
      return { numberOfChannels: 1, sampleRate: 100, getChannelData: () => new Float32Array(200) };
    }
  };
  const { readItemSound } = loadWithStubs<typeof Sound>(
    new URL("../src/features/audio/records/record-sound.ts", import.meta.url),
    {
      react: {},
      "@/features/library/api": {
        fetchLibraryBlob: async () => {
          did.push("download");
          return { size: item.sizeBytes, arrayBuffer: async () => new ArrayBuffer(0) };
        },
        fetchLibraryPeaks: async () => {
          did.push("outline");
          return [0.1, 0.8, 0.3];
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
  const sound = await readItemSound({ contentType: "audio/mpeg", audio: null, ...item } as never);
  return { did, seconds: sound.seconds };
}

test("a long upload is never decoded in the page", async () => {
  assert.deepEqual(await read({ id: "upload:hour", sizeBytes: 58 * MB }, 3600), {
    did: ["outline"],
    seconds: null,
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
