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

function sounds(item: Item, seconds: number | null, outline = true, held?: Promise<void>, pause = async () => true) {
  const did: string[] = [];
  (globalThis as { OfflineAudioContext?: unknown }).OfflineAudioContext = class {
    async decodeAudioData() {
      did.push("decode");
      await held;
      return { numberOfChannels: 1, sampleRate: 100, getChannelData: () => new Float32Array(200) };
    }
  };
  const records = loadWithStubs<typeof Sound>(
    new URL("../src/features/audio/records/record-sound.ts", import.meta.url),
    {
      react,
      "@/components/file-viewer/file-text": { pause },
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

const stubbed = (own: Record<string, unknown>) =>
  new Proxy(own, { has: () => true, get: (from, name) => from[String(name)] ?? {} });

async function player(item: Item, outline = true) {
  const { did, records, full } = sounds(item, 40, outline);
  const simple = loadWithStubs<{
    useTrackSound: (track: object, item: unknown) => Sound.RecordSound | null;
  }>(
    new URL("../src/features/audio/simple/player.tsx", import.meta.url),
    stubbed({ react, "react/jsx-runtime": jsxRuntime, "../records/record-sound": records }),
  );
  let sound: Sound.RecordSound | null = null;
  const drawn = open(() => {
    sound = simple.useTrackSound({ id: item.id }, full);
    return null;
  });
  await drawn.settle();
  return { did, sound: sound as Sound.RecordSound | null, records, full, simple };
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

test("the small player of the other pages reads the outline only, too", async () => {
  const { did, records, full, simple } = await player({ id: "audio:song", sizeBytes: 50 * MB, media: { durationS: 240 } });
  const { default: NowPlaying } = loadWithStubs<{ default: () => unknown }>(
    new URL("../src/features/audio/records/now-playing.tsx", import.meta.url),
    stubbed({
      react: { ...react, useLayoutEffect: () => undefined },
      "react/jsx-runtime": jsxRuntime,
      "@tanstack/react-router": { useNavigate: () => undefined, useRouterState: () => "/library" },
      "@/components/clear-corner-cards": { ClearCornerCards: "ClearCornerCards" },
      "@/features/library/audio-playback": { usePlayback: () => ({ track: { id: "audio:song", item: full } }), usePlaybackOf: () => "loaded" },
      "@/features/library/store": { useLibraryStore: () => [full] },
      "@/hooks/use-ui-space-scale": { useUiSpaceScale: () => 1 },
      "../components/waveform-peaks": { formatSeconds: String },
      "./clock": { useClock: () => 0, useGoneAfterEnd: () => false },
      "./use-record": {
        recordTitle: () => "Song",
        useRecord: () => ({ title: "Song", length: records.useItemSounds([full])[0]?.seconds }),
      },
      "../simple/clip-list": { ClipArt: "ClipArt" },
      "../simple/look": { PlayMark: "PlayMark", SmallButton: "SmallButton", scaled: String },
      "../simple/player": simple,
      "../simple/wave": { Wave: "Wave" },
    }),
  );
  const drawn = open(NowPlaying);
  await drawn.settle();
  assert.equal(drawn.find("Wave")[0].props.length, 240);
  assert.deepEqual(did, ["outline"]);
});

test("closing a clip midway stops the reading, and one that another card shows goes on", async () => {
  const clip = { id: "audio:song", sizeBytes: 50 * MB, media: { durationS: 240 } };
  let decoded = () => {};
  const held = new Promise<void>((go) => {
    decoded = go;
  });
  const { did, records, full } = sounds(clip, 40, true, held);
  const card = () => {
    let sound: Sound.RecordSound | null = null;
    const view = open(() => {
      sound = records.useItemSounds([full])[0];
      return null;
    });
    return { ...view, sound: () => sound };
  };
  const [first, second] = [card(), card()];
  await first.settle();
  await second.settle();
  assert.deepEqual(did, ["download", "decode"]);
  first.close();
  await second.settle();
  decoded();
  await second.settle();
  assert.equal(second.sound()?.seconds, 2);
  assert.equal(first.sound(), null);

  let go = () => {};
  const waits = new Promise<void>((done) => {
    go = done;
  });
  const other = sounds(clip, 40, true, waits);
  let closed: Sound.RecordSound | null = null;
  const view = open(() => {
    closed = other.records.useItemSounds([other.full])[0];
    return null;
  });
  await view.settle();
  view.close();
  await new Promise((done) => setImmediate(done));
  const again = open(() => {
    closed = other.records.useItemSounds([other.full])[0];
    return null;
  });
  await again.settle();
  assert.deepEqual(other.did, ["download", "decode", "download", "decode"]);
  go();
  await again.settle();
  assert.equal((closed as Sound.RecordSound | null)?.seconds, 2);
  assert.ok(!other.did.includes("outline"));
});
