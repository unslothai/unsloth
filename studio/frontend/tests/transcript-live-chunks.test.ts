// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  type LiveChunk,
  LiveCutter,
  fallsBehind,
  joinLive,
} from "../src/features/audio/transcript/live-chunks.ts";
import { open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const RATE = 16_000;
function talk(seconds: number, quiet: readonly (readonly [number, number])[] = []) {
  return Float32Array.from({ length: seconds * RATE }, (_, i) => {
    const at = i / RATE;
    const noise = 0.001 * Math.sin(i * 1.7);
    if (quiet.some(([from, to]) => at >= from && at < to)) return noise;
    return noise + 0.2 * Math.sin((i * 2 * Math.PI * 180) / RATE) * (0.6 + 0.4 * Math.sin(at * 9));
  });
}
function cutAll(samples: Float32Array): LiveChunk[] {
  const cutter = new LiveCutter(RATE);
  const chunks: LiveChunk[] = [];
  for (let at = 0; at < samples.length; at += 4096) {
    const chunk = cutter.push(samples.subarray(at, at + 4096));
    if (chunk) chunks.push(chunk);
  }
  const rest = cutter.flush();
  return rest ? [...chunks, rest] : chunks;
}

test("a piece ends in the first pause after four seconds", () => {
  const [first] = cutAll(talk(8, [[2, 2.6], [4.8, 5.3]]));
  assert.ok(first.seconds > 4.8 && first.seconds < 5.3, String(first.seconds));
  assert.equal(first.speech, true);
});

test("without a pause it ends by six seconds, and no sample is lost", () => {
  const samples = talk(20);
  const chunks = cutAll(samples);
  assert.ok(chunks.slice(0, -1).every(({ seconds }) => seconds >= 4 && seconds <= 6.3));
  assert.equal(chunks.reduce((sum, chunk) => sum + chunk.samples.length, 0), samples.length);
});

test("silence is cut away but not worth sending", () => {
  assert.ok(cutAll(talk(9, [[0, 9]])).every(({ speech }) => !speech));
});

test("a model slower than the talking falls behind; its first piece may take twice as long", () => {
  assert.equal(fallsBehind([]), false);
  assert.equal(fallsBehind([{ seconds: 5, took: 9 }, { seconds: 5, took: 4 }]), false);
  assert.equal(fallsBehind([{ seconds: 5, took: 11 }]), true);
  const slow = { seconds: 5, took: 6 };
  const quick = { seconds: 5, took: 1 };
  assert.equal(fallsBehind([slow, slow, slow, slow]), true);
  assert.equal(fallsBehind([quick, quick, quick, slow]), false);
});

test("pieces join with a space, except where the script has none", () => {
  assert.equal(joinLive("Hello there.", " How are you? "), "Hello there. How are you?");
  assert.equal(joinLive("", "Hi"), "Hi");
  assert.equal(joinLive("你好。", "世界"), "你好。世界");
  assert.equal(joinLive("Hi", " "), "Hi");
});

type Live = ReturnType<typeof import("../src/features/audio/transcript/use-live-transcript.ts").useLiveTranscript>;

function recording({ loads = true, sends = true }: { loads?: boolean; sends?: boolean } = {}) {
  const at = { active: { current: true }, sends, over: 0, kept: [] as (string | null)[], release: () => {} };
  const uploading = new Promise<void>((go) => {
    at.release = go;
  });
  const { useLiveTranscript } = loadWithStubs<typeof import("../src/features/audio/transcript/use-live-transcript.ts")>(
    new URL("../src/features/audio/transcript/use-live-transcript.ts", import.meta.url),
    {
      react,
      "@/features/chat/adapters/studio-model-dictation-adapter": { transcribeAudioBlob: async () => "words" },
      "@/features/chat/adapters/pcm-recorder": { encodeWav: () => new Uint8Array(44) },
      "@/features/library/audio-playback": { stopLibraryAudio: () => undefined },
      "@/lib/api-base": { isTauri: false },
      "../api": {
        uploadAudioInput: async () => {
          await uploading;
          if (!at.sends) throw new Error("The server is away.");
          return { id: "in1", duration_s: 9, expires_at: null };
        },
      },
      "../audio-workspace-constants": { RECORDING_MAX_SECONDS: 1800 },
      "../hooks/audio-source-state": { micErrorMessage: String },
      "./live-capture": { openLiveCapture: async () => ({ rate: RATE, level: () => 0, stop: () => new Blob(["sound"]) }) },
      "./live-chunks": { LiveCutter, fallsBehind, joinLive },
    },
  );
  let live = {} as Live;
  const view = open(() => {
    live = useLiveTranscript({
      activeRef: at.active,
      prepare: async () => (loads ? { model: "m", engine: "e" } : null),
      onOver: () => {
        at.over += 1;
      },
      onRecorded: (source) => void at.kept.push(source?.id ?? null),
    });
    return null;
  });
  const start = async (words: boolean) => {
    await view.settle();
    void live.start({ words, language: "", vocabulary: "", connection: null });
    await view.settle();
    assert.equal(live.phase, "on");
  };
  return { at, view, start, now: () => live };
}

Object.assign(globalThis, {
  window: {
    setTimeout: (run: () => void, ms: number) => {
      const timer = setTimeout(run, ms);
      timer.unref();
      return timer;
    },
    clearTimeout,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  },
});

test("a recording stops short of the half hour a connection takes, even when the timer is late", async () => {
  const { setTimeout: real } = window;
  const waits: number[] = [];
  window.setTimeout = ((run: () => void, ms: number) => {
    waits.push(ms);
    return real(run, ms);
  }) as typeof window.setTimeout;
  const { start, now } = recording();
  await start(false);
  window.setTimeout = real;
  now().discard();
  assert.equal(waits.length, 1);
  assert.ok(waits[0] <= 1798_000 && waits[0] > 1780_000, String(waits[0]));
});

test("leaving the page while recording keeps the recording", async () => {
  const { at, view, start, now } = recording();
  await start(false);
  at.active.current = false;
  await view.settle();
  assert.equal(now().phase, "closing");
  at.release();
  await view.settle();
  assert.deepEqual([now().phase, at.kept, at.over], ["off", ["in1"], 0]);
});

test("a model that does not load leaves the recording running", async () => {
  const { at, view, start, now } = recording({ loads: false });
  await start(true);
  assert.match(now().note ?? "", /still being recorded/);
  void now().stop();
  at.release();
  await view.settle();
  assert.deepEqual([at.kept, at.over], [["in1"], 0]);
});

test("a recording that cannot be sent is held until it can", async () => {
  const { at, view, start, now } = recording({ sends: false });
  at.release();
  await start(false);
  void now().stop();
  await view.settle();
  assert.deepEqual(at.kept, [null]);
  assert.deepEqual(now().unsent.map(({ why }) => why), ["The server is away."]);
  await now().sendAgain(now().unsent[0]);
  await view.settle();
  assert.equal(now().unsent.length, 1);
  at.sends = true;
  await now().sendAgain(now().unsent[0]);
  await view.settle();
  assert.deepEqual([now().unsent.length, at.kept, now().phase], [0, [null, "in1"], "off"]);
});

test("the microphone is opened at its own rate where 16 kHz is refused, and let go when nothing works", async () => {
  let stopped = 0;
  let opened = 0;
  let refuse = (rate: number): boolean => rate === RATE;
  const node = { connect: () => node, disconnect: () => undefined, gain: { value: 1 } };
  Object.assign(globalThis, {
    AudioContext: class {
      sampleRate: number;
      constructor(options?: { sampleRate: number }) {
        this.sampleRate = options?.sampleRate ?? 48_000;
      }
      createMediaStreamSource() {
        if (refuse(this.sampleRate)) throw new Error("different sample-rate");
        return node;
      }
      createScriptProcessor = () => node;
      createGain = () => node;
      resume = async () => undefined;
      close = async () => undefined;
    },
  });
  const { openLiveCapture } = loadWithStubs<typeof import("../src/features/audio/transcript/live-capture.ts")>(
    new URL("../src/features/audio/transcript/live-capture.ts", import.meta.url),
    {
      "@/features/chat/adapters/pcm-recorder": { encodeWav: () => new Uint8Array(44) },
      "@/features/chat/adapters/studio-web-speech-dictation-adapter": {
        onMicrophoneLost: () => undefined,
        openDictationMicrophone: async () => ({}),
        stopStream: () => {
          stopped += 1;
        },
      },
      "../microphone": {
        microphoneOpened: () => {
          opened += 1;
        },
      },
    },
  );
  const ask = () => openLiveCapture({ wanted: () => true, onSamples: () => undefined, onLost: () => undefined });
  assert.equal((await ask())?.rate, 48_000);
  assert.deepEqual([opened, stopped], [1, 0]);
  refuse = () => true;
  await assert.rejects(ask(), /different sample-rate/);
  assert.equal(stopped, 1);
});
