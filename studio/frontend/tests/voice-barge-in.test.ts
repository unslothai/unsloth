// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as bargeGate from "../src/features/chat/voice/barge-gate.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Bridge = typeof import("../src/features/chat/voice/voice-loop-bridge.ts");
type Adapter = typeof import("../src/features/chat/adapters/studio-voice-loop-adapter.ts");
type Arm = typeof import("../src/features/chat/voice/arm-dictation.ts");

type Processor = { onaudioprocess: ((e: unknown) => void) | null; connect(): void; disconnect(): void };

function world() {
  const processors: Processor[] = [];
  const events: string[] = [];
  const vad: { resolve: (r: { speech_ms: number }) => void }[] = [];
  class FakeAudioContext {
    sampleRate = 48000;
    destination = {};
    resume() {
      return Promise.resolve();
    }
    close() {
      return Promise.resolve();
    }
    createMediaStreamSource() {
      return { connect() {}, disconnect() {} };
    }
    createScriptProcessor() {
      const p: Processor = { connect() {}, disconnect() {}, onaudioprocess: null };
      processors.push(p);
      return p;
    }
    createGain() {
      return { gain: { value: 1 }, connect() {} };
    }
  }
  const track = { readyState: "live", stop() {} };
  Object.defineProperty(globalThis, "window", { value: { AudioContext: FakeAudioContext }, configurable: true });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: () => Promise.resolve({ getTracks: () => [track], getAudioTracks: () => [track] }),
      },
    },
  });
  const runtime = {
    selectedSttModelId: "whisper",
    selectedVadModelId: "pulsevad",
    setVoiceHearing() {},
    setVoiceTranscribing() {},
    setSttSlotLoaded() {},
    setVadSlotLoaded() {},
  };
  const bridge = loadWithStubs<Bridge>(
    new URL("../src/features/chat/voice/voice-loop-bridge.ts", import.meta.url),
    { react: { useSyncExternalStore: () => false } },
  );
  const adapter = loadWithStubs<Adapter>(
    new URL("../src/features/chat/adapters/studio-voice-loop-adapter.ts", import.meta.url),
    {
      "@/features/chat/adapters/pcm-recorder": { encodeWav: () => new ArrayBuffer(0) },
      "@/features/chat/stores/chat-runtime-store": { useChatRuntimeStore: { getState: () => runtime } },
      "@/features/chat/voice/barge-gate": bargeGate,
      "@/features/chat/voice/turn-complete": {
        isBackchannel: () => false,
        joinTurn: (a: string, b: string) => `${a} ${b}`,
        looksUnfinished: () => false,
      },
      "@/features/chat/voice/vad-client": {
        VadUnavailableError: class extends Error {},
        detectSpeech: () =>
          new Promise((resolve) => {
            events.push("vad asked");
            vad.push({ resolve });
          }),
        loadVadModel: () => Promise.resolve("pulsevad"),
        markVadUnavailable: () => {},
        vadUnavailable: () => false,
      },
      "@/features/chat/voice/voice-loop-bridge": bridge,
      "@/features/settings/stores/stt-download-prompt-store": { requestSttDownload: () => {} },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: { getState: () => ({ micDeviceId: "default", sttModel: "whisper" }) },
      },
      "@/lib/toast": { toast: { error: () => {} } },
      "./stt-errors": { SttModelNotDownloadedError: class extends Error {} },
      "./studio-model-dictation-adapter": {
        loadSttModel: () => Promise.resolve(),
        transcribeAudioBlob: () => Promise.resolve(""),
      },
      "./studio-web-speech-dictation-adapter": { isMissingDeviceError: () => false },
    },
  );
  bridge.setLoopMode("active");
  bridge.registerVoicePlayback(() => true);
  bridge.registerVoiceBargeIn(() => events.push("pause"));
  bridge.registerVoiceBargeAbort(() => events.push("resume"));
  return { adapter, bridge, processors, events, vad };
}

const settle = () => new Promise((r) => setTimeout(r, 0));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

function frames(p: Processor, rms: number, n: number) {
  for (let i = 0; i < n; i++) {
    const data = new Float32Array(4096).fill(rms);
    p.onaudioprocess?.({ inputBuffer: { getChannelData: () => data } });
  }
}

async function listening() {
  const w = world();
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  await settle();
  const p = w.processors.at(-1);
  assert.ok(p?.onaudioprocess);
  frames(p, 0.005, 10);
  return { ...w, session, p };
}

test("the reply pauses as soon as the gate passes, before the detector answers", async () => {
  const w = await listening();
  frames(w.p, 0.2, 3);
  assert.deepEqual(w.events, ["pause", "vad asked"]);
  w.session.cancel();
});

test("a detector no lets the paused reply play on", async () => {
  const w = await listening();
  frames(w.p, 0.2, 3);
  w.vad[0].resolve({ speech_ms: 0 });
  await settle();
  assert.deepEqual(w.events, ["pause", "vad asked", "resume"]);
  w.session.cancel();
});

test("a detector slower than the wait counts as speech and keeps the reply paused", async () => {
  const w = await listening();
  frames(w.p, 0.2, 3);
  await sleep(350);
  w.vad[0].resolve({ speech_ms: 0 });
  await settle();
  assert.equal(w.events.includes("resume"), false);
  w.session.cancel();
});

test("a session ending while the detector is asked does not leave the reply paused", async () => {
  const w = await listening();
  frames(w.p, 0.2, 3);
  w.session.cancel();
  assert.deepEqual(w.events, ["pause", "vad asked", "resume"]);
});

test("dictation arms after a slow previous session ends, not after a capped retry", async () => {
  const { armDictationWhenFree } = loadWithStubs<Arm>(
    new URL("../src/features/chat/voice/arm-dictation.ts", import.meta.url),
    {},
  );
  let busy = true;
  let starts = 0;
  const listeners = new Set<() => void>();
  armDictationWhenFree({
    busy: () => busy,
    wanted: () => true,
    start: () => starts++,
    subscribe: (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  });
  // Well past the old 8 x 60 ms give-up while STT on the last clip is still running.
  await sleep(600);
  for (const l of [...listeners]) l();
  assert.equal(starts, 0);
  busy = false;
  for (const l of [...listeners]) l();
  assert.equal(starts, 1);
  assert.equal(listeners.size, 0);
});

test("voice off while waiting drops the pending arm", () => {
  const { armDictationWhenFree } = loadWithStubs<Arm>(
    new URL("../src/features/chat/voice/arm-dictation.ts", import.meta.url),
    {},
  );
  let wanted = true;
  let starts = 0;
  const listeners = new Set<() => void>();
  armDictationWhenFree({
    busy: () => wanted,
    wanted: () => wanted,
    start: () => starts++,
    subscribe: (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
  });
  wanted = false;
  for (const l of [...listeners]) l();
  assert.equal(starts, 0);
  assert.equal(listeners.size, 0);
});

test("the reply's mic arms through the event-driven wait in both re-arm paths", async () => {
  const { readSrc } = await import("./helpers/kit.ts");
  const engine = readSrc("features/chat/voice/voice-engine.tsx");
  assert.doesNotMatch(engine, /if \(n < 8\) setTimeout\(\(\) => arm\(n \+ 1\), 60\)/);
  assert.equal(engine.match(/armDictationWhenFree\(\{/g)?.length, 2);
});
