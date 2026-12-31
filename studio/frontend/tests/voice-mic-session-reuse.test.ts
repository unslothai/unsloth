// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { loadWithStubs } from "./helpers/module-stubs.ts";

type Bridge = typeof import("../src/features/chat/voice/voice-loop-bridge.ts");
type Adapter = typeof import("../src/features/chat/adapters/studio-voice-loop-adapter.ts");

class FakeTrack {
  readyState = "live";
  stopped = false;
  stop() {
    this.stopped = true;
    this.readyState = "ended";
  }
}

class FakeStream {
  track = new FakeTrack();
  getTracks() {
    return [this.track];
  }
  getAudioTracks() {
    return [this.track];
  }
}

class FakeAudioContext {
  sampleRate = 16000;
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
  static opened = 0;
  constructor() {
    FakeAudioContext.opened += 1;
  }
  static processor: { onaudioprocess: ((event: unknown) => void) | null } | null = null;
  createScriptProcessor() {
    const processor = { connect() {}, disconnect() {}, onaudioprocess: null };
    FakeAudioContext.processor = processor;
    return processor;
  }
  createGain() {
    return { gain: { value: 1 }, connect() {} };
  }
}

function world(
  options: {
    micDeviceId?: string;
    missing?: string;
    sttMissing?: boolean;
    transcript?: string;
    transcribe?: () => Promise<string>;
  } = {},
) {
  const sttPrompts: string[] = [];
  class NotDownloaded extends Error {}
  const mic: { exact: string | null }[] = [];
  const streams: FakeStream[] = [];
  const loads = { stt: 0, vad: 0 };
  const settings = { micDeviceId: options.micDeviceId ?? "default", sttModel: "whisper" };
  const runtime = {
    selectedSttModelId: "whisper",
    selectedVadModelId: "pulsevad",
    setVoiceHearing() {},
    setVoiceTranscribing() {},
    setSttSlotLoaded() {},
    setVadSlotLoaded() {},
  };
  Object.defineProperty(globalThis, "window", {
    value: { AudioContext: FakeAudioContext },
    configurable: true,
  });
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {
      mediaDevices: {
        getUserMedia: (constraints: { audio: { deviceId?: { exact: string } } }) => {
          const exact = constraints.audio.deviceId?.exact ?? null;
          mic.push({ exact });
          if (exact !== null && exact === options.missing) {
            return Promise.reject(Object.assign(new Error("gone"), { name: "NotFoundError" }));
          }
          const stream = new FakeStream();
          streams.push(stream);
          return Promise.resolve(stream);
        },
      },
    },
  });
  const bridge = loadWithStubs<Bridge>(
    new URL("../src/features/chat/voice/voice-loop-bridge.ts", import.meta.url),
    { react: { useSyncExternalStore: () => false } },
  );
  const adapter = loadWithStubs<Adapter>(
    new URL("../src/features/chat/adapters/studio-voice-loop-adapter.ts", import.meta.url),
    {
      "@/features/chat/adapters/pcm-recorder": { encodeWav: () => new ArrayBuffer(0) },
      "@/features/chat/stores/chat-runtime-store": {
        useChatRuntimeStore: { getState: () => runtime },
      },
      "@/features/chat/voice/barge-gate": {
        createBargeGate: () => ({ loudMs: 0 }),
        stepBargeGate: () => false,
      },
      "@/features/chat/voice/turn-complete": {
        isBackchannel: () => false,
        joinTurn: (a: string, b: string) => `${a} ${b}`,
        looksUnfinished: () => false,
      },
      "@/features/chat/voice/vad-client": {
        VadUnavailableError: class extends Error {},
        detectSpeech: () => Promise.resolve({ speech_ms: 1000 }),
        loadVadModel: () => {
          loads.vad += 1;
          return Promise.resolve("pulsevad");
        },
        markVadUnavailable: () => {},
        vadUnavailable: () => false,
      },
      "@/features/chat/voice/voice-loop-bridge": bridge,
      "@/features/settings/stores/stt-download-prompt-store": {
        requestSttDownload: (model: string) => sttPrompts.push(model),
      },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: { getState: () => settings },
      },
      "@/lib/toast": { toast: { error: () => {} } },
      "./stt-errors": { SttModelNotDownloadedError: NotDownloaded },
      "./studio-model-dictation-adapter": {
        loadSttModel: () => {
          loads.stt += 1;
          return options.sttMissing ? Promise.reject(new NotDownloaded("missing")) : Promise.resolve();
        },
        transcribeAudioBlob: options.transcribe ?? (() => Promise.resolve(options.transcript ?? "")),
      },
      "./studio-web-speech-dictation-adapter": {
        isMissingDeviceError: (error: { name?: string }) =>
          error?.name === "NotFoundError" || error?.name === "OverconstrainedError",
      },
    },
  );
  return { adapter, bridge, mic, streams, loads, settings, sttPrompts };
}

const settle = () => new Promise((r) => setTimeout(r, 0));

async function turns(adapter: Adapter, n: number) {
  for (let i = 0; i < n; i++) {
    const session = new adapter.StudioVoiceLoopAdapter().listen();
    await settle();
    session.cancel();
  }
}

test("voice turns share one mic stream and load VAD and STT once", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  await turns(w.adapter, 5);
  assert.equal(w.mic.length, 1);
  assert.equal(w.loads.stt, 1);
  assert.equal(w.loads.vad, 1);
  assert.equal(w.streams[0].track.stopped, false);
});

test("voice off releases the mic and the next session opens and loads again", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  await turns(w.adapter, 2);
  w.bridge.setLoopMode("off");
  assert.equal(w.streams[0].track.stopped, true);
  w.bridge.setLoopMode("active");
  await turns(w.adapter, 2);
  assert.equal(w.mic.length, 2);
  assert.equal(w.loads.stt, 2);
  assert.equal(w.loads.vad, 2);
});

test("a missing saved mic falls back once and is not retried for the session", async () => {
  const w = world({ micDeviceId: "gone-mic", missing: "gone-mic" });
  w.bridge.setLoopMode("active");
  await turns(w.adapter, 3);
  assert.deepEqual(w.mic, [{ exact: "gone-mic" }, { exact: null }]);
  // The fallback track ended (device unplugged): reopen the default, not the missing id.
  w.streams[0].track.stop();
  await turns(w.adapter, 2);
  assert.deepEqual(w.mic, [{ exact: "gone-mic" }, { exact: null }, { exact: null }]);
});

test("picking another mic mid-session reopens the stream", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  await turns(w.adapter, 1);
  w.settings.micDeviceId = "usb-mic";
  await turns(w.adapter, 2);
  assert.deepEqual(w.mic, [{ exact: null }, { exact: "usb-mic" }]);
  assert.equal(w.streams[0].track.stopped, true);
});

test("a finished turn blocks a re-arm until its transcript is submitted", async () => {
  const w = world({ transcript: "What is two plus two?" });
  w.bridge.setLoopMode("active");
  const submits: boolean[] = [];
  w.bridge.registerVoiceSubmit(() => submits.push(w.adapter.voiceSubmitPending()));
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  const loud = new Float32Array(4096).fill(0.2);
  for (let i = 0; i < 3; i++) {
    FakeAudioContext.processor?.onaudioprocess?.({ inputBuffer: { getChannelData: () => loud } });
  }
  // The composer lets go of the session here: a waiting re-arm used to start and clear the transcript.
  const atEnd: boolean[] = [];
  session.onSpeechEnd(() => atEnd.push(w.adapter.voiceSubmitPending()));
  await session.stop();
  assert.deepEqual(atEnd, [true]);
  assert.deepEqual(submits, []);
  await settle();
  assert.deepEqual(submits, [false]);
});

test("a missing speech-to-text model is asked for when listening starts, once per session", async () => {
  const w = world({ sttMissing: true });
  w.bridge.setLoopMode("active");
  for (let i = 0; i < 3; i++) {
    const session = new w.adapter.StudioVoiceLoopAdapter().listen();
    await settle();
    await settle();
    session.cancel();
  }
  assert.deepEqual(w.sttPrompts, ["whisper"]);
  w.bridge.setLoopMode("off");
  w.bridge.setLoopMode("active");
  const again = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  await settle();
  again.cancel();
  assert.deepEqual(w.sttPrompts, ["whisper", "whisper"]);
});

const hear = (level: number, n: number) => {
  const data = new Float32Array(4096).fill(level);
  for (let i = 0; i < n; i++) {
    FakeAudioContext.processor?.onaudioprocess?.({ inputBuffer: { getChannelData: () => data } });
  }
};

test("words said while the last clip is transcribed open the next session", async () => {
  const answers: ((text: string) => void)[] = [];
  const w = world({ transcribe: () => new Promise((resolve) => answers.push(resolve)) });
  w.bridge.setLoopMode("active");
  const first = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  const opened = FakeAudioContext.opened;
  hear(0.2, 3);
  const stopped = first.stop();
  await settle();
  hear(0.2, 3);
  answers[0]("first half");
  await stopped;
  await settle();

  const second = new w.adapter.StudioVoiceLoopAdapter().listen();
  let started = 0;
  second.onSpeechStart(() => (started += 1));
  await settle();
  assert.equal(started, 1);
  assert.equal(FakeAudioContext.opened, opened);
  const said: string[] = [];
  second.onSpeechEnd((result) => said.push(result.transcript));
  const done = second.stop();
  await settle();
  answers[1]("second half");
  await done;
  assert.deepEqual(said, ["second half"]);
  w.bridge.setLoopMode("off");
});

test("words said before a thread switch, or over the reply, never reach the next session", async () => {
  for (const cut of ["switch", "reply"]) {
    const w = world({ transcript: "first half" });
    w.bridge.setLoopMode("active");
    const first = new w.adapter.StudioVoiceLoopAdapter().listen();
    await settle();
    hear(0.2, 3);
    const stopped = first.stop();
    if (cut === "reply") w.bridge.registerVoicePlayback(() => true);
    hear(0.2, 3);
    if (cut === "reply") w.bridge.registerVoicePlayback(() => false);
    else w.adapter.clearHeldTurn();
    await stopped;
    await settle();
    const second = new w.adapter.StudioVoiceLoopAdapter().listen();
    let started = 0;
    second.onSpeechStart(() => (started += 1));
    await settle();
    assert.equal(started, 0, cut);
    second.cancel();
    w.bridge.setLoopMode("off");
  }
});
