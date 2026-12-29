// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import * as clipSpeculation from "../src/features/chat/voice/clip-speculation.ts";
import * as hearingHint from "../src/features/chat/voice/hearing-hint.ts";
import * as heldEdit from "../src/features/chat/voice/held-edit.ts";
import * as layaOutcomes from "../src/features/chat/voice/laya-outcomes.ts";
import * as micHealth from "../src/features/chat/voice/mic-health.ts";
import * as turnAudio from "../src/features/chat/voice/turn-audio.ts";
import * as turnFuser from "../src/features/chat/voice/turn-fuser.ts";
import * as voiceModeOptions from "../src/features/chat/voice/voice-mode-options.ts";
import * as voiceModels from "../src/features/chat/voice/voice-models.ts";
import * as turnComplete from "../src/features/chat/voice/turn-complete.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

type Bridge = typeof import("../src/features/chat/voice/voice-loop-bridge.ts");
type Adapter = typeof import("../src/features/chat/adapters/studio-voice-loop-adapter.ts");

class FakeTrack extends EventTarget {
  readyState = "live";
  label = "fake mic";
  muted = false;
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

const processors: { onaudioprocess: ((event: unknown) => void) | null }[] = [];

class FakeAudioContext {
  static opened = 0;
  constructor() {
    FakeAudioContext.opened += 1;
  }
  sampleRate = 16000;
  state = "running";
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
    const processor = { connect() {}, disconnect() {}, onaudioprocess: null };
    processors.push(processor);
    return processor;
  }
  createGain() {
    return { gain: { value: 1 }, connect() {}, disconnect() {} };
  }
}

function world(
  options: {
    micDeviceId?: string;
    missing?: string;
    sttLoad?: () => Promise<void>;
    turnWarm?: () => Promise<void>;
    transcribe?: (wav: Blob, opts: { signal?: AbortSignal }) => Promise<string>;
  } = {},
) {
  const mic: { exact: string | null }[] = [];
  const streams: FakeStream[] = [];
  const loads = { stt: 0, vad: 0, turn: 0 };
  const traces: { event: string; data: Record<string, unknown> }[] = [];
  const settings = { micDeviceId: options.micDeviceId ?? "default", sttModel: "whisper" };
  const runtime = {
    selectedSttModelId: "whisper",
    selectedVadModelId: "pulsevad",
    setVoiceHearing() {},
    setVoiceTranscribing() {},
    setSttSlotLoaded() {},
    setVadSlotLoaded() {},
    voiceInputsLoading: false,
    setVoiceInputsLoading(loading: boolean) {
      runtime.voiceInputsLoading = loading;
    },
  };
  Object.defineProperty(globalThis, "window", {
    value: {
      AudioContext: FakeAudioContext,
      addEventListener() {},
      removeEventListener() {},
    },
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
        resetBargeGate: () => {},
        stepBargeGate: () => false,
      },
      "@/features/chat/voice/clip-speculation": clipSpeculation,
      "@/features/chat/voice/hearing-hint": hearingHint,
      "@/features/chat/voice/held-edit": heldEdit,
      "@/features/chat/voice/turn-audio": turnAudio,
      "@/features/chat/voice/turn-fuser": turnFuser,
      "@/features/chat/voice/voice-mode-options": voiceModeOptions,
      "@/features/chat/voice/turn-end": loadWithStubs(new URL("../src/features/chat/voice/turn-end.ts", import.meta.url), {
        "@/features/auth": { authFetch: () => Promise.reject(new Error("offline")) },
      }),
      "@/features/chat/voice/voice-models": voiceModels,
      "@/features/settings/lib/stt-download-mirror": { isTrackingSttDownload: () => false },
      "@/lib/api-base": { isTauri: false },
      "@/features/chat/voice/laya-outcomes": layaOutcomes,
      "@/features/chat/voice/mic-health": micHealth,
      "@/features/chat/voice/voice-decisions": {
        publishSttDecision: () => {},
        publishVadDecision: () => {},
      },
      "@/features/chat/voice/voice-models-client": {
        JUDGE_SEND_THRESHOLD: 0.5,
        judgeTurnComplete: () => Promise.resolve(null),
        warmTurnModel: () => {
          loads.turn += 1;
          return options.turnWarm?.() ?? Promise.resolve();
        },
        reportLayaOutcome: () => {},
      },
      "@/features/chat/voice/voice-spectrum": {
        attachInputSpectrum: () => {},
        detachInputSpectrum: () => {},
      },
      "@/features/chat/voice/voice-trace": {
        voiceTrace: (event: string, data: Record<string, unknown>) => traces.push({ event, data }),
      },
      "@/i18n": { translate: (key: string) => key },
      "@/features/chat/voice/turn-complete": {
        ...turnComplete,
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
        minSpeechMs: (_bars: unknown, barge: boolean) => (barge ? 100 : 250),
        vadUnavailable: () => false,
      },
      "@/features/chat/voice/voice-loop-bridge": bridge,
      "@/features/settings/stores/stt-download-prompt-store": { requestSttDownload: () => {} },
      "@/features/settings/stores/voice-settings-store": {
        useVoiceSettingsStore: { getState: () => settings, subscribe: () => () => {} },
      },
      "@/lib/toast": { toast: { error: () => {} } },
      "./stt-errors": { SttModelNotDownloadedError: class extends Error {} },
      "./studio-model-dictation-adapter": {
        loadSttModel: () => {
          loads.stt += 1;
          return options.sttLoad?.() ?? Promise.resolve();
        },
        transcribeAudioBlob: (wav: Blob, opts: { signal?: AbortSignal }) =>
          options.transcribe?.(wav, opts) ?? Promise.resolve(""),
        openSttLive: () => null,
      },
      "./studio-web-speech-dictation-adapter": {
        isMissingDeviceError: (error: { name?: string }) =>
          error?.name === "NotFoundError" || error?.name === "OverconstrainedError",
      },
    },
  );
  const loopSettings = () => ({ micTarget: "stt", dictationLanguage: "", turnEnding: "wait", turnJudgeBar: 0.5, ...settings });
  adapter.setVoiceLoopPorts({
    runtime: () => ({ sttSlotDownload: null, models: [], params: { checkpoint: "" }, ...runtime }) as never,
    settings: () => loopSettings() as never,
    onMicDeviceChange: () => () => {},
    setHearing: () => {},
    setTranscribing: () => {},
    setHeldForEdit: () => {},
    setSttSlotLoaded: () => {},
    setSttSlotDownload: () => {},
    setVadSlotLoaded: () => {},
    setVoiceInputsLoading: (loading) => runtime.setVoiceInputsLoading(loading),
    useVadFallback: () => {},
  });
  return { adapter, bridge, mic, streams, loads, settings, runtime, traces };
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

test("a re-acquire drops the shared stream, so the next listen opens a fresh one", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  w.adapter.reacquireMic("silent");
  assert.equal(w.streams[0].track.stopped, true);
  session.cancel();
  await turns(w.adapter, 2);
  assert.equal(w.mic.length, 2);
  assert.equal(w.streams[1].track.stopped, false);
  w.bridge.setLoopMode("off");
});

test("muting drops mic frames before they reach VAD, STT or barge-in, and keeps the stream", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  w.adapter.setMicMuted(true);
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  const frame = {
    get inputBuffer(): never {
      throw new Error("a muted frame was read");
    },
  };
  processors.at(-1)?.onaudioprocess?.(frame);
  assert.equal(w.streams[0].track.stopped, false);
  w.adapter.setMicMuted(false);
  assert.throws(() => processors.at(-1)?.onaudioprocess?.(frame), /a muted frame was read/);
  session.cancel();
  await turns(w.adapter, 1);
  assert.equal(w.mic.length, 1);
  w.bridge.setLoopMode("off");
});

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

test("no frame is taken until STT and the turn model are up, and the orb shows loading until then", async () => {
  const stt = deferred();
  const turn = deferred();
  const w = world({ sttLoad: () => stt.promise, turnWarm: () => turn.promise });
  w.bridge.setLoopMode("active");
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  const frame = {
    get inputBuffer(): never {
      throw new Error("frame read");
    },
  };
  const process = () => processors.at(-1)?.onaudioprocess?.(frame);
  assert.equal(w.runtime.voiceInputsLoading, true);
  process();
  stt.resolve();
  await settle();
  process();
  assert.equal(w.runtime.voiceInputsLoading, true);
  turn.resolve();
  await settle();
  assert.equal(w.runtime.voiceInputsLoading, false);
  assert.throws(process, /frame read/);
  session.cancel();
  // Later turns in the session are not gated again and load nothing more.
  await turns(w.adapter, 1);
  assert.equal(w.runtime.voiceInputsLoading, false);
  assert.deepEqual(w.loads, { stt: 1, vad: 1, turn: 1 });
  w.bridge.setLoopMode("off");
});

test("a slower load of the model picked before never takes the gate from the new model's session", async (t) => {
  const slow = deferred();
  const fast = deferred();
  const pending = [slow.promise, fast.promise];
  const w = world({ sttLoad: () => pending.shift() ?? Promise.resolve() });
  w.bridge.setLoopMode("active");
  const first = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  first.cancel();
  w.runtime.selectedSttModelId = "parakeet";
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  // An open session keeps a timer running, so a failed assertion would hang the file.
  t.after(() => {
    session.cancel();
    w.bridge.setLoopMode("off");
  });
  await settle();
  const process = () =>
    processors.at(-1)?.onaudioprocess?.({
      get inputBuffer(): never {
        throw new Error("frame read");
      },
    });
  fast.resolve();
  await settle();
  assert.throws(process, /frame read/);
  slow.resolve();
  await settle();
  assert.throws(process, /frame read/);
  assert.equal(w.runtime.voiceInputsLoading, false);
});

test("a failed STT load stops gating, so its error reaches the user instead of a silent mic", async () => {
  const w = world({ sttLoad: () => Promise.reject(new Error("not downloaded")) });
  w.bridge.setLoopMode("active");
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  await settle();
  assert.equal(w.runtime.voiceInputsLoading, false);
  session.cancel();
  w.bridge.setLoopMode("off");
});

test("the shared track's mute and unmute are traced with whether a reply was playing", async () => {
  const w = world();
  w.bridge.setLoopMode("active");
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  w.bridge.registerVoicePlayback(() => true);
  const track = w.streams[0].track;
  track.dispatchEvent(new Event("mute"));
  w.bridge.registerVoicePlayback(() => false);
  track.dispatchEvent(new Event("unmute"));
  const mic = w.traces.filter((t) => t.event.startsWith("mic.") && t.event !== "mic.open");
  assert.deepEqual(
    mic.map((t) => [t.event, t.data.playback]),
    [
      ["mic.muted", true],
      ["mic.unmuted", false],
    ],
  );
  assert.equal(typeof mic[1].data.mutedMs, "number");
  w.bridge.registerVoicePlayback(null);
  session.cancel();
  w.bridge.setLoopMode("off");
});

const hear = (level: number, n: number) => {
  const data = new Float32Array(4096).fill(level);
  for (let i = 0; i < n; i++) {
    processors.at(-1)?.onaudioprocess?.({ inputBuffer: { getChannelData: () => data } });
  }
};

test("words said while the last clip is transcribed open the next session", async () => {
  const answers: ((text: string) => void)[] = [];
  const w = world({ transcribe: () => new Promise((resolve) => answers.push(resolve)) });
  w.bridge.setLoopMode("active");
  const first = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  await settle();
  const opened = FakeAudioContext.opened;
  hear(0.2, 3);
  const stopped = first.stop();
  await settle();
  hear(0.2, 3);
  answers[0]("The first half.");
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
  answers[1]("The second half.");
  await done;
  assert.deepEqual(said, ["The second half."]);
  w.bridge.setLoopMode("off");
});

test("words said before a thread switch, over the reply or on a muted mic never reach the next session", async () => {
  for (const cut of ["switch", "reply", "muted"]) {
    const w = world({ transcribe: () => Promise.resolve("The first half.") });
    w.bridge.setLoopMode("active");
    const first = new w.adapter.StudioVoiceLoopAdapter().listen();
    await settle();
    await settle();
    hear(0.2, 3);
    const stopped = first.stop();
    if (cut === "reply") w.bridge.registerVoicePlayback(() => true);
    if (cut === "muted") w.adapter.setMicMuted(true);
    hear(0.2, 3);
    w.adapter.setMicMuted(false);
    w.bridge.registerVoicePlayback(() => false);
    if (cut === "switch") w.adapter.clearHeldTurn();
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

test("voice off while a turn is being transcribed aborts that STT request", async () => {
  const signals: AbortSignal[] = [];
  const w = world({
    transcribe: (_wav, opts) => {
      if (opts.signal) signals.push(opts.signal);
      return new Promise(() => {});
    },
  });
  w.bridge.setLoopMode("active");
  const session = new w.adapter.StudioVoiceLoopAdapter().listen();
  await settle();
  await settle();
  const p = processors.at(-1);
  const feed = (rms: number, n: number) => {
    for (let i = 0; i < n; i++) {
      const data = new Float32Array(4096).fill(rms);
      p?.onaudioprocess?.({ inputBuffer: { getChannelData: () => data } });
    }
  };
  feed(0.005, 10);
  feed(0.2, 6);
  void session.stop();
  for (let i = 0; i < 5 && signals.length === 0; i++) await settle();
  assert.equal(signals.length, 1, "the turn reached STT");
  assert.equal(signals[0].aborted, false);
  session.cancel();
  assert.equal(signals[0].aborted, true);
  w.bridge.setLoopMode("off");
});
