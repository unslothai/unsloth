// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

// WebKitGTK advertises MediaRecorder and audio/mp4, then records nothing.
const CHROME_LINUX =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36";
const FIREFOX_LINUX =
  "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0";
const SAFARI_MAC =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";
const SAFARI_IOS =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
const WEBKITGTK_LINUX =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15";

const supports =
  (...types: string[]) =>
  (type: string) =>
    types.includes(type);

class FakeNode {
  connections: unknown[] = [];
  disconnected = false;
  connect(target: unknown): void {
    this.connections.push(target);
  }
  disconnect(): void {
    this.disconnected = true;
  }
}

class FakeGainNode extends FakeNode {
  gain = { value: 1 };
}

type AudioProcessListener = (event: {
  inputBuffer: { getChannelData: (channel: number) => Float32Array };
}) => void;

class FakeScriptProcessorNode extends FakeNode {
  listener: AudioProcessListener | null = null;
  addEventListener(_type: string, listener: AudioProcessListener): void {
    this.listener = listener;
  }
  emit(samples: Float32Array): void {
    this.listener?.({ inputBuffer: { getChannelData: () => samples } });
  }
}

class FakeAudioContext {
  static last: FakeAudioContext | null = null;
  static refuseRequestedRate = false;
  static requestedRate: number | undefined;

  sampleRate: number;
  destination = new FakeNode();
  processor = new FakeScriptProcessorNode();
  gain = new FakeGainNode();
  resumed = false;
  closed = false;

  constructor(options?: { sampleRate?: number }) {
    FakeAudioContext.requestedRate = options?.sampleRate;
    if (
      options?.sampleRate !== undefined &&
      FakeAudioContext.refuseRequestedRate
    ) {
      throw new Error("unsupported sample rate");
    }
    this.sampleRate = options?.sampleRate ?? 48_000;
    FakeAudioContext.last = this;
  }
  createMediaStreamSource(): FakeNode {
    return new FakeNode();
  }
  createScriptProcessor(): FakeScriptProcessorNode {
    return this.processor;
  }
  createGain(): FakeGainNode {
    return this.gain;
  }
  resume(): Promise<void> {
    this.resumed = true;
    return Promise.resolve();
  }
  close(): Promise<void> {
    this.closed = true;
    return Promise.resolve();
  }
}

Object.assign(globalThis, {
  window: { AudioContext: FakeAudioContext },
});

const {
  PcmRecorder,
  createAudioRecorder,
  encodeWav,
  mediaRecorderCanEncodeAudio,
} = await import("../src/features/chat/adapters/pcm-recorder.ts");

const newRecorder = () => {
  FakeAudioContext.last = null;
  return new PcmRecorder({} as unknown as MediaStream);
};

const wavOf = async (event: { data: Blob }) =>
  new DataView(await event.data.arrayBuffer());

const ascii = (view: DataView, offset: number, length: number) =>
  String.fromCharCode(
    ...Array.from({ length }, (_, i) => view.getUint8(offset + i)),
  );

test("an engine that offers an Opus container keeps MediaRecorder", () => {
  assert.equal(
    mediaRecorderCanEncodeAudio(
      supports("audio/webm;codecs=opus", "audio/webm"),
      CHROME_LINUX,
    ),
    true,
  );
  assert.equal(
    mediaRecorderCanEncodeAudio(
      supports("audio/ogg;codecs=opus"),
      FIREFOX_LINUX,
    ),
    true,
  );
});

test("Apple WebKit keeps MediaRecorder despite offering audio/mp4 alone", () => {
  assert.equal(
    mediaRecorderCanEncodeAudio(supports("audio/mp4"), SAFARI_MAC),
    true,
  );
  assert.equal(
    mediaRecorderCanEncodeAudio(supports("audio/mp4"), SAFARI_IOS),
    true,
  );
});

test("WebKitGTK offers audio/mp4 alone off an Apple platform, so it takes PCM", () => {
  assert.equal(
    mediaRecorderCanEncodeAudio(supports("audio/mp4"), WEBKITGTK_LINUX),
    false,
  );
  assert.equal(mediaRecorderCanEncodeAudio(supports(), WEBKITGTK_LINUX), false);
});

test("encodeWav writes a header the backend's container sniff accepts", () => {
  const wav = encodeWav(new Float32Array(8), 16_000);
  const view = new DataView(wav.buffer);
  // _sniff_audio_container() in studio/backend/routes/inference.py passes WAV through on these two fields.
  assert.equal(ascii(view, 0, 4), "RIFF");
  assert.equal(ascii(view, 8, 4), "WAVE");
  assert.equal(ascii(view, 12, 4), "fmt ");
  assert.equal(ascii(view, 36, 4), "data");
  assert.equal(view.getUint32(16, true), 16);
  assert.equal(view.getUint16(20, true), 1);
  assert.equal(view.getUint16(22, true), 1);
  assert.equal(view.getUint32(24, true), 16_000);
  assert.equal(view.getUint32(28, true), 32_000);
  assert.equal(view.getUint16(32, true), 2);
  assert.equal(view.getUint16(34, true), 16);
});

test("encodeWav sizes both length fields for the samples it was given", () => {
  const wav = encodeWav(new Float32Array(100), 16_000);
  const view = new DataView(wav.buffer);
  assert.equal(wav.length, 44 + 200);
  assert.equal(view.getUint32(4, true), 36 + 200);
  assert.equal(view.getUint32(40, true), 200);
});

test("encodeWav clamps rather than wrapping an out-of-range sample", () => {
  const wav = encodeWav(new Float32Array([0, 1, -1, 2.5, -2.5, 0.5]), 16_000);
  const view = new DataView(wav.buffer);
  const sample = (index: number) => view.getInt16(44 + index * 2, true);
  assert.equal(sample(0), 0);
  assert.equal(sample(1), 32_767);
  assert.equal(sample(2), -32_768);
  // Without the clamp, int16 overflow gives a loud opposite-sign click.
  assert.equal(sample(3), 32_767);
  assert.equal(sample(4), -32_768);
  assert.equal(sample(5), 16_383);
});

test("a recording is reported as one WAV dataavailable, then stop", async () => {
  const recorder = newRecorder();
  const events: string[] = [];
  let recorded: { data: Blob } | null = null;
  recorder.addEventListener("dataavailable", (event) => {
    events.push("dataavailable");
    recorded = event;
  });
  recorder.addEventListener("stop", () => events.push("stop"));

  assert.equal(recorder.state, "inactive");
  recorder.start(250);
  assert.equal(recorder.state, "recording");
  FakeAudioContext.last?.processor.emit(new Float32Array([1, -1]));
  FakeAudioContext.last?.processor.emit(new Float32Array([0, 0.5]));
  recorder.stop();

  assert.deepEqual(events, ["dataavailable", "stop"]);
  assert.equal(recorder.state, "inactive");
  assert.ok(recorded);
  const event = recorded as { data: Blob };
  assert.equal(event.data.type, "audio/wav");
  const view = await wavOf(event);
  assert.equal(view.byteLength, 44 + 8);
  assert.equal(view.getInt16(44, true), 32_767);
  assert.equal(view.getInt16(46, true), -32_768);
  assert.equal(view.getInt16(50, true), 16_383);
});

test("samples outside a started recording are not captured", async () => {
  const recorder = newRecorder();
  let recorded: { data: Blob } | null = null;
  recorder.addEventListener("dataavailable", (event) => {
    recorded = event;
  });
  // The graph is live from construction, so pre-start samples must be dropped.
  FakeAudioContext.last?.processor.emit(new Float32Array([0.25, 0.25]));
  recorder.start();
  FakeAudioContext.last?.processor.emit(new Float32Array([0.5]));
  recorder.stop();
  FakeAudioContext.last?.processor.emit(new Float32Array([0.75, 0.75]));

  const view = await wavOf(recorded as unknown as { data: Blob });
  assert.equal(view.byteLength, 44 + 2);
  assert.equal(view.getInt16(44, true), 16_383);
});

test("stopping releases the audio graph and the context", () => {
  const recorder = newRecorder();
  const context = FakeAudioContext.last;
  recorder.start();
  recorder.stop();
  assert.equal(context?.closed, true);
  assert.equal(context?.processor.disconnected, true);
  assert.equal(context?.gain.disconnected, true);
  // A ScriptProcessorNode must reach the destination to run; muted so the mic is not played back.
  assert.equal(context?.gain.gain.value, 0);
});

test("a recording that collected nothing reports no bytes", () => {
  const recorder = newRecorder();
  let recorded: { data: Blob } | null = null;
  recorder.addEventListener("dataavailable", (event) => {
    recorded = event;
  });
  recorder.start();
  recorder.stop();
  // Callers treat zero bytes as silence; the decoder could refuse a bare header.
  assert.equal((recorded as unknown as { data: Blob }).data.size, 0);
});

test("a repeated stop does not emit a second recording", () => {
  const recorder = newRecorder();
  let dataEvents = 0;
  recorder.addEventListener("dataavailable", () => {
    dataEvents += 1;
  });
  recorder.start();
  recorder.stop();
  recorder.stop();
  assert.equal(dataEvents, 1);
});

test("a once stop listener is dropped before the handlers run", () => {
  const recorder = newRecorder();
  let onceCalls = 0;
  let persistentCalls = 0;
  recorder.addEventListener("stop", () => {
    persistentCalls += 1;
    // The dictation adapter adds listeners from a stop handler, so one-shots must already be removed.
    recorder.addEventListener("stop", () => {
      persistentCalls += 10;
    });
  });
  recorder.addEventListener(
    "stop",
    () => {
      onceCalls += 1;
    },
    { once: true },
  );
  recorder.start();
  recorder.stop();
  assert.equal(onceCalls, 1);
  assert.equal(persistentCalls, 1);
});

test("capture asks for Whisper's rate and accepts the device rate instead", () => {
  FakeAudioContext.refuseRequestedRate = false;
  const atTargetRate = newRecorder();
  assert.equal(FakeAudioContext.requestedRate, 16_000);
  assert.equal(atTargetRate.sampleRate, 16_000);

  FakeAudioContext.refuseRequestedRate = true;
  try {
    const atDeviceRate = newRecorder();
    assert.equal(atDeviceRate.sampleRate, 48_000);
  } finally {
    FakeAudioContext.refuseRequestedRate = false;
  }
});

test("secondsWithin keeps a WAV inside the upload cap", () => {
  const recorder = newRecorder();
  const cap = 25 * 1024 * 1024;
  const seconds = recorder.secondsWithin(cap);
  assert.equal(seconds, 818);
  const inFlightBytes = 4096 * 2;
  assert.ok(44 + seconds * 32_000 + inFlightBytes < cap);
});

test("a server that wants WAV gets it, unless this browser cannot record it", () => {
  class OpusRecorder {
    static isTypeSupported = () => true;
  }
  Object.assign(globalThis, { MediaRecorder: OpusRecorder });
  const refused = "createMediaStreamSource" as const;
  const working = FakeAudioContext.prototype[refused];
  const stream = {} as unknown as MediaStream;
  const wav = (prefer?: boolean) =>
    createAudioRecorder(stream, "audio/webm", prefer) instanceof PcmRecorder;
  try {
    assert.equal(wav(), false);
    assert.equal(wav(true), true);
    FakeAudioContext.prototype[refused] = () => {
      throw new Error("different sample-rate");
    };
    assert.equal(wav(true), false);
  } finally {
    FakeAudioContext.prototype[refused] = working;
    delete (globalThis as { MediaRecorder?: unknown }).MediaRecorder;
  }
});

test("a MediaRecorder that refuses to start falls back to PCM", () => {
  let startError = new Error("device lost");
  let constructed = 0;
  class RefusingMediaRecorder {
    static isTypeSupported = (type: string) =>
      type === "audio/webm;codecs=opus";
    state = "inactive";
    mimeType = "audio/webm;codecs=opus";
    constructor() {
      constructed += 1;
    }
    addEventListener(): void {}
    start(): void {
      throw startError;
    }
    stop(): void {}
  }
  Object.assign(globalThis, { MediaRecorder: RefusingMediaRecorder });
  const stream = { active: true } as unknown as MediaStream;

  assert.throws(() => createAudioRecorder(stream).start(250), /device lost/);

  startError = Object.assign(new Error("unsupported"), {
    name: "NotSupportedError",
  });
  // So is the same error name for a stream whose tracks have ended.
  const ended = { active: false } as unknown as MediaStream;
  assert.throws(() => createAudioRecorder(ended).start(250), /unsupported/);
  const recorder = createAudioRecorder(stream, "audio/webm;codecs=opus");
  const events: string[] = [];
  let recorded: { data: Blob } | null = null;
  recorder.addEventListener("dataavailable", (event) => {
    events.push("dataavailable");
    recorded = event;
  });
  recorder.addEventListener("stop", () => events.push("stop"), { once: true });
  recorder.start(250);
  assert.equal(recorder.state, "recording");
  assert.equal(recorder.mimeType, "audio/wav");
  FakeAudioContext.last?.processor.emit(new Float32Array([1, -1]));
  recorder.stop();
  assert.deepEqual(events, ["dataavailable", "stop"]);
  assert.equal((recorded as unknown as { data: Blob }).data.type, "audio/wav");
  recorder.start();
  recorder.stop();
  assert.deepEqual(events, ["dataavailable", "stop", "dataavailable"]);

  assert.equal(constructed, 3);
  assert.ok(createAudioRecorder(stream) instanceof PcmRecorder);
  assert.equal(constructed, 3);
  delete (globalThis as { MediaRecorder?: unknown }).MediaRecorder;
});

// --- Neither call site may construct a MediaRecorder directly again ----------

test("the recording call sites go through the shared recorder or raw capture", () => {
  for (const path of [
    "../src/features/chat/adapters/studio-model-dictation-adapter.ts",
    "../src/features/audio/hooks/use-audio-source.ts",
  ]) {
    const source = readFileSync(new URL(path, import.meta.url), "utf8");
    assert.equal(
      source.includes("new MediaRecorder("),
      false,
      `${path} must not construct a MediaRecorder directly: WebKitGTK's records nothing`,
    );
    // Dictation reads raw PCM so it can cut at a pause; the Audio page keeps the
    // MediaRecorder wrapper with its PCM fallback.
    const records = path.includes("studio-model-dictation")
      ? source.includes("new PcmCapture(")
      : source.includes("createAudioRecorder(");
    assert.equal(records, true, path);
  }
});

test("discard tears the graph down without encoding or firing events", () => {
  const recorder = newRecorder();
  const events: string[] = [];
  recorder.addEventListener("dataavailable", () => events.push("dataavailable"));
  recorder.addEventListener("stop", () => events.push("stop"));
  recorder.start();
  FakeAudioContext.last?.processor.emit(new Float32Array([0.5, 0.5]));
  recorder.discard();
  assert.deepEqual(events, []);
  assert.equal(recorder.state, "inactive");
  assert.equal(FakeAudioContext.last?.closed, true);
  recorder.stop();
  assert.deepEqual(events, []);
});

test("stop trims the WAV to maxBytes", async () => {
  const recorder = newRecorder();
  let recorded: { data: Blob } | null = null;
  recorder.addEventListener("dataavailable", (event) => {
    recorded = event;
  });
  recorder.maxBytes = 44 + 3 * 2;
  recorder.start();
  FakeAudioContext.last?.processor.emit(new Float32Array([0.5, 0.5]));
  FakeAudioContext.last?.processor.emit(new Float32Array([0.5, 0.5]));
  recorder.stop();
  assert.ok(recorded);
  assert.equal((recorded as { data: Blob }).data.size, 44 + 3 * 2);
});

test("PCM recording is supported without MediaRecorder", () => {
  const saved = {
    window: Object.getOwnPropertyDescriptor(globalThis, "window"),
    navigator: Object.getOwnPropertyDescriptor(globalThis, "navigator"),
    MediaRecorder: Object.getOwnPropertyDescriptor(globalThis, "MediaRecorder"),
  };
  const define = (key: string, value: unknown) =>
    Object.defineProperty(globalThis, key, { value, configurable: true, writable: true });
  try {
    define("MediaRecorder", undefined);
    define("navigator", { mediaDevices: { getUserMedia: async () => ({}) } });
    define("window", { isSecureContext: true, AudioContext: FakeAudioContext });
    assert.equal(PcmRecorder.isSupported(), true);
    define("window", {
      isSecureContext: true,
      webkitAudioContext: FakeAudioContext,
    });
    assert.equal(PcmRecorder.isSupported(), true);
    define("window", { isSecureContext: false, AudioContext: FakeAudioContext });
    assert.equal(PcmRecorder.isSupported(), false);
    define("window", { isSecureContext: true });
    assert.equal(PcmRecorder.isSupported(), false);
  } finally {
    for (const [key, descriptor] of Object.entries(saved)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete (globalThis as Record<string, unknown>)[key];
    }
  }
});

test("bytesFor sizes a WAV at the recorder's actual rate", () => {
  FakeAudioContext.refuseRequestedRate = true;
  try {
    const recorder = newRecorder();
    assert.equal(recorder.sampleRate, 48_000);
    assert.equal(recorder.bytesFor(1), 44 + 96_000);
  } finally {
    FakeAudioContext.refuseRequestedRate = false;
  }
});

test("discard closes a recorder that was never started, once", () => {
  const recorder = newRecorder();
  const context = FakeAudioContext.last;
  let closes = 0;
  if (context) {
    const close = context.close.bind(context);
    context.close = () => {
      closes += 1;
      return close();
    };
  }
  recorder.discard();
  assert.equal(context?.closed, true);
  assert.equal(context?.processor.disconnected, true);
  recorder.discard();
  recorder.stop();
  assert.equal(closes, 1);
});
