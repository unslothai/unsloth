// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** WebKitGTK MediaRecorder records 0 bytes (#9543): send WAV. */

export interface RecordedDataEvent {
  readonly data: Blob;
}

export interface SegmentRecorder {
  readonly state: RecordingState;
  readonly mimeType: string;
  start(timesliceMs?: number): void;
  stop(): void;
  addEventListener(
    type: "dataavailable",
    listener: (event: RecordedDataEvent) => void,
    options?: AddEventListenerOptions,
  ): void;
  addEventListener(
    type: "stop",
    listener: (event: Event) => void,
    options?: AddEventListenerOptions,
  ): void;
}

const OPUS_MIME_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus"];
// Apple WebKit encodes but lists only audio/mp4; platform excludes WebKitGTK.
const APPLE_WEBKIT = /iPad|iPhone|iPod|Macintosh|Mac OS X/;

export function mediaRecorderCanEncodeAudio(
  isTypeSupported: (type: string) => boolean = (type) =>
    typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(type),
  userAgent: string = typeof navigator === "undefined"
    ? ""
    : navigator.userAgent,
): boolean {
  if (OPUS_MIME_TYPES.some((type) => isTypeSupported(type))) return true;
  return APPLE_WEBKIT.test(userAgent);
}

const TARGET_SAMPLE_RATE = 16_000;
const BUFFER_FRAMES = 4096;
const BYTES_PER_SAMPLE = 2;
const WAV_HEADER_BYTES = 44;

export function encodeWav(
  samples: Float32Array,
  sampleRate: number,
): Uint8Array<ArrayBuffer> {
  const dataBytes = samples.length * BYTES_PER_SAMPLE;
  const bytes = new Uint8Array(WAV_HEADER_BYTES + dataBytes);
  const view = new DataView(bytes.buffer);
  const writeAscii = (offset: number, text: string) => {
    for (let index = 0; index < text.length; index += 1) {
      bytes[offset + index] = text.charCodeAt(index);
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * BYTES_PER_SAMPLE, true);
  view.setUint16(32, BYTES_PER_SAMPLE, true);
  view.setUint16(34, 8 * BYTES_PER_SAMPLE, true);
  writeAscii(36, "data");
  view.setUint32(40, dataBytes, true);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.min(1, Math.max(-1, samples[index]));
    view.setInt16(
      WAV_HEADER_BYTES + index * BYTES_PER_SAMPLE,
      sample < 0 ? sample * 0x8000 : sample * 0x7fff,
      true,
    );
  }
  return bytes;
}

function createAudioContext(): AudioContext {
  const Ctx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext })
      .webkitAudioContext;
  try {
    return new Ctx({ sampleRate: TARGET_SAMPLE_RATE });
  } catch {
    return new Ctx();
  }
}

export class PcmRecorder implements SegmentRecorder {
  readonly mimeType = "audio/wav";
  readonly sampleRate: number;

  static isSupported(): boolean {
    return (
      typeof window !== "undefined" &&
      window.isSecureContext &&
      typeof (
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: unknown })
          .webkitAudioContext
      ) === "function" &&
      navigator.mediaDevices?.getUserMedia !== undefined
    );
  }
  maxBytes = Number.POSITIVE_INFINITY;
  private recordingState: RecordingState = "inactive";
  private readonly context: AudioContext;
  private source: MediaStreamAudioSourceNode;
  private readonly processor: ScriptProcessorNode;
  private readonly sink: GainNode;
  private readonly chunks: Float32Array[] = [];
  private frames = 0;
  private readonly dataListeners: ((event: RecordedDataEvent) => void)[] = [];
  private readonly stopListeners: {
    listener: (event: Event) => void;
    once: boolean;
  }[] = [];

  constructor(stream: MediaStream) {
    this.context = createAudioContext();
    this.sampleRate = this.context.sampleRate;
    this.source = this.context.createMediaStreamSource(stream);
    this.processor = this.context.createScriptProcessor(BUFFER_FRAMES, 1, 1);
    this.processor.addEventListener("audioprocess", (event) => {
      if (this.recordingState !== "recording") return;
      const input = event.inputBuffer.getChannelData(0);
      // Copy reused buffer.
      this.chunks.push(new Float32Array(input));
      this.frames += input.length;
    });
    // A ScriptProcessorNode only runs if it reaches a destination.
    this.sink = this.context.createGain();
    this.sink.gain.value = 0;
    this.source.connect(this.processor);
    this.processor.connect(this.sink);
    this.sink.connect(this.context.destination);
  }

  get state(): RecordingState {
    return this.recordingState;
  }

  get recordedSeconds(): number {
    return this.frames / this.sampleRate;
  }

  pause(): void {
    if (this.recordingState !== "recording") return;
    this.recordingState = "paused";
    this.source.disconnect();
  }

  resume(stream: MediaStream): void {
    if (this.recordingState !== "paused") return;
    this.source = this.context.createMediaStreamSource(stream);
    this.source.connect(this.processor);
    this.recordingState = "recording";
    this.context.resume().catch(() => {
    });
  }

  bytesFor(seconds: number): number {
    return WAV_HEADER_BYTES + Math.ceil(seconds * this.sampleRate) * BYTES_PER_SAMPLE;
  }

  secondsWithin(maxBytes: number): number {
    const bytesPerSecond = this.sampleRate * BYTES_PER_SAMPLE;
    return Math.max(
      1,
      Math.floor((maxBytes - WAV_HEADER_BYTES) / bytesPerSecond) - 1,
    );
  }

  addEventListener(
    type: "dataavailable",
    listener: (event: RecordedDataEvent) => void,
    options?: AddEventListenerOptions,
  ): void;
  addEventListener(
    type: "stop",
    listener: (event: Event) => void,
    options?: AddEventListenerOptions,
  ): void;
  addEventListener(
    type: "dataavailable" | "stop",
    listener: ((event: RecordedDataEvent) => void) & ((event: Event) => void),
    options?: AddEventListenerOptions,
  ): void {
    if (type === "dataavailable") {
      this.dataListeners.push(listener);
      return;
    }
    this.stopListeners.push({ listener, once: options?.once === true });
  }

  start(_timesliceMs?: number): void {
    if (this.recordingState !== "inactive") return;
    this.recordingState = "recording";
    this.context.resume().catch(() => {
      // Running or self-resumed on mic grant.
    });
  }

  stop(): void {
    if (this.recordingState === "inactive") return;
    this.recordingState = "inactive";
    const fit = Math.floor((this.maxBytes - WAV_HEADER_BYTES) / BYTES_PER_SAMPLE);
    const samples = new Float32Array(Math.max(0, Math.min(this.frames, fit)));
    let offset = 0;
    for (const chunk of this.chunks) {
      if (offset >= samples.length) break;
      const part = chunk.subarray(0, samples.length - offset);
      samples.set(part, offset);
      offset += part.length;
    }
    this.chunks.length = 0;
    this.frames = 0;
    this.teardown();
    const data =
      samples.length === 0
        ? new Blob([])
        : new Blob([encodeWav(samples, this.sampleRate)], {
            type: this.mimeType,
          });
    const event = { data };
    for (const listener of this.dataListeners) listener(event);
    const stopEvent = new Event("stop");
    const listeners = this.stopListeners.slice();
    // Drop `once` listeners first: stop handlers add more.
    for (let index = this.stopListeners.length - 1; index >= 0; index -= 1) {
      if (this.stopListeners[index].once) this.stopListeners.splice(index, 1);
    }
    for (const entry of listeners) entry.listener(stopEvent);
  }

  discard(): void {
    if (this.tornDown) return;
    this.recordingState = "inactive";
    this.chunks.length = 0;
    this.frames = 0;
    this.teardown();
  }

  private tornDown = false;

  private teardown(): void {
    if (this.tornDown) return;
    this.tornDown = true;
    this.source.disconnect();
    this.processor.disconnect();
    this.sink.disconnect();
    this.context.close().catch(() => {
      // Already closing or closed.
    });
  }
}

type RecorderListener = ((event: RecordedDataEvent) => void) &
  ((event: Event) => void);

let mediaRecorderRefusedStart = false;
let pcmRefused = false;

/** Without uritranscodebin, WebKitGTK may offer Opus but refuse start() (#11939). */
class StartFallbackRecorder implements SegmentRecorder {
  private recorder: SegmentRecorder;
  private readonly stream: MediaStream;
  private readonly listeners: [
    "dataavailable" | "stop",
    RecorderListener,
    AddEventListenerOptions | undefined,
  ][] = [];

  constructor(stream: MediaStream, mimeType?: string) {
    this.stream = stream;
    this.recorder = new MediaRecorder(
      stream,
      mimeType ? { mimeType } : undefined,
    );
  }

  get state(): RecordingState {
    return this.recorder.state;
  }

  get mimeType(): string {
    return this.recorder.mimeType;
  }

  addEventListener(
    type: "dataavailable" | "stop",
    listener: RecorderListener,
    options?: AddEventListenerOptions,
  ): void {
    this.listeners.push([type, listener, options]);
    this.recorder.addEventListener(type as "stop", listener, options);
  }

  start(timesliceMs?: number): void {
    try {
      this.recorder.start(timesliceMs);
    } catch (error) {
      // Ended streams also get NotSupportedError: rethrow.
      if (
        (error as { name?: unknown } | null)?.name !== "NotSupportedError" ||
        !this.stream.active
      ) {
        throw error;
      }
      mediaRecorderRefusedStart = true;
      this.recorder = new PcmRecorder(this.stream);
      for (const [type, listener, options] of this.listeners) {
        this.recorder.addEventListener(type as "stop", listener, options);
      }
      this.recorder.start(timesliceMs);
    }
  }

  stop(): void {
    this.recorder.stop();
  }
}

export function createAudioRecorder(
  stream: MediaStream,
  mimeType?: string,
  preferWav = false,
): SegmentRecorder {
  if (mediaRecorderRefusedStart || !mediaRecorderCanEncodeAudio()) {
    return new PcmRecorder(stream);
  }
  if (preferWav && !pcmRefused) {
    try {
      return new PcmRecorder(stream);
    } catch {
      // Firefox: no 16 kHz graph for a microphone with another rate.
      pcmRefused = true;
    }
  }
  return new StartFallbackRecorder(stream, mimeType);
}
