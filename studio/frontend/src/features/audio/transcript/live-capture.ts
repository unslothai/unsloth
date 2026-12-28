// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { encodeWav } from "@/features/chat/adapters/pcm-recorder";
import {
  onMicrophoneLost,
  openDictationMicrophone,
  stopStream,
} from "@/features/chat/adapters/studio-web-speech-dictation-adapter";
import { microphoneOpened } from "../microphone";

const RATE = 16_000;
const BUFFER = 4096;

export interface LiveCapture {
  rate: number;
  level: () => number;
  stop: () => Blob;
}

function wavOf(parts: readonly Int16Array<ArrayBuffer>[], rate: number): Blob {
  const header = encodeWav(new Float32Array(0), rate);
  const bytes = parts.reduce((sum, part) => sum + part.byteLength, 0);
  const view = new DataView(header.buffer);
  view.setUint32(4, 36 + bytes, true);
  view.setUint32(40, bytes, true);
  return new Blob([header, ...parts], { type: "audio/wav" });
}

/** Older Firefox refuses a microphone at another rate than its own, so that is tried next. */
function listenTo(stream: MediaStream) {
  let problem: unknown;
  for (const options of [{ sampleRate: RATE }, undefined]) {
    let context: AudioContext | null = null;
    try {
      context = new AudioContext(options);
      return { context, source: context.createMediaStreamSource(stream) };
    } catch (error) {
      problem = error;
      void context?.close().catch(() => undefined);
    }
  }
  stopStream(stream);
  throw problem;
}

export async function openLiveCapture({
  wanted,
  onSamples,
  onLost,
}: {
  wanted: () => boolean;
  onSamples: (samples: Float32Array) => void;
  onLost: () => void;
}): Promise<LiveCapture | null> {
  const stream = await openDictationMicrophone(wanted);
  if (!stream) return null;
  microphoneOpened(stream);
  const { context, source } = listenTo(stream);
  const tap = context.createScriptProcessor(BUFFER, 1, 1);
  const sink = context.createGain();
  const parts: Int16Array<ArrayBuffer>[] = [];
  let level = 0;
  tap.onaudioprocess = ({ inputBuffer }) => {
    const samples = new Float32Array(inputBuffer.getChannelData(0));
    let sum = 0;
    const kept = new Int16Array(samples.length);
    samples.forEach((sample, index) => {
      sum += sample * sample;
      kept[index] = Math.max(-1, Math.min(1, sample)) * 0x7fff;
    });
    level = Math.min(1, Math.sqrt(sum / samples.length) * 7);
    parts.push(kept);
    onSamples(samples);
  };
  // The tap only runs while it reaches a destination.
  sink.gain.value = 0;
  source.connect(tap).connect(sink).connect(context.destination);
  void context.resume().catch(() => undefined);
  onMicrophoneLost(stream, onLost);
  return {
    rate: context.sampleRate,
    level: () => level,
    stop: () => {
      tap.onaudioprocess = null;
      source.disconnect();
      stopStream(stream);
      void context.close().catch(() => undefined);
      return wavOf(parts, context.sampleRate);
    },
  };
}
